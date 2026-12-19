"""Core assistant service integrating tasks, reminders, schedule, shortcuts, voice, and AI.

Restores and unifies functionality from assistent.py, voice.py, app.py, and backend.py.
"""

from __future__ import annotations

import datetime
import logging
import os
import re
import threading
import time
import webbrowser
from typing import Any, Dict, Iterator, List, Optional, Tuple

from backend.ai_service import generate_ai_reply, is_complex_query, stream_ai_reply
from backend.database import (
    ChatHistory,
    ReminderItem,
    TaskItem,
    get_db_session,
    get_or_create_user,
    get_setting,
    save_chat,
)
from backend.voice_service import voice_manager

logger = logging.getLogger(__name__)

WEBSITE_SHORTCUTS: Dict[str, Dict[str, str]] = {
    "google": {"name": "Google", "url": "https://www.google.com"},
    "youtube": {"name": "YouTube", "url": "https://www.youtube.com"},
    "wikipedia": {"name": "Wikipedia", "url": "https://www.wikipedia.org"},
    "spotify": {"name": "Spotify", "url": "https://open.spotify.com"},
}

# In-memory store for recent triggered reminders & pending confirmations
_triggered_notifications: List[Dict[str, Any]] = []
_pending_confirmations: Dict[str, Dict[str, Any]] = {}
_notif_lock = threading.Lock()
_scheduler_started = False


def send_desktop_notification(title: str, message: str) -> bool:
    """Send a desktop notification where supported, failing gracefully."""
    try:
        from plyer import notification

        notification.notify(
            title=title,
            message=message,
            app_name="FutureSelf AI",
            timeout=6,
        )
        return True
    except Exception as exc:
        logger.debug("Desktop notification unavailable: %s", exc)
        return False


def _reminder_loop() -> None:
    """Background loop that checks SQLite reminders and triggers notifications + voice."""
    while True:
        try:
            now = time.time()
            due_items: List[Dict[str, Any]] = []
            with get_db_session() as db:
                due = (
                    db.query(ReminderItem)
                    .filter(ReminderItem.triggered == False, ReminderItem.remind_at <= now)  # noqa: E712
                    .all()
                )
                for item in due:
                    item.triggered = True
                    item.announced = True
                    due_items.append(
                        {
                            "id": item.id,
                            "message": item.message,
                            "remind_at": item.remind_at,
                            "triggered_at": now,
                        }
                    )

            for item in due_items:
                msg = f"Reminder: {item['message']}"
                logger.info("Triggering reminder #%s: %s", item["id"], item["message"])
                voice_manager.say(msg)
                send_desktop_notification("FutureSelf AI Reminder", item["message"])
                with _notif_lock:
                    if not any(existing["id"] == item["id"] for existing in _triggered_notifications):
                        _triggered_notifications.append(item)
                    if len(_triggered_notifications) > 25:
                        _triggered_notifications.pop(0)
        except Exception as exc:
            logger.error("Reminder loop error: %s", exc)
        time.sleep(1.0)


def start_reminder_scheduler() -> None:
    global _scheduler_started
    if not _scheduler_started:
        _scheduler_started = True
        threading.Thread(target=_reminder_loop, daemon=True).start()


def get_recent_triggered_reminders() -> List[Dict[str, Any]]:
    """Return only unacknowledged triggered reminders currently present in SQLite."""
    with get_db_session() as db:
        user = get_or_create_user(db)
        rows = (
            db.query(ReminderItem)
            .filter(
                ReminderItem.user_id == user.id,
                ReminderItem.triggered == True,  # noqa: E712
                ReminderItem.acknowledged == False,  # noqa: E712
            )
            .order_by(ReminderItem.remind_at.asc())
            .all()
        )
        return [
            {
                "id": r.id,
                "message": r.message,
                "remind_at": r.remind_at,
                "triggered_at": r.remind_at,
            }
            for r in rows
        ]


def remove_triggered_notification(reminder_id: int) -> None:
    with _notif_lock:
        _triggered_notifications[:] = [
            item for item in _triggered_notifications if item.get("id") != reminder_id
        ]


def acknowledge_reminder(reminder_id: int) -> bool:
    remove_triggered_notification(reminder_id)
    with get_db_session() as db:
        row = db.query(ReminderItem).filter(ReminderItem.id == reminder_id).first()
        if not row:
            return False
        row.acknowledged = True
        db.flush()
        return True


def acknowledge_all_reminders() -> int:
    with _notif_lock:
        _triggered_notifications.clear()
    with get_db_session() as db:
        user = get_or_create_user(db)
        rows = (
            db.query(ReminderItem)
            .filter(
                ReminderItem.user_id == user.id,
                ReminderItem.triggered == True,  # noqa: E712
                ReminderItem.acknowledged == False,  # noqa: E712
            )
            .all()
        )
        for row in rows:
            row.acknowledged = True
        db.flush()
        return len(rows)


# ================== TIME & SCHEDULE HELPERS ==================
def parse_hhmm(hhmm: str) -> int:
    try:
        h, m = map(int, hhmm.split(":"))
        return h * 60 + m
    except Exception:
        return 0


def get_time_from_query(q: str) -> Optional[int]:
    match = re.search(r"(\d{1,2}):?(\d{2})?\s*(am|pm)", q.lower())
    if match:
        hour = int(match.group(1))
        minute = int(match.group(2)) if match.group(2) else 0
        period = match.group(3)
        if period == "pm" and hour != 12:
            hour += 12
        if period == "am" and hour == 12:
            hour = 0
        return hour * 60 + minute
    return None


def get_schedule_summary(target_minutes: Optional[int] = None) -> Dict[str, Any]:
    now = datetime.datetime.now()
    current_minutes = now.hour * 60 + now.minute
    check_minutes = target_minutes if target_minutes is not None else current_minutes

    with get_db_session() as db:
        user = get_or_create_user(db)
        tasks = (
            db.query(TaskItem)
            .filter(TaskItem.user_id == user.id)
            .order_by(TaskItem.start.asc(), TaskItem.id.asc())
            .all()
        )
        task_list = [
            {"id": t.id, "task": t.task, "start": t.start, "end": t.end, "done": t.done}
            for t in tasks
        ]

    current_task = None
    for t in task_list:
        start = parse_hhmm(t["start"])
        end = parse_hhmm(t["end"])
        if end < start:  # Overnight block e.g. 23:00-07:30
            if check_minutes >= start or check_minutes <= end:
                current_task = t
                break
        elif start <= check_minutes <= end:
            current_task = t
            break

    pending_tasks = [t for t in task_list if not t["done"]]
    suggestions: List[str] = []
    if current_task:
        if current_task["done"]:
            suggestions.append(f"You already completed '{current_task['task']}'. Great discipline!")
        else:
            suggestions.append(f"Current scheduled block ({current_task['start']}–{current_task['end']}): {current_task['task']}.")

    if 6 <= now.hour < 12:
        suggestions.append("Morning focus window: ideal for your 5–10 daily DSA problems or core study.")
    elif 12 <= now.hour < 17:
        suggestions.append("Afternoon block: balance college work, revision, and a short recharge.")
    elif 17 <= now.hour < 21:
        suggestions.append("Evening growth window: great for AI/ML practice, English speaking, or a walk.")
    else:
        suggestions.append("Night wind-down: wrap up Night Study, read 5 pages, and prepare for rest.")

    if pending_tasks:
        top_pending = ", ".join(t["task"] for t in pending_tasks[:3])
        suggestions.append(f"Top pending tasks ({len(pending_tasks)} remaining): {top_pending}.")
    else:
        suggestions.append("All daily tasks are completed! Amazing consistency.")

    return {
        "current_date": now.strftime("%A, %d %B %Y"),
        "current_time": now.strftime("%I:%M:%S %p"),
        "current_time_24": now.strftime("%H:%M"),
        "current_task": current_task,
        "pending_count": len(pending_tasks),
        "total_count": len(task_list),
        "pending_tasks": pending_tasks,
        "suggestions": suggestions,
    }


def _format_tasks_text(tasks: List[TaskItem]) -> str:
    if not tasks:
        return "No tasks found."
    lines = ["Your tasks:"]
    for idx, t in enumerate(tasks, start=1):
        status = "Done" if t.done else "Pending"
        lines.append(f"{idx}. [{t.start} - {t.end}] {t.task} ({status})")
    return "\n".join(lines)


def _create_confirmation(action: str, label: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    conf_id = f"conf_{int(time.time() * 1000)}"
    conf = {
        "id": conf_id,
        "action": action,
        "label": label,
        "payload": payload,
    }
    _pending_confirmations[conf_id] = conf
    return conf


def execute_confirmation(conf_id: str, approved: bool) -> Dict[str, Any]:
    conf = _pending_confirmations.pop(conf_id, None)
    if not conf:
        return {"ok": False, "message": "Confirmation expired or not found."}
    if not approved:
        return {"ok": True, "cancelled": True, "message": f"Cancelled: {conf['label']}."}

    action = conf["action"]
    payload = conf["payload"]

    if action == "open_website":
        url = payload["url"]
        name = payload["name"]
        if os.getenv("RENDER", "").lower() != "true":
            webbrowser.open(url)
        msg = f"Opening {name}."
        voice_manager.say(msg)
        return {"ok": True, "message": msg, "url": url}

    if action == "clear_tasks":
        with get_db_session() as db:
            user = get_or_create_user(db)
            deleted = db.query(TaskItem).filter(TaskItem.user_id == user.id).delete()
        msg = f"Cleared {deleted} tasks."
        voice_manager.say(msg)
        return {"ok": True, "message": msg}

    return {"ok": False, "message": f"Unknown confirmation action: {action}"}


def _try_handle_local_command(raw: str) -> Optional[Tuple[str, Optional[Dict[str, Any]], bool]]:
    """Handle non-LLM commands locally in <5ms. Returns (reply, pending_conf, state_changed) or None."""
    q = raw.lower()
    pending_conf: Optional[Dict[str, Any]] = None
    state_changed = False

    if q in {"yes", "confirm", "yes open it", "proceed", "ok open"} and len(_pending_confirmations) == 1:
        only_id = next(iter(_pending_confirmations))
        res = execute_confirmation(only_id, True)
        return res["message"], None, True

    if q in {"no", "cancel", "stop", "don't open"} and len(_pending_confirmations) == 1:
        only_id = next(iter(_pending_confirmations))
        res = execute_confirmation(only_id, False)
        return res["message"], None, False

    if any(phrase in q for phrase in ("the time", "what time", "current time")):
        return f"The current time is {datetime.datetime.now().strftime('%I:%M:%S %p')}.", None, False

    if any(phrase in q for phrase in ("the date", "today's date", "what date", "what day is it")):
        return f"Today is {datetime.datetime.now().strftime('%A, %d %B %Y')}.", None, False

    if any(site in q for site in ("google", "youtube", "wikipedia", "spotify", "open music")) and (
        "open" in q or "launch" in q or "play" in q or q in WEBSITE_SHORTCUTS
    ):
        matched_key = "spotify" if "music" in q or "spotify" in q else next(
            (k for k in WEBSITE_SHORTCUTS if k in q), "google"
        )
        site = WEBSITE_SHORTCUTS[matched_key]
        if os.getenv("RENDER", "").lower() != "true":
            webbrowser.open(site["url"])
        return f"Opening {site['name']}.", {"open_url": site["url"]}, False

    if "show task" in q or q == "tasks" or "my tasks" in q or "list tasks" in q:
        with get_db_session() as db:
            user = get_or_create_user(db)
            tasks = (
                db.query(TaskItem)
                .filter(TaskItem.user_id == user.id)
                .order_by(TaskItem.start.asc(), TaskItem.id.asc())
                .all()
            )
            return _format_tasks_text(tasks), None, False

    if "add task" in q or (q.startswith("add ") and "task" in q):
        task_text = re.sub(r"\b(add|task|to my list)\b", "", raw, flags=re.IGNORECASE).strip(" :-")
        if not task_text:
            return "Please tell me the task name, for example: 'add task Revise Binary Trees'.", None, False
        with get_db_session() as db:
            user = get_or_create_user(db)
            db.add(TaskItem(user_id=user.id, task=task_text, start="00:00", end="00:30", done=False))
        return f"Added task: {task_text}.", None, True

    if "complete task" in q or "mark task" in q or ("complete" in q and re.search(r"\d+", q)):
        with get_db_session() as db:
            user = get_or_create_user(db)
            tasks = (
                db.query(TaskItem)
                .filter(TaskItem.user_id == user.id)
                .order_by(TaskItem.start.asc(), TaskItem.id.asc())
                .all()
            )
            if "all" in q:
                for t in tasks:
                    t.done = True
                return "All tasks marked as completed!", None, True
            m = re.search(r"\d+", q)
            if m:
                idx = int(m.group()) - 1
                if 0 <= idx < len(tasks):
                    tasks[idx].done = True
                    return f"Marked task {idx + 1} ('{tasks[idx].task}') as completed.", None, True
                return f"Task #{idx + 1} does not exist. You have {len(tasks)} tasks.", None, False
            return "Please specify a task number, e.g., 'complete task 2'.", None, False

    if "clear task" in q or "clear all task" in q or "delete all task" in q:
        pending_conf = _create_confirmation(
            action="clear_tasks",
            label="Clear all tasks from your schedule",
            payload={},
        )
        return "Are you sure you want to clear all tasks? Please confirm.", pending_conf, False

    if "remind me" in q:
        match = re.search(r"(\d+)\s*(second|minute|min|hour|hr)s?.*?\bto\s+(.+)", q)
        if match:
            amount = int(match.group(1))
            unit = match.group(2)
            msg = match.group(3).strip()
            seconds = amount
            if unit.startswith("min"):
                seconds = amount * 60
            elif unit.startswith("h"):
                seconds = amount * 3600
            remind_at = time.time() + seconds
            with get_db_session() as db:
                user = get_or_create_user(db)
                db.add(ReminderItem(user_id=user.id, message=msg, remind_at=remind_at, triggered=False))
            dt_str = datetime.datetime.fromtimestamp(remind_at).strftime("%I:%M %p")
            return f"Reminder set for {dt_str}: {msg}.", None, True
        return "Try saying: 'remind me in 10 minutes to drink water' or use the Reminders panel for a specific date & time.", None, False

    if ("what" in q and "do" in q) or "my schedule" in q or ("suggest" in q and "schedule" in q):
        target_min = get_time_from_query(q)
        sched = get_schedule_summary(target_min)
        if sched["current_task"]:
            ct = sched["current_task"]
            return (
                f"At that time ({ct['start']}–{ct['end']}), your scheduled task is: {ct['task']}. "
                + " ".join(sched["suggestions"][1:]),
                None,
                state_changed,
            )
        return "No specific task is scheduled for that time. " + " ".join(sched["suggestions"]), None, False

    return None


def _prepare_ai_context(raw: str, provider: Optional[str]) -> Tuple[str, List[Dict[str, str]], str, str]:
    """Fetch provider setting, recent history, and compact schedule context in a single DB session."""
    complex_mode = is_complex_query(raw)
    history_limit = 8 if complex_mode else 4
    now = datetime.datetime.now()
    current_minutes = now.hour * 60 + now.minute

    with get_db_session() as db:
        user = get_or_create_user(db)
        active_provider = (provider or get_setting(db, "ai_provider", "ollama") or "ollama").lower()
        recent = (
            db.query(ChatHistory)
            .filter(ChatHistory.user_id == user.id)
            .order_by(ChatHistory.id.desc())
            .limit(history_limit)
            .all()
        )
        history = [{"message": c.message, "response": c.response} for c in reversed(recent)]

        sched_ctx = ""
        pending_ctx = ""
        if complex_mode:
            tasks = (
                db.query(TaskItem)
                .filter(TaskItem.user_id == user.id)
                .order_by(TaskItem.start.asc(), TaskItem.id.asc())
                .all()
            )
            current_task = None
            pending = []
            for t in tasks:
                if not t.done:
                    pending.append(t.task)
                start_m = parse_hhmm(t.start)
                end_m = parse_hhmm(t.end)
                if (end_m < start_m and (current_minutes >= start_m or current_minutes <= end_m)) or (
                    start_m <= current_minutes <= end_m
                ):
                    if current_task is None:
                        current_task = t
            sched_ctx = (
                f"Current scheduled task: {current_task.task} ({current_task.start}–{current_task.end})"
                if current_task
                else "Current scheduled task: None"
            )
            pending_ctx = f"Pending tasks ({len(pending)}): " + ", ".join(pending[:5])

    return active_provider, history, sched_ctx, pending_ctx


def process_user_message(
    message: str,
    provider: Optional[str] = None,
    speak: bool = False,
) -> Dict[str, Any]:
    """Process a user text/voice message, execute commands or call AI, and persist chat."""
    raw = (message or "").strip()
    if not raw:
        raise ValueError("Message cannot be empty.")

    pending_conf: Optional[Dict[str, Any]] = None
    used_provider = provider or "assistant"
    used_model = "command"
    state_changed = False

    open_url: Optional[str] = None
    local_result = _try_handle_local_command(raw)
    if local_result is not None:
        reply, extra, state_changed = local_result
        if extra and "open_url" in extra:
            open_url = extra["open_url"]
        else:
            pending_conf = extra
    else:
        active_provider, history, sched_ctx, pending_ctx = _prepare_ai_context(raw, provider)
        ai_result = generate_ai_reply(
            user_message=raw,
            provider=active_provider,
            history=history,
            schedule_summary=sched_ctx,
            pending_tasks_summary=pending_ctx,
        )
        reply = ai_result["reply"]
        used_provider = ai_result["provider"]
        used_model = ai_result["model"]

    with get_db_session() as db:
        user = get_or_create_user(db)
        chat_row = save_chat(
            db,
            user=user,
            message=raw,
            response=reply,
            provider=used_provider,
            model=used_model,
        )
        chat_id = chat_row.id
        timestamp = chat_row.timestamp.isoformat()

    if speak:
        voice_manager.say(reply)

    return {
        "id": chat_id,
        "message": raw,
        "response": reply,
        "provider": used_provider,
        "model": used_model,
        "timestamp": timestamp,
        "pending_confirmation": pending_conf,
        "state_changed": state_changed,
        "open_url": open_url,
    }


def stream_user_message(
    message: str,
    provider: Optional[str] = None,
    speak: bool = False,
) -> Iterator[Dict[str, Any]]:
    """Stream a user chat response progressively, persisting to SQLite upon completion."""
    raw = (message or "").strip()
    if not raw:
        raise ValueError("Message cannot be empty.")

    local_result = _try_handle_local_command(raw)
    if local_result is not None:
        reply, extra, state_changed = local_result
        open_url = extra.get("open_url") if extra and "open_url" in extra else None
        pending_conf = None if open_url else extra
        used_provider = provider or "assistant"
        used_model = "command"
        with get_db_session() as db:
            user = get_or_create_user(db)
            chat_row = save_chat(db, user=user, message=raw, response=reply, provider=used_provider, model=used_model)
            chat_id = chat_row.id
            timestamp = chat_row.timestamp.isoformat()
        if speak:
            voice_manager.say(reply)
        yield {"type": "delta", "text": reply}
        yield {
            "type": "done",
            "item": {
                "id": chat_id,
                "message": raw,
                "response": reply,
                "provider": used_provider,
                "model": used_model,
                "timestamp": timestamp,
                "pending_confirmation": pending_conf,
                "state_changed": state_changed,
                "open_url": open_url,
            },
        }
        return

    active_provider, history, sched_ctx, pending_ctx = _prepare_ai_context(raw, provider)
    used_provider = active_provider
    used_model = "unknown"
    parts: List[str] = []
    spoken_buffer = ""

    for event in stream_ai_reply(
        user_message=raw,
        provider=active_provider,
        history=history,
        schedule_summary=sched_ctx,
        pending_tasks_summary=pending_ctx,
    ):
        if event["type"] == "meta":
            used_provider = event["provider"]
            used_model = event["model"]
        elif event["type"] == "delta":
            chunk = event["text"]
            parts.append(chunk)
            yield {"type": "delta", "text": chunk}
            if speak:
                spoken_buffer += chunk
                if any(p in spoken_buffer for p in (". ", "! ", "? ", "। ", "\n")) and len(spoken_buffer) >= 12:
                    voice_manager.say(spoken_buffer.strip())
                    spoken_buffer = ""

    full_reply = "".join(parts).strip()
    if speak and spoken_buffer.strip():
        voice_manager.say(spoken_buffer.strip())

    with get_db_session() as db:
        user = get_or_create_user(db)
        chat_row = save_chat(db, user=user, message=raw, response=full_reply, provider=used_provider, model=used_model)
        chat_id = chat_row.id
        timestamp = chat_row.timestamp.isoformat()

    yield {
        "type": "done",
        "item": {
            "id": chat_id,
            "message": raw,
            "response": full_reply,
            "provider": used_provider,
            "model": used_model,
            "timestamp": timestamp,
            "pending_confirmation": None,
            "state_changed": False,
        },
    }
