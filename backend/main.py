"""Unified FastAPI application for FutureSelf AI."""

from __future__ import annotations

import datetime
import json
import logging
import os
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

load_dotenv()

from backend.ai_service import check_gemini_status, check_ollama_status, load_personality
from backend.assistant_service import (
    WEBSITE_SHORTCUTS,
    acknowledge_all_reminders,
    acknowledge_reminder,
    execute_confirmation,
    get_recent_triggered_reminders,
    get_schedule_summary,
    process_user_message,
    remove_triggered_notification,
    start_reminder_scheduler,
    stream_user_message,
)
from backend.database import (
    ChatHistory,
    ReminderItem,
    TaskItem,
    get_db_session,
    get_or_create_user,
    get_setting,
    init_db,
    set_setting,
)
from backend.voice_service import voice_manager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
WEB_DIST_DIR = BASE_DIR / "web" / "dist"


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    with get_db_session() as db:
        tts_enabled = get_setting(db, "tts_enabled", "true") == "true"
        voice_manager.set_tts_enabled(tts_enabled)
    start_reminder_scheduler()
    yield
    voice_manager.stop_voice_mode()


app = FastAPI(title="FutureSelf AI", version="2.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ================== SCHEMAS ==================
class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    provider: Optional[str] = None
    speak: bool = False


class ConfirmationRequest(BaseModel):
    approved: bool


class TaskCreate(BaseModel):
    task: str = Field(..., min_length=1)
    start: str = "00:00"
    end: str = "00:30"


class TaskUpdate(BaseModel):
    task: Optional[str] = None
    start: Optional[str] = None
    end: Optional[str] = None
    done: Optional[bool] = None


class ReminderCreate(BaseModel):
    message: str = Field(..., min_length=1)
    remind_at: Optional[str] = None  # ISO datetime string e.g. 2026-12-18T23:00
    delay_seconds: Optional[int] = None


class SettingsUpdate(BaseModel):
    ai_provider: Optional[str] = None
    tts_enabled: Optional[bool] = None


class SpeakRequest(BaseModel):
    text: str = Field(..., min_length=1)


class ShortcutRequest(BaseModel):
    confirmed: bool = False


# ================== HEALTH & PROFILE ==================
@app.get("/api/health")
def health() -> Dict[str, Any]:
    with get_db_session() as db:
        provider = get_setting(db, "ai_provider", "ollama")
        if provider == "openai":
            provider = "gemini"
        tts_enabled = get_setting(db, "tts_enabled", "true") == "true"
    return {
        "status": "ok",
        "active_provider": provider,
        "tts_enabled": tts_enabled,
        "gemini": check_gemini_status(),
        "ollama": check_ollama_status(),
    }


@app.get("/api/profile")
def get_profile() -> Dict[str, Any]:
    with get_db_session() as db:
        user = get_or_create_user(db)
        return {
            "id": user.id,
            "name": user.name,
            "email": user.email,
            "personality_preview": load_personality()[:400],
        }


# ================== CHAT & HISTORY ==================
@app.post("/api/chat")
def chat(req: ChatRequest) -> Dict[str, Any]:
    try:
        return process_user_message(req.message, provider=req.provider, speak=req.speak)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Chat error")
        raise HTTPException(status_code=500, detail=f"AI error: {exc}") from exc


@app.post("/api/chat/stream")
def chat_stream(req: ChatRequest):
    def _event_gen():
        try:
            for event in stream_user_message(req.message, provider=req.provider, speak=req.speak):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as exc:
            logger.exception("Chat stream error")
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"

    return StreamingResponse(
        _event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/confirmations/{conf_id}")
def confirm_action(conf_id: str, req: ConfirmationRequest) -> Dict[str, Any]:
    result = execute_confirmation(conf_id, req.approved)
    if not result.get("ok"):
        raise HTTPException(status_code=404, detail=result.get("message", "Confirmation not found"))
    return result


@app.get("/api/history")
def get_history(limit: int = 50) -> Dict[str, List[Dict[str, Any]]]:
    safe_limit = min(max(limit, 1), 200)
    with get_db_session() as db:
        user = get_or_create_user(db)
        rows = (
            db.query(ChatHistory)
            .filter(ChatHistory.user_id == user.id)
            .order_by(ChatHistory.id.desc())
            .limit(safe_limit)
            .all()
        )
        items = [
            {
                "id": r.id,
                "message": r.message,
                "response": r.response,
                "provider": r.provider,
                "model": r.model,
                "timestamp": r.timestamp.isoformat() if r.timestamp else None,
            }
            for r in reversed(rows)
        ]
    return {"history": items}


@app.delete("/api/history")
def clear_history() -> Dict[str, Any]:
    with get_db_session() as db:
        user = get_or_create_user(db)
        deleted = db.query(ChatHistory).filter(ChatHistory.user_id == user.id).delete()
    return {"deleted": deleted}


# ================== TASKS ==================
@app.get("/api/tasks")
def list_tasks() -> Dict[str, List[Dict[str, Any]]]:
    with get_db_session() as db:
        user = get_or_create_user(db)
        rows = (
            db.query(TaskItem)
            .filter(TaskItem.user_id == user.id)
            .order_by(TaskItem.start.asc(), TaskItem.id.asc())
            .all()
        )
        return {
            "tasks": [
                {"id": t.id, "task": t.task, "start": t.start, "end": t.end, "done": t.done}
                for t in rows
            ]
        }


@app.post("/api/tasks")
def create_task(req: TaskCreate) -> Dict[str, Any]:
    with get_db_session() as db:
        user = get_or_create_user(db)
        row = TaskItem(
            user_id=user.id,
            task=req.task.strip(),
            start=req.start,
            end=req.end,
            done=False,
        )
        db.add(row)
        db.flush()
        return {"id": row.id, "task": row.task, "start": row.start, "end": row.end, "done": row.done}


@app.patch("/api/tasks/{task_id}")
def update_task(task_id: int, req: TaskUpdate) -> Dict[str, Any]:
    with get_db_session() as db:
        row = db.query(TaskItem).filter(TaskItem.id == task_id).first()
        if not row:
            raise HTTPException(status_code=404, detail="Task not found")
        if req.task is not None:
            row.task = req.task.strip()
        if req.start is not None:
            row.start = req.start
        if req.end is not None:
            row.end = req.end
        if req.done is not None:
            row.done = req.done
        db.flush()
        return {"id": row.id, "task": row.task, "start": row.start, "end": row.end, "done": row.done}


@app.delete("/api/tasks/{task_id}")
def delete_task(task_id: int) -> Dict[str, Any]:
    with get_db_session() as db:
        row = db.query(TaskItem).filter(TaskItem.id == task_id).first()
        if not row:
            raise HTTPException(status_code=404, detail="Task not found")
        db.delete(row)
        return {"deleted": task_id}


# ================== REMINDERS ==================
@app.get("/api/reminders")
def list_reminders() -> Dict[str, Any]:
    with get_db_session() as db:
        user = get_or_create_user(db)
        rows = (
            db.query(ReminderItem)
            .filter(ReminderItem.user_id == user.id)
            .order_by(ReminderItem.remind_at.asc())
            .all()
        )
        items = [
            {
                "id": r.id,
                "message": r.message,
                "remind_at": r.remind_at,
                "remind_at_iso": datetime.datetime.fromtimestamp(r.remind_at).isoformat(),
                "triggered": r.triggered,
            }
            for r in rows
        ]
    return {"reminders": items, "recent_triggered": get_recent_triggered_reminders()}


@app.post("/api/reminders")
def create_reminder(req: ReminderCreate) -> Dict[str, Any]:
    if req.delay_seconds is not None and req.delay_seconds > 0:
        remind_ts = datetime.datetime.now().timestamp() + req.delay_seconds
    elif req.remind_at:
        try:
            dt = datetime.datetime.fromisoformat(req.remind_at)
            remind_ts = dt.timestamp()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid remind_at datetime: {exc}") from exc
    else:
        raise HTTPException(status_code=400, detail="Provide either remind_at or delay_seconds")

    with get_db_session() as db:
        user = get_or_create_user(db)
        row = ReminderItem(
            user_id=user.id,
            message=req.message.strip(),
            remind_at=remind_ts,
            triggered=False,
            announced=False,
        )
        db.add(row)
        db.flush()
        return {
            "id": row.id,
            "message": row.message,
            "remind_at": row.remind_at,
            "remind_at_iso": datetime.datetime.fromtimestamp(row.remind_at).isoformat(),
            "triggered": row.triggered,
        }


@app.delete("/api/reminders/{reminder_id}")
def delete_reminder(reminder_id: int) -> Dict[str, Any]:
    with get_db_session() as db:
        row = db.query(ReminderItem).filter(ReminderItem.id == reminder_id).first()
        if not row:
            raise HTTPException(status_code=404, detail="Reminder not found")
        db.delete(row)
    remove_triggered_notification(reminder_id)
    return {"deleted": reminder_id}


@app.post("/api/reminders/{reminder_id}/ack")
def ack_reminder(reminder_id: int) -> Dict[str, Any]:
    if not acknowledge_reminder(reminder_id):
        raise HTTPException(status_code=404, detail="Reminder not found")
    return {"acknowledged": reminder_id}


@app.post("/api/reminders/ack-all")
def ack_all_reminders() -> Dict[str, Any]:
    count = acknowledge_all_reminders()
    return {"acknowledged_count": count}


# ================== SCHEDULE & SHORTCUTS ==================
@app.get("/api/schedule")
def get_schedule() -> Dict[str, Any]:
    return get_schedule_summary()


@app.get("/api/shortcuts")
def get_shortcuts() -> Dict[str, Any]:
    return {
        "shortcuts": [
            {"key": k, "name": v["name"], "url": v["url"]}
            for k, v in WEBSITE_SHORTCUTS.items()
        ]
    }


@app.post("/api/shortcuts/{site_key}/open")
def open_shortcut(site_key: str, req: ShortcutRequest) -> Dict[str, Any]:
    site = WEBSITE_SHORTCUTS.get(site_key.lower())
    if not site:
        raise HTTPException(status_code=404, detail="Shortcut not found")
    if not req.confirmed:
        raise HTTPException(status_code=400, detail="User confirmation required before opening external website.")
    if os.getenv("RENDER", "").lower() != "true":
        webbrowser.open(site["url"])
        voice_manager.say(f"Opening {site['name']}")
    return {"opened": True, "name": site["name"], "url": site["url"]}


# ================== SETTINGS ==================
@app.get("/api/settings")
def get_settings() -> Dict[str, Any]:
    with get_db_session() as db:
        provider = get_setting(db, "ai_provider", "ollama")
        if provider == "openai":
            provider = "gemini"
        tts_enabled = get_setting(db, "tts_enabled", "true") == "true"
    return {
        "ai_provider": provider,
        "tts_enabled": tts_enabled,
        "providers": {
            "gemini": check_gemini_status(),
            "ollama": check_ollama_status(),
        },
    }


@app.post("/api/settings")
def update_settings(req: SettingsUpdate) -> Dict[str, Any]:
    with get_db_session() as db:
        if req.ai_provider is not None:
            p = req.ai_provider.lower().strip()
            if p not in {"gemini", "ollama"}:
                raise HTTPException(status_code=400, detail="ai_provider must be 'gemini' or 'ollama'")
            set_setting(db, "ai_provider", p)
        if req.tts_enabled is not None:
            set_setting(db, "tts_enabled", "true" if req.tts_enabled else "false")
            voice_manager.set_tts_enabled(req.tts_enabled)
    return get_settings()


# ================== VOICE ==================
@app.get("/api/voice/status")
def voice_status() -> Dict[str, Any]:
    return voice_manager.get_status()


@app.post("/api/voice/speak")
def voice_speak(req: SpeakRequest) -> Dict[str, Any]:
    spoken = voice_manager.say(req.text, force=True)
    return {"queued": spoken}


@app.post("/api/voice/listen")
def voice_listen(speak_reply: bool = True, language: str = "en-IN") -> Dict[str, Any]:
    result = voice_manager.listen_once(language=language)
    transcript = result.get("transcript")
    if not transcript:
        return {"transcript": None, "error": result.get("error"), "chat": None}
    chat_res = process_user_message(transcript, speak=speak_reply)
    return {"transcript": transcript, "error": None, "chat": chat_res}


@app.post("/api/voice/start")
def voice_start() -> Dict[str, Any]:
    def _handle(text: str) -> str:
        res = process_user_message(text, speak=False)
        return res["response"]

    return voice_manager.start_voice_mode(_handle)


@app.post("/api/voice/stop")
def voice_stop() -> Dict[str, Any]:
    return voice_manager.stop_voice_mode()


# ================== FRONTEND STATIC SERVING (optional prod) ==================
if (WEB_DIST_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(WEB_DIST_DIR / "assets")), name="assets")


@app.get("/")
def serve_root():
    index = WEB_DIST_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"message": "FutureSelf AI Backend is running. Start the Vite frontend or build web/dist."}
