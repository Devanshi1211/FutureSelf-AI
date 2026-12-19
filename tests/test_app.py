"""Integration and regression tests for FutureSelf AI unified backend.

All tests are independent of external Ollama/Gemini network calls via mocks.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
TEST_DB_PATH = Path(tempfile.gettempdir()) / "futureself_pytest_isolated.db"
if TEST_DB_PATH.exists():
    TEST_DB_PATH.unlink()
os.environ["FUTURESELF_DB_PATH"] = str(TEST_DB_PATH)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import ai_service, assistant_service, main as backend_main  # noqa: E402
from backend.ai_service import (  # noqa: E402
    COMPACT_PERSONALITY,
    detect_language,
    load_personality,
    select_ollama_model,
)
from backend.database import DB_PATH, get_db_session, init_db  # noqa: E402
from backend.main import app  # noqa: E402
from backend.voice_service import voice_manager  # noqa: E402


def _mock_provider_checks(monkeypatch) -> None:
    """Prevent live network calls to Ollama during unit/API tests."""
    ollama_stub = lambda force_refresh=False: {  # noqa: E731
        "provider": "ollama",
        "model": "llama3",
        "available": False,
        "models": [],
        "reason": "Mocked Ollama status for offline test.",
    }
    monkeypatch.setattr(ai_service, "check_ollama_status", ollama_stub)
    monkeypatch.setattr(backend_main, "check_ollama_status", ollama_stub)


def test_isolated_test_database():
    assert DB_PATH == TEST_DB_PATH
    assert DB_PATH.name != "futureself.db"


def test_root_and_settings(monkeypatch):
    _mock_provider_checks(monkeypatch)
    with TestClient(app) as client:
        root_res = client.get("/")
        assert root_res.status_code == 200

        settings_res = client.get("/api/settings")
        assert settings_res.status_code == 200
        data = settings_res.json()
        assert data["ai_provider"] in {"gemini", "ollama"}
        assert "tts_enabled" in data
        assert "gemini" in data["providers"] and "ollama" in data["providers"]


def test_health_and_profile(monkeypatch):
    _mock_provider_checks(monkeypatch)
    with TestClient(app) as client:
        res = client.get("/api/health")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "ok"
        assert data["active_provider"] in {"gemini", "ollama"}
        assert "gemini" in data and "ollama" in data

        prof = client.get("/api/profile")
        assert prof.status_code == 200
        assert bool(prof.json()["name"])


def test_personality_loaded_and_render_fallback(monkeypatch):
    text = load_personality()
    assert "FutureSelf" in text or len(text) > 100

    # Simulate Render deployment without personality.txt
    missing_path = ROOT / "nonexistent_personality_for_test.txt"
    monkeypatch.setattr(ai_service, "PERSONALITY_PATH", missing_path)
    fallback = load_personality()
    assert fallback == COMPACT_PERSONALITY
    assert "Devanshi" not in fallback


def test_chat_and_stream_mocked(monkeypatch):
    _mock_provider_checks(monkeypatch)

    def fake_reply(user_message, provider, history=None, schedule_summary="", pending_tasks_summary=""):
        lang = detect_language(user_message)
        return {
            "reply": f"[{lang}] Mocked reply for: {user_message}",
            "provider": provider or "gemini",
            "model": "mock-model",
        }

    def fake_stream(user_message, provider, history=None, schedule_summary="", pending_tasks_summary=""):
        lang = detect_language(user_message)
        yield {"type": "meta", "provider": provider or "gemini", "model": "mock-model"}
        yield {"type": "delta", "text": f"[{lang}] "}
        yield {"type": "delta", "text": f"Streamed: {user_message}"}

    monkeypatch.setattr(assistant_service, "generate_ai_reply", fake_reply)
    monkeypatch.setattr(assistant_service, "stream_ai_reply", fake_stream)

    with TestClient(app) as client:
        for prompt, expected_tag in [
            ("Explain binary search simply", "[en]"),
            ("आप कैसे हैं?", "[hi]"),
            ("સરસ છે તમે!", "[gu]"),
        ]:
            chat_res = client.post("/api/chat", json={"message": prompt, "provider": "gemini"})
            assert chat_res.status_code == 200
            payload = chat_res.json()
            assert expected_tag in payload["response"]
            assert payload["model"] == "mock-model"

        stream_res = client.post("/api/chat/stream", json={"message": "Kem cho?", "provider": "gemini"})
        assert stream_res.status_code == 200
        events = [
            json.loads(line.replace("data:", "", 1).strip())
            for line in stream_res.text.splitlines()
            if line.startswith("data:")
        ]
        assert any(e.get("type") == "delta" for e in events)
        done_events = [e for e in events if e.get("type") == "done"]
        assert len(done_events) == 1
        assert "[gu-en]" in done_events[0]["item"]["response"]


def test_tasks_crud_and_schedule(monkeypatch):
    _mock_provider_checks(monkeypatch)
    with TestClient(app) as client:
        res = client.get("/api/tasks")
        assert res.status_code == 200
        tasks = res.json()["tasks"]
        assert len(tasks) >= 12  # seeded from default_tasks / tasks.json

        created = client.post(
            "/api/tasks",
            json={"task": "Test Unified Task", "start": "14:00", "end": "14:30"},
        )
        assert created.status_code == 200
        tid = created.json()["id"]

        updated = client.patch(f"/api/tasks/{tid}", json={"done": True})
        assert updated.status_code == 200
        assert updated.json()["done"] is True

        sched = client.get("/api/schedule")
        assert sched.status_code == 200
        assert "current_date" in sched.json()
        assert isinstance(sched.json()["suggestions"], list)

        deleted = client.delete(f"/api/tasks/{tid}")
        assert deleted.status_code == 200


def test_reminders_and_trigger(monkeypatch):
    _mock_provider_checks(monkeypatch)
    with TestClient(app) as client:
        res = client.post(
            "/api/reminders",
            json={"message": "Pytest reminder check", "delay_seconds": 1},
        )
        assert res.status_code == 200
        rid = res.json()["id"]

        time.sleep(2.2)
        listed = client.get("/api/reminders")
        assert listed.status_code == 200
        data = listed.json()
        found = [r for r in data["reminders"] if r["id"] == rid]
        assert found and found[0]["triggered"] is True
        assert any(t["id"] == rid for t in data["recent_triggered"])

        # Acknowledge should remove it from recent_triggered permanently
        ack = client.post(f"/api/reminders/{rid}/ack")
        assert ack.status_code == 200
        listed_after_ack = client.get("/api/reminders").json()
        assert not any(t["id"] == rid for t in listed_after_ack["recent_triggered"])

        client.delete(f"/api/reminders/{rid}")
        listed_after_del = client.get("/api/reminders").json()
        assert not any(t["id"] == rid for t in listed_after_del["recent_triggered"])


def test_shortcuts_and_sensitive_confirmation(monkeypatch):
    _mock_provider_checks(monkeypatch)
    monkeypatch.setenv("RENDER", "true")
    with TestClient(app) as client:
        sc_list = client.get("/api/shortcuts")
        assert sc_list.status_code == 200
        keys = {s["key"] for s in sc_list.json()["shortcuts"]}
        assert {"google", "youtube", "wikipedia", "spotify"}.issubset(keys)

        res = client.post("/api/shortcuts/google/open", json={"confirmed": False})
        assert res.status_code == 400

        opened = client.post("/api/shortcuts/google/open", json={"confirmed": True})
        assert opened.status_code == 200
        assert opened.json()["opened"] is True

        # Direct "open youtube" opens without nagging confirmation
        yt_res = client.post("/api/chat", json={"message": "open youtube"})
        assert yt_res.status_code == 200
        yt_payload = yt_res.json()
        assert yt_payload["pending_confirmation"] is None
        assert "Opening YouTube" in yt_payload["response"]

        # Sensitive destructive command still requires confirmation
        chat_res = client.post("/api/chat", json={"message": "clear all tasks"})
        assert chat_res.status_code == 200
        payload = chat_res.json()
        assert payload["pending_confirmation"] is not None
        conf_id = payload["pending_confirmation"]["id"]

        cancel_res = client.post(f"/api/confirmations/{conf_id}", json={"approved": False})
        assert cancel_res.status_code == 200
        assert cancel_res.json()["cancelled"] is True


def test_multilingual_detection_and_routing():
    assert detect_language("સરસ છે તમે!") == "gu"
    assert detect_language("Kem cho tame?") == "gu-en"
    assert detect_language("आप कैसे हैं?") == "hi"
    assert detect_language("Kaise ho aap?") == "hi-en"
    assert detect_language("How are you?") == "en"

    status = {"models": ["llama3.2:1b", "llama3:latest"]}
    assert select_ollama_model("Hi!", status) == "llama3.2:1b"
    assert select_ollama_model("સરસ છે તમે!", status) == "llama3"
    assert select_ollama_model("Kem cho tame?", status) == "llama3"
    assert select_ollama_model("Kaise ho?", status) == "llama3"


def test_provider_switching_and_history(monkeypatch):
    _mock_provider_checks(monkeypatch)
    with TestClient(app) as client:
        orig = client.get("/api/settings").json()["ai_provider"]
        target = "ollama" if orig == "gemini" else "gemini"
        sw = client.post("/api/settings", json={"ai_provider": target})
        assert sw.status_code == 200
        assert sw.json()["ai_provider"] == target

        # Switch back
        sw2 = client.post("/api/settings", json={"ai_provider": orig})
        assert sw2.status_code == 200
        assert sw2.json()["ai_provider"] == orig

        hist = client.get("/api/history")
        assert hist.status_code == 200
        assert isinstance(hist.json()["history"], list)


def test_database_persistence_across_reinit(monkeypatch):
    _mock_provider_checks(monkeypatch)
    with TestClient(app) as client:
        created = client.post(
            "/api/tasks",
            json={"task": "Persistent Check Task", "start": "16:00", "end": "16:30"},
        )
        assert created.status_code == 200
        tid = created.json()["id"]

        # Re-running init_db() must not wipe or overwrite existing tasks
        init_db()
        tasks_after = client.get("/api/tasks").json()["tasks"]
        assert any(t["id"] == tid and t["task"] == "Persistent Check Task" for t in tasks_after)
        client.delete(f"/api/tasks/{tid}")


def test_voice_lifecycle_and_local_mic_compat(monkeypatch):
    monkeypatch.delenv("RENDER", raising=False)
    voice_manager.set_tts_enabled(True)
    # Prevent actual audio playback during automated test while testing queue & dedup logic
    monkeypatch.setattr(voice_manager, "_ensure_tts_worker", lambda: None)

    first = voice_manager.say("Duplicate test phrase")
    second = voice_manager.say("Duplicate test phrase")
    assert first is True
    assert second is False

    # Reset speaking flags since worker was mocked in this unit test
    with voice_manager._state_lock:
        voice_manager._pending_speech_count = 0
        voice_manager._is_speaking = False

    status = voice_manager.get_status()
    assert status["mode"] == "local"
    assert status["tts_enabled"] is True

    # Test mocked local microphone capture path
    monkeypatch.setattr(
        voice_manager,
        "_capture_audio",
        lambda sr, recognizer, timeout, phrase_time_limit: object(),
    )
    import speech_recognition as sr

    monkeypatch.setattr(sr.Recognizer, "recognize_google", lambda self, audio, language="en-IN": "hello future self")
    listen_res = voice_manager.listen_once()
    assert listen_res["transcript"] == "hello future self"
    assert listen_res["error"] is None

    stop_res = voice_manager.stop_voice_mode()
    assert stop_res["stopped"] is True


def test_render_mode_guards(monkeypatch):
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    ollama_status = ai_service.check_ollama_status(force_refresh=True)
    assert ollama_status["available"] is False
    assert "Render" in ollama_status["reason"]

    status = voice_manager.get_status()
    assert status["mode"] == "browser"

    listen_res = voice_manager.listen_once()
    assert listen_res["transcript"] is None
    assert "Render" in (listen_res["error"] or "")

    start_res = voice_manager.start_voice_mode(lambda t: t)
    assert start_res["started"] is False


def test_gemini_sdk_integration_and_errors(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-placeholder-not-real")

    class _Resp:
        def __init__(self, text):
            self.text = text

    class _Models:
        def generate_content(self, model, contents, config):
            assert model == ai_service.GEMINI_MODEL
            assert config.system_instruction
            assert len(contents) == 3  # 1 history turn (user+model) + current user
            return _Resp("Hello from mocked Gemini!")

        def generate_content_stream(self, model, contents, config):
            yield _Resp("Part 1 ")
            yield _Resp("Part 2")

    class _FakeClient:
        models = _Models()

    monkeypatch.setattr(ai_service, "_get_gemini_client", lambda: _FakeClient())

    res = ai_service.generate_ai_reply(
        "Hi Gemini",
        provider="gemini",
        history=[{"message": "Earlier", "response": "Earlier reply"}],
    )
    assert res["provider"] == "gemini"
    assert res["model"] == ai_service.GEMINI_MODEL
    assert res["reply"] == "Hello from mocked Gemini!"

    chunks = list(ai_service.stream_ai_reply("Stream test", provider="gemini"))
    assert chunks[0] == {"type": "meta", "provider": "gemini", "model": ai_service.GEMINI_MODEL}
    assert "".join(c["text"] for c in chunks[1:]) == "Part 1 Part 2"

    # Error mapping checks (invalid key, quota, unavailable model, network timeout)
    assert "invalid" in ai_service._format_gemini_error(RuntimeError("401 API_KEY_INVALID")).lower()
    assert "quota" in ai_service._format_gemini_error(RuntimeError("429 RESOURCE_EXHAUSTED")).lower()
    assert "unavailable" in ai_service._format_gemini_error(RuntimeError("404 NOT_FOUND")).lower()
    assert "network" in ai_service._format_gemini_error(TimeoutError("Request timed out")).lower()


def test_render_startup_with_gemini_key(monkeypatch):
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setenv("GEMINI_API_KEY", "test-placeholder-not-real")
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11434")

    # Simulate fresh app_settings state on Render
    with get_db_session() as db:
        from backend.database import AppSetting

        db.query(AppSetting).filter(AppSetting.key == "ai_provider").delete()

    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert health["active_provider"] == "gemini"
        assert health["gemini"]["available"] is True
        assert health["ollama"]["available"] is False
