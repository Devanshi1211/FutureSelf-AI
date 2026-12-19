"""AI provider service supporting Google Gemini (gemini-2.5-flash) and Ollama (llama3.2:1b + llama3).

Optimizations:
- Persistent HTTP / Ollama / Gemini clients (connection reuse)
- Cached personality.txt & compact digest for simple queries
- 120-second cached Ollama availability check
- Smart model routing: llama3.2:1b for simple queries, llama3 for complex queries
- Streaming token generator for progressive UI and early TTS
"""

from __future__ import annotations

import datetime
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
PERSONALITY_PATH = BASE_DIR / "personality.txt"
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
OLLAMA_MODEL = "llama3"
OLLAMA_FAST_MODEL = "llama3.2:1b"

COMPACT_PERSONALITY = (
    "You are FutureSelf AI, a personal intelligent voice and text assistant. "
    "You help users stay organized, productive, and focused on their goals, schedules, and reminders. "
    "Tone: warm, motivating, concise, professional, and natural."
)

GUJARATI_ROMAN_WORDS = {
    "kem", "cho", "chho", "chhe", "che", "majama", "maja", "tame", "tamaru", "tamne",
    "hu", "shu", "su", "karo", "karse", "karvu", "saras", "bahu", "khub", "saru",
    "ekdum", "haa", "ha", "avjo", "aavjo", "kyare", "kya", "ketla", "bol", "bolo",
    "samajh", "samjho", "maru", "mari", "mara", "aaje", "kale", "pachi", "nathi",
    "mate", "aapo", "apjo", "ne",
}

HINDI_ROMAN_WORDS = {
    "kaise", "kaisa", "kaisi", "kya", "tum", "aap", "main", "mein", "hoon", "hu",
    "hai", "hain", "rahe", "raha", "rahi", "theek", "thik", "accha", "acha",
    "bahut", "mera", "meri", "mere", "batao", "bataiye", "karna", "karo", "nahi",
    "chahiye", "samjhe", "samajh", "yaar", "aaj", "kal", "kyu", "kyun",
}

COMPLEX_KEYWORDS = (
    "explain",
    "analyze",
    "analyse",
    "architecture",
    "compare",
    "difference",
    "design",
    "roadmap",
    "step by step",
    "detailed",
    "in detail",
    "algorithm",
    "implement",
    "debug",
    "code",
    "write a ",
    "plan for",
    "strategy",
    "interview",
)

# Persistent clients & caches
_http_client = httpx.Client(timeout=15.0)
_ollama_client: Any = None
_gemini_client: Optional[genai.Client] = None
_gemini_client_key: str = ""

_personality_cache: str = ""
_personality_mtime: float = -1.0

_ollama_status_cache: Optional[Dict[str, Any]] = None
_ollama_status_ts: float = 0.0
_OLLAMA_CACHE_TTL = 120.0


def _get_ollama_client():
    global _ollama_client
    if _ollama_client is None:
        import ollama

        _ollama_client = ollama.Client(host=OLLAMA_HOST)
    return _ollama_client


def _get_gemini_client() -> genai.Client:
    global _gemini_client, _gemini_client_key
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if _gemini_client is None or _gemini_client_key != key:
        _gemini_client = genai.Client(
            api_key=key,
            http_options=genai_types.HttpOptions(timeout=30_000),
        )
        _gemini_client_key = key
    return _gemini_client


def load_personality() -> str:
    """Load assistant personality instructions from personality.txt with mtime caching."""
    global _personality_cache, _personality_mtime
    if PERSONALITY_PATH.exists():
        mtime = PERSONALITY_PATH.stat().st_mtime
        if mtime != _personality_mtime or not _personality_cache:
            _personality_cache = PERSONALITY_PATH.read_text(encoding="utf-8").strip()
            _personality_mtime = mtime
        return _personality_cache
    return COMPACT_PERSONALITY


def detect_language(text: str) -> str:
    """Detect Gujarati, Hindi, Romanized Gujarati/Hindi, or English."""
    raw = (text or "").strip()
    if any("\u0a80" <= ch <= "\u0aff" for ch in raw):
        return "gu"
    if any("\u0900" <= ch <= "\u097f" for ch in raw):
        return "hi"

    tokens = set(re.findall(r"[a-zA-Z]+", raw.lower()))
    gu_hits = len(tokens & GUJARATI_ROMAN_WORDS)
    hi_hits = len(tokens & HINDI_ROMAN_WORDS)

    if gu_hits >= 1 and gu_hits >= hi_hits:
        return "gu-en"
    if hi_hits >= 1:
        return "hi-en"
    return "en"


def language_instruction(lang: str) -> str:
    if lang == "gu":
        return "The user wrote in Gujarati. Reply naturally, meaningfully, and warmly in Gujarati script (ગુજરાતી)."
    if lang == "gu-en":
        return (
            "The user wrote Gujarati using English letters (e.g., 'kem cho', 'saras che'). "
            "Understand the Gujarati meaning accurately and reply naturally in Gujarati (or Gujarati-English)."
        )
    if lang == "hi":
        return "The user wrote in Hindi. Reply naturally, meaningfully, and warmly in Hindi (हिन्दी)."
    if lang == "hi-en":
        return (
            "The user wrote Hindi using English letters (Hinglish). "
            "Understand the Hindi meaning accurately and reply naturally in Hindi/Hinglish."
        )
    return "Reply naturally and concisely in English."


def is_complex_query(user_message: str) -> bool:
    """Heuristic to route complex/reasoning/code/multilingual queries to llama3 and simple English to llama3.2:1b."""
    text = (user_message or "").strip().lower()
    if detect_language(text) != "en":
        return True
    if len(text) > 120 or len(text.split()) > 22:
        return True
    return any(kw in text for kw in COMPLEX_KEYWORDS)


def check_gemini_status() -> Dict[str, Any]:
    """Check whether GEMINI_API_KEY is configured (without exposing the key)."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return {
            "provider": "gemini",
            "model": GEMINI_MODEL,
            "available": False,
            "reason": "GEMINI_API_KEY environment variable is not set.",
        }
    return {
        "provider": "gemini",
        "model": GEMINI_MODEL,
        "available": True,
        "reason": f"Gemini API key configured ({GEMINI_MODEL}).",
    }


def check_ollama_status(force_refresh: bool = False) -> Dict[str, Any]:
    """Check whether Ollama daemon is reachable and which Llama 3 models are available."""
    global _ollama_status_cache, _ollama_status_ts
    is_render = os.getenv("RENDER", "").lower() == "true"
    if is_render and ("127.0.0.1" in OLLAMA_HOST or "localhost" in OLLAMA_HOST):
        return {
            "provider": "ollama",
            "model": OLLAMA_MODEL,
            "available": False,
            "models": [],
            "reason": "Local Ollama is not available on Render. Use Google Gemini or configure an external OLLAMA_HOST.",
        }
    now = time.monotonic()
    if not force_refresh and _ollama_status_cache is not None and (now - _ollama_status_ts) < _OLLAMA_CACHE_TTL:
        return _ollama_status_cache

    try:
        resp = _http_client.get(f"{OLLAMA_HOST}/api/tags")
        resp.raise_for_status()
        data = resp.json()
        models = [m.get("name", "") for m in data.get("models", [])]
        has_llama3 = any(m == "llama3" or m.startswith("llama3:") for m in models)
        has_fast = any(m == OLLAMA_FAST_MODEL or m.startswith("llama3.2:1b") for m in models)
        if not has_llama3 and not has_fast:
            result = {
                "provider": "ollama",
                "model": OLLAMA_MODEL,
                "available": False,
                "models": models,
                "reason": "Ollama is running, but 'llama3' is not installed. Run: ollama pull llama3",
            }
        else:
            ready_label = "llama3.2:1b (fast) + llama3" if (has_fast and has_llama3) else (
                OLLAMA_FAST_MODEL if has_fast else OLLAMA_MODEL
            )
            result = {
                "provider": "ollama",
                "model": OLLAMA_MODEL,
                "fast_model": OLLAMA_FAST_MODEL if has_fast else None,
                "available": True,
                "models": models,
                "reason": f"Ollama is running ({ready_label} ready).",
            }
    except Exception as exc:
        result = {
            "provider": "ollama",
            "model": OLLAMA_MODEL,
            "available": False,
            "models": [],
            "reason": f"Ollama is unavailable at {OLLAMA_HOST}: {exc}",
        }

    _ollama_status_cache = result
    _ollama_status_ts = now
    return result


def select_ollama_model(user_message: str, status: Dict[str, Any]) -> str:
    """Pick llama3 for multilingual or complex queries, and llama3.2:1b for simple English queries."""
    models = status.get("models") or []
    has_fast = any(m == OLLAMA_FAST_MODEL or m.startswith("llama3.2:1b") for m in models)
    has_llama3 = any(m == "llama3" or m.startswith("llama3:") for m in models)

    if is_complex_query(user_message) or detect_language(user_message) != "en":
        return OLLAMA_MODEL if has_llama3 else OLLAMA_FAST_MODEL
    return OLLAMA_FAST_MODEL if has_fast else OLLAMA_MODEL


def build_system_prompt(
    schedule_summary: str = "",
    pending_tasks_summary: str = "",
    compact: bool = False,
    detected_lang: str = "en",
) -> str:
    """Construct system prompt; uses compact digest for simple English queries and full context for complex/multilingual."""
    now_str = datetime.datetime.now().strftime("%A, %d %B %Y, %I:%M %p")
    lang_rule = language_instruction(detected_lang)
    if compact:
        return (
            f"{COMPACT_PERSONALITY}\n"
            f"{lang_rule}\n"
            f"Time: {now_str}. {schedule_summary}".strip()
        )

    personality = load_personality()
    return (
        "You are FutureSelf AI, a personal intelligent voice and text assistant.\n"
        f"{lang_rule}\n"
        "Respond naturally, warmly, and meaningfully according to the personality and profile below.\n"
        "Maintain conversation context across messages and answer follow-up questions accurately.\n"
        f"Current local date & time: {now_str}\n"
        f"{schedule_summary}\n"
        f"{pending_tasks_summary}\n\n"
        "--- PERSONALITY & PROFILE (personality.txt) ---\n"
        f"{personality}"
    ).strip()


def _build_messages(
    user_message: str,
    history: Optional[List[Dict[str, str]]],
    schedule_summary: str,
    pending_tasks_summary: str,
    complex_mode: bool,
) -> List[Dict[str, str]]:
    detected_lang = detect_language(user_message)
    system_prompt = build_system_prompt(
        schedule_summary=schedule_summary,
        pending_tasks_summary=pending_tasks_summary,
        compact=not complex_mode,
        detected_lang=detected_lang,
    )
    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
    history_limit = 6 if complex_mode else 3
    if history:
        for turn in history[-history_limit:]:
            msg = turn.get("message") or ""
            resp = turn.get("response") or ""
            if detected_lang == "en" and any(ord(ch) > 0x024F for ch in resp):
                continue
            if msg:
                messages.append({"role": "user", "content": msg})
            if resp:
                messages.append({"role": "assistant", "content": resp})
    messages.append({"role": "user", "content": f"[{language_instruction(detected_lang)}]\n{user_message}" if detected_lang != "en" else user_message})
    return messages


def _build_gemini_payload(
    user_message: str,
    history: Optional[List[Dict[str, str]]],
    schedule_summary: str,
    pending_tasks_summary: str,
    complex_mode: bool,
) -> tuple[str, List[genai_types.Content]]:
    """Build system instruction and multi-turn Content list for Gemini."""
    detected_lang = detect_language(user_message)
    system_prompt = build_system_prompt(
        schedule_summary=schedule_summary,
        pending_tasks_summary=pending_tasks_summary,
        compact=not complex_mode,
        detected_lang=detected_lang,
    )
    contents: List[genai_types.Content] = []
    history_limit = 6 if complex_mode else 3
    if history:
        for turn in history[-history_limit:]:
            msg = turn.get("message") or ""
            resp = turn.get("response") or ""
            if detected_lang == "en" and any(ord(ch) > 0x024F for ch in resp):
                continue
            if msg:
                contents.append(
                    genai_types.Content(
                        role="user",
                        parts=[genai_types.Part.from_text(text=msg)],
                    )
                )
            if resp:
                contents.append(
                    genai_types.Content(
                        role="model",
                        parts=[genai_types.Part.from_text(text=resp)],
                    )
                )
    final_prompt = (
        f"[{language_instruction(detected_lang)}]\n{user_message}"
        if detected_lang != "en"
        else user_message
    )
    contents.append(
        genai_types.Content(
            role="user",
            parts=[genai_types.Part.from_text(text=final_prompt)],
        )
    )
    return system_prompt, contents


def _format_gemini_error(exc: Exception) -> str:
    """Return a clear, safe error message without leaking any API key."""
    msg = str(exc)
    lower = msg.lower()
    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)

    if status_code in (401, 403) or "api_key_invalid" in lower or "api key not valid" in lower or "permission_denied" in lower:
        return "Gemini API key is invalid or unauthorized. Please check GEMINI_API_KEY."
    if status_code == 429 or "resource_exhausted" in lower or "quota" in lower or "rate limit" in lower:
        return "Gemini API quota or rate limit exceeded. Please try again shortly."
    if status_code == 404 or "not_found" in lower or "is not found" in lower or "unsupported model" in lower:
        return f"Configured Gemini model '{GEMINI_MODEL}' is unavailable. Update GEMINI_MODEL or check API access."
    if isinstance(exc, (httpx.TimeoutException, httpx.ConnectError, TimeoutError, ConnectionError)) or any(
        tok in lower for tok in ("timeout", "timed out", "connection", "connecterror", "getaddrinfo", "network")
    ):
        return "Network error or timeout while connecting to Google Gemini API. Please check your connection and retry."
    if isinstance(exc, genai_errors.APIError):
        return f"Gemini API error ({status_code or 'unknown'}): {msg}"
    return f"Gemini error: {msg}"


def generate_ai_reply(
    user_message: str,
    provider: str,
    history: Optional[List[Dict[str, str]]] = None,
    schedule_summary: str = "",
    pending_tasks_summary: str = "",
) -> Dict[str, str]:
    """Generate a complete reply from Google Gemini or Ollama (llama3.2:1b / llama3)."""
    selected = (provider or "ollama").lower().strip()
    if selected == "openai":
        selected = "gemini"
    deep_reasoning = len(user_message) > 120 or len(user_message.split()) > 22 or any(
        kw in user_message.lower() for kw in COMPLEX_KEYWORDS
    )

    if selected == "gemini":
        status = check_gemini_status()
        if not status["available"]:
            raise RuntimeError(status["reason"])
        system_prompt, contents = _build_gemini_payload(
            user_message, history, schedule_summary, pending_tasks_summary, deep_reasoning
        )
        client = _get_gemini_client()
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=contents,
                config=genai_types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.7,
                ),
            )
        except Exception as exc:
            raise RuntimeError(_format_gemini_error(exc)) from exc
        reply = (getattr(response, "text", None) or "").strip()
        if not reply:
            raise RuntimeError("Gemini returned an empty response. Please try again.")
        return {"reply": reply, "provider": "gemini", "model": GEMINI_MODEL}

    messages = _build_messages(
        user_message, history, schedule_summary, pending_tasks_summary, deep_reasoning
    )

    if selected == "ollama":
        status = check_ollama_status()
        if not status["available"]:
            raise RuntimeError(status["reason"])
        model_name = select_ollama_model(user_message, status)
        if model_name == OLLAMA_FAST_MODEL:
            options = {"num_ctx": 512, "num_predict": 70, "temperature": 0.7}
        elif deep_reasoning:
            options = {"num_ctx": 2048, "num_predict": 200, "temperature": 0.7}
        else:
            options = {"num_ctx": 1024, "num_predict": 110, "temperature": 0.7}
        client = _get_ollama_client()
        try:
            resp = client.chat(
                model=model_name,
                messages=messages,
                keep_alive="30m",
                options=options,
            )
        except Exception as exc:
            _ollama_status_cache = None
            raise RuntimeError(
                f"Ollama error ({model_name}): {exc}. Make sure Ollama is running and the model is pulled."
            ) from exc
        reply = (resp.get("message", {}).get("content") or "").strip()
        return {"reply": reply, "provider": "ollama", "model": model_name}

    raise ValueError(f"Unsupported AI provider: {provider}")


def stream_ai_reply(
    user_message: str,
    provider: str,
    history: Optional[List[Dict[str, str]]] = None,
    schedule_summary: str = "",
    pending_tasks_summary: str = "",
) -> Iterator[Dict[str, str]]:
    """Stream tokens from Google Gemini or Ollama, yielding metadata then delta chunks."""
    selected = (provider or "ollama").lower().strip()
    if selected == "openai":
        selected = "gemini"
    deep_reasoning = len(user_message) > 120 or len(user_message.split()) > 22 or any(
        kw in user_message.lower() for kw in COMPLEX_KEYWORDS
    )

    if selected == "gemini":
        status = check_gemini_status()
        if not status["available"]:
            raise RuntimeError(status["reason"])
        system_prompt, contents = _build_gemini_payload(
            user_message, history, schedule_summary, pending_tasks_summary, deep_reasoning
        )
        yield {"type": "meta", "provider": "gemini", "model": GEMINI_MODEL}
        client = _get_gemini_client()
        try:
            stream = client.models.generate_content_stream(
                model=GEMINI_MODEL,
                contents=contents,
                config=genai_types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.7,
                ),
            )
            for chunk in stream:
                delta = getattr(chunk, "text", None)
                if delta:
                    yield {"type": "delta", "text": delta}
        except Exception as exc:
            raise RuntimeError(_format_gemini_error(exc)) from exc
        return

    messages = _build_messages(
        user_message, history, schedule_summary, pending_tasks_summary, deep_reasoning
    )

    if selected == "ollama":
        status = check_ollama_status()
        if not status["available"]:
            raise RuntimeError(status["reason"])
        model_name = select_ollama_model(user_message, status)
        if model_name == OLLAMA_FAST_MODEL:
            options = {"num_ctx": 512, "num_predict": 70, "temperature": 0.7}
        elif deep_reasoning:
            options = {"num_ctx": 2048, "num_predict": 200, "temperature": 0.7}
        else:
            options = {"num_ctx": 1024, "num_predict": 110, "temperature": 0.7}
        yield {"type": "meta", "provider": "ollama", "model": model_name}
        client = _get_ollama_client()
        try:
            stream = client.chat(
                model=model_name,
                messages=messages,
                keep_alive="30m",
                options=options,
                stream=True,
            )
            for chunk in stream:
                delta = chunk.get("message", {}).get("content")
                if delta:
                    yield {"type": "delta", "text": delta}
        except Exception as exc:
            raise RuntimeError(
                f"Ollama error ({model_name}): {exc}. Make sure Ollama is running and the model is pulled."
            ) from exc
        return

    raise ValueError(f"Unsupported AI provider: {provider}")
