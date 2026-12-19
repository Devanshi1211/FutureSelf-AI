"""Voice assistant service restoring voice.py and assistent.py voice features.

Provides:
- Thread-safe TTS queue (pyttsx3 with Windows System.Speech fallback)
- Duplicate response prevention (debounce + speaking lock)
- Microphone speech recognition (SpeechRecognition / Google en-IN)
- Voice conversation mode start/stop and live listening/speaking state
"""

from __future__ import annotations

import logging
import os
import queue
import subprocess
import sys
import threading
import time
from typing import Callable, Dict, Optional

logger = logging.getLogger(__name__)


class VoiceManager:
    def __init__(self) -> None:
        self._speech_queue: queue.Queue[Optional[str]] = queue.Queue()
        self._speak_lock = threading.Lock()
        self._state_lock = threading.Lock()

        self._is_speaking = False
        self._pending_speech_count = 0
        self._last_speech_ended_at = 0.0
        self._is_listening = False
        self._voice_mode_active = False
        self._tts_enabled = True
        self._last_spoken_text = ""
        self._last_spoken_time = 0.0
        self._last_transcript = ""
        self._last_reply = ""
        self._last_error: Optional[str] = None

        self._voice_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        self._tts_thread: Optional[threading.Thread] = None

    @staticmethod
    def _is_render() -> bool:
        return os.getenv("RENDER", "").lower() == "true"

    def _ensure_tts_worker(self) -> None:
        if self._is_render():
            return
        with self._speak_lock:
            if self._tts_thread is None or not self._tts_thread.is_alive():
                self._tts_thread = threading.Thread(target=self._tts_worker, daemon=True)
                self._tts_thread.start()

    def _tts_worker(self) -> None:
        engine = None
        sapi_speaker = None
        try:
            import pyttsx3

            engine = pyttsx3.init()
            engine.setProperty("rate", 180)
        except Exception as exc:
            logger.info("pyttsx3 unavailable (%s); trying persistent SAPI.SpVoice.", exc)
            if sys.platform == "win32":
                try:
                    import pythoncom
                    import win32com.client

                    pythoncom.CoInitialize()
                    sapi_speaker = win32com.client.Dispatch("SAPI.SpVoice")
                    sapi_speaker.Rate = 1
                except Exception as sapi_exc:
                    logger.warning("SAPI.SpVoice unavailable, falling back to PowerShell: %s", sapi_exc)

        while True:
            text = self._speech_queue.get()
            if text is None:
                self._speech_queue.task_done()
                break
            try:
                with self._state_lock:
                    self._is_speaking = True
                if engine is not None:
                    engine.say(text)
                    engine.runAndWait()
                elif sapi_speaker is not None:
                    sapi_speaker.Speak(text)
                else:
                    self._powershell_speak(text)
            except Exception as exc:
                logger.warning("TTS playback error, trying fallback: %s", exc)
                try:
                    self._powershell_speak(text)
                except Exception as fallback_exc:
                    logger.error("Fallback TTS failed: %s", fallback_exc)
            finally:
                with self._state_lock:
                    self._pending_speech_count = max(0, self._pending_speech_count - 1)
                    self._is_speaking = self._pending_speech_count > 0
                    self._last_speech_ended_at = time.time()
                self._speech_queue.task_done()

    @staticmethod
    def _powershell_speak(text: str) -> None:
        if sys.platform != "win32":
            return
        safe = text.replace("'", " ").replace('"', " ")
        cmd = (
            "Add-Type -AssemblyName System.Speech; "
            f"(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{safe}');"
        )
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", cmd],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
        )

    def set_tts_enabled(self, enabled: bool) -> None:
        with self._state_lock:
            self._tts_enabled = enabled

    def get_status(self) -> Dict[str, object]:
        with self._state_lock:
            return {
                "mode": "browser" if self._is_render() else "local",
                "is_speaking": self._is_speaking or self._pending_speech_count > 0,
                "is_listening": self._is_listening,
                "voice_mode_active": self._voice_mode_active,
                "tts_enabled": self._tts_enabled,
                "last_transcript": self._last_transcript,
                "last_reply": self._last_reply,
                "last_error": self._last_error,
            }

    def say(self, text: str, force: bool = False) -> bool:
        """Queue text for TTS while preventing duplicate consecutive responses."""
        clean = (text or "").strip()
        if not clean:
            return False

        with self._state_lock:
            if not self._tts_enabled and not force:
                return False
            now = time.time()
            # Prevent duplicate responses within 4 seconds
            if not force and clean == self._last_spoken_text and (now - self._last_spoken_time) < 4.0:
                logger.info("Skipped duplicate TTS response.")
                return False
            self._last_spoken_text = clean
            self._last_spoken_time = now
            self._pending_speech_count += 1
            self._is_speaking = True

        # Strip emojis/markdown symbols that sound awkward in TTS
        spoken_text = clean.replace("**", "").replace("`", "")
        if self._is_render():
            with self._state_lock:
                self._pending_speech_count = max(0, self._pending_speech_count - 1)
                self._is_speaking = False
            return True
        self._ensure_tts_worker()
        self._speech_queue.put(spoken_text)
        return True

    def listen_once(
        self,
        timeout: int = 5,
        phrase_time_limit: int = 10,
        language: str = "en-IN",
    ) -> Dict[str, Optional[str]]:
        """Capture a single voice command from the system microphone."""
        if self._is_render():
            msg = "Server microphone is unavailable on Render. Please use your browser microphone."
            with self._state_lock:
                self._last_error = msg
            return {"transcript": None, "error": msg}
        if not self._voice_mode_active:
            self._stop_event.clear()
        try:
            import speech_recognition as sr
        except ImportError as exc:
            msg = f"SpeechRecognition package unavailable: {exc}"
            with self._state_lock:
                self._last_error = msg
            return {"transcript": None, "error": msg}

        # Wait briefly if currently speaking (or just finished) to avoid capturing own TTS output
        wait_start = time.time()
        while (
            self.get_status()["is_speaking"]
            or (time.time() - self._last_speech_ended_at) < 0.4
        ) and (time.time() - wait_start) < 8:
            if self._stop_event.is_set():
                return {"transcript": None, "error": "Voice mode stopped."}
            time.sleep(0.15)

        recognizer = sr.Recognizer()
        recognizer.pause_threshold = 1.0

        try:
            with self._state_lock:
                self._is_listening = True
                self._last_error = None

            audio = self._capture_audio(sr, recognizer, timeout=timeout, phrase_time_limit=phrase_time_limit)
            if audio is None:
                msg = "No speech detected within timeout."
                with self._state_lock:
                    self._last_error = msg
                return {"transcript": None, "error": msg}

            transcript = recognizer.recognize_google(audio, language=language)
            with self._state_lock:
                self._last_transcript = transcript
            return {"transcript": transcript, "error": None}
        except sr.WaitTimeoutError:
            msg = "No speech detected within timeout."
            with self._state_lock:
                self._last_error = msg
            return {"transcript": None, "error": msg}
        except sr.UnknownValueError:
            msg = "Could not understand audio."
            with self._state_lock:
                self._last_error = msg
            return {"transcript": None, "error": msg}
        except sr.RequestError as exc:
            msg = f"Speech recognition service error: {exc}"
            with self._state_lock:
                self._last_error = msg
            return {"transcript": None, "error": msg}
        except Exception as exc:
            msg = f"Microphone error: {exc}"
            with self._state_lock:
                self._last_error = msg
            return {"transcript": None, "error": msg}
        finally:
            with self._state_lock:
                self._is_listening = False

    def _capture_audio(self, sr, recognizer, timeout: int, phrase_time_limit: int):
        """Capture audio via PyAudio if installed, else VAD-enabled sounddevice stream."""
        try:
            with sr.Microphone() as source:
                recognizer.adjust_for_ambient_noise(source, duration=0.4)
                return recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)
        except Exception as mic_exc:
            try:
                import numpy as np
                import sounddevice as sd
            except ImportError:
                raise mic_exc

            sample_rate = 16000
            chunk_samples = 1600  # 100ms chunks
            frames: list[bytes] = []
            speech_started = False
            silence_chunks = 0
            max_silence_chunks = 7  # ~0.7s trailing silence stops recording early
            speech_rms_threshold = 350.0
            start_time = time.monotonic()

            with sd.InputStream(samplerate=sample_rate, channels=1, dtype="int16", blocksize=chunk_samples) as stream:
                while not self._stop_event.is_set():
                    elapsed = time.monotonic() - start_time
                    if not speech_started and elapsed >= timeout:
                        return None
                    if speech_started and elapsed >= phrase_time_limit:
                        break
                    data, _ = stream.read(chunk_samples)
                    rms = float(np.sqrt(np.mean(data.astype(np.float32) ** 2)))
                    frames.append(data.tobytes())
                    if rms >= speech_rms_threshold:
                        speech_started = True
                        silence_chunks = 0
                    elif speech_started:
                        silence_chunks += 1
                        if silence_chunks >= max_silence_chunks:
                            break

            if not frames or not speech_started:
                return None
            return sr.AudioData(b"".join(frames), sample_rate, 2)

    def start_voice_mode(self, command_handler: Callable[[str], str]) -> Dict[str, object]:
        """Start continuous voice conversation loop in a background thread."""
        if self._is_render():
            return {
                "started": False,
                "message": "Server-side voice mode is unavailable on Render. Use browser microphone.",
            }
        with self._state_lock:
            if self._voice_mode_active:
                return {"started": True, "message": "Voice mode already active."}
            self._voice_mode_active = True
            self._stop_event.clear()
            self._last_error = None

        def _loop() -> None:
            self.say("Voice assistant ready!")
            while not self._stop_event.is_set():
                result = self.listen_once(timeout=5, phrase_time_limit=10)
                if self._stop_event.is_set():
                    break
                transcript = result.get("transcript")
                if not transcript:
                    continue
                if any(word in transcript.lower() for word in ("stop listening", "exit voice", "goodbye")):
                    self.say("Stopping voice mode. Goodbye!")
                    break
                try:
                    reply = command_handler(transcript)
                    with self._state_lock:
                        self._last_reply = reply
                    self.say(reply)
                except Exception as exc:
                    err = f"Voice command error: {exc}"
                    with self._state_lock:
                        self._last_error = err
                    logger.error(err)
            with self._state_lock:
                self._voice_mode_active = False
                self._is_listening = False

        self._voice_thread = threading.Thread(target=_loop, daemon=True)
        self._voice_thread.start()
        return {"started": True, "message": "Voice conversation mode started."}

    def stop_voice_mode(self) -> Dict[str, object]:
        self._stop_event.set()
        with self._state_lock:
            self._voice_mode_active = False
            self._is_listening = False
        return {"stopped": True, "message": "Voice conversation mode stopped."}


voice_manager = VoiceManager()
