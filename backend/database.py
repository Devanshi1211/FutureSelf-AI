"""Unified SQLite database layer for FutureSelf AI.

Restores and extends the original database.py (users, chat_history) and adds
persistent storage for tasks, reminders, and application settings.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Generator, Optional

from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, String, Text, create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, declarative_base, relationship, sessionmaker

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.getenv("FUTURESELF_DB_PATH", str(BASE_DIR / "futureself.db")))
TASKS_JSON_PATH = BASE_DIR / "tasks.json"
DATABASE_URL = f"sqlite:///{DB_PATH.as_posix()}"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False, "timeout": 15},
    pool_pre_ping=True,
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

DEFAULT_TASKS = [
    {"start": "07:30", "end": "08:00", "task": "Wake up", "done": False},
    {"start": "08:00", "end": "09:15", "task": "Exercise", "done": False},
    {"start": "09:15", "end": "09:45", "task": "Have breakfast", "done": False},
    {"start": "10:00", "end": "12:00", "task": "Study DSA", "done": False},
    {"start": "12:00", "end": "13:00", "task": "Lunch", "done": False},
    {"start": "13:00", "end": "15:00", "task": "Relax / Watch TV", "done": False},
    {"start": "15:00", "end": "16:00", "task": "Evening Relax", "done": False},
    {"start": "16:00", "end": "18:00", "task": "Study new topics / practice / college work", "done": False},
    {"start": "18:00", "end": "19:00", "task": "Dinner", "done": False},
    {"start": "19:00", "end": "20:00", "task": "Evening walk / relax", "done": False},
    {"start": "20:00", "end": "23:00", "task": "Night Study", "done": False},
    {"start": "23:00", "end": "07:30", "task": "Sleep / rest", "done": False},
]


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, nullable=False, default="FutureSelf User")
    email = Column(String, unique=True, nullable=False)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    chats = relationship("ChatHistory", back_populates="user", cascade="all, delete-orphan")
    tasks = relationship("TaskItem", back_populates="user", cascade="all, delete-orphan")
    reminders = relationship("ReminderItem", back_populates="user", cascade="all, delete-orphan")


class ChatHistory(Base):
    __tablename__ = "chat_history"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    message = Column(Text, nullable=False)
    response = Column(Text, nullable=False)
    provider = Column(String, default="gemini")
    model = Column(String, default="gemini-2.5-flash")
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)

    user = relationship("User", back_populates="chats")


class TaskItem(Base):
    __tablename__ = "tasks"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    task = Column(String, nullable=False)
    start = Column(String, default="00:00")
    end = Column(String, default="00:30")
    done = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    user = relationship("User", back_populates="tasks")


class ReminderItem(Base):
    __tablename__ = "reminders"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    message = Column(String, nullable=False)
    remind_at = Column(Float, nullable=False, index=True)  # Unix timestamp (seconds)
    triggered = Column(Boolean, default=False, index=True)
    announced = Column(Boolean, default=False)
    acknowledged = Column(Boolean, default=False, index=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    user = relationship("User", back_populates="reminders")


class AppSetting(Base):
    __tablename__ = "app_settings"

    key = Column(String, primary_key=True)
    value = Column(String, nullable=False)
    updated_at = Column(DateTime, default=datetime.datetime.utcnow, onupdate=datetime.datetime.utcnow)


@contextmanager
def get_db_session() -> Generator[Session, None, None]:
    """Provide a transactional scope around a series of operations."""
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception("Database error: %s", exc)
        raise
    finally:
        db.close()


def init_db() -> None:
    """Create tables and seed default user, tasks, and settings if needed."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(bind=engine)
    # Ensure schema migration for existing SQLite databases
    with engine.begin() as conn:
        conn.execute(text("PRAGMA journal_mode=WAL"))
        cols = [row[1] for row in conn.execute(text("PRAGMA table_info(reminders)")).fetchall()]
        if "acknowledged" not in cols:
            conn.execute(text("ALTER TABLE reminders ADD COLUMN acknowledged BOOLEAN DEFAULT 0"))
    with get_db_session() as db:
        user = get_or_create_user(db)
        existing_tasks = db.query(TaskItem).filter(TaskItem.user_id == user.id).count()
        if existing_tasks == 0:
            seed_tasks = DEFAULT_TASKS
            if TASKS_JSON_PATH.exists():
                try:
                    loaded = json.loads(TASKS_JSON_PATH.read_text(encoding="utf-8"))
                    if isinstance(loaded, list) and loaded and isinstance(loaded[0], dict):
                        seed_tasks = loaded
                except Exception as exc:
                    logger.warning("Could not read tasks.json, using default tasks: %s", exc)
            for item in seed_tasks:
                db.add(
                    TaskItem(
                        user_id=user.id,
                        task=str(item.get("task", "Untitled task")),
                        start=str(item.get("start", "00:00")),
                        end=str(item.get("end", "00:30")),
                        done=bool(item.get("done", False)),
                    )
                )

        provider_row = db.query(AppSetting).filter(AppSetting.key == "ai_provider").first()
        if not provider_row:
            is_render = os.getenv("RENDER", "").lower() == "true"
            has_custom_ollama = bool(os.getenv("OLLAMA_HOST", "").strip()) and not (
                "127.0.0.1" in os.getenv("OLLAMA_HOST", "") or "localhost" in os.getenv("OLLAMA_HOST", "")
            )
            default_provider = "gemini" if (is_render and not has_custom_ollama) else "ollama"
            db.add(AppSetting(key="ai_provider", value=default_provider))
        elif provider_row.value == "openai":
            provider_row.value = "gemini"
        if not db.query(AppSetting).filter(AppSetting.key == "tts_enabled").first():
            db.add(AppSetting(key="tts_enabled", value="true"))


def get_or_create_user(
    db: Session,
    name: Optional[str] = None,
    email: Optional[str] = None,
) -> User:
    if email:
        user = db.query(User).filter(User.email == email).first()
    else:
        user = db.query(User).first()
    if not user:
        resolved_name = name or os.getenv("FUTURESELF_USER_NAME", "FutureSelf User")
        resolved_email = email or os.getenv("FUTURESELF_USER_EMAIL", "user@futureself.local")
        user = User(name=resolved_name, email=resolved_email)
        db.add(user)
        db.flush()
    return user


def get_setting(db: Session, key: str, default: Optional[str] = None) -> Optional[str]:
    row = db.query(AppSetting).filter(AppSetting.key == key).first()
    return row.value if row else default


def set_setting(db: Session, key: str, value: str) -> None:
    row = db.query(AppSetting).filter(AppSetting.key == key).first()
    if row:
        row.value = value
        row.updated_at = datetime.datetime.utcnow()
    else:
        db.add(AppSetting(key=key, value=value))
    db.flush()


def save_chat(
    db: Session,
    user: User,
    message: str,
    response: str,
    provider: str = "gemini",
    model: str = "gemini-2.5-flash",
) -> ChatHistory:
    chat = ChatHistory(
        user_id=user.id,
        message=message,
        response=response,
        provider=provider,
        model=model,
    )
    db.add(chat)
    db.flush()
    return chat
