"""Conversation history, kept in memory and forgotten when the server stops."""
import os
import threading
import time
import uuid

MAX_MESSAGES = int(os.getenv("SESSION_MAX_MESSAGES", "12"))
TTL_SECONDS  = int(os.getenv("SESSION_TTL_SECONDS", "3600"))

_sessions: dict[str, dict] = {}
_lock = threading.Lock()


def open_session(session_id: str | None) -> tuple[str, list[dict]]:
    """Return (id, history). An unknown or expired id starts a new conversation."""
    now = time.time()
    with _lock:
        for key in [k for k, s in _sessions.items() if now - s["used"] > TTL_SECONDS]:
            del _sessions[key]
        if session_id not in _sessions:
            session_id = str(uuid.uuid4())
            _sessions[session_id] = {"used": now, "messages": []}
        _sessions[session_id]["used"] = now
        return session_id, list(_sessions[session_id]["messages"])


def add_turn(session_id: str, user: str, assistant: str) -> None:
    with _lock:
        session = _sessions.get(session_id)
        if session is None:  # deleted while the reply was being written
            return
        session["messages"] += [{"role": "user", "content": user},
                                {"role": "assistant", "content": assistant}]
        session["messages"] = session["messages"][-MAX_MESSAGES:]


def delete_session(session_id: str) -> bool:
    with _lock:
        return _sessions.pop(session_id, None) is not None
