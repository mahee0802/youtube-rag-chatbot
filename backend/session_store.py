from threading import Lock
from typing import Any
from uuid import uuid4


class SessionStore:
    """Thread-safe in-memory store for processed YouTube video sessions."""

    def __init__(self) -> None:
        self._sessions: dict[str, dict[str, Any]] = {}
        self._lock = Lock()

    def create_session(
        self,
        *,
        video_id: str,
        video_url: str,
        chunks: list[Any],
        vector_store: Any,
        retriever: Any,
    ) -> dict[str, Any]:
        """Create and store a new isolated session for a processed video."""
        session_id = uuid4().hex
        session = {
            "session_id": session_id,
            "video_id": video_id,
            "video_url": video_url,
            "chunks": chunks,
            "vector_store": vector_store,
            "retriever": retriever,
            "chunk_count": len(chunks),
            "summary": None,
        }
        with self._lock:
            self._sessions[session_id] = session
        return session

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        """Return the session matching session_id, or None if not found."""
        normalized_id = session_id.strip()
        if not normalized_id:
            return None
        with self._lock:
            return self._sessions.get(normalized_id)

    def set_summary(self, session_id: str, summary: str) -> None:
        """Cache the generated summary on an existing session."""
        with self._lock:
            session = self._sessions.get(session_id)
            if session is not None:
                session["summary"] = summary

    def clear(self) -> None:
        """Remove all stored sessions."""
        with self._lock:
            self._sessions.clear()


session_store = SessionStore()
