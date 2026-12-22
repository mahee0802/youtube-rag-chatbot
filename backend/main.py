from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.services.chunking import create_chunks
from backend.services.transcript import extract_video_id, get_transcript
from backend.services.vector_store import create_retriever, create_vector_store

# Local frontend development origins allowed to call this backend.
# Add or update origins in this list as your frontend setup changes.
ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:5500",
    "http://127.0.0.1:5500",
]

app = FastAPI(
    title="YouTube RAG Chatbot API",
    description="FastAPI backend for the YouTube RAG Chatbot.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Simple in-memory session storage keyed by session_id.
video_sessions: dict[str, dict[str, Any]] = {}


class VideoProcessRequest(BaseModel):
    video_url: str = Field(..., min_length=1, description="YouTube video URL or 11-character video ID.")


class VideoProcessResponse(BaseModel):
    session_id: str
    video_id: str
    status: str
    chunk_count: int


@app.get("/")
def read_root():
    """Confirm that the backend server is running."""
    return {"message": "YouTube RAG Chatbot backend is running."}


@app.get("/health")
def health_check():
    """Return the health status of the backend service."""
    return {"status": "healthy"}


@app.post("/api/video/process", response_model=VideoProcessResponse)
def process_video(payload: VideoProcessRequest):
    """Extract a YouTube transcript, build a FAISS retriever, and store a session."""
    video_url = payload.video_url.strip()
    if not video_url:
        raise HTTPException(status_code=400, detail="YouTube URL must not be empty.")

    try:
        video_id = extract_video_id(video_url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        segments = get_transcript(video_id)
        chunks = create_chunks(segments)
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    try:
        vector_store = create_vector_store(chunks)
        retriever = create_retriever(vector_store)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to index video transcript: {exc}",
        ) from exc

    session_id = uuid4().hex
    video_sessions[session_id] = {
        "session_id": session_id,
        "video_id": video_id,
        "video_url": video_url,
        "chunks": chunks,
        "vector_store": vector_store,
        "retriever": retriever,
        "chunk_count": len(chunks),
        "summary": None,
    }

    return VideoProcessResponse(
        session_id=session_id,
        video_id=video_id,
        status="processed",
        chunk_count=len(chunks),
    )
