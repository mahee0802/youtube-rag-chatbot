import time

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.services.chunking import create_chunks
from backend.services.rag import (
    answer_question,
    create_rag_chain,
    format_timestamp,
)
from backend.services.summarizer import summarize_video
from backend.services.transcript import extract_video_id, get_transcript
from backend.services.vector_store import create_retriever, create_vector_store
from backend.session_store import session_store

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


class VideoProcessRequest(BaseModel):
    video_url: str = Field(..., min_length=1, description="YouTube video URL or 11-character video ID.")


class VideoProcessResponse(BaseModel):
    session_id: str
    video_id: str
    status: str
    chunk_count: int


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1, description="Session ID returned by /api/video/process.")
    question: str = Field(..., min_length=1, description="Question about the processed YouTube video.")


class SourceTimestamp(BaseModel):
    start: str
    end: str


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    sources: list[SourceTimestamp]


class SummarizeRequest(BaseModel):
    session_id: str = Field(..., min_length=1, description="Session ID returned by /api/video/process.")


class SummarizeResponse(BaseModel):
    session_id: str
    summary: str


class VideoStatusResponse(BaseModel):
    session_id: str
    video_id: str
    status: str
    chunk_count: int
    summary_cached: bool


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

    total_start = time.perf_counter()
    cached = session_store.get_cached_video(video_id)

    if cached is not None:
        chunks = cached["chunks"]
        vector_store = cached["vector_store"]
        retriever = create_retriever(vector_store)
        total_time = time.perf_counter() - total_start
        print(
            f"\nReused cached index for video {video_id} "
            f"({len(chunks)} chunks) in {total_time:.4f}s"
        )
    else:
        try:
            transcript_start = time.perf_counter()
            segments = get_transcript(video_id)
            transcript_time = time.perf_counter() - transcript_start

            chunk_start = time.perf_counter()
            chunks = create_chunks(segments)
            chunk_time = time.perf_counter() - chunk_start
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        try:
            index_start = time.perf_counter()
            vector_store = create_vector_store(chunks)
            retriever = create_retriever(vector_store)
            index_time = time.perf_counter() - index_start
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to index video transcript: {exc}",
            ) from exc

        session_store.cache_video(
            video_id=video_id,
            chunks=chunks,
            vector_store=vector_store,
        )

        total_time = time.perf_counter() - total_start
        print(
            f"Video {video_id} processed in {total_time:.3f}s "
            f"(transcript: {transcript_time:.3f}s, "
            f"chunking: {chunk_time:.3f}s, "
            f"indexing: {index_time:.3f}s)"
        )

    session = session_store.create_session(
        video_id=video_id,
        video_url=video_url,
        chunks=chunks,
        vector_store=vector_store,
        retriever=retriever,
    )

    return VideoProcessResponse(
        session_id=session["session_id"],
        video_id=video_id,
        status="processed",
        chunk_count=len(chunks),
    )


@app.post("/api/chat", response_model=ChatResponse)
def chat_with_video(payload: ChatRequest):
    """Answer a question using the session's FAISS retriever and RAG chain."""
    session_id = payload.session_id.strip()
    if not session_id:
        raise HTTPException(status_code=400, detail="Session ID must not be empty.")

    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    session = session_store.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found. Please process a video first.")

    try:
        rag_chain = create_rag_chain()
        answer, retrieved_docs = answer_question(
            question,
            session["retriever"],
            rag_chain,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to answer question: {exc}",
        ) from exc

    sources = [
        SourceTimestamp(
            start=format_timestamp(doc.metadata["start_time"]),
            end=format_timestamp(doc.metadata["end_time"]),
        )
        for doc in retrieved_docs
    ]

    return ChatResponse(
        session_id=session_id,
        answer=answer,
        sources=sources,
    )


@app.post("/api/video/summarize", response_model=SummarizeResponse)
def summarize_processed_video(payload: SummarizeRequest):
    """Generate and cache a full-video summary for the given session."""
    session_id = payload.session_id.strip()
    if not session_id:
        raise HTTPException(status_code=400, detail="Session ID must not be empty.")

    session = session_store.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found. Please process a video first.")

    if session["summary"] is None:
        try:
            summary = summarize_video(session["chunks"])
            session_store.set_summary(session_id, summary)
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to summarize video: {exc}",
            ) from exc

    return SummarizeResponse(
        session_id=session_id,
        summary=session["summary"],
    )


@app.get("/api/video/status/{session_id}", response_model=VideoStatusResponse)
def get_video_status(session_id: str):
    """Return processing status and summary cache state for a session."""
    normalized_session_id = session_id.strip()
    session = session_store.get_session(normalized_session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found. Please process a video first.")

    return VideoStatusResponse(
        session_id=normalized_session_id,
        video_id=session["video_id"],
        status="processed",
        chunk_count=session["chunk_count"],
        summary_cached=session["summary"] is not None,
    )
