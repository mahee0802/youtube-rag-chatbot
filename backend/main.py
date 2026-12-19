from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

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


@app.get("/")
def read_root():
    """Confirm that the backend server is running."""
    return {"message": "YouTube RAG Chatbot backend is running."}


@app.get("/health")
def health_check():
    """Return the health status of the backend service."""
    return {"status": "healthy"}
