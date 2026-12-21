import os
from pathlib import Path

from dotenv import load_dotenv

from backend.services.chunking import create_chunks
from backend.services.rag import answer_question, create_rag_chain, format_timestamp
from backend.services.summarizer import summarize_video
from backend.services.transcript import extract_video_id, get_transcript
from backend.services.vector_store import create_retriever, create_vector_store


# ============================================================
# STEP 0: ENVIRONMENT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

if not GOOGLE_API_KEY:
    raise ValueError(
        "Google API key not found! Please add GOOGLE_API_KEY to your .env file."
    )


# ============================================================
# STEP 7: MAIN PROGRAM
# ============================================================

def main():
    print("\n===================================")
    print("       YOUTUBE RAG CHATBOT")
    print("===================================")

    video_url = input("\nEnter YouTube video URL: ").strip()

    try:
        video_id = extract_video_id(video_url)
        print("\nVideo ID:", video_id)

        # Step 1: Transcript extraction.
        segments = get_transcript(video_id)

        # Step 2: Text chunking.
        chunks = create_chunks(segments)

        # Step 3: Embeddings and FAISS.
        vector_store = create_vector_store(chunks)

        # Step 4: Retriever.
        retriever = create_retriever(vector_store)

        # Step 5: Gemini RAG chain.
        rag_chain = create_rag_chain()

        print("\n===================================")
        print("Video processed successfully!")
        print("You can now ask questions.")
        print("Type 'exit' to stop.")
        print("===================================")

        # Cache the summary so it is not regenerated for every summary request.
        video_summary = None

        while True:
            question = input("\nAsk a question: ").strip()

            if not question:
                print("Please enter a question.")
                continue

            if question.lower() in {"exit", "quit"}:
                print("\nExiting chatbot...")
                break

            # Full-video summarization.
            if any(
                word in question.lower()
                for word in ["summarize", "summary", "overview"]
            ):
                if video_summary is None:
                    video_summary = summarize_video(chunks)

                print("\n===================================")
                print("FULL VIDEO SUMMARY")
                print("===================================")
                print(video_summary)
                continue

            # Existing question-answering pipeline.
            try:
                answer, retrieved_docs = answer_question(
                    question,
                    retriever,
                    rag_chain
                )

                print("\nAnswer:", answer)

                if retrieved_docs:
                    print("\nSource Timestamps:")

                    for doc in retrieved_docs:
                        start = format_timestamp(doc.metadata["start_time"])
                        end = format_timestamp(doc.metadata["end_time"])
                        print(f"- {start} to {end}")

            except Exception as e:
                print("\nCould not answer this question:", e)

    except Exception as e:
        print("\nError:", e)


# ============================================================
# PROGRAM EXECUTION
# ============================================================

if __name__ == "__main__":
    main()
