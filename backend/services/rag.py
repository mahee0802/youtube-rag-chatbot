import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


def _load_gemini_config():
    load_dotenv(BASE_DIR / ".env")
    google_api_key = os.getenv("GOOGLE_API_KEY")
    gemini_model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)

    if not google_api_key:
        raise ValueError(
            "Google API key not found! Please add GOOGLE_API_KEY to your .env file."
        )

    return google_api_key, gemini_model


def create_rag_chain():
    google_api_key, gemini_model = _load_gemini_config()

    llm = ChatGoogleGenerativeAI(
        model=gemini_model,
        google_api_key=google_api_key
    )

    prompt = PromptTemplate.from_template(
        """
        You are a helpful YouTube video assistant.

        Answer the user's question directly and naturally using ONLY the provided transcript context.

        Instructions:
        1. Start straight with the answer. Do not use repetitive openings like "Based on the provided video transcript", "According to the transcript", or "In the provided context".
        2. Do not make up information or use outside knowledge.
        3. If the answer is not in the transcript context, say clearly that the information is not available in the video transcript.
        4. Keep the response clear, concise, and informative.

        Transcript Context:
        {context}

        Question:
        {question}

        Answer:
        """
    )

    return prompt | llm | StrOutputParser()


def format_timestamp(seconds):
    seconds = int(seconds)
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    seconds = seconds % 60

    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    return f"{minutes:02d}:{seconds:02d}"


def answer_question(question, retriever, rag_chain):
    # Retrieve relevant transcript chunks.
    retrieved_docs = retriever.invoke(question)

    if not retrieved_docs:
        return "No relevant transcript information found.", []

    # Include timestamps in the context supplied to Gemini.
    context_parts = []

    for doc in retrieved_docs:
        start = format_timestamp(doc.metadata["start_time"])
        end = format_timestamp(doc.metadata["end_time"])

        context_parts.append(
            f"[Timestamp: {start} - {end}]\n{doc.page_content}"
        )

    context_text = "\n\n".join(context_parts)

    answer = rag_chain.invoke({
        "context": context_text,
        "question": question
    })

    if "not available in the video transcript" in answer.lower():
        return answer, []

    return answer, retrieved_docs
