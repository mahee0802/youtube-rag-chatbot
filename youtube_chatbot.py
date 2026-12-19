import os
import re
import time
from pathlib import Path
from urllib.parse import urlparse, parse_qs
from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import load_dotenv

from youtube_transcript_api import YouTubeTranscriptApi

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.runnables import RunnablePassthrough, RunnableLambda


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
# STEP 1A: VIDEO URL EXTRACTION
# ============================================================

def extract_video_id(video_url):

    video_url = video_url.strip()

    # Accept a video ID directly.
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", video_url):
        return video_url

    # Handle URLs entered without https://.
    if "://" not in video_url:
        video_url = "https://" + video_url

    parsed_url = urlparse(video_url)
    hostname = (parsed_url.hostname or "").lower()
    video_id = None

    if hostname in {"youtu.be", "www.youtu.be"}:
        video_id = parsed_url.path.lstrip("/").split("/")[0]

    elif hostname in {"youtube.com", "www.youtube.com", "m.youtube.com"}:
        if parsed_url.path == "/watch":
            video_id = parse_qs(parsed_url.query).get("v", [None])[0]

        elif parsed_url.path.startswith(("/embed/", "/shorts/", "/live/")):
            path_parts = parsed_url.path.strip("/").split("/")
            if len(path_parts) >= 2:
                video_id = path_parts[1]

    if not video_id or not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise ValueError("Invalid YouTube URL or video ID.")

    return video_id


# ============================================================
# STEP 1B: TRANSCRIPT EXTRACTION
# ============================================================

def get_transcript(video_id):

    try:
        api = YouTubeTranscriptApi()
        transcript_data = api.fetch(video_id, languages=["en"])

        segments = []

        for item in transcript_data:
            text = item.text.strip()
            if text:
                segments.append({
                    "text": text,
                    "start": item.start,
                    "duration": item.duration
                })

        if not segments:
            raise ValueError("The transcript is empty.")

        print("\nTranscript fetched successfully!")
        print("Total transcript segments:", len(segments))

        return segments

    except Exception as e:
        raise RuntimeError(f"Could not retrieve transcript: {e}") from e


# ============================================================
# STEP 1C: TIMESTAMP-AWARE TEXT CHUNKING
# ============================================================

def create_chunks(segments):
    chunk_size = 1000
    chunk_overlap = 200

    # Split unusually long individual transcript segments first.
    small_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=0
    )

    atomic_segments = []

    for segment in segments:
        text = segment["text"].strip()
        if not text:
            continue

        if len(text) > chunk_size:
            pieces = small_splitter.split_text(text)
        else:
            pieces = [text]

        for piece in pieces:
            atomic_segments.append({
                "text": piece,
                "start": segment["start"],
                "end": segment["start"] + segment["duration"]
            })

    documents = []
    start_index = 0

    while start_index < len(atomic_segments):
        current_text = []
        current_length = 0

        start_time = atomic_segments[start_index]["start"]
        end_time = start_time
        end_index = start_index

        while end_index < len(atomic_segments):
            segment_text = atomic_segments[end_index]["text"]

            if current_text and current_length + len(segment_text) > chunk_size:
                break

            current_text.append(segment_text)
            current_length += len(segment_text)
            end_time = max(end_time, atomic_segments[end_index]["end"])
            end_index += 1

        combined_text = "\n".join(current_text).strip()

        if combined_text:
            documents.append(
                Document(
                    page_content=combined_text,
                    metadata={
                        "start_time": start_time,
                        "end_time": end_time
                    }
                )
            )

        # Retain approximately 200 characters of overlap.
        next_index = end_index
        overlap_length = 0

        while (
            next_index > start_index + 1
            and overlap_length < chunk_overlap
        ):
            next_index -= 1
            overlap_length += len(atomic_segments[next_index]["text"])

        # Always move forward to prevent an infinite loop.
        start_index = max(start_index + 1, next_index)

    if not documents:
        raise ValueError("No usable transcript chunks could be created.")

    print("\nText chunking completed!")
    print("Total chunks created:", len(documents))
    return documents


# ============================================================
# STEP 1D: EMBEDDING GENERATION AND FAISS STORAGE
# ============================================================

def create_vector_store(chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    print("\nDocuments successfully embedded and stored in FAISS!")
    return vector_store


# ============================================================
# STEP 2: RETRIEVAL
# ============================================================

def create_retriever(vector_store):
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )


# ============================================================
# STEP 3 AND STEP 4: AUGMENTATION AND GENERATION
# ============================================================

def create_rag_chain():
    llm = ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=GOOGLE_API_KEY
    )

    prompt = PromptTemplate.from_template(
        """
        You are a helpful YouTube video assistant.

        Answer the user's question ONLY using the provided transcript context.

        Instructions:
        1. Do not make up information.
        2. If the answer is not available in the context, clearly say
           that the information is not available in the video transcript.
        3. Give clear and informative answers.
        4. Do not use outside knowledge.

        Transcript Context:
        {context}

        Question:
        {question}

        Answer:
        """
    )

    return prompt | llm | StrOutputParser()


# ============================================================
# STEP 5: FULL-VIDEO SUMMARIZATION USING MAP-REDUCE
# ============================================================

def get_retry_wait_time(error, attempt):
    """Use Gemini's suggested retry delay when it is present."""
    retry_match = re.search(
        r"retry in\s*([\d.]+)\s*s",
        str(error),
        re.IGNORECASE
    )

    if retry_match:
        return float(retry_match.group(1))

    return 2 ** attempt


def is_retryable_error(error):
    error_message = str(error).upper()
    return any(code in error_message for code in [
        "429",
        "RESOURCE_EXHAUSTED",
        "503",
        "UNAVAILABLE",
        "500"
    ])


def generate_partial_summary(index, chunk, map_chain, max_retries=3):
    """Generate one Map summary, retrying temporary API errors."""
    for attempt in range(max_retries):
        try:
            summary = map_chain.invoke({
                "transcript": chunk.page_content
            })

            if not summary or not summary.strip():
                raise ValueError(f"Map returned an empty summary for chunk {index + 1}.")

            return summary.strip()

        except Exception as e:
            if not is_retryable_error(e) or attempt == max_retries - 1:
                raise

            wait_time = get_retry_wait_time(e, attempt)
            print(
                f"Chunk {index + 1} failed temporarily. "
                f"Retrying in {wait_time:.1f} seconds..."
            )
            time.sleep(wait_time)


def invoke_reduce_with_retry(reduce_chain, batch_text, max_retries=3):
    """Run one Reduce request, retrying temporary API errors."""
    if not batch_text or not batch_text.strip():
        raise ValueError("Reduce input is empty. No summaries were provided.")

    for attempt in range(max_retries):
        try:
            result = reduce_chain.invoke({
                "summaries": batch_text
            })

            if not result or not result.strip():
                raise ValueError("Reduce returned an empty summary.")

            # Catch the specific kind of invalid response seen in the earlier run.
            invalid_response_phrases = [
                "forgot to include the partial summaries",
                "please paste the partial summaries"
            ]
            if any(phrase in result.lower() for phrase in invalid_response_phrases):
                raise RuntimeError(
                    "Gemini did not process the supplied partial summaries. "
                    "Reduce stopped instead of accepting an invalid result."
                )

            return result.strip()

        except Exception as e:
            if not is_retryable_error(e) or attempt == max_retries - 1:
                raise

            wait_time = get_retry_wait_time(e, attempt)
            print(
                f"Reduce request failed temporarily. "
                f"Retrying in {wait_time:.1f} seconds..."
            )
            time.sleep(wait_time)

    raise RuntimeError("Reduce phase failed after all retry attempts.")


def summarize_video(chunks):
    """Summarize all transcript chunks using parallel Map and iterative Reduce."""
    if not chunks:
        return "No transcript chunks available for summarization."

    total_start_time = time.perf_counter()

    llm = ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=GOOGLE_API_KEY
    )
    parser = StrOutputParser()

    # ---------------- MAP PHASE ----------------
    print("\n===================================")
    print("MAP PHASE: SUMMARIZING TRANSCRIPT CHUNKS")
    print("===================================")

    map_start_time = time.perf_counter()

    map_prompt = PromptTemplate(
        input_variables=["transcript"],
        template="""
        You are summarizing a portion of a YouTube video transcript.

        Summarize the important information in this transcript.

        Instructions:
        1. Preserve important concepts and explanations.
        2. Include relevant examples and arguments.
        3. Retain important technical details.
        4. Do not introduce information outside the transcript.
        5. Avoid unnecessary repetition.
        6. Keep the summary concise but informative.

        Transcript:
        {transcript}

        Partial Summary:
        """
    )

    map_chain = map_prompt | llm | parser

    partial_summaries = [None] * len(chunks)
    failed_chunks = []

    # Keep the worker count at 3 while testing API rate limits.
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = {
            executor.submit(
                generate_partial_summary,
                index,
                chunk,
                map_chain
            ): index
            for index, chunk in enumerate(chunks)
        }

        for future in as_completed(futures):
            index = futures[future]

            try:
                partial_summaries[index] = future.result()
                print(
                    f"Completed Map processing: "
                    f"{index + 1}/{len(chunks)}"
                )

            except Exception as e:
                failed_chunks.append((index, str(e)))
                print(
                    f"FAILED: Chunk {index + 1}/{len(chunks)} "
                    f"after all retry attempts."
                )
                print(f"Error: {e}")

    # Report every failed chunk before stopping the summarization.
    if failed_chunks:
        print("\nMAP PHASE FAILED.")
        print("The following chunks could not be processed:")

        for index, error in failed_chunks:
            print(f"Chunk {index + 1}: {error}")

        raise RuntimeError(
            f"Summarization stopped because "
            f"{len(failed_chunks)} chunk(s) failed."
        )

    # Ensure all Map results exist and retain their original transcript order.
    if any(summary is None for summary in partial_summaries):
        raise RuntimeError("Map phase finished with one or more missing summaries.")

    map_end_time = time.perf_counter()
    map_time = map_end_time - map_start_time

    # ---------------- REDUCE PHASE ----------------
    reduce_prompt = PromptTemplate(
        input_variables=["summaries"],
        template="""
        You are an expert technical summarization assistant.
        Combine the supplied partial summaries of consecutive sections of a
        YouTube video into one comprehensive summary.

        The partial summaries are included between the markers below.
        Treat everything between the markers as source material to summarize.
        Do not ask the user to provide summaries; they are already supplied.

        Instructions:
        1. COVERAGE: Preserve all major topics, subtopics, definitions,
           technical concepts, and important details.
        2. TECHNICAL DEPTH: Retain important technical explanations, mechanisms,
           processes, formulas, and relationships between concepts. Do not
           oversimplify technical information.
        3. EXAMPLES: Preserve meaningful examples, demonstrations, and analogies
           that help explain important concepts.
        4. REMOVE REPETITION: Combine repeated explanations of the same concept
           without removing unique information.
        5. LOGICAL FLOW: Arrange the content in a coherent sequence that follows
           the progression of the video. Maintain connections between concepts.
        6. ACCURACY: Use only information in the supplied partial summaries.
           Do not introduce external knowledge, assumptions, or unsupported
           explanations. Do not change the meaning of technical statements.
        7. STRUCTURE: Use meaningful headings and subheadings where appropriate.
           Use bullet points for important explanations and maintain readability.
        8. COMPLETENESS: Do not excessively shorten the content. Preserve
           important information rather than aiming for a very short answer.
        9. CONSISTENCY: Consolidate repeated concepts into clear explanations
           and avoid contradictions.

        BEGIN PARTIAL SUMMARIES
        {summaries}
        END PARTIAL SUMMARIES

        Produce the comprehensive summary directly. Do not describe your task
        or ask for more input.

        Comprehensive Video Summary:
        """
    )

    reduce_chain = reduce_prompt | llm | parser

    print("\n===================================")
    print("REDUCE PHASE: COMBINING SUMMARIES")
    print("===================================")

    reduce_start_time = time.perf_counter()
    reduce_round = 1

    # Repeatedly combine summaries in groups of five until one remains.
    while len(partial_summaries) > 1:
        print(
            f"\nReduce round {reduce_round}: "
            f"processing {len(partial_summaries)} summaries..."
        )

        combined_summaries = []

        for i in range(0, len(partial_summaries), 5):
            batch = partial_summaries[i:i + 5]

            # A single leftover summary can be carried forward unchanged.
            # This avoids an unnecessary Gemini request.
            if len(batch) == 1:
                combined_summaries.append(batch[0])
                continue

            batch_text = "\n\n".join(batch)

            if not batch_text.strip():
                raise RuntimeError(
                    f"Reduce round {reduce_round}, group {i // 5 + 1} "
                    "has empty input."
                )

            reduced_summary = invoke_reduce_with_retry(
                reduce_chain,
                batch_text,
                max_retries=3
            )

            combined_summaries.append(reduced_summary)
            print(f"Combined summary group {i // 5 + 1}")

        # IMPORTANT: Update the list only after every group in this round
        # has been processed. Do not move this assignment inside the for loop.
        partial_summaries = combined_summaries
        reduce_round += 1

    reduce_end_time = time.perf_counter()
    reduce_time = reduce_end_time - reduce_start_time

    total_end_time = time.perf_counter()
    total_time = total_end_time - total_start_time

    print("\n===================================")
    print("SUMMARIZATION EXECUTION TIME")
    print("===================================")
    print(f"Map execution time:    {map_time:.2f} seconds")
    print(f"Reduce execution time: {reduce_time:.2f} seconds")
    print(f"Total execution time:  {total_time:.2f} seconds")
    print("\nFull-video summary generated successfully!")

    return partial_summaries[0]


# ============================================================
# STEP 6: ANSWER GENERATION WITH SOURCE TIMESTAMPS
# ============================================================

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
