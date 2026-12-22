import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from backend.services.rag import _load_gemini_config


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

    google_api_key, gemini_model = _load_gemini_config()

    llm = ChatGoogleGenerativeAI(
        model=gemini_model,
        google_api_key=google_api_key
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

        Summarize the key points in this transcript concisely as clear bullet points.

        Instructions:
        1. Preserve important concepts, technical details, and explanations.
        2. Include key examples and arguments.
        3. Do not introduce information outside the transcript.
        4. Avoid filler, repetition, and introductory phrasing.

        Transcript:
        {transcript}

        Partial Summary:
        """
    )

    map_chain = map_prompt | llm | parser

    partial_summaries = [None] * len(chunks)
    failed_chunks = []

    if len(chunks) == 1:
        try:
            partial_summaries[0] = generate_partial_summary(0, chunks[0], map_chain)
            print("Completed Map processing: 1/1")
        except Exception as e:
            failed_chunks.append((0, str(e)))
            print("FAILED: Chunk 1/1 after all retry attempts.")
            print(f"Error: {e}")
    else:
        # Process transcript chunks in parallel using 5 workers.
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

        batches = [
            partial_summaries[i:i + 5]
            for i in range(0, len(partial_summaries), 5)
        ]
        combined_summaries = [None] * len(batches)
        batches_to_reduce = []

        for group_idx, batch in enumerate(batches):
            # A single leftover summary can be carried forward unchanged.
            # This avoids an unnecessary Gemini request.
            if len(batch) == 1:
                combined_summaries[group_idx] = batch[0]
                continue

            batch_text = "\n\n".join(batch)
            if not batch_text.strip():
                raise RuntimeError(
                    f"Reduce round {reduce_round}, group {group_idx + 1} "
                    "has empty input."
                )
            batches_to_reduce.append((group_idx, batch_text))

        if len(batches_to_reduce) == 1:
            group_idx, batch_text = batches_to_reduce[0]
            combined_summaries[group_idx] = invoke_reduce_with_retry(
                reduce_chain,
                batch_text,
                max_retries=3
            )
            print(f"Combined summary group {group_idx + 1}")
        elif len(batches_to_reduce) > 1:
            with ThreadPoolExecutor(max_workers=min(5, len(batches_to_reduce))) as executor:
                futures = {
                    executor.submit(
                        invoke_reduce_with_retry,
                        reduce_chain,
                        batch_text,
                        3,
                    ): group_idx
                    for group_idx, batch_text in batches_to_reduce
                }
                for future in as_completed(futures):
                    group_idx = futures[future]
                    combined_summaries[group_idx] = future.result()
                    print(f"Combined summary group {group_idx + 1}")

        # IMPORTANT: Update the list only after every group in this round
        # has been processed. Do not move this assignment inside the loop.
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
