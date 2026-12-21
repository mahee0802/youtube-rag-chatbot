from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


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
