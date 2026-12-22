from threading import Lock
import time

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

_embeddings = None
_embeddings_cls = None
_embeddings_lock = Lock()


def get_embeddings():
    """Return a cached Hugging Face embedding model, loading it once per process."""
    global _embeddings, _embeddings_cls

    if _embeddings is None or _embeddings_cls is not HuggingFaceEmbeddings:
        with _embeddings_lock:
            if _embeddings is None or _embeddings_cls is not HuggingFaceEmbeddings:
                load_start = time.perf_counter()
                _embeddings = HuggingFaceEmbeddings(
                    model_name=EMBEDDING_MODEL_NAME
                )
                _embeddings_cls = HuggingFaceEmbeddings
                load_time = time.perf_counter() - load_start
                print(
                    f"Loaded embedding model ({EMBEDDING_MODEL_NAME}) "
                    f"in {load_time:.2f}s"
                )

    return _embeddings


def create_vector_store(chunks):
    model_start = time.perf_counter()
    embeddings = get_embeddings()
    model_time = time.perf_counter() - model_start

    texts = [doc.page_content for doc in chunks]
    metadatas = [doc.metadata for doc in chunks]

    embed_start = time.perf_counter()
    vectors = embeddings.embed_documents(texts)
    embed_time = time.perf_counter() - embed_start

    faiss_start = time.perf_counter()
    vector_store = FAISS.from_embeddings(
        text_embeddings=list(zip(texts, vectors)),
        embedding=embeddings,
        metadatas=metadatas,
    )
    faiss_time = time.perf_counter() - faiss_start

    print("\nDocuments successfully embedded and stored in FAISS!")
    print(
        f"Vector store timings -> model: {model_time:.3f}s, "
        f"embed: {embed_time:.3f}s, faiss: {faiss_time:.3f}s"
    )
    return vector_store


def create_retriever(vector_store):
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )
