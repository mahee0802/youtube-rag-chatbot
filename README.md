# YouTube RAG Chatbot

An AI-powered YouTube video chatbot that allows users to interact with YouTube video content through natural language questions and comprehensive video summarization. The system uses Retrieval-Augmented Generation (RAG) to generate context-aware answers grounded in video transcripts and a Map-Reduce approach to summarize entire videos.

## Features

### 1. YouTube Transcript Extraction
- Extracts transcripts directly from YouTube videos using the YouTube Transcript API.
- Supports common YouTube URL formats, including standard, shortened, Shorts, and embedded URLs.
- Retrieves English transcripts for further processing.

### 2. Text Chunking
- Splits transcripts into manageable chunks using `RecursiveCharacterTextSplitter` and custom chunk grouping.
- Uses a chunk size of 1000 characters with an overlap of 200 characters.
- Preserves transcript timestamps as metadata for source identification.

### 3. Embeddings and Vector Storage
- Generates text embeddings using Hugging Face's `sentence-transformers/all-MiniLM-L6-v2`.
- Stores transcript embeddings in a FAISS vector database.
- Enables efficient similarity-based retrieval of relevant transcript chunks.

### 4. Retrieval-Augmented Generation (RAG)
- Retrieves the top 4 most relevant transcript chunks for each user query.
- Uses Google Gemini to generate context-aware answers based on retrieved transcript content.
- Includes timestamps of relevant transcript sections.
- Uses a transcript-grounded prompt to reduce unsupported answers.

### 5. Full-Video Summarization using Map-Reduce
- Implements a Map-Reduce pipeline to summarize videos in their entirety.
- **Map Phase:** Generates individual summaries for transcript chunks.
- **Parallel Processing:** Processes chunks concurrently using Python's `ThreadPoolExecutor` with 5 workers.
- **Reduce Phase:** Iteratively combines partial summaries in batches of 5 until a comprehensive final summary is generated.
- Uses separate Map and Reduce prompts to preserve important concepts, technical details, and examples while reducing repetition.
- Implements retry handling with exponential backoff and Gemini-suggested retry delays for temporary API failures.
- Handles individual chunk failures and prevents incomplete summarization.
- Caches the generated full-video summary to avoid unnecessary regeneration during the same execution session.

### 6. Execution-Time Measurement
- Measures Map phase execution time.
- Measures Reduce phase execution time.
- Tracks total summarization execution time.

## Tech Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| LLM | Google Gemini |
| LLM Integration | LangChain |
| Embedding Model | Hugging Face Sentence Transformers |
| Vector Database | FAISS |
| Transcript Extraction | YouTube Transcript API |
| Text Splitting | LangChain Text Splitters |
| Parallel Processing | Python ThreadPoolExecutor |
| Environment Management | Python Dotenv |

## Project Structure

```text
youtube-rag-chatbot/
│
├── youtube_chatbot.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/mahee0802/youtube-rag-chatbot
cd youtube-rag-chatbot
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root directory:

```env
GOOGLE_API_KEY=your_google_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

Obtain your Google API key through Google AI Studio.

**Important:** Never upload your `.env` file or expose your API key publicly.

### 5. Run the Application

```bash
python youtube_chatbot.py
```

Enter a YouTube video URL when prompted. Once the transcript is extracted and processed, you can ask questions about the video or request a comprehensive full-video summary.

## Current Implementation

The project currently supports:
- Interactive question answering using RAG.
- Transcript-based retrieval with source timestamps.
- Full-video summarization using parallel Map-Reduce.
- Retry handling for temporary API failures.
- Summary caching within the current execution session.
- Execution-time measurement for summarization.

The current implementation runs through a command-line interface and processes one video per execution.

## Planned Improvements

- Develop a Python backend using FastAPI.
- Build an interactive frontend using HTML, CSS, and JavaScript.
- Integrate the frontend with the backend through REST APIs.
- Implement improved session management and conversational memory.
- Enhance the user interface for video-based question answering and summarization.
- Deploy the application.

## Future Vision

The goal is to develop a complete YouTube RAG chatbot that enables users to upload a YouTube video URL, interact with its content through natural language conversations, access relevant transcript timestamps, and obtain comprehensive summaries through an intuitive web interface.