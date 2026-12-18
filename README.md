# YouTube RAG Chatbot

A YouTube video question-answering chatbot built using Retrieval-Augmented Generation (RAG). It extracts a video's transcript, converts it into searchable vector embeddings, and uses Google's Gemini model to answer questions based on the video content.

## Features

- Extracts transcripts from YouTube videos.
- Splits transcripts into smaller, timestamp-aware text chunks.
- Generates embeddings using the Hugging Face `all-MiniLM-L6-v2` model.
- Stores and retrieves relevant chunks using FAISS.
- Uses Google Gemini to generate context-grounded answers.
- Displays source timestamps for retrieved information.
- Avoids answering questions when the information is not available in the transcript.

## Tech Stack

- **Language:** Python
- **LLM:** Google Gemini
- **Framework:** LangChain
- **Embeddings:** Hugging Face Sentence Transformers
- **Vector Database:** FAISS
- **Transcript Extraction:** YouTube Transcript API

## Project Structure

```text
youtube-rag-chatbot/
├── youtube_chatbot.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Setup and Installation

### 1. Clone the repository

```bash
git clone https://github.com/mahee0802/youtube-rag-chatbot
cd youtube-rag-chatbot
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

Replace the placeholder with your own Google API key. Never commit your `.env` file or expose your API key publicly.

### 5. Run the application

```bash
python youtube_chatbot.py
```

Enter a YouTube video URL when prompted and start asking questions about its transcript.

## Current Implementation

The current version implements the core RAG pipeline, from transcript extraction and vector indexing to retrieval and Gemini-powered question answering.

## Planned Improvements

- Full-video summarization using a Map-Reduce approach.
- Conversational memory for contextual follow-up questions.
- Modular FastAPI backend.
- Interactive frontend using HTML, CSS, and JavaScript.
- Improved video and session management.

## Note

The chatbot currently processes one video at a time and uses transcript-based retrieval to answer questions. Its answers are limited to information available in the video's transcript.
