# Ask Your Data (Local RAG Pipeline)

A Retrieval-Augmented Generation (RAG) application that allows users to chat with their own PDF documents. Built with a "Privacy-First" architecture, this application runs entirely locally using Llama 3.2 for inference, Postgres with pgvector for storage, and a Python API for orchestration.

## Project Overview

In the era of Large Language Models, data privacy and grounding are critical challenges. This project solves both by implementing a local RAG pipeline. Instead of sending sensitive documents to external cloud providers, "Ask Your Data" processes files locally, generating vector embeddings and storing them in a Dockerized PostgreSQL instance.

When a user asks a question, the system retrieves the most relevant semantic chunks from the document and uses Llama 3.2 to generate an answer based strictly on the provided context, ensuring high accuracy and reduced hallucinations.

## Key Features

* **Semantic Search:** Utilizes `pgvector` and high-dimensional embeddings (via HuggingFace) to understand the meaning behind queries, not just keyword matching.
* **Privacy-First Architecture:** Runs entirely on-device. No data is sent to OpenAI or Anthropic; the LLM (Llama 3.2) and embedding models run locally.
* **Evidence-Based Answers:** Every response includes specific citations, highlighting the exact page number and text snippet used to generate the answer.
* **Smart Data Ingestion:** Implements recursive character splitting with overlap to preserve context across chunk boundaries, ensuring sentences aren't cut mid-thought.
* **Interactive UI:** Features a Streamlit-based frontend for easy file uploading and natural conversation.

## Technical Architecture

The application follows a microservices-style architecture:

1. **Frontend:** A Streamlit interface that handles file uploads and chat history.
2. **API Layer:** A FastAPI backend that routes requests, manages file processing, and orchestrates the RAG pipeline.
3. **Vector Database:** A PostgreSQL instance extended with `pgvector` to store 384-dimensional text embeddings.
4. **Inference Engine:** Ollama running Llama 3.2 serves as the reasoning engine, while HuggingFace's `all-MiniLM-L6-v2` handles text embeddings.

## Tech Stack

* **Language:** Python 3.10+
* **AI & ML Frameworks:** LangChain, Ollama, HuggingFace Transformers
* **Backend:** FastAPI, Uvicorn
* **Database:** PostgreSQL 16 (via Docker) with pgvector extension
* **Frontend:** Streamlit
* **Infrastructure:** Docker Compose

## Quick Start

### 1. Prerequisites

Ensure you have the following installed on your machine:

* **Docker Desktop** (for running the database)
* **Ollama** (for running the LLM)
* **Python 3.10** or higher
* **Git**

### 2. Model Setup

Before running the app, pull the required LLM using Ollama:

```bash
ollama pull llama3.2

```

### 3. Installation

Clone the repository and set up the environment:

```bash
# Clone the repo
git clone https://github.com/RamjeU/ask-your-data.git
cd ask-your-data

# Start the Database Infrastructure
docker-compose up -d

# Create and activate Virtual Environment
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate

# Install Python Dependencies
pip install -r requirements.txt

```

### 4. Running the Application

You will need two terminal windows to run the full stack.

**Terminal 1: Start the Backend API**
This launches the FastAPI server on port 8000.

```bash
source venv/bin/activate
python app/main.py

```

**Terminal 2: Start the Frontend UI**
This launches the Streamlit interface on port 8501.

```bash
source venv/bin/activate
streamlit run app/gui.py

```

Open your browser and navigate to `http://localhost:8501` to use the application.

## API Reference

If you prefer to interact with the backend programmatically, the following endpoints are available:

**POST /upload**

* **Description:** Uploads a PDF file, splits it into chunks, and saves embeddings to the vector database.
* **Payload:** `multipart/form-data` with key `file`.

**POST /chat**

* **Description:** Asks a question to the context-aware agent.
* **Payload:** JSON body `{"question": "Your question here", "history": "Optional chat history"}`.
* **Response:** JSON object containing the `answer` and a list of `sources`.

## Troubleshooting

* **Database Connection Error:** Ensure Docker is running and the container is active. Run `docker ps` to verify.
* **Ollama Connection Error:** Ensure Ollama is running in the background. You should see the Ollama icon in your taskbar or menu bar.
* **Missing Libraries:** If you encounter `ModuleNotFoundError`, double-check that you have activated your virtual environment (`source venv/bin/activate`) before running commands.
