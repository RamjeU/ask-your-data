# 🧠 Ask Your Data (Local RAG Pipeline)

A Retrieval-Augmented Generation (RAG) application that allows users to chat with their own PDF documents. 
Built with a "Privacy-First" architecture using local LLMs (Llama 3.2), Postgres Vector storage, and a Python API.

## 🚀 Key Features
- **Semantic Search:** Uses `pgvector` and Hybrid Search to understand meaning, not just keywords.
- **Local AI Brain:** Runs entirely on-device using **Ollama (Llama 3.2)** and **HuggingFace Embeddings**.
- **Evidence-Based Answers:** Returns exact page numbers and citations for every claim.
- **Instant Ingestion:** Drag-and-drop PDF processing with smart chunking.

## 🛠️ Tech Stack
- **AI/ML:** LangChain, Ollama, HuggingFace Transformers
- **Backend:** FastAPI (Python)
- **Database:** PostgreSQL + pgvector (Dockerized)
- **Frontend:** Streamlit
- **Infrastructure:** Docker Compose

## ⚡ Quick Start

### 1. Prerequisites
- Docker Desktop
- Ollama (running `llama3.2`)
- Python 3.10+

### 2. Installation
```bash
# Clone the repo
git clone [https://github.com/YOUR_USERNAME/ask-your-data.git](https://github.com/YOUR_USERNAME/ask-your-data.git)
cd ask-your-data

# Start Infrastructure (Postgres)
docker-compose up -d

# Install Dependencies
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt