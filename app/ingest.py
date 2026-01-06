import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_postgres import PGVector
from langchain_huggingface import HuggingFaceEmbeddings # <--- NEW: Local Embeddings

# Load environment variables
load_dotenv()

DB_URL = os.getenv("DATABASE_URL")

def ingest_pdf(file_path: str):
    print(f"📄 Processing: {file_path}...")

    # 1. Load the PDF
    loader = PyPDFLoader(file_path)
    raw_docs = loader.load()
    print(f"   - Loaded {len(raw_docs)} pages.")

    # 2. Intelligent Chunking
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True
    )
    splits = text_splitter.split_documents(raw_docs)
    print(f"   - Split into {len(splits)} semantic chunks.")

    # 3. Vector Embeddings (RUNNING LOCALLY)
    # This downloads a small, high-performance model (all-MiniLM-L6-v2) to your machine.
    # It converts text to vectors without sending data to OpenAI.
    print("   - Generating Embeddings locally (HuggingFace)...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # 4. Store in Postgres (PGVector)
    print("   - Storing in Vector Database...")
    
    PGVector.from_documents(
        documents=splits,
        embedding=embeddings,
        collection_name="genetic_paper_vectors", # Naming the collection clearly
        connection=DB_URL,
    )
    
    print("✅ Ingestion Complete! Your PDF is now vector-searchable.")

if __name__ == "__main__":
    ingest_pdf("paper.pdf")