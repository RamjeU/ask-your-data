import os
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

# LangChain imports
from langchain_postgres import PGVector
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

app = FastAPI(title="RAG Knowledge Base API")

# 1. Setup Database & AI
DB_URL = os.getenv("DATABASE_URL")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
llm = ChatOllama(model="llama3.2", temperature=0)

# Connect to the Vector Store
vector_store = PGVector(
    connection=DB_URL,
    embeddings=embeddings, 
    collection_name="user_uploads", 
    use_jsonb=True,
)

# 2. Retrieval Prompt
# --- IMPROVED SYSTEM PROMPT ---
template = """
You are "DataPal", a friendly and enthusiastic research assistant. 
You are chatting with a user who wants to learn from their documents.

Here are your instructions:
1. **Personality:** Be polite, helpful, and slightly conversational. If the user says "Hi" or asks how you are, reply naturally without looking at the Context.
2. **The Context:** Use the provided "Context" chunks below to answer the user's question.
3. **Citations:** If you use a specific fact from the context, mention it (e.g., "According to the document...").
4. **Honesty:** If the answer is NOT in the context, do not make it up. Instead, say: "I couldn't find that specific detail in the document, but..." and offer to help with something else.
5. **Creativity:** If the user asks you to "Write a summary", "Draft an email", or "Create a quiz" based on the text, go ahead and do it! Use the context as your source material.

Context:
{context}

Chat History:
{history}

User Question: {question}
"""
prompt = ChatPromptTemplate.from_template(template)
retriever = vector_store.as_retriever(search_kwargs={"k": 4})

# 3. Request Models
class QueryRequest(BaseModel):
    question: str
    history: str = "" 

# --- ENDPOINT: Upload PDF ---
@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    file_location = f"temp_{file.filename}"
    with open(file_location, "wb+") as file_object:
        shutil.copyfileobj(file.file, file_object)
    
    try:
        print(f"📄 Processing upload: {file.filename}")
        
        # --- FIX: SAFE INITIALIZATION ---
        # 1. Ensure tables exist
        vector_store.create_tables_if_not_exists()
        
        # 2. (Optional) Clear old data using SQL instead of drop_tables 
        # For now, we will just APPEND data to keep it simple and crash-free.
        # If you want to clear old data, we can add that logic later.

        # 3. Load & Split PDF
        loader = PyPDFLoader(file_location)
        docs = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        splits = text_splitter.split_documents(docs)

        # 4. Ingest into Vector DB
        print(f"   - Ingesting {len(splits)} chunks...")
        vector_store.add_documents(splits)
        
        print("✅ Success!")
        return {"message": f"Successfully processed {len(splits)} chunks from {file.filename}"}
        
    except Exception as e:
        print(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(file_location):
            os.remove(file_location)

# --- Chat Endpoint ---
@app.post("/chat")
async def chat(request: QueryRequest):
    # A. Retrieve relevant documents
    docs = retriever.invoke(request.question)
    context_text = "\n\n".join([doc.page_content for doc in docs])
    
    # B. Generate Answer
    chain = prompt | llm
    response = chain.invoke({
        "context": context_text, 
        "question": request.question,
        "history": request.history
    })
    
    sources = [{"page": d.metadata.get("page", "?"), "snippet": d.page_content[:100]} for d in docs]

    return {"answer": response.content, "sources": sources}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)