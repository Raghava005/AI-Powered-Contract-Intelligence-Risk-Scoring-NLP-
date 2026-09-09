from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException
from pydantic import BaseModel
import chromadb
from sentence_transformers import SentenceTransformer
import os
import shutil
import uuid

app = FastAPI()

# Temporary upload folder
UPLOAD_DIR = "./uploaded_files"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# 1. Initialize Persistent Vector DB & Model
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="contract_documents")
model = SentenceTransformer('all-MiniLM-L6-v2')


# 2. Pydantic Schemas
class SearchRequest(BaseModel):
    query: str
    n_results: int = 5

class SearchResultItem(BaseModel):
    id: str
    document: str
    distance: float | None = None

class SearchResponse(BaseModel):
    results: list[SearchResultItem]


# 3. Simple Text Chunker Helper
def chunk_text(text: str, chunk_size: int = 300, overlap: int = 50) -> list[str]:
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk:
            chunks.append(chunk)
    return chunks


# 4. Asynchronous Document Processing Function
def process_document_async(file_path: str, original_filename: str):
    try:
        # Read text file
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()

        if not content.strip():
            return

        # Create chunks
        chunks = chunk_text(content)
        if not chunks:
            return

        # Generate embeddings
        embeddings = model.encode(chunks).tolist()

        # Prepare IDs and Metadata
        ids = [f"{original_filename}_{uuid.uuid4().hex[:8]}_{idx}" for idx in range(len(chunks))]
        metadatas = [{"source": original_filename, "chunk_index": idx} for idx in range(len(chunks))]

        # Store in ChromaDB
        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadatas
        )

    except Exception as e:
        print(f"Error processing {original_filename}: {e}")
    finally:
        # Cleanup temp file after indexing
        if os.path.exists(file_path):
            os.remove(file_path)


# 5. Upload Endpoint
@app.post("/upload")
async def upload_document(
    file: UploadFile = File(...), 
    background_tasks: BackgroundTasks = BackgroundTasks()
):
    temp_file_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}_{file.filename}")
    
    # Save file to disk
    with open(temp_file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Trigger background task
    background_tasks.add_task(process_document_async, temp_file_path, file.filename)

    return {
        "message": "Document uploaded successfully and queued for processing.",
        "filename": file.filename
    }


# 6. Search Endpoint
@app.post("/search", response_model=SearchResponse)
def search_contracts(payload: SearchRequest):
    if not payload.query.strip():
        raise HTTPException(status_code=400, detail="Query string cannot be empty.")

    # Generate query embedding
    query_embedding = model.encode(payload.query).tolist()

    # Query ChromaDB
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=payload.n_results
    )

    formatted_results = []
    if results and results.get("ids") and results["ids"][0]:
        ids = results["ids"][0]
        documents = results["documents"][0]
        distances = results["distances"][0] if results.get("distances") else [0.0] * len(ids)

        for doc_id, doc_text, dist in zip(ids, documents, distances):
            formatted_results.append(
                SearchResultItem(
                    id=doc_id,
                    document=doc_text,
                    distance=float(dist)
                )
            )

    return SearchResponse(results=formatted_results)
