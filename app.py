import os
import json
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, HTTPException, File, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

# Always resolve paths relative to THIS file, not the cwd
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR.mkdir(exist_ok=True)
TEMPLATES_DIR.mkdir(exist_ok=True)

# Import existing helpers and connection from main
from main import conn, agent, get_embedding

CONFIG_PATH = str(BASE_DIR / "agent_config.json")

DEFAULT_CONFIG = {
    "agent_name": "Hotel Booking Assistant",
    "greeting": "Welcome! Ask me anything about the hotel, policies, bookings, or booking guidelines. I will answer only from the uploaded knowledge base context.",
    "system_prompt": "You are a helpful AI assistant.\n\nAnswer the question ONLY from the provided context.\n\nIf the answer is not present in the context, say:\n\n\"I could not find that information in the knowledge base.\"\n\nCONTEXT:\n{context}\n\nQUESTION:\n{question}\n\nANSWER:\n",
    "top_k": 5,
    "model_name": "llama-3.3-70b-versatile"
}
system_prompt =""

def load_config():
    if not os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(DEFAULT_CONFIG, f, indent=4)
        return DEFAULT_CONFIG
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return DEFAULT_CONFIG

def save_config(config):
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    yield
    # Shutdown: Close database connection
    try:
        conn.close()
    except Exception:
        pass

app = FastAPI(
    title="Agno Hotel Booking Chatbot Console",
    description="Ultravox-inspired Playground interface for RAG chatbot.",
    version="1.0.0",
    lifespan=lifespan
)

# Mount static files and templates using absolute paths
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

class ChatRequest(BaseModel):
    question: str

class ConfigUpdate(BaseModel):
    agent_name: str
    greeting: str
    system_prompt: str
    top_k: int
    model_name: str

@app.get("/", response_class=HTMLResponse)
async def get_home(request: Request):
    config = load_config()
    return templates.TemplateResponse(
        request=request, 
        name="index.html",
        context={
            "request": request,
            "agent_name": config.get("agent_name", DEFAULT_CONFIG["agent_name"]),
            "greeting": config.get("greeting", DEFAULT_CONFIG["greeting"]),
            "system_prompt":system_prompt,
            "top_k": config.get("top_k", DEFAULT_CONFIG["top_k"]),
            "model_name": config.get("model_name", DEFAULT_CONFIG["model_name"])
        }
    )

@app.get("/status")
async def get_status():
    """
    Check connection status to PostgreSQL
    """
    try:
        with conn.cursor() as cursor:
            cursor.execute("SELECT 1;")
            cursor.fetchone()
        return {"status": "connected", "database": "hotel_booking_system"}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.get("/config")
async def get_config():
    return load_config()

@app.post("/config")
async def post_config(config: ConfigUpdate):
    try:
        config_dict = config.model_dump()
        save_config(config_dict)
        return {"status": "success", "message": "Configuration saved successfully."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

class DeleteRequest(BaseModel):
    document_name: str

@app.post("/db/delete")
async def delete_document(payload: DeleteRequest):
    try:
        with conn.cursor() as cursor:
            cursor.execute("DELETE FROM document_embeddings WHERE document_name = %s;", (payload.document_name,))
        conn.commit()
        return {"status": "success", "message": f"Document '{payload.document_name}' deleted successfully."}
    except Exception as e:
        conn.rollback()
        raise HTTPException(status_code=500, detail=str(e))

class IngestPathRequest(BaseModel):
    file_path: str

@app.post("/db/ingest-path")
async def ingest_file_path(payload: IngestPathRequest):
    import tempfile
    file_path = payload.file_path.strip()
    if not os.path.exists(file_path):
        raise HTTPException(status_code=400, detail=f"File path does not exist: {file_path}")
    
    try:
        from extract_doc import process_document
        from chunk_embedding import chunk_text, get_embedding
        
        text = process_document(file_path)
        if not text:
            raise HTTPException(status_code=400, detail="Could not extract text from document.")
            
        chunks = chunk_text(text)
        if not chunks:
            raise HTTPException(status_code=400, detail="No chunks generated from the document.")
            
        sample_embedding = get_embedding(chunks[0])
        vector_dimension = len(sample_embedding)
        
        with conn.cursor() as cursor:
            cursor.execute("""
                CREATE EXTENSION IF NOT EXISTS vector;
            """)
            cursor.execute(f"""
                CREATE TABLE IF NOT EXISTS document_embeddings (
                    id BIGSERIAL PRIMARY KEY,
                    document_name TEXT NOT NULL,
                    source_path TEXT,
                    chunk_id INTEGER NOT NULL,
                    chunk_text TEXT NOT NULL,
                    embedding VECTOR({vector_dimension}),
                    metadata JSONB,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
        conn.commit()
        
        document_name = os.path.basename(file_path)
        
        # Delete existing document with the same name if exists
        with conn.cursor() as cursor:
            cursor.execute("DELETE FROM document_embeddings WHERE document_name = %s;", (document_name,))
        conn.commit()
        
        with conn.cursor() as cursor:
            for idx, chunk in enumerate(chunks, start=1):
                embedding = get_embedding(chunk)
                vector_str = "[" + ",".join(map(str, embedding)) + "]"
                cursor.execute(
                    """
                    INSERT INTO document_embeddings (
                        document_name, source_path, chunk_id, chunk_text, embedding, metadata
                    )
                    VALUES (%s, %s, %s, %s, %s::vector, %s)
                    """,
                    (
                        document_name,
                        file_path,
                        idx,
                        chunk,
                        vector_str,
                        json.dumps({"chunk_number": idx})
                    )
                )
        conn.commit()
        
        return {"status": "success", "message": f"Successfully ingested {len(chunks)} chunks for {document_name}."}
        
    except Exception as e:
        conn.rollback()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/db/upload")
async def upload_document(file: UploadFile = File(...)):
    import tempfile
    suffix = os.path.splitext(file.filename)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content_bytes = await file.read()
        tmp.write(content_bytes)
        tmp_path = tmp.name

    try:
        from extract_doc import process_document
        from chunk_embedding import chunk_text, get_embedding
        
        text = process_document(tmp_path)
        if not text:
            raise HTTPException(status_code=400, detail="Could not extract text from document or document was empty.")
        
        chunks = chunk_text(text)
        if not chunks:
            raise HTTPException(status_code=400, detail="No chunks generated from the document.")
        
        sample_embedding = get_embedding(chunks[0])
        vector_dimension = len(sample_embedding)
        
        with conn.cursor() as cursor:
            cursor.execute("""
                CREATE EXTENSION IF NOT EXISTS vector;
            """)
            cursor.execute(f"""
                CREATE TABLE IF NOT EXISTS document_embeddings (
                    id BIGSERIAL PRIMARY KEY,
                    document_name TEXT NOT NULL,
                    source_path TEXT,
                    chunk_id INTEGER NOT NULL,
                    chunk_text TEXT NOT NULL,
                    embedding VECTOR({vector_dimension}),
                    metadata JSONB,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
        conn.commit()
        
        document_name = file.filename
        
        with conn.cursor() as cursor:
            cursor.execute("DELETE FROM document_embeddings WHERE document_name = %s;", (document_name,))
        conn.commit()
        
        with conn.cursor() as cursor:
            for idx, chunk in enumerate(chunks, start=1):
                embedding = get_embedding(chunk)
                vector_str = "[" + ",".join(map(str, embedding)) + "]"
                cursor.execute(
                    """
                    INSERT INTO document_embeddings (
                        document_name, source_path, chunk_id, chunk_text, embedding, metadata
                    )
                    VALUES (%s, %s, %s, %s, %s::vector, %s)
                    """,
                    (
                        document_name,
                        "Uploaded File",
                        idx,
                        chunk,
                        vector_str,
                        json.dumps({"chunk_number": idx})
                    )
                )
        conn.commit()
        
        return {"status": "success", "message": f"Successfully ingested {len(chunks)} chunks for {document_name}."}
        
    except Exception as e:
        conn.rollback()
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

@app.get("/db-stats")
async def get_db_stats():
    """
    Retrieve counts and document names from PostgreSQL pgvector table
    """
    stats = {
        "status": "connected",
        "total_chunks": 0,
        "documents": [],
        "error": None
    }
    try:
        with conn.cursor() as cursor:
            # Check if table exists
            cursor.execute("""
                SELECT EXISTS (
                    SELECT FROM information_schema.tables 
                    WHERE table_name = 'document_embeddings'
                );
            """)
            exists = cursor.fetchone()[0]
            
            if not exists:
                stats["status"] = "table_missing"
                return stats
                
            # Count total chunks
            cursor.execute("SELECT COUNT(*) FROM document_embeddings;")
            stats["total_chunks"] = cursor.fetchone()[0]
            
            # List distinct documents
            cursor.execute("SELECT DISTINCT document_name, source_path FROM document_embeddings;")
            rows = cursor.fetchall()
            stats["documents"] = [{"name": r[0], "path": r[1]} for r in rows]
            
    except Exception as e:
        stats["status"] = "error"
        stats["error"] = str(e)
        
    return stats

@app.post("/chat")
async def post_chat(payload: ChatRequest):
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    
    try:
        config = load_config()
        top_k = config.get("top_k", 5)
        system_prompt = config.get("system_prompt", DEFAULT_CONFIG["system_prompt"])
        model_name = config.get("model_name", "llama-3.3-70b-versatile")
        
        # 1. Try to route through RetailMind SQL Engine first
        # Determine provider based on model_name configuration
        provider = "openai"
        if model_name:
            if "claude" in model_name.lower() or "anthropic" in model_name.lower():
                provider = "claude"
            elif "gemini" in model_name.lower() or "google" in model_name.lower():
                provider = "gemini"

        try:
            from retailmind_classifier import classify_question
            from retailmind_engine import ask_retailmind
            
            classification = classify_question(question, provider)
            category = classification.get("category", "unknown")
            
            if category != "unknown":
                result = ask_retailmind(question, provider)
                exp = result.get("explanation", {})
                summary = exp.get("summary", "No summary generated.")
                highlight = exp.get("highlight", "")
                status_val = exp.get("status", "")
                recommendation = exp.get("recommendation", "")
                sql = result.get("sql", "")
                
                answer_lines = [
                    f"**Category:** {category.upper()}",
                    "",
                    summary
                ]
                if highlight:
                    answer_lines.append(f"**Highlight:** {highlight}")
                if status_val:
                    status_emoji = {"good": "🟢", "warning": "🟡", "critical": "🔴", "neutral": "⚪"}.get(status_val, "⚪")
                    answer_lines.append(f"**Status:** {status_emoji} {status_val.upper()}")
                if recommendation:
                    answer_lines.append(f"**Recommendation:** {recommendation}")
                # if sql:
                #     answer_lines.append("")
                #     answer_lines.append("**Generated SQL Query:**")
                #     answer_lines.append(f"```sql\n{sql}\n```")
                
                return {
                    "answer": "\n".join(answer_lines),
                    "sources": []
                }
        except Exception as e:
            print(f"RetailMind Engine routing bypassed or failed: {e}")
        
        # 2. Fallback to existing pgvector RAG chatbot logic
        # Generate Query Embedding
        embedding = get_embedding(question)
        vector_str = "[" + ",".join(map(str, embedding)) + "]"
        
        # Retrieve top matching chunks from pgvector
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    document_name,
                    chunk_id,
                    chunk_text,
                    embedding <=> %s::vector AS distance
                FROM document_embeddings
                ORDER BY distance ASC
                LIMIT %s;
                """,
                (vector_str, top_k)
            )
            rows = cursor.fetchall()
            
        sources = []
        context_parts = []
        for doc_name, chunk_id, chunk_text, distance in rows:
            sources.append({
                "document_name": doc_name,
                "chunk_id": chunk_id,
                "chunk_text": chunk_text,
                "distance": round(float(distance), 4)
            })
            context_parts.append(
                f"Document: {doc_name}\nChunk ID: {chunk_id}\nDistance: {round(distance, 4)}\n\n{chunk_text}"
            )
            
        context = "\n\n".join(context_parts)
        
        # If no documents are retrieved and context is empty
        if not rows:
            return {
                "answer": "I could not find any relevant information in the knowledge base.",
                "sources": []
            }
        
        # Format dynamic system prompt and query the Agent
        prompt = system_prompt
        if "{context}" in prompt:
            prompt = prompt.replace("{context}", context)
        else:
            prompt = f"{prompt}\n\nCONTEXT:\n{context}"
            
        if "{question}" in prompt:
            prompt = prompt.replace("{question}", question)
        else:
            prompt = f"{prompt}\n\nQUESTION:\n{question}"
            
        response = agent.run(prompt)
        answer = response.content
        
        return {
            "answer": answer,
            "sources": sources
        }
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
