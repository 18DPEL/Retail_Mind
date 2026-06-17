import os
from dotenv import load_dotenv

import psycopg2
from pgvector.psycopg2 import register_vector

from agno.agent import Agent
from agno.models.groq import Groq

from google import genai

# =====================================================
# Load Environment Variables
# =====================================================

load_dotenv()

DATABASE_URL = "postgresql://postgres:Ayub%40123@localhost:5432/hotel_booking_system"

# =====================================================
# Gemini Client
# =====================================================

client = genai.Client(
    api_key=os.getenv("GOOGLE_API_KEY")
)

# =====================================================
# PostgreSQL Connection
# =====================================================

conn = psycopg2.connect(DATABASE_URL)

# Register pgvector adapter
register_vector(conn)

# =====================================================
# Gemini Embedding Function
# =====================================================

def get_embedding(text: str):

    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
        config={
            
                "output_dimensionality": 768,
            }

    )

    return response.embeddings[0].values

# =====================================================
# Retrieve Context From PGVector
# =====================================================

def retrieve_context(question: str, top_k: int = 5):

    embedding = get_embedding(question)

    print(f"\nEmbedding Dimension: {len(embedding)}")

    # Convert embedding list to pgvector string
    vector_str = "[" + ",".join(map(str, embedding)) + "]"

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

    context_parts = []

    for doc_name, chunk_id, chunk_text, distance in rows:

        context_parts.append(
            f"""
Document: {doc_name}
Chunk ID: {chunk_id}
Distance: {round(distance, 4)}

{chunk_text}
"""
        )

    return "\n\n".join(context_parts)

# =====================================================
# Agent
# =====================================================

agent = Agent(
    name="Custom PGVector RAG Agent",
    model=Groq(
        id="llama-3.3-70b-versatile"
    ),
    markdown=True,
)

# =====================================================
# Ask Agent
# =====================================================

def ask_agent(question: str):

    context = retrieve_context(question)

    prompt = f"""
You are a helpful AI assistant.

Answer the question ONLY from the provided context.

If the answer is not present in the context, say:

"I could not find that information in the knowledge base."

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    response = agent.run(prompt)

    return response.content

# =====================================================
# Main Chat Loop
# =====================================================

if __name__ == "__main__":

    print("=" * 60)
    print("Custom PGVector RAG Chatbot")
    print("Type 'exit' to quit")
    print("=" * 60)

    while True:

        question = input("\nYou: ")

        if question.lower() in ["exit", "quit"]:
            break

        try:

            answer = ask_agent(question)

            print("\nAssistant:")
            print(answer)

        except Exception as e:

            print("\nERROR:")
            print(str(e))

    conn.close()