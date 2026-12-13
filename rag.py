
import sqlite3
import json
import requests
import fitz
import numpy as np

DB_PATH = "chatbot.db"
OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"


def initialize_rag_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS pdf_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                page INTEGER DEFAULT 1,
                chunk_text TEXT NOT NULL,
                embedding TEXT NOT NULL
            )
        """)

        # Migration for an existing database
        columns = [
            row[1]
            for row in conn.execute(
                "PRAGMA table_info(pdf_chunks)"
            ).fetchall()
        ]

        if "page" not in columns:
            conn.execute(
                "ALTER TABLE pdf_chunks ADD COLUMN page INTEGER DEFAULT 1"
            )


def extract_pdf_pages(pdf_file):
    """Extract text separately from every PDF page."""

    pages = []

    pdf = fitz.open(
        stream=pdf_file.getvalue(),
        filetype="pdf"
    )

    for page_number, page in enumerate(pdf, start=1):
        text = page.get_text("text").strip()

        if text:
            pages.append({
                "page": page_number,
                "text": text
            })

    pdf.close()
    return pages


def split_text(text, chunk_size=700, overlap=100):
    """Split text into overlapping word chunks."""

    words = text.split()
    chunks = []

    start = 0

    while start < len(words):
        end = start + chunk_size

        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def get_embedding(text):
    response = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={
            "model": EMBED_MODEL,
            "prompt": text
        },
        timeout=120
    )

    response.raise_for_status()

    return response.json()["embedding"]


def index_pdf(pdf_file):
    """Extract, chunk, embed and store PDF content."""

    initialize_rag_db()

    filename = pdf_file.name
    pages = extract_pdf_pages(pdf_file)

    if not pages:
        raise ValueError(
            "No readable text found. This may be a scanned PDF."
        )

    indexed_chunks = []

    for page_data in pages:
        chunks = split_text(page_data["text"])

        for chunk in chunks:
            embedding = get_embedding(chunk)

            indexed_chunks.append({
                "filename": filename,
                "page": page_data["page"],
                "text": chunk,
                "embedding": embedding
            })

    with sqlite3.connect(DB_PATH) as conn:

        # Replace previous indexing of the same PDF
        conn.execute(
            "DELETE FROM pdf_chunks WHERE filename = ?",
            (filename,)
        )

        for item in indexed_chunks:
            conn.execute("""
                INSERT INTO pdf_chunks
                (filename, page, chunk_text, embedding)
                VALUES (?, ?, ?, ?)
            """, (
                item["filename"],
                item["page"],
                item["text"],
                json.dumps(item["embedding"])
            ))

    return len(indexed_chunks)


def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0.0

    return float(np.dot(a, b) / denominator)


def retrieve_context(question, top_k=3):
    """Retrieve the most relevant PDF chunks."""

    initialize_rag_db()

    query_embedding = get_embedding(question)

    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute("""
            SELECT filename, page, chunk_text, embedding
            FROM pdf_chunks
        """).fetchall()

    results = []

    for filename, page, text, embedding_json in rows:

        embedding = json.loads(embedding_json)

        score = cosine_similarity(
            query_embedding,
            embedding
        )

        results.append({
            "filename": filename,
            "page": page,
            "text": text,
            "score": score
        })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:top_k]
