
import os
import uuid
import requests
import numpy as np
import chromadb

from pathlib import Path
from pypdf import PdfReader
from docx import Document

from langchain_text_splitters import RecursiveCharacterTextSplitter
from embedding_manager import generate_embeddings


# ==========================================
# CONFIGURATION
# ==========================================

OLLAMA_URL = "http://localhost:11434/api/chat"
LLM_MODEL = "qwen2.5:1.5b"

DB_PATH = "./nexus_vector_db"
COLLECTION_NAME = "nexus_knowledge"

CHUNK_SIZE = 700
CHUNK_OVERLAP = 100
TOP_K = 4

# ==========================================
# VECTOR DATABASE
# ==========================================

client = chromadb.PersistentClient(path=DB_PATH)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)


# ==========================================
# DOCUMENT LOADER
# ==========================================

def load_document(file_path):

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(file_path)

    extension = path.suffix.lower()

    documents = []

    if extension == ".pdf":

        reader = PdfReader(str(path))

        for page_number, page in enumerate(reader.pages, start=1):

            text = page.extract_text() or ""

            if text.strip():

                documents.append({
                    "text": text,
                    "source": path.name,
                    "page": page_number
                })

    elif extension == ".docx":

        doc = Document(str(path))

        text = "\n".join(
            paragraph.text
            for paragraph in doc.paragraphs
        )

        if text.strip():

            documents.append({
                "text": text,
                "source": path.name,
                "page": None
            })

    elif extension == ".txt":

        text = path.read_text(
            encoding="utf-8",
            errors="replace"
        )

        if text.strip():

            documents.append({
                "text": text,
                "source": path.name,
                "page": None
            })

    else:

        raise ValueError(
            "Supported formats: PDF, DOCX, TXT"
        )

    return documents


# ==========================================
# TEXT CHUNKING
# ==========================================

def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = []

    for document in documents:

        pieces = splitter.split_text(
            document["text"]
        )

        for index, piece in enumerate(pieces):

            chunks.append({
                "text": piece,
                "source": document["source"],
                "page": document["page"],
                "chunk_index": index
            })

    return chunks


# ==========================================
# EMBEDDINGS
# ==========================================

def create_embeddings(texts):

    vectors = generate_embeddings(texts)

    vectors = np.asarray(vectors, dtype=np.float32)

    if vectors.ndim != 2:
        raise ValueError("Invalid embedding dimensions")

    if vectors.shape[0] != len(texts):
        raise ValueError("Embedding count mismatch")

    return vectors


# ==========================================
# DOCUMENT INGESTION
# ==========================================

def ingest_document(file_path):

    documents = load_document(file_path)

    if not documents:
        return {
            "success": False,
            "message": "No readable text found."
        }

    chunks = split_documents(documents)

    if not chunks:
        return {
            "success": False,
            "message": "No text chunks generated."
        }

    texts = [chunk["text"] for chunk in chunks]

    embeddings = create_embeddings(texts)

    source = Path(file_path).name

    # Remove old version of the same document
    collection.delete(
        where={"source": source}
    )

    ids = [
        str(uuid.uuid4())
        for _ in chunks
    ]

    metadatas = [
        {
            "source": chunk["source"],
            "page": chunk["page"] or -1,
            "chunk_index": chunk["chunk_index"]
        }
        for chunk in chunks
    ]

    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings.tolist(),
        metadatas=metadatas
    )

    return {
        "success": True,
        "source": source,
        "documents": len(documents),
        "chunks": len(chunks),
        "message": "Document indexed successfully."
    }


# ==========================================
# COSINE SIMILARITY
# ==========================================

def cosine_similarity(vector_a, vector_b):

    vector_a = np.asarray(vector_a)
    vector_b = np.asarray(vector_b)

    denominator = (
        np.linalg.norm(vector_a) *
        np.linalg.norm(vector_b)
    )

    if denominator == 0:
        return 0.0

    return float(
        np.dot(vector_a, vector_b) / denominator
    )


# ==========================================
# SEMANTIC SEARCH
# ==========================================

def semantic_search(query, top_k=TOP_K):

    if collection.count() == 0:
        return []

    query_embedding = create_embeddings([query])[0]

    results = collection.query(
        query_embeddings=[
            query_embedding.tolist()
        ],
        n_results=min(top_k, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    matches = []

    for i, text in enumerate(results["documents"][0]):

        metadata = results["metadatas"][0][i]
        distance = results["distances"][0][i]

        matches.append({
            "text": text,
            "source": metadata["source"],
            "page": metadata["page"],
            "chunk_index": metadata["chunk_index"],
            "similarity": float(1 - distance)
        })

    return matches


# ==========================================
# RETRIEVER
# ==========================================

def retrieve_context(query, top_k=TOP_K):

    results = semantic_search(
        query,
        top_k=top_k
    )

    if not results:
        return "", []

    context_parts = []

    for index, result in enumerate(results, start=1):

        page = result["page"]

        location = (
            f"Page {page}"
            if page != -1
            else "Page unavailable"
        )

        context_parts.append(
            f"""
[Source {index}]
File: {result['source']}
Location: {location}
Content:
{result['text']}
"""
        )

    context = "\n".join(context_parts)

    return context, results


# ==========================================
# OLLAMA LLM
# ==========================================

def generate_answer(prompt):

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": LLM_MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "stream": False,
            "options": {
                "temperature": 0.2
            }
        },
        timeout=180
    )

    response.raise_for_status()

    return response.json()["message"]["content"]


# ==========================================
# RAG PIPELINE
# ==========================================

def ask_documents(question):

    context, sources = retrieve_context(question)

    if not sources:

        return {
            "answer": (
                "I could not find any indexed documents. "
                "Please upload a document first."
            ),
            "sources": []
        }

    prompt = f"""
You are NEXUS AI, an intelligent document assistant.

Answer the user's question using ONLY the provided context.

Rules:
1. Do not invent information.
2. If the answer is not in the context, say so.
3. Explain clearly and accurately.
4. Mention relevant source filenames.
5. Never invent page numbers.

DOCUMENT CONTEXT:

{context}

USER QUESTION:

{question}

Provide a clear answer:
"""

    answer = generate_answer(prompt)

    return {
        "answer": answer,
        "sources": sources
    }


# ==========================================
# DATABASE INFORMATION
# ==========================================

def get_database_info():

    return {
        "collection": COLLECTION_NAME,
        "total_chunks": collection.count(),
        "database_path": DB_PATH
    }


# ==========================================
# DELETE DOCUMENT
# ==========================================

def delete_document(filename):

    collection.delete(
        where={"source": filename}
    )

    return True


# ==========================================
# CLEAR DATABASE
# ==========================================

def clear_database():

    client.delete_collection(COLLECTION_NAME)

    global collection

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    return True
