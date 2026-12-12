
from rag_engine import (
    ingest_document,
    semantic_search,
    ask_documents,
    get_database_info,
    cosine_similarity
)

import numpy as np


print("\nNEXUS AI V3 TEST")
print("=" * 45)


# 1. Cosine Similarity

a = np.array([1, 0, 1])
b = np.array([1, 0, 1])
c = np.array([0, 1, 0])

print("\n1. COSINE SIMILARITY")

print("Similar:", cosine_similarity(a, b))
print("Different:", cosine_similarity(a, c))


# 2. Document Ingestion

print("\n2. DOCUMENT INGESTION")

file_path = input("Enter PDF/DOCX/TXT path: ").strip()
file_path = file_path.strip('"')

result = ingest_document(file_path)

print(result)


if not result["success"]:
    raise SystemExit("Document ingestion failed.")


# 3. Database

print("\n3. DATABASE INFORMATION")

print(get_database_info())


# 4. Semantic Search

print("\n4. SEMANTIC SEARCH")

question = input("Enter search query: ")

results = semantic_search(question)

for result in results:

    print("\nSource:", result["source"])
    print("Page:", result["page"])
    print("Similarity:", round(result["similarity"], 4))
    print("Content:", result["text"][:250])


# 5. RAG

print("\n5. RAG QUESTION ANSWERING")

result = ask_documents(question)

print("\nANSWER:")
print(result["answer"])

print("\nSOURCES:")

for source in result["sources"]:

    print(
        source["source"],
        "| Page:",
        source["page"],
        "| Similarity:",
        round(source["similarity"], 4)
    )


print("\nV3 TEST FINISHED")
