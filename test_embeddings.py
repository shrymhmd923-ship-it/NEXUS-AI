
from embedding_manager import generate_embeddings

sentences = [
    "I love artificial intelligence.",
    "Machine learning is a branch of AI.",
    "I enjoy playing football.",
    "Deep learning uses neural networks."
]

embeddings = generate_embeddings(sentences)

print("\nEmbedding Test Results")
print("-" * 40)

print("Number of sentences:", len(sentences))
print("Embedding shape:", embeddings.shape)

for index, embedding in enumerate(embeddings):
    print(f"\nSentence {index + 1}:")
    print(sentences[index])
    print("Vector dimensions:", len(embedding))
    print("First 5 values:", embedding[:5])
