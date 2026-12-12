
from document_loader import load_document
from text_splitter import split_text

# Load the sample document
text = load_document("sample.txt")

# Split the document
chunks = split_text(
    text,
    chunk_size=100,
    chunk_overlap=20
)

# Display results
print(f"Total Chunks: {len(chunks)}")

for index, chunk in enumerate(chunks, start=1):
    print(f"\nChunk {index}:")
    print("-" * 30)
    print(chunk)
