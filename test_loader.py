from document_loader import load_document

files = [
    "sample.txt",
    "sample.docx",
    "sample.pdf"
]

for file in files:
    print(f"\nTesting: {file}")
    print("-" * 40)

    try:
        text = load_document(file)
        print(text)
        print("STATUS: SUCCESS")

    except Exception as error:
        print(f"STATUS: FAILED - {error}")