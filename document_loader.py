
from pathlib import Path
from pypdf import PdfReader
from docx import Document


def load_txt(file_path):
    """Read text from a TXT file."""
    path = Path(file_path)

    return path.read_text(encoding="utf-8")


def load_pdf(file_path):
    """Extract text from a PDF file."""
    reader = PdfReader(file_path)

    pages_text = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            pages_text.append(
                f"[Page {page_number}]\n{text}"
            )

    return "\n\n".join(pages_text)


def load_docx(file_path):
    """Extract text from a Word DOCX file."""
    document = Document(file_path)

    paragraphs = [
        paragraph.text
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    ]

    return "\n".join(paragraphs)


def load_document(file_path):
    """Load a supported document based on its extension."""
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    extension = path.suffix.lower()

    if extension == ".txt":
        return load_txt(path)

    elif extension == ".pdf":
        return load_pdf(path)

    elif extension == ".docx":
        return load_docx(path)

    else:
        raise ValueError(
            f"Unsupported file format: {extension}"
        )
