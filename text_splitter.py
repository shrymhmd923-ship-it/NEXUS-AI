
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_text(
    text,
    chunk_size=500,
    chunk_overlap=50
):
    """
    Split a document into smaller overlapping chunks.
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = splitter.split_text(text)

    return chunks
