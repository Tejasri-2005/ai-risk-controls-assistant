"""Load a PDF and split it into overlapping chunks (page numbers are kept)."""
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHUNK_SIZE, CHUNK_OVERLAP


def load_and_split(pdf_path: str, display_name: str | None = None):
    pages = PyPDFLoader(pdf_path).load()

    if not any(p.page_content.strip() for p in pages):
        raise ValueError(
            "No text found in this PDF. It may be a scanned image; "
            "this tool needs a text-based PDF."
        )

    for p in pages:
        p.metadata["page"] = int(p.metadata.get("page", 0)) + 1  # 1-based
        if display_name:
            p.metadata["source"] = display_name

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    return splitter.split_documents(pages)
