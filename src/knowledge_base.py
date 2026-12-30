import os

from src.pdf_loader import load_single_pdf
from src.text_splitter import split_documents
from src.embedding import create_embedding

from src.vector_store import (
    create_vector_store,
    save_vector_store
)

from src.storage import save_chunks

from config import FAISS_PATH, CHUNKS_PATH


def build_knowledge_base_from_pdfs(pdf_paths):
    """
    Build one FAISS knowledge base from multiple PDF files.
    """

    documents = []

    # 1. Load every PDF
    for pdf_path in pdf_paths:

        pdf_documents = load_single_pdf(pdf_path)

        documents.extend(pdf_documents)

    if not documents:
        raise ValueError(
            "No documents could be extracted from the PDFs."
        )

    # 2. Split all documents into chunks
    chunks = split_documents(documents)

    if not chunks:
        raise ValueError(
            "No text chunks could be extracted from the PDFs."
        )

    # 3. Create embeddings
    embeddings = create_embedding(chunks)

    # 4. Create one FAISS index
    index = create_vector_store(
        embeddings
    )

    # 5. Make sure storage folders exist
    os.makedirs(
        os.path.dirname(FAISS_PATH),
        exist_ok=True
    )

    os.makedirs(
        os.path.dirname(CHUNKS_PATH),
        exist_ok=True
    )

    # 6. Save FAISS index
    save_vector_store(
        index,
        FAISS_PATH
    )

    # 7. Save all chunks
    save_chunks(
        chunks,
        CHUNKS_PATH
    )

    return index, chunks


def build_knowledge_base_from_pdf(pdf_path):
    """
    Keep compatibility with the old single-PDF workflow.
    """

    return build_knowledge_base_from_pdfs(
        [pdf_path]
    )