"""
One-time script to build the FAISS vector index from policy PDFs.
Run: python ingest/build_index.py
"""
import os
import sys
import uuid
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from app.config import get_settings

settings = get_settings()

# ── Document → doc_type mapping ──────────────────────────────────────────────
DOC_TYPE_MAP = {
    "CommercialProperty_PolicyWording":          "property",
    "PublicEmployersLiability_PolicyWording":     "liability",
    "ProfessionalIndemnity_PolicyWording":        "pi",
    "CyberLiability_BusinessInterruption":        "cyber_bi",
    "Directors_Officers_DOLiability":             "do",
    "ClaimsTriage_NotificationGuide":             "claims",
    "CommercialInsurance_ProductGuide":           "product",
    "CommercialInsurance_Glossary":               "glossary",
}


def infer_doc_type(filename: str) -> str:
    for key, dtype in DOC_TYPE_MAP.items():
        if key in filename:
            return dtype
    return "general"


def infer_policy_tier(text: str) -> str:
    text_lower = text.lower()
    if "enterprise premier" in text_lower:
        return "enterprise"
    if "corporate shield" in text_lower:
        return "corporate"
    if "sme protect" in text_lower:
        return "sme"
    return "all"


def build_index():
    pdf_dir = Path("data/pdfs")
    if not pdf_dir.exists():
        print(f"ERROR: PDF directory not found: {pdf_dir}")
        print("Ensure you have placed the dataset PDFs in data/pdfs/")
        sys.exit(1)

    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        print(f"ERROR: No PDF files found in {pdf_dir}")
        sys.exit(1)

    print(f"Found {len(pdf_files)} PDF files to process.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=120,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    embeddings = OpenAIEmbeddings(
        model=settings.embedding_model,
        openai_api_key=settings.openai_api_key,
    )

    all_docs = []
    for pdf_path in pdf_files:
        print(f"  Loading: {pdf_path.name}")
        try:
            loader = PyPDFLoader(str(pdf_path))
            pages  = loader.load()
            chunks = splitter.split_documents(pages)

            doc_type = infer_doc_type(pdf_path.name)
            for chunk in chunks:
                chunk.metadata.update({
                    "doc_type":      doc_type,
                    "policy_tier":   infer_policy_tier(chunk.page_content),
                    "section_title": chunk.metadata.get("source", ""),
                    "page_num":      chunk.metadata.get("page", 0) + 1,
                    "source_file":   pdf_path.name,
                    "chunk_id":      str(uuid.uuid4()),
                })
            all_docs.extend(chunks)
            print(f"    → {len(chunks)} chunks (doc_type={doc_type})")
        except Exception as e:
            print(f"  ERROR loading {pdf_path.name}: {e}")

    print(f"\nTotal chunks to embed: {len(all_docs)}")
    print("Building FAISS index (this may take a few minutes)...")

    index = FAISS.from_documents(all_docs, embeddings)

    output_path = settings.faiss_index_path
    os.makedirs(output_path, exist_ok=True)
    index.save_local(output_path)

    print(f"\nFAISS index saved to: {output_path}")
    print(f"Total vectors: {index.index.ntotal}")
    print("Ingestion complete.")


if __name__ == "__main__":
    build_index()
