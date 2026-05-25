from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from app.config import get_settings
from functools import lru_cache

settings = get_settings()


@lru_cache(maxsize=1)
def get_faiss_index() -> FAISS:
    embeddings = OpenAIEmbeddings(
        model=settings.embedding_model,
        openai_api_key=settings.openai_api_key,
    )
    return FAISS.load_local(
        settings.faiss_index_path,
        embeddings,
        allow_dangerous_deserialization=True,
    )


def retrieve_chunks(
    query: str,
    doc_type: str = None,
    policy_tier: str = None,
    k: int = 6,
) -> list:
    """
    Retrieve top-k chunks from FAISS with optional metadata filtering.

    Args:
        query:       The search query string.
        doc_type:    Filter by coverage type (property|liability|pi|cyber_bi|do|claims|product|glossary).
        policy_tier: Filter by tier (sme|corporate|enterprise|all).
        k:           Number of chunks to return.

    Returns:
        List of LangChain Document objects with metadata.
    """
    index = get_faiss_index()
    filter_dict = {}
    if doc_type:
        filter_dict["doc_type"] = doc_type
    if policy_tier:
        filter_dict["policy_tier"] = policy_tier

    if filter_dict:
        docs = index.similarity_search(query, k=k, filter=filter_dict)
    else:
        docs = index.similarity_search(query, k=k)

    return docs
