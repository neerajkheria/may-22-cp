from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # OpenAI
    openai_api_key: str = ""
    openai_model: str = "gpt-4o"
    embedding_model: str = "text-embedding-3-small"

    # Application paths
    faiss_index_path: str = "data/faiss_index"
    csv_data_path: str = "data/csv"

    # CRAG pipeline
    crag_relevance_threshold: float = 0.65
    crag_max_reflections: int = 2

    # MCP Server
    mcp_server_url: str = "http://localhost:8001"

    # LangSmith
    langchain_tracing_v2: str = "true"
    langchain_api_key: str = ""
    langchain_project: str = "proshield-copilot-project06"

    # AWS (optional — only needed for deployment)
    aws_region: str = ""
    s3_bucket: str = ""

    # DeepEval (optional — only needed for evaluation)
    deepeval_api_key: str = ""

    class Config:
        env_file = ".env"
        extra = "ignore"   # silently ignore any unknown env vars


@lru_cache()
def get_settings() -> Settings:
    return Settings()
