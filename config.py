import os
from dataclasses import dataclass
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv(), override=True)

@dataclass(frozen=True)
class Settings:
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    pinecone_api_key: str = os.getenv("PINECONE_API_KEY", "")
    serpapi_key: str = os.getenv("SERPAPI_KEY", "")
    pinecone_index_name: str = os.getenv("PINECONE_INDEX_NAME", "langgraph-research-agent")
    pinecone_cloud: str = os.getenv("PINECONE_CLOUD", "aws")
    pinecone_region: str = os.getenv("PINECONE_REGION", "us-east-1")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    llm_model: str = os.getenv("OPENAI_MODEL", "gpt-5-mini")
    files_dir: str = os.getenv("FILES_DIR", "files")
    langchain_tracing_v2: str = "false"

settings = Settings()
os.environ["LANGCHAIN_TRACING_V2"] = settings.langchain_tracing_v2


def validate_runtime_keys(require_pinecone: bool = True, require_serpapi: bool = True) -> None:
    missing = []
    if not settings.openai_api_key:
        missing.append("OPENAI_API_KEY")
    if require_pinecone and not settings.pinecone_api_key:
        missing.append("PINECONE_API_KEY")
    if require_serpapi and not settings.serpapi_key:
        missing.append("SERPAPI_KEY")
    if missing:
        raise RuntimeError("Missing required environment variables: " + ", ".join(missing))
