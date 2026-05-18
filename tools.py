import re
from typing import List

import requests
from langchain_core.tools import tool
from pinecone import Pinecone
from semantic_router.encoders import OpenAIEncoder
from serpapi import GoogleSearch

from config import settings, validate_runtime_keys

abstract_pattern = re.compile(
    r'<blockquote class="abstract mathjax">\s*'
    r'<span class="descriptor">Abstract:</span>\s*'
    r'(.*?)\s*</blockquote>',
    re.DOTALL,
)

_encoder = None
_index = None


def get_encoder():
    global _encoder

    if _encoder is None:
        validate_runtime_keys(
            require_pinecone=False,
            require_serpapi=False
        )

        _encoder = OpenAIEncoder(
            name=settings.embedding_model
        )

    return _encoder


def get_index():
    global _index

    if _index is None:
        validate_runtime_keys(
            require_pinecone=True,
            require_serpapi=False
        )

        pc = Pinecone(
            api_key=settings.pinecone_api_key
        )

        _index = pc.Index(
            settings.pinecone_index_name
        )

    return _index


def format_rag_contexts(matches: List[dict]) -> str:
    """Formats retrieved Pinecone matches into readable text."""

    if not matches:
        return "No relevant context found in the selected knowledge base."

    formatted_results = []

    for x in matches:
        metadata = x.get("metadata", {})

        text = (
            f"Title: {metadata.get('title', '')}\n"
            f"Chunk: {metadata.get('chunk', '')}\n"
            f"ArXiv ID: {metadata.get('arxiv_id', '')}\n"
            f"Namespace: {metadata.get('namespace', '')}\n"
        )

        formatted_results.append(text)

    return "\n---\n".join(formatted_results)


@tool("fetch_arxiv")
def fetch_arxiv(arxiv_id: str) -> str:
    """Fetches the abstract from an ArXiv paper given its ArXiv ID."""

    res = requests.get(
        f"https://arxiv.org/abs/{arxiv_id}",
        timeout=60
    )

    re_match = abstract_pattern.search(res.text)

    return re_match.group(1) if re_match else "Abstract not found."


@tool("web_search")
def web_search(query: str) -> str:
    """Finds general knowledge information using Google Search via SerpAPI."""

    validate_runtime_keys(
        require_pinecone=False,
        require_serpapi=True
    )

    serpapi_params = {
        "engine": "google",
        "api_key": settings.serpapi_key
    }

    search = GoogleSearch({
        **serpapi_params,
        "q": query,
        "num": 5
    })

    results = search.get_dict().get(
        "organic_results",
        []
    )

    formatted_results = "\n---\n".join(
        [
            "\n".join([
                x.get("title", ""),
                x.get("snippet", ""),
                x.get("link", "")
            ])
            for x in results
        ]
    )

    return formatted_results if results else "No results found."


@tool
def rag_search_filter(
    query: str,
    arxiv_id: str,
    namespace: str = "ai"
) -> str:
    """Searches a specific ArXiv paper inside the selected namespace."""

    encoder = get_encoder()
    index = get_index()

    xq = encoder([query])

    xc = index.query(
        vector=xq,
        top_k=6,
        include_metadata=True,
        filter={"arxiv_id": arxiv_id},
        namespace=namespace
    )

    return format_rag_contexts(
        xc.get("matches", [])
    )


@tool("rag_search")
def rag_search(
    query: str,
    namespace: str = "ai"
) -> str:
    """Searches the selected research knowledge base."""

    encoder = get_encoder()
    index = get_index()

    xq = encoder([query])

    xc = index.query(
        vector=xq,
        top_k=5,
        include_metadata=True,
        namespace=namespace
    )

    return format_rag_contexts(
        xc.get("matches", [])
    )


@tool
def final_answer(
    introduction: str,
    research_steps: str | list,
    main_body: str,
    conclusion: str,
    sources: str | list,
) -> str:
    """Returns a structured research report."""

    if isinstance(research_steps, list):
        research_steps = "\n".join(
            [f"- {r}" for r in research_steps]
        )

    if isinstance(sources, list):
        sources = "\n".join(
            [f"- {s}" for s in sources]
        )

    return (
        f"{introduction}\n\n"
        f"Research Steps:\n{research_steps}\n\n"
        f"Main Body:\n{main_body}\n\n"
        f"Conclusion:\n{conclusion}\n\n"
        f"Sources:\n{sources}"
    )