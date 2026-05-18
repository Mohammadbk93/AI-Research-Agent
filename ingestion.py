import json
import os
import time
import xml.etree.ElementTree as ET
from typing import Optional

import pandas as pd
import requests
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec
from semantic_router.encoders import OpenAIEncoder
from tqdm.auto import tqdm

from config import settings, validate_runtime_keys

ARXIV_NAMESPACE = "{http://www.w3.org/2005/Atom}"


def extract_from_arxiv(
    search_query: str = "cat:cs.AI",
    max_results: int = 10,
    json_file_path: Optional[str] = None
) -> pd.DataFrame:
    """
    Fetches papers from the ArXiv API based on a search query,
    saves them as JSON, and returns a pandas DataFrame.
    """

    os.makedirs(settings.files_dir, exist_ok=True)

    if json_file_path is None:
        json_file_path = os.path.join(
            settings.files_dir,
            "arxiv_dataset.json"
        )

    url = (
        f"http://export.arxiv.org/api/query?"
        f"search_query={search_query}&max_results={max_results}"
    )

    headers = {
        "User-Agent": "ResearchAgent/1.0"
    }

    response = None

    for attempt in range(3):
        try:
            response = requests.get(
                url,
                headers=headers,
                timeout=60
            )

            if response.status_code == 429:
                print("ArXiv rate limit reached. Waiting 15 seconds...")
                time.sleep(15)
                continue

            response.raise_for_status()
            break

        except requests.exceptions.RequestException as e:
            print(f"Attempt {attempt + 1} failed: {e}")

            if attempt < 2:
                print("Retrying in 10 seconds...")
                time.sleep(10)
            else:
                raise

    root = ET.fromstring(response.content)

    papers = []

    for entry in root.findall(f"{ARXIV_NAMESPACE}entry"):

        title = entry.find(f"{ARXIV_NAMESPACE}title").text.strip()

        summary = entry.find(
            f"{ARXIV_NAMESPACE}summary"
        ).text.strip()

        author_elements = entry.findall(
            f"{ARXIV_NAMESPACE}author"
        )

        authors = [
            author.find(f"{ARXIV_NAMESPACE}name").text
            for author in author_elements
        ]

        paper_url = entry.find(
            f"{ARXIV_NAMESPACE}id"
        ).text

        arxiv_id = paper_url.split("/")[-1]

        pdf_link = next(
            (
                link.attrib["href"]
                for link in entry.findall(f"{ARXIV_NAMESPACE}link")
                if link.attrib.get("title") == "pdf"
            ),
            None,
        )

        papers.append({
            "title": title,
            "summary": summary,
            "authors": authors,
            "arxiv_id": arxiv_id,
            "url": paper_url,
            "pdf_link": pdf_link,
        })

    with open(json_file_path, "w", encoding="utf-8") as f:
        json.dump(
            papers,
            f,
            ensure_ascii=False,
            indent=4
        )

        print(f"Data saved to {json_file_path} ...")

    return pd.DataFrame(papers)


def download_pdfs(df: pd.DataFrame, download_folder: Optional[str] = None) -> pd.DataFrame:
    """
    Downloads PDFs from URLs listed in the DataFrame and saves them to a specified folder.
    The file names are stored in a new column 'pdf_file_name' in the DataFrame.
    """
    if download_folder is None:
        download_folder = settings.files_dir
    os.makedirs(download_folder, exist_ok=True)

    pdf_file_names = []
    for _, row in df.iterrows():
        pdf_link = row.get("pdf_link")
        if not pdf_link:
            pdf_file_names.append(None)
            continue
        try:
            response = requests.get(pdf_link, timeout=120)
            response.raise_for_status()
            file_name = os.path.join(download_folder, pdf_link.split("/")[-1]) + ".pdf"
            with open(file_name, "wb") as f:
                f.write(response.content)
            pdf_file_names.append(file_name)
            print(f"PDF downloaded successfully and saved as {file_name}")
        except requests.exceptions.RequestException as e:
            print(f"Failed to download the PDF: {e}")
            pdf_file_names.append(None)

    df = df.copy()
    df["pdf_file_name"] = pdf_file_names
    return df


def load_and_chunk_pdf(pdf_file_name: str, chunk_size: int = 512):
    """Loads a PDF file and splits its content into chunks of a specified size."""
    print(f"Loading and splitting into chunks: {pdf_file_name}")
    loader = PyPDFLoader(pdf_file_name)
    data = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=64)
    return text_splitter.split_documents(data)


def expand_df(df: pd.DataFrame) -> pd.DataFrame:
    """Expands each row in the DataFrame by splitting PDF documents into chunks."""
    expanded_rows = []
    for _, row in df.iterrows():
        if not row.get("pdf_file_name"):
            continue
        try:
            chunks = load_and_chunk_pdf(row["pdf_file_name"])
        except Exception as e:
            print(f"Error processing file {row['pdf_file_name']}: {e}")
            continue

        for i, chunk in enumerate(chunks):
            prechunk_id = i - 1 if i > 0 else ""
            postchunk_id = i + 1 if i < len(chunks) - 1 else ""
            expanded_rows.append({
                "id": f"{row['arxiv_id']}#{i}",
                "title": row["title"],
                "summary": row["summary"],
                "authors": row["authors"],
                "arxiv_id": row["arxiv_id"],
                "url": row["url"],
                "chunk": chunk.page_content,
                "prechunk_id": "" if i == 0 else f"{row['arxiv_id']}#{prechunk_id}",
                "postchunk_id": "" if i == len(chunks) - 1 else f"{row['arxiv_id']}#{postchunk_id}",
            })
    return pd.DataFrame(expanded_rows)


def get_encoder() -> OpenAIEncoder:
    validate_runtime_keys(require_pinecone=False, require_serpapi=False)
    return OpenAIEncoder(name=settings.embedding_model)


def get_or_create_index(dims: int):
    validate_runtime_keys(require_pinecone=True, require_serpapi=False)
    pc = Pinecone(api_key=settings.pinecone_api_key)
    spec = ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region)

    if settings.pinecone_index_name not in pc.list_indexes().names():
        pc.create_index(
            settings.pinecone_index_name,
            dimension=dims,
            metric="cosine",
            spec=spec,
        )
        while not pc.describe_index(settings.pinecone_index_name).status["ready"]:
            time.sleep(1)

    index = pc.Index(settings.pinecone_index_name)
    time.sleep(1)
    return index


def populate_knowledge_base(
    expanded_df: pd.DataFrame,
    batch_size: int = 64,
    namespace: str = "default"
) -> dict:
    """Populates Pinecone with embedded PDF chunks."""
    encoder = get_encoder()
    dims = len(encoder("hello hallo hola salut")[0])
    index = get_or_create_index(dims)

    data = expanded_df

    for i in tqdm(range(0, len(data), batch_size)):
        i_end = min(len(data), i + batch_size)
        batch = data[i:i_end].to_dict(orient="records")

        metadata = [
            {
                "arxiv_id": r["arxiv_id"],
                "title": r["title"],
                "chunk": r["chunk"],
                "namespace": namespace,
            }
            for r in batch
        ]

        ids = [f"{namespace}-{r['id']}" for r in batch]
        chunks = [r["chunk"] for r in batch]
        embeds = encoder(chunks)

        index.upsert(
            vectors=zip(ids, embeds, metadata),
            namespace=namespace
        )

    return index.describe_index_stats().to_dict()


def run_ingestion(
    search_query: str = "cat:cs.AI",
    max_results: int = 5,
    batch_size: int = 64,
    namespace: str = "ai"
) -> dict:
    """Full pipeline: ArXiv -> PDFs -> chunks -> Pinecone."""
    os.makedirs(settings.files_dir, exist_ok=True)

    df = extract_from_arxiv(
        search_query=search_query,
        max_results=max_results
    )

    df = download_pdfs(df)
    expanded = expand_df(df)

    expanded_path = os.path.join(
        settings.files_dir,
        "expanded_arxiv_dataset.json"
    )

    expanded.to_json(
        expanded_path,
        orient="records",
        force_ascii=False,
        indent=2
    )

    stats = populate_knowledge_base(
        expanded,
        batch_size=batch_size,
        namespace=namespace
    )

    return {
        "papers": len(df),
        "chunks": len(expanded),
        "namespace": namespace,
        "expanded_path": expanded_path,
        "pinecone_stats": stats
    }


if __name__ == "__main__":
    result = run_ingestion()
    print(json.dumps(result, indent=2))