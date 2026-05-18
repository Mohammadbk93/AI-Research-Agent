# 🔎 AI Research Agent

AI Research Agent is a LangGraph-powered research assistant that generates structured research reports using ArXiv papers, web search, and RAG pipelines.  
It combines AI agents, vector search, and scientific paper ingestion to automate research workflows across multiple domains.

---

## 🚀 Features

- AI-powered research report generation
- ArXiv paper ingestion & PDF processing
- RAG semantic search with Pinecone
- Web search integration using SerpAPI
- Multi-domain research support
- Interactive Streamlit interface

---

## 🛠️ Tech Stack

- Python
- LangGraph
- LangChain
- OpenAI API
- Pinecone
- Streamlit
- SerpAPI
- ArXiv API

---

## 📂 Project Structure

```bash
Research_Agent_LangGraph/
│
├── app.py
├── agent.py
├── tools.py
├── ingestion.py
├── config.py
├── requirements.txt
└── files/
```

---

## ⚙️ Installation

```bash
git clone <repo-url>
cd Research_Agent_LangGraph

pip install -r requirements.txt
```

Create `.env` file:

```env
OPENAI_API_KEY=your_key
PINECONE_API_KEY=your_key
SERPAPI_KEY=your_key
```

---

## ▶️ Run

### Ingest Papers

```bash
python ingestion.py
```

### Start App

```bash
streamlit run app.py
```

---

## 🧠 Workflow

1. Fetch papers from ArXiv
2. Download & chunk PDFs
3. Store embeddings in Pinecone
4. Run AI agent with LangGraph
5. Generate research reports

---

## 🔗 References

- https://www.langchain.com/langgraph
- https://www.pinecone.io
- https://streamlit.io
- https://serpapi.com
- https://info.arxiv.org/help/api/index.html