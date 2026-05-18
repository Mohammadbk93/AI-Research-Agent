import traceback

import streamlit as st
from agent import answer_query

ARXIV_TOPICS = {
    "Artificial Intelligence": {"query": "cat:cs.AI", "namespace": "ai"},
    "Natural Language Processing": {"query": "cat:cs.CL", "namespace": "nlp"},
    "Computer Vision": {"query": "cat:cs.CV", "namespace": "computer-vision"},
    "Machine Learning": {"query": "cat:cs.LG", "namespace": "machine-learning"},
    "Robotics": {"query": "cat:cs.RO", "namespace": "robotics"},
    "Physics": {"query": "cat:physics.gen-ph", "namespace": "physics"},
    "Mathematics": {"query": "cat:math", "namespace": "mathematics"},
    "Biology": {"query": "cat:q-bio", "namespace": "biology"},
    "Finance": {"query": "cat:q-fin", "namespace": "finance"},
}

st.set_page_config(
    page_title="AI Research Agent",
    page_icon="🔎",
    layout="wide"
)

with st.sidebar:
    st.title("Research Settings")

    topic = st.selectbox(
        "Research area",
        list(ARXIV_TOPICS.keys())
    )

    
    st.divider()

    st.caption(
        "You can select your area of interest for your research."
    )

st.title("🔎 AI Research Agent")
st.caption(
    "Ask research questions and generate structured reports using scientific papers, "
    "web search, and AI."
)

st.subheader("Ask a research question")

query = st.text_area(
    "Your question",
    height=140,
    placeholder="Example: Create a summary about the future of LLM agents."
)

if "history" not in st.session_state:
    st.session_state.history = []

col1, col2 = st.columns([1, 1])

with col1:
    run_button = st.button(
        "Generate Research Report",
        type="primary",
        use_container_width=True
    )

with col2:
    clear_button = st.button(
        "Clear Reports",
        use_container_width=True
    )

if clear_button:
    st.session_state.history = []
    st.rerun()

if run_button:
    if not query.strip():
        st.warning("Please enter a research question.")
    else:
        with st.spinner("Research agent is collecting information and writing the report..."):
            try:
                result = answer_query(
                    query=query.strip(),
                    chat_history=[]
                )

                report = result["report"]

                st.session_state.history.append({
                    "query": query.strip(),
                    "report": report
                })

                st.markdown(report)

            except Exception:
                st.error("Something went wrong while generating the report.")
                st.code(traceback.format_exc())

if st.session_state.history:
    st.divider()
    st.subheader("Previous Reports")

    for item in reversed(st.session_state.history):
        with st.expander(item["query"]):
            st.markdown(item["report"])