import operator
from typing import Annotated, List, TypedDict

from langchain_core.agents import AgentAction
from langchain_core.messages import BaseMessage, ToolCall
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from config import settings, validate_runtime_keys
from tools import fetch_arxiv, final_answer, rag_search, rag_search_filter, web_search

# Define the system prompt guiding the AI's decision-making process.
system_prompt = (
    '''You are the oracle, the great AI decision-maker.
    Given the user's query, you must decide what to do with it based on the
    list of tools provided to you.

    If you see that a tool has been used (in the scratchpad) with a particular
    query, do NOT use that same tool with the same query again. Also, do NOT use
    any tool more than twice (i.e., if the tool appears in the scratchpad twice, do
    not use it again).

    You should aim to collect information from a diverse range of sources before
    providing the answer to the user. Once you have collected plenty of information
    to answer the user's question (stored in the scratchpad), use the final_answer tool.'''
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    MessagesPlaceholder(variable_name="chat_history"),
    ("user", "{input}"),
    ("assistant", "scratchpad: {scratchpad}"),
])

tools = [rag_search_filter, rag_search, fetch_arxiv, web_search, final_answer]
tool_str_to_func = {
    "rag_search_filter": rag_search_filter,
    "rag_search": rag_search,
    "fetch_arxiv": fetch_arxiv,
    "web_search": web_search,
    "final_answer": final_answer,
}

MAX_TURNS = 6


def get_llm():
    validate_runtime_keys(require_pinecone=False, require_serpapi=False)
    return ChatOpenAI(
        model=settings.llm_model,
        openai_api_key=settings.openai_api_key,
        temperature=0,
    )


def create_scratchpad(intermediate_steps: list[ToolCall]) -> str:
    research_steps = []
    for action in intermediate_steps:
        if action.log != "TBD":
            research_steps.append(
                f"Tool: {action.tool}, input: {action.tool_input}\n"
                f"Output: {action.log}"
            )
    return "\n---\n".join(research_steps)


def get_oracle(tool_choice="any"):
    llm = get_llm()
    return (
        {
            "input": lambda x: x["input"],
            "chat_history": lambda x: x.get("chat_history", []),
            "scratchpad": lambda x: create_scratchpad(intermediate_steps=x.get("intermediate_steps", [])),
        }
        | prompt
        | llm.bind_tools(tools, tool_choice=tool_choice)
    )


def run_oracle(state: dict) -> dict:
    """Runs the oracle and processes the output to extract tool information."""
    if len(state.get("intermediate_steps", [])) >= MAX_TURNS:
        out = get_oracle(tool_choice="final_answer").invoke(state)
    else:
        out = get_oracle(tool_choice="any").invoke(state)

    tool_name = out.tool_calls[0]["name"]
    tool_args = out.tool_calls[0]["args"]
    action_out = AgentAction(tool=tool_name, tool_input=tool_args, log="TBD")
    return {"intermediate_steps": [action_out]}


def router(state: dict) -> str:
    """Determines the next tool to use based on the current state."""
    if isinstance(state["intermediate_steps"], list):
        return state["intermediate_steps"][-1].tool
    return "final_answer"


def run_tool(state: dict) -> dict:
    """Executes the appropriate tool based on the current state."""
    tool_name = state["intermediate_steps"][-1].tool
    tool_args = state["intermediate_steps"][-1].tool_input
    if tool_name in ["rag_search", "rag_search_filter"]:
        tool_args["namespace"] = state.get("namespace", "ai")
    out = tool_str_to_func[tool_name].invoke(input=tool_args)
    action_out = AgentAction(tool=tool_name, tool_input=tool_args, log=str(out))
    return {"intermediate_steps": [action_out]}


class AgentState(TypedDict):
    """Represents the state of an agent."""

    input: str
    chat_history: List[BaseMessage]
    namespace: str
    intermediate_steps: Annotated[List[AgentAction], operator.add]


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("oracle", run_oracle)
    graph.add_node("rag_search_filter", run_tool)
    graph.add_node("rag_search", run_tool)
    graph.add_node("fetch_arxiv", run_tool)
    graph.add_node("web_search", run_tool)
    graph.add_node("final_answer", run_tool)
    graph.set_entry_point("oracle")
    graph.add_conditional_edges(source="oracle", path=router)
    for tool_obj in tools:
        if tool_obj.name != "final_answer":
            graph.add_edge(tool_obj.name, "oracle")
    graph.add_edge("final_answer", END)
    return graph.compile()


def build_report(output: dict) -> str:
    """Builds a formatted report based on the oracle's output."""
    research_steps = output["research_steps"]
    if isinstance(research_steps, list):
        research_steps = "\n".join([f"- {r}" for r in research_steps])

    sources = output["sources"]
    if isinstance(sources, list):
        sources = "\n".join([f"- {s}" for s in sources])

    return f"""
INTRODUCTION
------------
{output['introduction']}

RESEARCH STEPS
--------------
{research_steps}

REPORT
------
{output['main_body']}

CONCLUSION
----------
{output['conclusion']}

SOURCES
-------
{sources}
""".strip()


def answer_query(query: str, chat_history=None, namespace: str = "ai") -> dict:
    runnable = build_graph()
    output = runnable.invoke({
    "input": query,
    "chat_history": chat_history or [],
    "namespace": namespace,
    })
    final_action = output["intermediate_steps"][-1]

    if final_action.tool == "final_answer" and isinstance(final_action.tool_input, dict):
        report = build_report(final_action.tool_input)
    else:
        report = final_action.log

    return {"report": report, "raw_output": output, "final_action": final_action}
