# RAG_tool_module.py (fixed — safe tool descriptions, no curly braces)
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

from langchain_core.tools import Tool
from week7_rag import build_rag_chain

_rag_chain = None


def _get_rag_chain():
    global _rag_chain
    if _rag_chain is None:
        _rag_chain = build_rag_chain()
    return _rag_chain


def rag_query_tool(question: str) -> str:
    """
    Calls the RAG system and returns ONLY the final answer string.
    Expects a plain string question.
    """
    rag = _get_rag_chain()
    result = rag.invoke({"input": question})

    # robust extraction from different chain return shapes
    answer = None
    if isinstance(result, dict):
        answer = result.get("answer") or result.get("result") or result.get("output")
    else:
        answer = str(result)

    if not answer:
        return "I Don't Know. The information is not available in the provided documents."

    return answer.strip()


rag_tool = Tool(
    name="pdf_rag_tool",
    func=rag_query_tool,
    description=(
        "Tool that answers questions using only the internal PDF documents. "
        "Action Input must be a plain question string. "
        "If the documents do not contain the answer, the tool returns the exact string: "
        "I Don't Know. The information is not available in the provided documents."
    ),
)