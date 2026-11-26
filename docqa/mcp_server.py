"""MCP server: lets Claude Desktop, Cursor or any MCP client search and question
the same documents.   python -m docqa.mcp_server"""
from __future__ import annotations
from mcp.server.mcpserver import MCPServer
from .pipeline import DocQA

server = MCPServer("grounded-docqa")
_qa: DocQA | None = None


def qa() -> DocQA:
    global _qa
    if _qa is None:
        _qa = DocQA()
    return _qa


@server.tool()
def search_documents(query: str, top_k: int = 5) -> list[dict]:
    """Hybrid keyword + semantic search over the indexed documents.
    Returns passages with document, section and text."""
    _, passages = qa().search(query, "hybrid")
    return [{k: p.as_dict()[k] for k in ("id", "doc", "section", "page", "text", "flagged")}
            for p in passages[:top_k]]


@server.tool()
def ask_documents(question: str) -> dict:
    """Answer a question from the documents only, with verified citations.
    status is 'answered', 'not_found' or 'unsafe'."""
    a = qa().ask(question)
    return {"status": a.status, "answer": a.answer, "conflicts": a.conflicts,
            "confidence": a.confidence, "citations": a.citations}


@server.tool()
def list_documents() -> list[str]:
    """Names of the indexed documents."""
    return sorted({c.doc for c in qa().chunks})


if __name__ == "__main__":
    server.run(transport="stdio")
