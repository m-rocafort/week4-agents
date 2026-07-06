"""
Week 4 build — Research Agent (web search + calculator -> written report).

Run it:  python src/03_research_agent.py "your research topic"
         (or run with no argument to use the default topic)

What it does:
- Gives a LangGraph agent two tools: WEB SEARCH (live) and a CALCULATOR
- The agent decides how many searches to run, then writes a structured report
- Web search uses DuckDuckGo — free, no API key

This is the "agent that decides and acts" milestone: it plans its own research,
gathers current information, does any math, and produces a report — unsupervised.
"""

import sys

from dotenv import load_dotenv
from ddgs import DDGS
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

load_dotenv(override=True)


@tool
def web_search(query: str) -> str:
    """Search the web for current information. Use for facts, news, and recent data."""
    with DDGS() as ddgs:
        results = list(ddgs.text(query, max_results=5))
    if not results:
        return "No results found."
    # Be tolerant of slightly different result keys across ddgs versions.
    lines = []
    for r in results:
        title = r.get("title", "")
        body = r.get("body") or r.get("description", "")
        url = r.get("href") or r.get("url", "")
        lines.append(f"{title}\n{body}\n{url}")
    return "\n\n".join(lines)


@tool
def calculator(expression: str) -> str:
    """Evaluate a math expression, e.g. '(1200 - 900) / 900 * 100'."""
    return str(eval(expression, {"__builtins__": {}}, {}))


# Opus is worth it here — multi-step research + synthesis is real reasoning.
model = ChatAnthropic(model="claude-opus-4-8", max_tokens=2000)

SYSTEM = (
    "You are a research analyst. Use web_search to gather current information "
    "(run several focused searches), and calculator for any math. Then write a "
    "concise report with: a one-line summary, 3-5 key findings as bullets, and a "
    "Sources section listing the URLs you used. Only state facts you found."
)

agent = create_react_agent(model, tools=[web_search, calculator], prompt=SYSTEM)


def main() -> None:
    topic = " ".join(sys.argv[1:]) or "the current job market for AI automation engineers in 2026"
    print(f"🔎 Researching: {topic}\n(this runs several searches — give it ~20-40s)\n")

    result = agent.invoke({"messages": [{"role": "user", "content": f"Research: {topic}"}]})

    print("=" * 60)
    print(result["messages"][-1].content)
    print("=" * 60)

    # 🧪 TRY THIS:
    #  1. Run it on your OWN topic:  python src/03_research_agent.py "n8n vs Zapier pricing"
    #  2. Add print statements to watch each tool call (which searches it chose).
    #  3. This is your Week 4 milestone: an agent that plans, gathers, computes, and writes.


if __name__ == "__main__":
    main()
