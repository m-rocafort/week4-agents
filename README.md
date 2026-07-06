# Week 4 — Your First Real Agent (LangGraph)

Part of my journey leveling up automation skills as the field shifts toward AI.
This week: moving from "an LLM that answers" to an **agent that decides and acts** —
planning its own steps, using tools, and remembering state.

## What's here

| File | Concept | One-line idea |
|------|---------|---------------|
| `src/01_agent_loop_raw.py` | The agent loop | An agent is just a while-loop: model → tool → result → repeat |
| `src/02_agent_langgraph.py` | LangGraph + memory | `create_react_agent` writes that loop for you, and adds state/memory |
| `src/03_research_agent.py` | **Week 4 build** | A research agent: web search + calculator → a written report |

## Why LangGraph

For a two-tool demo, the raw loop (Exercise 1) is fine. Real agents need state,
memory, branching, retries, and streaming — LangGraph manages all of that as a
graph, which is why it's the agent framework employers ask for in 2026.

## How to run

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# copy .env.example to .env and paste your key

python src/01_agent_loop_raw.py                       # see the loop
python src/02_agent_langgraph.py                      # same agent, framework + memory
python src/03_research_agent.py "n8n vs Zapier"       # the research agent
```

Web search uses **DuckDuckGo** (free, no key). If it rate-limits, Tavily
(`langchain-tavily`, free tier) is a reliable drop-in upgrade.

## What I learned / what's production-ready vs. not

- An agent is a **loop around tool calls** — the "magic" is just structured iteration.
- **Memory** = a checkpointer keyed by a thread id; the agent recalls prior turns.
- **Not yet production-ready:** the `calculator` uses `eval` (sanitize in prod),
  no retries/rate-limit handling on search, no eval suite or cost tracking. (Weeks 8+.)

## Stack

Python · **LangGraph** · `langchain-anthropic` (Claude) · DuckDuckGo search ·
`claude-haiku-4-5` (cheap steps) / `claude-opus-4-8` (research reasoning)
