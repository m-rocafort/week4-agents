"""
Exercise 2 — The SAME agent, built with LangGraph (+ memory).

Run it:  python src/02_agent_langgraph.py

What you'll learn:
- LangGraph's create_react_agent writes the agent loop from Exercise 1 for you
- Tools are just Python functions marked with @tool (docstring = the instructions)
- A "checkpointer" (MemorySaver) gives the agent MEMORY across turns

WHY LANGGRAPH: for a 2-tool demo the raw loop is fine. But real agents need
state, memory, branching, retries, and streaming. LangGraph manages all that as
a graph — which is why it's the framework employers ask for in 2026.
"""

import os

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

load_dotenv(override=True)

RATES = {"USD": 1.0, "EUR": 0.92, "GBP": 0.79, "JPY": 157.0}


# The @tool decorator turns a function into a LangChain tool. The docstring and
# type hints become the description + schema Claude reads — just like Week 2.
@tool
def calculator(expression: str) -> str:
    """Evaluate a math expression, e.g. '250 * 1.085'."""
    return str(eval(expression, {"__builtins__": {}}, {}))


@tool
def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    """Convert an amount between currencies (USD, EUR, GBP, JPY)."""
    f, t = from_currency.upper(), to_currency.upper()
    if f not in RATES or t not in RATES:
        return f"Unknown currency (I know: {', '.join(RATES)})."
    usd = amount / RATES[f]
    return f"{amount} {f} = {usd * RATES[t]:.2f} {t}"


# The model, wrapped by LangChain so LangGraph can drive it.
model = ChatAnthropic(model="claude-haiku-4-5", max_tokens=1000)

# MemorySaver gives the agent memory. Each conversation is keyed by a thread_id.
memory = MemorySaver()

# This ONE line builds the whole agent loop from Exercise 1 (plus state + memory).
agent = create_react_agent(model, tools=[calculator, convert_currency], checkpointer=memory)


def ask(question: str, thread_id: str = "demo") -> str:
    result = agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        config={"configurable": {"thread_id": thread_id}},  # same id = same memory
    )
    return result["messages"][-1].content


def main() -> None:
    q1 = "Convert 250 EUR to USD, then what's an 8.5% sales tax on that USD amount?"
    print(f"You: {q1}")
    print(f"Agent: {ask(q1)}\n")

    # Because we reuse the same thread_id, the agent REMEMBERS the previous answer:
    q2 = "What was the tax amount you just calculated, times 12 months?"
    print(f"You: {q2}")
    print(f"Agent: {ask(q2)}")

    # 🧪 TRY THIS:
    #  1. Notice Exercise 1's whole while-loop became create_react_agent(...) here.
    #  2. Change q2's thread_id to "other" and re-run — it FORGETS (new memory bucket).
    #  3. Add a 3rd @tool (e.g. a currency you support) — the agent uses it automatically.


if __name__ == "__main__":
    main()
