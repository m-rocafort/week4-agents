"""
Exercise 1 — What an AGENT really is (the raw loop, no framework).

Run it:  python src/01_agent_loop_raw.py

What you'll learn:
- An "agent" is just a LOOP: model calls a tool -> you run it -> feed result back -> repeat
- The loop keeps going until the model stops asking for tools (stop_reason != "tool_use")
- The model chains tools on its own (convert currency, THEN calculate tax)

THE BIG IDEA: There's no magic. An agent is a while-loop around the Claude API
that lets the model use tools until it can answer. Frameworks (Exercise 2) just
write this loop for you.
"""

import os

import anthropic
from dotenv import load_dotenv

load_dotenv(override=True)
client = anthropic.Anthropic()
MODEL = "claude-haiku-4-5"

# --- Two simple tools (plain Python) ---
RATES = {"USD": 1.0, "EUR": 0.92, "GBP": 0.79, "JPY": 157.0}  # vs 1 USD


def calculate(expression: str) -> str:
    # Tiny sandboxed eval — fine for a local demo; sanitize inputs in production.
    return str(eval(expression, {"__builtins__": {}}, {}))


def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    f, t = from_currency.upper(), to_currency.upper()
    if f not in RATES or t not in RATES:
        return f"Unknown currency (I know: {', '.join(RATES)})."
    usd = amount / RATES[f]
    return f"{amount} {f} = {usd * RATES[t]:.2f} {t}"


def run_tool(name: str, tool_input: dict) -> str:
    if name == "calculator":
        return calculate(tool_input["expression"])
    if name == "convert_currency":
        return convert_currency(tool_input["amount"], tool_input["from_currency"], tool_input["to_currency"])
    return f"Unknown tool: {name}"


# --- Tool schemas (what Claude sees) ---
TOOLS = [
    {
        "name": "calculator",
        "description": "Evaluate a math expression, e.g. '250 * 1.085'.",
        "input_schema": {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
        },
    },
    {
        "name": "convert_currency",
        "description": "Convert an amount from one currency to another (USD, EUR, GBP, JPY).",
        "input_schema": {
            "type": "object",
            "properties": {
                "amount": {"type": "number"},
                "from_currency": {"type": "string"},
                "to_currency": {"type": "string"},
            },
            "required": ["amount", "from_currency", "to_currency"],
        },
    },
]


def main() -> None:
    question = "Convert 250 EUR to USD, then tell me what an 8.5% sales tax on that USD amount is."
    messages = [{"role": "user", "content": question}]
    print(f"Question: {question}\n")

    # THE AGENT LOOP.
    while True:
        response = client.messages.create(
            model=MODEL, max_tokens=1000, tools=TOOLS, messages=messages
        )

        # If Claude isn't asking for a tool, it's done — print the answer.
        if response.stop_reason != "tool_use":
            answer = "".join(b.text for b in response.content if b.type == "text")
            print(f"Final answer:\n{answer}")
            break

        # Otherwise: record Claude's turn, run each requested tool, feed results back.
        messages.append({"role": "assistant", "content": response.content})
        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                result = run_tool(block.name, block.input)
                print(f"  [tool] {block.name}({block.input}) -> {result}")
                tool_results.append(
                    {"type": "tool_result", "tool_use_id": block.id, "content": result}
                )
        messages.append({"role": "user", "content": tool_results})

    # 🧪 TRY THIS:
    #  1. Watch the [tool] lines — the agent calls convert_currency, THEN calculator.
    #  2. Ask something needing no tools ("what's the capital of France?") — the loop
    #     exits on the first pass (stop_reason='end_turn').
    #  3. Compare this ~20-line loop to Exercise 2, where LangGraph writes it for you.


if __name__ == "__main__":
    main()
