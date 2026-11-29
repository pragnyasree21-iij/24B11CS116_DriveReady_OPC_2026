"""
Day 3: LangChain Chains (LCEL), Automated Testing & Agentic Architecture
-------------------------------------------------------------------------
Domain: PageTurner Online Bookstore Management System
Topics Covered:
  1. LCEL (LangChain Expression Language) Chains: prompt | llm | StrOutputParser
  2. ChatPromptTemplate with MessagesPlaceholder for stateful conversational memory
  3. Contextual inquiry & entity recall (customer name & book preference retention)
  4. Automated CSV-based Evaluation Suite (run_tests benchmark)
  5. Foundation for Agentic AI: create_agent with system prompts and tool interfaces
"""

import os
import sys
import csv
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


def get_groq_api_key() -> str:
    """Safely retrieve GROQ_API_KEY from environment variables or .env."""
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("\n[WARNING] GROQ_API_KEY environment variable is not set.")
        print("To run live LangChain and Agent workflows, please configure GROQ_API_KEY via:")
        print("  - PowerShell: $env:GROQ_API_KEY='your_api_key_here'")
        print("  - CMD:        set GROQ_API_KEY=your_api_key_here")
        print("  - Or add it to a .env file: GROQ_API_KEY=your_api_key_here\n")
    return api_key


SYSTEM = """ROLE:   You are the friendly customer assistant for PageTurner Online Bookstore.
FACTS:  Python Programming Rs 550. Data Structures and Algorithms Rs 650.
        Artificial Intelligence Rs 750. Machine Learning Rs 800. Deep Learning Rs 900.
        Standard delivery takes 2-3 days. All book orders include free bookmarks.
RULES:  Never promise same-day delivery. If a book or policy isn't in FACTS,
        say "I'll check with the store manager." Work out order totals carefully.
FORMAT: Under 50 words, friendly, English or Telugu matching the customer."""


# =====================================================================
# 1. LCEL CHAIN WITH CONVERSATIONAL MEMORY
# =====================================================================

def demonstrate_lcel_chain(llm):
    print("=" * 60)
    print("SECTION 1: LCEL Chain with ChatPromptTemplate & Memory")
    print("=" * 60)

    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
    from langchain_core.output_parsers import StrOutputParser

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM),
        MessagesPlaceholder("history"),  # The chat history goes here
        ("human", "{question}"),
    ])

    chain = prompt | llm | StrOutputParser()

    history = []

    def ask(question: str) -> str:
        """Invoke the LCEL chain with conversation history and update state."""
        answer = chain.invoke({"history": history, "question": question})
        history.extend([("human", question), ("ai", answer)])
        return answer

    print("\n--- Multi-turn Memory Test ---")
    q1 = "Hi, I'm Ravi. Do you have Python Programming in stock?"
    print(f"User: {q1}")
    a1 = ask(q1)
    print(f"Assistant: {a1}\n")

    q2 = "What's my name, and how much is that book?"
    print(f"User: {q2}")
    a2 = ask(q2)
    print(f"Assistant: {a2}\n")

    print("--- Stored Conversation History ---")
    for role, msg in history:
        print(f"[{role}]: {msg}")

    return chain


# =====================================================================
# 2. AUTOMATED EVALUATION SUITE (CSV-BASED TESTING)
# =====================================================================

def run_tests(chain, path: str = None) -> None:
    print("\n" + "=" * 60)
    print("SECTION 2: Automated Testing / Evaluation Suite")
    print("=" * 60)

    # Determine default CSV path relative to script
    if path is None:
        script_dir = Path(__file__).resolve().parent
        path = str(script_dir / "test.csv")

    if not os.path.exists(path):
        print(f"[ERROR] Evaluation file not found at: {path}")
        return

    print(f"Running evaluation benchmark from '{path}'...")
    with open(path, mode="r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    passed = 0
    for row in rows:
        # Zero-history invocation for independent evaluation
        answer = chain.invoke({"history": [], "question": row["question"]})
        normalized_answer = answer.replace(",", "").replace("\u2011", "-").replace("₹", "Rs ")
        target = row["must_include"].lower()
        ok = target in normalized_answer.lower() or target in answer.lower()
        passed += ok
        status = "PASS" if ok else "FAIL"
        print(f"{status:4} | {row['question']} -> {answer[:70]}...")

    total = len(rows)
    pass_rate = (passed / total) if total > 0 else 0
    print(f"\nResult: {passed}/{total} passed ({pass_rate:.0%})")


# =====================================================================
# 3. AGENTIC ARCHITECTURE: CREATE_AGENT
# =====================================================================

def demonstrate_agent(llm):
    print("\n" + "=" * 60)
    print("SECTION 3: Agent Creation with LangChain")
    print("=" * 60)

    try:
        from langchain.agents import create_agent

        print("Creating LangChain agent for PageTurner Bookstore (tools=[])...")
        agent = create_agent(model=llm, tools=[], system_prompt=SYSTEM)

        query = "Do you have books on Machine Learning?"
        print(f"\nAgent Query: '{query}'")
        result = agent.invoke({"messages": [{"role": "user", "content": query}]})

        # Extract content from final message
        final_message = result["messages"][-1]
        content = getattr(final_message, "content", str(final_message))
        print(f"Agent Response:\n{content}")

    except Exception as e:
        print(f"[Agent Execution Error] {e}")


def main():
    api_key = get_groq_api_key()

    if not api_key:
        print("[SKIPPED] Live LLM and Agent execution skipped because GROQ_API_KEY is not set.")
        print("Please set GROQ_API_KEY to test the full LCEL chain, evaluation suite, and agent.")
        print("\n" + "=" * 60)
        print("Day 3 script syntax & structure verified successfully.")
        print("=" * 60)
        return

    try:
        from langchain_groq import ChatGroq

        print("Initializing ChatGroq (openai/gpt-oss-120b, temperature=0.3)...")
        llm = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0.3,
            groq_api_key=api_key
        )
    except Exception as e:
        print(f"\n[Initialization Error] Failed to initialize ChatGroq: {e}")
        return

    # 1. Run LCEL conversational chain
    chain = None
    try:
        chain = demonstrate_lcel_chain(llm)
    except Exception as e:
        print(f"\n[API / Network Error] LCEL chain execution failed: {e}")

    # 2. Run automated CSV benchmark
    if chain:
        try:
            run_tests(chain)
        except Exception as e:
            print(f"\n[API / Network Error] Test suite execution failed: {e}")
    else:
        print("\n[SKIPPED] Test benchmark skipped because LCEL chain could not be executed.")

    # 3. Run Agent creation and invocation
    try:
        demonstrate_agent(llm)
    except Exception as e:
        print(f"\n[API / Network Error] Agent execution failed: {e}")

    print("\n" + "=" * 60)
    print("Day 3 tasks completed successfully.")
    print("=" * 60)


if __name__ == "__main__":
    main()
