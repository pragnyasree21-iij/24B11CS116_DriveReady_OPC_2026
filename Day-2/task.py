"""
Day 2: OpenAI Client with Groq, Python Tooling, Error Handling & Conversational AI
---------------------------------------------------------------------------------
Topics Covered:
  1. OpenAI Python client configured with Groq endpoint (base_url)
  2. Persona-based prompting (Joker persona)
  3. Domain-specific assistant with usage stats & temperature tuning
  4. Core Python structures: dictionaries, safe lookup (.get), JSON serialization
  5. Function definition and calculation: get_price()
  6. Python exception handling (try-except)
  7. Function decorator (@log_call) for execution tracking
  8. Resilient Conversational Assistant with turn windowing and RateLimit/Connection error handling
"""

import os
import sys
import json
import functools
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


def get_groq_api_key() -> str:
    """Safely retrieve GROQ_API_KEY from environment variables or .env."""
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("\n[WARNING] GROQ_API_KEY environment variable is not set.")
        print("To run live API calls, configure GROQ_API_KEY via environment variables or a .env file.\n")
    return api_key


# =====================================================================
# 1. CORE PYTHON TOOLING & DATA STRUCTURES
# =====================================================================

MENU = {"plum cake": 500, "chocolate cake": 650, "cupcake": 80}


def demonstrate_python_fundamentals():
    print("=" * 60)
    print("SECTION 1: Python Fundamentals - Dictionaries, JSON & Error Handling")
    print("=" * 60)

    # Dictionary Lookup & Safe Access
    print("\n--- Menu & Safe Lookups ---")
    print(f"MENU: {MENU}")
    donut_lookup = MENU.get("donut", "donuts not available")
    print(f"MENU.get('donut', 'donuts not available') -> '{donut_lookup}'")

    # Order processing
    order = {"name": "Ravi", "item": "plum cake", "qty": 2, "eggless": True}
    total_cost = order["qty"] * MENU[order["item"]]
    print(f"Order: {order}")
    print(f"Calculated Total for {order['qty']}x {order['item']}: Rs {total_cost}")

    # JSON Serialization & Deserialization
    print("\n--- JSON Serialization / Deserialization ---")
    json_text = json.dumps(order)
    print(f"Serialized JSON string (json.dumps): {json_text}")
    order_back = json.loads(json_text)
    print(f"Deserialized dict (json.loads): {order_back}")

    # Function definition with string normalization
    print("\n--- get_price() Function ---")
    def get_price_basic(item: str, qty: int = 1) -> int:
        """Return the total price in rupees for qty of an item on the Sweet Crumbs menu."""
        return MENU[item.lower().strip()] * qty

    print(f"get_price_basic('cupcake', 6) -> Rs {get_price_basic('cupcake', 6)}")
    print(f"get_price_basic('Plum Cake')   -> Rs {get_price_basic('Plum Cake')}")

    # Error handling demonstration (try/except)
    print("\n--- Exception Handling (try / except) ---")
    try:
        a = 10
        # Simulating NameError as shown in notebook cell 28/29
        print(a + b)  # type: ignore # noqa: F821
    except NameError as e:
        print(f"Caught expected exception: {e} ('b' is not defined)")


# =====================================================================
# 2. LOGGING DECORATOR & PRICING TOOL
# =====================================================================

def log_call(func):
    """Decorator to log function calls and their return values."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        result = func(*args, **kwargs)
        print(f"   [log] {func.__name__}{args} -> {result!r}")
        return result
    return wrapper


@log_call
def get_price(item: str, qty: int = 1) -> int:
    """Return the total price in rupees for qty of an item on the menu."""
    return MENU[item.lower().strip()] * qty


# =====================================================================
# 3. OPENAI CLIENT WITH GROQ ENDPOINT
# =====================================================================

def demonstrate_openai_client(api_key: str):
    print("\n" + "=" * 60)
    print("SECTION 2: OpenAI Client via Groq Endpoint")
    print("=" * 60)

    if not api_key:
        print("[SKIPPED] Live OpenAI client calls skipped because GROQ_API_KEY is not set.")
        return None

    try:
        from openai import OpenAI

        client = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1"
        )

        # 3.1 Persona Example: Joker
        print("\n--- 1. Persona Prompt: Joker ---")
        joke_response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {"role": "system", "content": "You are a funny joker"},
                {"role": "user",   "content": "tell me a joke"},
            ],
        )
        print(f"Joker Response:\n{joke_response.choices[0].message.content}")

        # 3.2 Domain-specific Bakery Prompt with Usage Info
        print("\n--- 2. Domain Assistant: Sweet Crumbs Bakery ---")
        SYSTEM = """ROLE:   You are the assistant for Sweet Crumbs Home Bakery.
FACTS:  We bake to order. Orders need 24 hours' notice. All cakes have eggless versions.
        Plum cake Rs 500. Chocolate cake Rs 650. Cupcake Rs 80.
RULES:  Never promise a delivery time. If the answer isn't in FACTS, say "I'll check with the owner."
FORMAT: Under 50 words, friendly, English or Telugu matching the customer."""

        bakery_response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            temperature=0.2,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user",   "content": "Can I get an eggless cake today evening?"}
            ],
        )
        print(f"Assistant Response:\n{bakery_response.choices[0].message.content}")
        print(f"\nUsage Stats:\n{bakery_response.usage}")

        return client

    except Exception as e:
        print(f"\n[API / Network Error] OpenAI client call failed: {e}")
        return None


# =====================================================================
# 4. FULL CONVERSATIONAL BOT WITH HISTORY WINDOW & RESILIENCY
# =====================================================================

def run_conversational_bot(client):
    print("\n" + "=" * 60)
    print("SECTION 3: Conversational Chatbot with History & Error Handling")
    print("=" * 60)

    # Test decorated tool call
    print("Testing decorated get_price tool:")
    get_price("cupcake", 6)
    get_price("plum cake", 2)

    if not client:
        print("\n[INFO] Bot chat loop requires an active Groq API client.")
        return

    from openai import RateLimitError, APIConnectionError

    MODEL = "openai/gpt-oss-120b"
    SYSTEM = f"""ROLE:   You are the friendly assistant for Sweet Crumbs Home Bakery.
FACTS:  Menu with prices in rupees: {json.dumps(MENU)}
        Orders need 24 hours' notice. All cakes have eggless versions.
RULES:  Never promise a delivery time. If it isn't in FACTS, say "I'll check with the owner."
        Remember the customer's name and order during the chat.
FORMAT: Under 50 words, friendly, English or Telugu matching the customer."""

    history = [{"role": "system", "content": SYSTEM}]
    MAX_TURNS = 8

    def chat(user_text: str) -> str:
        history.append({"role": "user", "content": user_text})
        recent = [history[0]] + history[1:][-MAX_TURNS:]
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=recent,
                temperature=0.3
            )
            reply = response.choices[0].message.content
        except RateLimitError:
            reply = "We're a little busy. Please try again in a minute."
        except APIConnectionError:
            reply = "I can't reach the server right now. Please try again shortly."
        except Exception as err:
            reply = f"An unexpected error occurred: {err}"

        history.append({"role": "assistant", "content": reply})
        return reply

    # Interactive vs Non-interactive execution
    # If standard input is connected to a tty (terminal), allow user typing.
    # Otherwise, execute the test queries from the notebook session.
    if sys.stdin.isatty():
        print("\nEntering interactive chat session. Type 'quit', 'exit' or 'bye' to finish.\n")
        while True:
            try:
                text = input("You: ")
            except (EOFError, KeyboardInterrupt):
                print("\nExiting chat.")
                break
            if text.lower().strip() in ("bye", "exit", "quit"):
                print("Bot: Thank you for visiting Sweet Crumbs!")
                break
            print("Bot:", chat(text))
    else:
        print("\nRunning simulated multi-turn conversation (Non-interactive mode):")
        sample_queries = [
            "what are the languages your are aware of",
            "cupcakes unnaya",
            "quit"
        ]
        for query in sample_queries:
            print(f"You: {query}")
            if query.lower().strip() in ("bye", "exit", "quit"):
                print("Bot: Thank you for visiting Sweet Crumbs!")
                break
            print("Bot:", chat(query))


def main():
    api_key = get_groq_api_key()
    demonstrate_python_fundamentals()
    client = demonstrate_openai_client(api_key)
    run_conversational_bot(client)
    print("\n" + "=" * 60)
    print("Day 2 tasks completed successfully.")
    print("=" * 60)


if __name__ == "__main__":
    main()
