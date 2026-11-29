"""
Day 2: OpenAI Client with Groq, Python Tooling, Error Handling & Conversational AI
---------------------------------------------------------------------------------
Domain: PageTurner Online Bookstore Management System
Topics Covered:
  1. OpenAI Python client configured with Groq endpoint (base_url)
  2. Persona-based prompting (Librarian / Book Critic persona)
  3. Domain-specific assistant with usage stats & temperature tuning
  4. Core Python structures: dictionaries, safe lookup (.get), JSON serialization
  5. Function definition and calculation: get_book_price()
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
# 1. CORE PYTHON TOOLING & DATA STRUCTURES (Bookstore Catalogue)
# =====================================================================

CATALOGUE = {
    "python programming": 550,
    "data structures and algorithms": 650,
    "artificial intelligence": 750,
    "machine learning": 800,
    "deep learning": 900
}


def demonstrate_python_fundamentals():
    print("=" * 60)
    print("SECTION 1: Python Fundamentals - Dictionaries, JSON & Error Handling")
    print("=" * 60)

    # Dictionary Lookup & Safe Access
    print("\n--- Book Catalogue & Safe Lookups ---")
    print(f"CATALOGUE: {CATALOGUE}")
    cloud_lookup = CATALOGUE.get("cloud computing", "Book not found in catalogue")
    print(f"CATALOGUE.get('cloud computing', 'Book not found') -> '{cloud_lookup}'")

    # Order processing
    order = {"name": "Ravi", "book": "python programming", "qty": 2, "edition": "paperback"}
    total_cost = order["qty"] * CATALOGUE[order["book"]]
    print(f"Sample Order: {order}")
    print(f"Calculated Total for {order['qty']}x '{order['book']}': Rs {total_cost}")

    # JSON Serialization & Deserialization
    print("\n--- JSON Serialization / Deserialization ---")
    json_text = json.dumps(order)
    print(f"Serialized JSON string (json.dumps): {json_text}")
    order_back = json.loads(json_text)
    print(f"Deserialized dict (json.loads): {order_back}")

    # Function definition with string normalization
    print("\n--- get_book_price() Function ---")
    def get_book_price_basic(book: str, qty: int = 1) -> int:
        """Return the total price in rupees for qty copies of a book in the catalogue."""
        return CATALOGUE[book.lower().strip()] * qty

    print(f"get_book_price_basic('deep learning', 2)         -> Rs {get_book_price_basic('deep learning', 2)}")
    print(f"get_book_price_basic('Python Programming')       -> Rs {get_book_price_basic('Python Programming')}")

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
def get_book_price(book: str, qty: int = 1) -> int:
    """Return the total price in rupees for qty copies of a book on the catalogue."""
    return CATALOGUE[book.lower().strip()] * qty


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

        # 3.1 Persona Example: Enthusiastic Librarian / Book Critic
        print("\n--- 1. Persona Prompt: Enthusiastic Librarian ---")
        persona_response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {"role": "system", "content": "You are a witty, knowledgeable bookstore librarian who loves computer science."},
                {"role": "user",   "content": "Why should I read about algorithms?"},
            ],
        )
        print(f"Librarian Response:\n{persona_response.choices[0].message.content}")

        # 3.2 Domain-specific Bookstore Prompt with Usage Info
        print("\n--- 2. Domain Assistant: PageTurner Online Bookstore ---")
        SYSTEM = """ROLE:   You are the customer assistant for PageTurner Online Bookstore.
FACTS:  We stock top technical books. Standard delivery takes 2-3 business days.
        Python Programming Rs 550. Data Structures and Algorithms Rs 650.
        Artificial Intelligence Rs 750. Machine Learning Rs 800. Deep Learning Rs 900.
RULES:  Never promise same-day delivery. If a book or policy isn't in FACTS, say "I'll check with the bookstore manager."
FORMAT: Under 50 words, helpful and polite, English or Telugu matching the customer."""

        bookstore_response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            temperature=0.2,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user",   "content": "Can I get the Deep Learning book delivered today evening?"}
            ],
        )
        print(f"Assistant Response:\n{bookstore_response.choices[0].message.content}")
        print(f"\nUsage Stats:\n{bookstore_response.usage}")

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
    print("Testing decorated get_book_price tool:")
    get_book_price("python programming", 2)
    get_book_price("deep learning", 1)

    if not client:
        print("\n[INFO] Bot chat loop requires an active Groq API client.")
        return

    from openai import RateLimitError, APIConnectionError

    MODEL = "openai/gpt-oss-120b"
    SYSTEM = f"""ROLE:   You are the friendly customer assistant for PageTurner Online Bookstore.
FACTS:  Catalogue with prices in rupees: {json.dumps(CATALOGUE)}
        Standard shipping takes 2-3 business days. Free bookmarks with every order.
RULES:  Never promise same-day or instant delivery. If it isn't in FACTS, say "I'll check with the bookstore manager."
        Remember the customer's name and requested books during the chat.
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
            reply = "We're currently handling high traffic. Please try again in a minute."
        except APIConnectionError:
            reply = "I can't reach the bookstore server right now. Please try again shortly."
        except Exception as err:
            reply = f"An unexpected error occurred: {err}"

        history.append({"role": "assistant", "content": reply})
        return reply

    # Interactive vs Non-interactive execution
    if sys.stdin.isatty():
        print("\nEntering interactive chat session. Type 'quit', 'exit' or 'bye' to finish.\n")
        while True:
            try:
                text = input("You: ")
            except (EOFError, KeyboardInterrupt):
                print("\nExiting chat.")
                break
            if text.lower().strip() in ("bye", "exit", "quit"):
                print("Bot: Thank you for visiting PageTurner Books!")
                break
            print("Bot:", chat(text))
    else:
        print("\nRunning simulated multi-turn conversation (Non-interactive mode):")
        sample_queries = [
            "What technical books do you have in stock?",
            "How much for 2 copies of Python Programming?",
            "quit"
        ]
        for query in sample_queries:
            print(f"You: {query}")
            if query.lower().strip() in ("bye", "exit", "quit"):
                print("Bot: Thank you for visiting PageTurner Books!")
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
