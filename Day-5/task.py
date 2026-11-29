"""
Day 5: Vector Databases (ChromaDB), Semantic FAQ Retrieval (RAG) & LangGraph Checkpointed Memory
------------------------------------------------------------------------------------------------
Domain: PageTurner Online Bookstore Management System
Topics Covered:
  1. Managing environment and API credentials via python-dotenv
  2. Setting up ChromaDB local in-memory vector store
  3. Indexing bookstore domain knowledge base (12 store policy & service documents)
  4. Performing semantic vector search queries with ChromaDB
  5. Building a RAG tool (@tool search_faq) for bookstore policy lookup
  6. Multi-tool Agentic integration (get_book_price, is_open, log_order, search_faq)
  7. Thread-scoped state persistence & memory using LangGraph's InMemorySaver checkpointer
  8. Multi-turn cross-thread isolation and recall evaluation
"""

import os
import sys
import csv
from pathlib import Path
from typing import Literal, Optional
from dotenv import load_dotenv
from pydantic import BaseModel, Field
import chromadb
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

# Load environment variables
load_dotenv()


def get_groq_api_key() -> Optional[str]:
    """Safely retrieve GROQ_API_KEY from environment variables or .env."""
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("\n[WARNING] GROQ_API_KEY environment variable is not set.")
        print("To run live LangChain and Agent workflows, configure GROQ_API_KEY via:")
        print("  - PowerShell: $env:GROQ_API_KEY='your_api_key_here'")
        print("  - CMD:        set GROQ_API_KEY=your_api_key_here")
        print("  - Or create a .env file with GROQ_API_KEY=your_api_key_here\n")
    return api_key


# =====================================================================
# 1. DOMAIN DATA, CATALOGUE & WORKSHEET BACKEND
# =====================================================================

CATALOGUE = {
    "python programming": 550,
    "data structures and algorithms": 650,
    "artificial intelligence": 750,
    "machine learning": 800,
    "deep learning": 900
}

HOURS = {
    "monday": "9 am to 8 pm",
    "tuesday": "9 am to 8 pm",
    "wednesday": "9 am to 8 pm",
    "thursday": "9 am to 8 pm",
    "friday": "9 am to 8 pm",
    "saturday": "10 am to 7 pm",
    "sunday": "11 am to 5 pm"
}


class LocalWorksheet:
    """Local CSV storage backend for book order logging."""
    def __init__(self, filepath: str = "orders_sheet.csv"):
        self.filepath = Path(filepath)
        if not self.filepath.exists():
            with open(self.filepath, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["name", "book", "qty", "address", "hardcover", "total"])
        self.url = f"file:///{self.filepath.resolve()}"

    def append_row(self, row: list):
        with open(self.filepath, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(row)
        print(f"  [Storage] Appended row to {self.filepath.name}: {row}")


def setup_orders_worksheet():
    creds_file = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "service_account.json")
    if os.path.exists(creds_file):
        try:
            import gspread
            gc = gspread.service_account(filename=creds_file)
            sh = gc.open("PageTurner Bookstore Orders")
            ws = sh.sheet1
            print(f"[Storage] Connected to Google Sheet: {sh.url}")
            return ws
        except Exception as e:
            print(f"[Storage] Google Sheet connection fallback ({e}).")

    local_ws = LocalWorksheet(filepath=os.path.join(os.path.dirname(__file__), "orders_sheet.csv"))
    return local_ws


ws = setup_orders_worksheet()


class BookOrder(BaseModel):
    """A book purchase order taken from a customer's chat message."""
    name: str = Field(description="Customer's full name")
    book: Literal[
        "python programming",
        "data structures and algorithms",
        "artificial intelligence",
        "machine learning",
        "deep learning"
    ] = Field(description="Book title from catalogue")
    qty: int = Field(description="Quantity of copies ordered", ge=1)
    delivery_address: str = Field(description="Delivery city or shipping address")
    hardcover: bool = Field(description="True if customer requests hardcover edition")


# =====================================================================
# 2. CHROMADB VECTOR DATABASE & BOOKSTORE FAQ KNOWLEDGE BASE
# =====================================================================

FAQS = {
    "shipping":       "We offer free shipping on all book orders above Rs 1,000. Standard delivery is Rs 50 within 2-3 business days.",
    "payment":        "We accept UPI, credit/debit cards, net banking, and cash on delivery (COD for orders under Rs 2,000).",
    "returns":        "Books can be returned or exchanged within 7 days of delivery if undamaged and in original condition.",
    "preorders":      "Upcoming technical titles can be pre-ordered with a 20% advance; books ship on the official release date.",
    "ebooks":         "Digital eBook editions (PDF and ePub) are delivered instantly via email upon successful payment confirmation.",
    "discounts":      "College student discounts (10%) and bulk institutional orders (15% for 10+ books) require manager approval.",
    "packaging":      "All books are bubble-wrapped and shipped in weatherproof, tamper-evident protective cardboard packaging.",
    "bookmarks":      "Free designer collectible bookmarks are included with every physical book purchase.",
    "condition":      "All our books are brand new, original publisher editions. We do not sell pirated or second-hand copies.",
    "international":  "International shipping is available via DHL/FedEx with calculated customs and freight rates.",
    "cancellation":   "Orders can be cancelled free of charge before dispatch (within 12 hours of placing the order).",
    "store_timings":  "Our physical bookstore and customer support are open Monday to Saturday 9 am to 8 pm, Sunday 11 am to 5 pm."
}

# Initialize ChromaDB client and collection
chroma_client = chromadb.Client()
faq_collection = chroma_client.get_or_create_collection(name="pageturner_faq")
faq_collection.upsert(ids=list(FAQS.keys()), documents=list(FAQS.values()))


# =====================================================================
# 3. AGENT TOOLS (@tool)
# =====================================================================

@tool
def get_book_price(book: str, qty: int = 1) -> str:
    """Get the total price in rupees for a quantity of one book title.

    Args:
        book: Book title, e.g. "python programming", "machine learning", or "deep learning"
        qty: How many copies the customer wants
    """
    price = CATALOGUE.get(book.lower().strip())
    if price is None:
        return f"'{book}' is not in our catalogue. We have: {', '.join(CATALOGUE)}."
    return f"{qty} x {book} = Rs {price * qty}"


@tool
def is_open(day: str) -> str:
    """Check the bookstore's customer support and store opening hours for a day of the week, e.g. 'sunday'."""
    hours = HOURS.get(day.lower().strip())
    return f"Open {hours} on {day}." if hours else f"'{day}' is not a valid day of the week."


@tool
def log_order(name: str, book: str, qty: int, delivery_address: str, hardcover: bool) -> str:
    """Save a confirmed book order to the bookstore Orders sheet.
    Use only when the customer has provided their name, book title, quantity, and delivery address."""
    try:
        order = BookOrder(
            name=name,
            book=book.lower().strip(),
            qty=qty,
            delivery_address=delivery_address,
            hardcover=hardcover
        )
    except Exception as e:
        return f"Could not save the order: {e}. Ask the customer to clarify or correct it."
    total = CATALOGUE[order.book] * order.qty
    ws.append_row([
        order.name,
        order.book,
        order.qty,
        order.delivery_address,
        "yes" if order.hardcover else "no",
        total
    ])
    return f"Saved: {order.qty} x '{order.book}' for {order.name} to {order.delivery_address}, Rs {total}."


@tool
def search_faq(question: str) -> str:
    """Search PageTurner Bookstore policies, FAQs, shipping rates, payment options,
    returns, cancellations, discounts, packaging, and eBooks.
    Use for any question about rules or policies, not for book prices or opening hours."""
    results = faq_collection.query(query_texts=[question], n_results=3)
    return "\n".join(results["documents"][0])


# =====================================================================
# 4. SYSTEM PROMPT & AGENT INITIALIZATION
# =====================================================================

SYSTEM = """ROLE:   You are the friendly customer assistant for PageTurner Online Bookstore.
RULES:  Use get_book_price for book prices and is_open for store timings; never guess them.
        For any store policy or shipping question, use search_faq and answer ONLY from what it returns.
        If the answer isn't in search_faq, say "I'll check with the store manager."
        Before log_order, make sure you have customer name, book title, quantity, and delivery address; ask if missing.
FORMAT: Under 60 words, friendly, English or Telugu matching the customer."""


def main():
    print("=" * 60)
    print("DAY 5: Vector DB (ChromaDB), RAG Tool & Checkpointed Memory")
    print("=" * 60)

    # 1. Demonstrate ChromaDB indexing & vector search
    print("\n--- ChromaDB Knowledge Base Initialization ---")
    print(f"Total bookstore policy facts stored: {faq_collection.count()}")

    sample_query = "Do you deliver books to my home address?"
    print(f"Testing direct ChromaDB vector search for: '{sample_query}'")
    direct_search = faq_collection.query(query_texts=[sample_query], n_results=2)
    print(f"Top Matched Policy: {direct_search['documents'][0]}")

    api_key = get_groq_api_key()
    if not api_key:
        print("\n[TERMINATED] Live Agent execution skipped because GROQ_API_KEY is not set.")
        return

    try:
        from langchain_groq import ChatGroq
        from langchain.agents import create_agent

        # Initialize Groq LLM
        print("\n--- Initializing ChatGroq (openai/gpt-oss-20b) ---")
        llm = ChatGroq(
            model="openai/gpt-oss-20b",
            temperature=0.2,
            max_retries=3,
            groq_api_key=api_key
        )

        tools = [get_book_price, is_open, log_order, search_faq]
        print(f"Registered Agent Tools: {[t.name for t in tools]}")

        # Initialize InMemorySaver checkpointer for thread-isolated stateful memory
        checkpointer = InMemorySaver()

        # Create Agent with tools and checkpointer
        agent = create_agent(
            model=llm,
            tools=tools,
            system_prompt=SYSTEM,
            checkpointer=checkpointer
        )
        print("[Agent Ready] Compiled LangChain Agent with InMemorySaver Checkpointer.")

        def chat(thread_id: str, text: str) -> str:
            config = {"configurable": {"thread_id": thread_id}}
            try:
                result = agent.invoke({"messages": [{"role": "user", "content": text}]}, config)
                return result["messages"][-1].content
            except Exception as e:
                print(f"Agent error in thread '{thread_id}': {e}")
                return "Sorry, I'm a little busy. Please try again in a minute."

        # -------------------------------------------------------------
        # Multi-Thread Conversational Evaluation
        # -------------------------------------------------------------
        print("\n" + "=" * 60)
        print("RUNNING MULTI-THREAD CONVERSATIONS (Memory + RAG)")
        print("=" * 60)

        # Thread: 'ravi' - Turn 1 (Shipping policy RAG inquiry)
        print("\n[Thread: 'ravi']")
        q1 = "Hi, I'm Ravi. Do you offer free shipping? My book order is about Rs 1,200."
        print(f"Customer: {q1}")
        a1 = chat("ravi", q1)
        print(f"Assistant: {a1}")

        # Thread: 'ravi' - Turn 2 (Returns policy RAG inquiry)
        print("\n[Thread: 'ravi']")
        q2 = "What is your return policy if the book is damaged?"
        print(f"Customer: {q2}")
        a2 = chat("ravi", q2)
        print(f"Assistant: {a2}")

        # Thread: 'sravani' - Turn 1 (Cancellation policy in a different thread)
        print("\n[Thread: 'sravani' (Separate Isolated Session)]")
        q3 = "Can I cancel my order before it ships?"
        print(f"Customer: {q3}")
        a3 = chat("sravani", q3)
        print(f"Assistant: {a3}")

        # Thread: 'ravi' - Turn 3 (Cross-turn memory recall + RAG synthesis)
        print("\n[Thread: 'ravi' (Verifying Thread Memory Recall)]")
        q4 = "What's my name, and will I pay for shipping?"
        print(f"Customer: {q4}")
        a4 = chat("ravi", q4)
        print(f"Assistant: {a4}")

        print("\n" + "=" * 60)
        print("Day 5 tasks completed successfully.")
        print("=" * 60)

    except Exception as exc:
        print(f"\n[Execution Error] Day 5 agent failed: {exc}", file=sys.stderr)
        raise exc


if __name__ == "__main__":
    main()
