"""
Day 4: Agentic Tools, Pydantic Structured Output & Bookstore Order Logging
-------------------------------------------------------------------------
Domain: PageTurner Online Bookstore Management System
Topics Covered:
  1. API Key handling and environment management via python-dotenv
  2. Initializing ChatGroq with tool calling support (openai/gpt-oss-20b)
  3. Structured Data Validation with Pydantic (BookOrder schema with constraints)
  4. LangChain Tool creation using @tool decorator:
     - get_book_price: Dynamic book price calculation
     - is_open: Operating hours schedule lookup
     - log_order: Order validation & persistence to Worksheet (Google Sheets / CSV)
  5. Building an Autonomous Tool-Calling Agent via LangChain's create_agent
  6. Conversational state management & multi-turn message history tracking
  7. Execution trace inspection with pretty_print()
"""

import os
import sys
import csv
from pathlib import Path
from typing import Literal, Optional
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain.tools import tool

# Load environment variables from .env file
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
# 1. WORKSHEET / STORAGE BACKEND (Google Sheets with Local CSV Fallback)
# =====================================================================

class LocalWorksheet:
    """
    Local CSV-backed worksheet providing the same .append_row() interface
    as gspread.Worksheet. Used for standalone local execution when Google
    service account credentials are not configured.
    """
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
    """
    Attempts to initialize Google Sheets via gspread if credentials exist;
    otherwise seamlessly initializes the local CSV-backed worksheet.
    """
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
            print(f"[Storage] Could not connect to Google Sheet ({e}). Falling back to local storage.")

    local_ws = LocalWorksheet(filepath=os.path.join(os.path.dirname(__file__), "orders_sheet.csv"))
    print(f"[Storage] Order logging initialized via local CSV: {local_ws.filepath}")
    return local_ws


# Global worksheet instance
ws = setup_orders_worksheet()


# =====================================================================
# 2. DOMAIN DATA & PYDANTIC BOOKORDER SCHEMA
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
    hardcover: bool = Field(description="True if the customer requested hardcover edition")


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


# =====================================================================
# 4. SYSTEM PROMPT & AGENT INITIALIZATION
# =====================================================================

SYSTEM = """ROLE:   You are the friendly order assistant for PageTurner Online Bookstore.
FACTS:  Standard shipping takes 2-3 business days. All orders include collectible bookmarks.
RULES:  Always use get_book_price for book prices and is_open for timings; never guess them.
        Before log_order, make sure you have customer name, book title, quantity, and delivery address; ask if missing.
        After saving the order, read the order details back with the total.
FORMAT: Under 60 words, friendly, English or Telugu matching the customer."""


def main():
    print("=" * 60)
    print("DAY 4: Agentic Tools, Pydantic Schema & Order Logging")
    print("=" * 60)

    api_key = get_groq_api_key()
    if not api_key:
        print("[TERMINATED] Please provide a valid GROQ_API_KEY to execute live agent tools.")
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

        tools = [get_book_price, is_open, log_order]
        print(f"Registered tools: {[t.name for t in tools]}")

        # Create LangChain Agent
        agent = create_agent(
            model=llm,
            tools=tools,
            system_prompt=SYSTEM
        )
        print("[Agent Ready] Successfully compiled LangChain tool agent.")

        # Multi-turn conversation state
        history = []

        def chat(text: str) -> str:
            nonlocal history
            try:
                result = agent.invoke({
                    "messages": history + [{"role": "user", "content": text}]
                })
                history = result["messages"]  # Keep the whole run as memory
                return history[-1].content
            except Exception as e:
                print(f"Agent error: {e}")
                return "Sorry, I'm a little busy. Please try again in a minute."

        # Interaction 1: Timings and Price inquiry
        print("\n" + "-" * 50)
        query_1 = "Are you open on Sunday? How much are 2 copies of Deep Learning?"
        print(f"Customer: {query_1}")
        response_1 = chat(query_1)
        print(f"Assistant: {response_1}")

        # Interaction 2: Booking an order with validation & logging
        print("\n" + "-" * 50)
        query_2 = "I'm Ravi. Please order 2 hardcover copies of Deep Learning to Hyderabad."
        print(f"Customer: {query_2}")
        response_2 = chat(query_2)
        print(f"Assistant: {response_2}")

        # Interaction 3: Detailed message history trace
        print("\n" + "=" * 60)
        print("CONVERSATION EXECUTION TRACE (pretty_print)")
        print("=" * 60)
        for m in history:
            m.pretty_print()

        print("\n" + "=" * 60)
        print("Day 4 tasks completed successfully.")
        print("=" * 60)

    except Exception as exc:
        print(f"\n[Execution Error] Day 4 agent failed: {exc}", file=sys.stderr)
        raise exc


if __name__ == "__main__":
    main()
