"""
Day 5: Vector Databases (ChromaDB), Semantic FAQ Retrieval (RAG) & LangGraph Checkpointed Memory
------------------------------------------------------------------------------------------------
Topics Covered:
  1. Managing environment and API credentials via python-dotenv
  2. Setting up ChromaDB local in-memory vector store
  3. Indexing domain knowledge base (12 bakery policy documents)
  4. Performing semantic vector search queries with ChromaDB
  5. Building a RAG tool (@tool search_faq) for policy lookup
  6. Multi-tool Agentic integration (get_price, is_open, log_order, search_faq)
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
# 1. DOMAIN DATA, MENU & WORKSHEET BACKEND
# =====================================================================

MENU = {
    "plum cake": 500,
    "chocolate cake": 650,
    "cupcake": 80
}

HOURS = {
    "monday": "9 am to 8 pm",
    "tuesday": "9 am to 8 pm",
    "wednesday": "9 am to 8 pm",
    "thursday": "9 am to 8 pm",
    "friday": "9 am to 8 pm",
    "saturday": "9 am to 8 pm",
    "sunday": "10 am to 6 pm"
}


class LocalWorksheet:
    """Local CSV storage backend for order logging."""
    def __init__(self, filepath: str = "orders_sheet.csv"):
        self.filepath = Path(filepath)
        if not self.filepath.exists():
            with open(self.filepath, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["name", "item", "qty", "date", "eggless", "total"])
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
            sh = gc.open("Sweet Crumbs Orders")
            ws = sh.sheet1
            print(f"[Storage] Connected to Google Sheet: {sh.url}")
            return ws
        except Exception as e:
            print(f"[Storage] Google Sheet connection fallback ({e}).")

    local_ws = LocalWorksheet(filepath=os.path.join(os.path.dirname(__file__), "orders_sheet.csv"))
    return local_ws


ws = setup_orders_worksheet()


class Order(BaseModel):
    """A cake order taken from a customer's chat message."""
    name: str = Field(description="Customer's first name")
    item: Literal["plum cake", "chocolate cake", "cupcake"] = Field(description="Menu item")
    qty: int = Field(description="How many", ge=1)
    date: str = Field(description="Pickup date as the customer said it")
    eggless: bool = Field(description="True if the customer asked for eggless")


# =====================================================================
# 2. CHROMADB VECTOR DATABASE & FAQ KNOWLEDGE BASE
# =====================================================================

FAQS = {
    "delivery":     "We deliver within 5 km of the bakery. Delivery is Rs 50, free for orders above Rs 1,000.",
    "payment":      "We accept UPI and cash. Orders above Rs 1,000 need a 50% advance by UPI.",
    "cancellation": "Cancellation is free up to 12 hours before pickup. After that, the advance is not refunded.",
    "photo_cake":   "Photo cakes and custom designs need 48 hours' notice.",
    "notice":       "Regular orders need 24 hours' notice.",
    "eggless":      "All our cakes have eggless versions at the same price.",
    "allergens":    "Plum cake contains nuts and dried fruit. Cupcakes and chocolate cake are nut-free.",
    "storage":      "Keep cakes in the fridge and eat them within 3 days.",
    "message":      "A message on the cake is free, up to 20 letters.",
    "candles":      "Candles are free with every cake.",
    "discounts":    "Bulk-order discounts need the owner's approval.",
    "pickup":       "Pickup is during opening hours: Monday to Saturday 9 am to 8 pm, Sunday 10 am to 6 pm.",
}

# Initialize ChromaDB client and collection
chroma_client = chromadb.Client()
faq_collection = chroma_client.get_or_create_collection(name="sweet_crumbs_faq")
faq_collection.upsert(ids=list(FAQS.keys()), documents=list(FAQS.values()))


# =====================================================================
# 3. AGENT TOOLS (@tool)
# =====================================================================

@tool
def get_price(item: str, qty: int = 1) -> str:
    """Get the total price in rupees for a quantity of one menu item.

    Args:
        item: Menu item, e.g. "plum cake", "chocolate cake" or "cupcake"
        qty: How many the customer wants
    """
    price = MENU.get(item.lower().strip())
    if price is None:
        return f"'{item}' is not on the menu. We have: {', '.join(MENU)}."
    return f"{qty} x {item} = Rs {price * qty}"


@tool
def is_open(day: str) -> str:
    """Check the bakery's opening hours for a day of the week, e.g. "sunday"."""
    hours = HOURS.get(day.lower().strip())
    return f"Open {hours} on {day}." if hours else f"'{day}' is not a day of the week."


@tool
def log_order(name: str, item: str, qty: int, date: str, eggless: bool) -> str:
    """Save a confirmed cake order to the Orders sheet.
    Use only when the customer has given their name, item, quantity and pickup date."""
    try:
        order = Order(name=name, item=item.lower().strip(), qty=qty, date=date, eggless=eggless)
    except Exception as e:
        return f"Could not save the order: {e}. Ask the customer to correct it."
    total = MENU[order.item] * order.qty
    ws.append_row([
        order.name,
        order.item,
        order.qty,
        order.date,
        "yes" if order.eggless else "no",
        total
    ])
    return f"Saved: {order.qty} x {order.item} for {order.name} on {order.date}, Rs {total}."


@tool
def search_faq(question: str) -> str:
    """Search Sweet Crumbs' policies and FAQs: delivery, payment, cancellation,
    photo cakes, allergens, storage, candles and messages on cakes.
    Use for any question about rules or policies, not for prices or opening hours."""
    results = faq_collection.query(query_texts=[question], n_results=3)
    return "\n".join(results["documents"][0])


# =====================================================================
# 4. SYSTEM PROMPT & AGENT INITIALIZATION
# =====================================================================

SYSTEM = """ROLE:   You are the friendly assistant for Sweet Crumbs Home Bakery.
RULES:  Use get_price for prices and is_open for timings; never guess them.
        For any policy question, use search_faq and answer ONLY from what it returns.
        If the answer isn't there, say "I'll check with the owner."
        Before log_order, make sure you have name, item, quantity and pickup date; ask if missing.
FORMAT: Under 60 words, friendly, English or Telugu matching the customer."""


def main():
    print("=" * 60)
    print("DAY 5: Vector DB (ChromaDB), RAG Tool & Checkpointed Memory")
    print("=" * 60)

    # 1. Demonstrate ChromaDB indexing & vector search
    print("\n--- ChromaDB Knowledge Base Initialization ---")
    print(f"Total facts stored: {faq_collection.count()}")

    sample_query = "Can you send the cake to my house?"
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

        tools = [get_price, is_open, log_order, search_faq]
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

        # Thread: 'ravi' - Turn 1 (Delivery policy RAG inquiry)
        print("\n[Thread: 'ravi']")
        q1 = "Hi, I'm Ravi. Do you deliver? My order is about Rs 1,300."
        print(f"Customer: {q1}")
        a1 = chat("ravi", q1)
        print(f"Assistant: {a1}")

        # Thread: 'ravi' - Turn 2 (Allergens policy RAG inquiry)
        print("\n[Thread: 'ravi']")
        q2 = "Does the plum cake have nuts?"
        print(f"Customer: {q2}")
        a2 = chat("ravi", q2)
        print(f"Assistant: {a2}")

        # Thread: 'sravani' - Turn 1 (Cancellation policy in a different thread)
        print("\n[Thread: 'sravani' (Separate Isolated Session)]")
        q3 = "Can I cancel tomorrow morning if I pick up tomorrow evening?"
        print(f"Customer: {q3}")
        a3 = chat("sravani", q3)
        print(f"Assistant: {a3}")

        # Thread: 'ravi' - Turn 3 (Cross-turn memory recall + RAG synthesis)
        print("\n[Thread: 'ravi' (Verifying Thread Memory Recall)]")
        q4 = "What's my name, and will I pay for delivery?"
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
