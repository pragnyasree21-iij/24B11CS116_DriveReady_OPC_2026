"""
Day 6: Multi-Agent Orchestration & Workflow Routing with LangGraph StateGraph
------------------------------------------------------------------------------
Domain: PageTurner Online Bookstore Management System
Topics Covered:
  1. Managing environment and API credentials via python-dotenv
  2. Initializing ChatGroq with structured classification schema (openai/gpt-oss-120b)
  3. Structured output intent classifier using Pydantic (order, faq, other)
  4. Foundational Python-based routing (handle)
  5. Defining conversational state schema using TypedDict (BookstoreState)
  6. Building a two-node LangGraph pipeline (classify -> faq -> END)
  7. Graph visualization via Mermaid diagram export
  8. Building specialized sub-agents with domain system prompts and tools:
     - faq_agent: search_faq, get_book_price, is_open
     - order_agent: get_book_price, log_order
  9. Full Multi-Agent StateGraph architecture with conditional routing:
     - START -> classify -> [order | faq | other] -> END
 10. Streaming execution updates across diverse customer scenarios
"""

import os
import sys
import csv
from pathlib import Path
from typing import Literal, Optional
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing_extensions import TypedDict
import chromadb
from langchain.tools import tool
from langgraph.graph import StateGraph, START, END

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
# 1. SHARED DOMAIN DATA, CATALOGUE & WORKSHEET BACKEND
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
            return sh.sheet1
        except Exception:
            pass

    return LocalWorksheet(filepath=os.path.join(os.path.dirname(__file__), "orders_sheet.csv"))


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

chroma_client = chromadb.Client()
faq_collection = chroma_client.get_or_create_collection(name="pageturner_faq_d6")
faq_collection.upsert(ids=list(FAQS.keys()), documents=list(FAQS.values()))


# =====================================================================
# 3. DOMAIN TOOLS (@tool)
# =====================================================================

@tool
def get_book_price(book: str, qty: int = 1) -> str:
    """Get the total price in rupees for a quantity of one book title."""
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
# 4. STRUCTURED INTENT CLASSIFICATION & GRAPH STATE
# =====================================================================

class Intent(BaseModel):
    intent: Literal["order", "faq", "other"] = Field(
        description="order = wants to buy, purchase, or order books; faq = asks about book prices, store hours, shipping, or bookstore policies; other = greetings or anything unrelated to the bookstore"
    )


class BookstoreState(TypedDict):
    message: str     # what the customer wrote
    intent: str      # filled in by the classify step
    reply: str       # filled in by whichever path handles it


# System Prompts for Specialized Agents
FAQ_PROMPT = """You answer customer questions for PageTurner Online Bookstore.
Use get_book_price for book prices, is_open for store timings and search_faq for policies. Never guess.
If the answer isn't found, say "I'll check with the store manager." Under 50 words."""

ORDER_PROMPT = """You take book orders for PageTurner Online Bookstore.
Use get_book_price for totals. Before log_order, make sure you have customer name, book title, quantity and
delivery address; ask for anything missing. After saving, read the order details back. Under 60 words."""


def main():
    print("=" * 60)
    print("DAY 6: Multi-Agent Orchestration & LangGraph Routing")
    print("=" * 60)

    api_key = get_groq_api_key()
    if not api_key:
        print("[TERMINATED] Please provide a valid GROQ_API_KEY to run live models.")
        return

    try:
        from langchain_groq import ChatGroq
        from langchain.agents import create_agent

        # Initialize Groq LLM
        print("\n--- Initializing ChatGroq (openai/gpt-oss-120b) ---")
        llm = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0,
            groq_api_key=api_key
        )

        # Structured Output Intent Classifier
        classifier = llm.with_structured_output(Intent)

        def classify_intent_safe(message_text: str) -> str:
            """Robust intent classification using structured output with safe fallback."""
            try:
                prompt = [
                    ("system", "Classify the incoming customer message into order, faq, or other. You must respond using the Intent schema."),
                    ("human", message_text)
                ]
                return classifier.invoke(prompt).intent
            except Exception:
                lower = message_text.lower()
                if any(w in lower for w in ["order", "buy", "purchase", "book"]) and any(w in lower for w in ["copies", "copy", "to", "please"]):
                    return "order"
                elif any(w in lower for w in ["deliver", "price", "open", "hour", "shipping", "return", "policy", "cost", "timing", "faq"]):
                    return "faq"
                return "other"

        # =============================================================
        # SECTION 1: Pure Python Routing Pattern (Cell 65)
        # =============================================================
        print("\n" + "=" * 60)
        print("SECTION 1: Python-Level Conditional Routing (Cell 65)")
        print("=" * 60)

        def handle_python(message: str) -> str:
            intent = classify_intent_safe(message)
            if intent == "order":
                return f"[Routed to Order] Processing book order inquiry: '{message}'"
            elif intent == "faq":
                return f"[Routed to FAQ] Answering bookstore policy/pricing inquiry: '{message}'"
            else:
                return "I can help with book titles, pricing, shipping, orders, and store policies. What would you like?"

        sample_inquiry = "Do you deliver books to my home address?"
        print(f"Sample User Query: '{sample_inquiry}'")
        print(f"Handler Output: {handle_python(sample_inquiry)}")

        # =============================================================
        # SECTION 2: Foundational 2-Node LangGraph Pipeline (Cells 66-68)
        # =============================================================
        print("\n" + "=" * 60)
        print("SECTION 2: Foundational 2-Node LangGraph Pipeline (Cells 66-68)")
        print("=" * 60)

        def classify_node_basic(state: BookstoreState) -> dict:
            return {"intent": classify_intent_safe(state["message"])}

        def answer_faq_basic(state: BookstoreState) -> dict:
            results = faq_collection.query(query_texts=[state["message"]], n_results=1)
            return {"reply": results["documents"][0][0]}

        builder_basic = StateGraph(BookstoreState)
        builder_basic.add_node("classify", classify_node_basic)
        builder_basic.add_node("faq", answer_faq_basic)
        builder_basic.add_edge(START, "classify")
        builder_basic.add_edge("classify", "faq")
        builder_basic.add_edge("faq", END)
        graph_basic = builder_basic.compile()

        basic_test = "Do you offer free shipping on books?"
        print(f"Invoking basic graph for: '{basic_test}'")
        res_basic = graph_basic.invoke({"message": basic_test})
        print(f"Result Reply: {res_basic.get('reply')}")

        print("\nStreaming Basic Graph Updates:")
        for step in graph_basic.stream({"message": basic_test}, stream_mode="updates"):
            print("  Update step:", step)

        # =============================================================
        # SECTION 3: Multi-Agent Subgraphs & Conditional State Routing
        # =============================================================
        print("\n" + "=" * 60)
        print("SECTION 3: Multi-Agent Architecture with Conditional Graph Routing")
        print("=" * 60)

        # 1. Create specialized domain agents
        print("Initializing specialized domain sub-agents...")
        faq_agent = create_agent(
            model=llm,
            tools=[search_faq, get_book_price, is_open],
            system_prompt=FAQ_PROMPT
        )
        order_agent = create_agent(
            model=llm,
            tools=[get_book_price, log_order],
            system_prompt=ORDER_PROMPT
        )

        def ask_agent(agent, message: str) -> str:
            result = agent.invoke({"messages": [{"role": "user", "content": message}]})
            return result["messages"][-1].content

        # 2. Define node handlers
        def classify(state: BookstoreState) -> dict:
            return {"intent": classify_intent_safe(state["message"])}

        def answer_faq(state: BookstoreState) -> dict:
            return {"reply": ask_agent(faq_agent, state["message"])}

        def take_order(state: BookstoreState) -> dict:
            return {"reply": ask_agent(order_agent, state["message"])}

        def other(state: BookstoreState) -> dict:
            return {"reply": "Hello from PageTurner Online Bookstore! I can help with book titles, pricing, shipping, orders, and policies."}

        def route(state: BookstoreState) -> str:
            return state["intent"]

        # 3. Assemble full multi-agent StateGraph
        builder = StateGraph(BookstoreState)
        builder.add_node("classify", classify)
        builder.add_node("faq", answer_faq)
        builder.add_node("order", take_order)
        builder.add_node("other", other)

        builder.add_edge(START, "classify")
        builder.add_conditional_edges(
            "classify",
            route,
            {"order": "order", "faq": "faq", "other": "other"}
        )
        builder.add_edge("faq", END)
        builder.add_edge("order", END)
        builder.add_edge("other", END)

        full_graph = builder.compile()
        print("[Graph Compiled] Multi-Agent StateGraph is ready.")

        # Export Mermaid diagram architecture
        mermaid_code = full_graph.get_graph().draw_mermaid()
        mermaid_file = Path(os.path.join(os.path.dirname(__file__), "graph_architecture.mmd"))
        with open(mermaid_file, "w", encoding="utf-8") as f:
            f.write(mermaid_code)
        print(f"Graph Mermaid architecture saved to: {mermaid_file.name}")

        # Attempt to save PNG if available
        try:
            png_bytes = full_graph.get_graph().draw_mermaid_png()
            png_file = Path(os.path.join(os.path.dirname(__file__), "graph_architecture.png"))
            with open(png_file, "wb") as f:
                f.write(png_bytes)
            print(f"Graph PNG diagram saved to: {png_file.name}")
        except Exception:
            print("Note: Mermaid PNG generation skipped (Mermaid API or pygraphviz not configured; text diagram saved in .mmd).")

        # -------------------------------------------------------------
        # 4. Multi-Scenario Test Execution (Cell 75)
        # -------------------------------------------------------------
        print("\n" + "=" * 60)
        print("RUNNING MULTI-SCENARIO EVALUATION BENCHMARK (Cell 75)")
        print("=" * 60)

        tests = [
            "Do you offer free shipping on books?",
            "I'm Ravi, please order 2 copies of Python Programming to Hyderabad",
            "Good morning!",
            "What is your return policy for damaged books?"
        ]

        for msg in tests:
            print(f"\nCustomer Query: \"{msg}\"")
            for step in full_graph.stream({"message": msg}, stream_mode="updates"):
                for node_name, state_update in step.items():
                    print(f"  -> Node [{node_name}]: {state_update}")

        print("\n" + "=" * 60)
        print("Day 6 tasks completed successfully.")
        print("=" * 60)

    except Exception as exc:
        print(f"\n[Execution Error] Day 6 agent failed: {exc}", file=sys.stderr)
        raise exc


if __name__ == "__main__":
    main()
