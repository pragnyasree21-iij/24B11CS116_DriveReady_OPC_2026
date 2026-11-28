"""
Day 6: Multi-Agent Orchestration & Workflow Routing with LangGraph StateGraph
------------------------------------------------------------------------------
Topics Covered:
  1. Managing environment and API credentials via python-dotenv
  2. Initializing ChatGroq with structured classification schema (openai/gpt-oss-120b)
  3. Structured output intent classifier using Pydantic (order, faq, other)
  4. Foundational Python-based routing (handle)
  5. Defining conversational state schema using TypedDict (BakeryState)
  6. Building a two-node LangGraph pipeline (classify -> faq -> END)
  7. Graph visualization via Mermaid diagram export
  8. Building specialized sub-agents with domain system prompts and tools:
     - faq_agent: search_faq, get_price, is_open
     - order_agent: get_price, log_order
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
# 1. SHARED DOMAIN DATA, MENU & WORKSHEET BACKEND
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
            return sh.sheet1
        except Exception:
            pass

    return LocalWorksheet(filepath=os.path.join(os.path.dirname(__file__), "orders_sheet.csv"))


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

chroma_client = chromadb.Client()
faq_collection = chroma_client.get_or_create_collection(name="sweet_crumbs_faq_d6")
faq_collection.upsert(ids=list(FAQS.keys()), documents=list(FAQS.values()))


# =====================================================================
# 3. DOMAIN TOOLS (@tool)
# =====================================================================

@tool
def get_price(item: str, qty: int = 1) -> str:
    """Get the total price in rupees for a quantity of one menu item."""
    price = MENU.get(item.lower().strip())
    if price is None:
        return f"'{item}' is not on the menu. We have: {', '.join(MENU)}."
    return f"{qty} x {item} = Rs {price * qty}"


@tool
def is_open(day: str) -> str:
    """Check the bakery's opening hours for a day of the week, e.g. 'sunday'."""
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
# 4. STRUCTURED INTENT CLASSIFICATION & GRAPH STATE
# =====================================================================

class Intent(BaseModel):
    intent: Literal["order", "faq", "other"] = Field(
        description="order = wants to buy or book cakes; faq = asks about prices, timings or "
                    "policies; other = greetings or anything unrelated to the bakery"
    )


class BakeryState(TypedDict):
    message: str     # what the customer wrote
    intent: str      # filled in by the classify step
    reply: str       # filled in by whichever path handles it


# System Prompts for Specialized Agents
FAQ_PROMPT = """You answer questions for Sweet Crumbs Home Bakery.
Use get_price for prices, is_open for timings and search_faq for policies. Never guess.
If the answer isn't found, say "I'll check with the owner." Under 50 words."""

ORDER_PROMPT = """You take cake orders for Sweet Crumbs Home Bakery.
Use get_price for totals. Before log_order, make sure you have name, item, quantity and
pickup date; ask for anything missing. After saving, read the order back. Under 60 words."""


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
                if any(w in lower for w in ["order", "book", "buy"]) and any(w in lower for w in ["cake", "cupcake", "for"]):
                    return "order"
                elif any(w in lower for w in ["deliver", "price", "open", "hour", "nut", "timing", "faq"]):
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
                return f"[Routed to Order] Processing order inquiry: '{message}'"
            elif intent == "faq":
                return f"[Routed to FAQ] Answering policy/hours inquiry: '{message}'"
            else:
                return "I can help with cakes, orders and our policies. What would you like?"

        sample_inquiry = "Do you deliver to my area?"
        print(f"Sample User Query: '{sample_inquiry}'")
        print(f"Handler Output: {handle_python(sample_inquiry)}")

        # =============================================================
        # SECTION 2: Foundational 2-Node LangGraph Pipeline (Cells 66-68)
        # =============================================================
        print("\n" + "=" * 60)
        print("SECTION 2: Foundational 2-Node LangGraph Pipeline (Cells 66-68)")
        print("=" * 60)

        def classify_node_basic(state: BakeryState) -> dict:
            return {"intent": classify_intent_safe(state["message"])}

        def answer_faq_basic(state: BakeryState) -> dict:
            results = faq_collection.query(query_texts=[state["message"]], n_results=1)
            return {"reply": results["documents"][0][0]}

        builder_basic = StateGraph(BakeryState)
        builder_basic.add_node("classify", classify_node_basic)
        builder_basic.add_node("faq", answer_faq_basic)
        builder_basic.add_edge(START, "classify")
        builder_basic.add_edge("classify", "faq")
        builder_basic.add_edge("faq", END)
        graph_basic = builder_basic.compile()

        basic_test = "Do you deliver?"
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
            tools=[search_faq, get_price, is_open],
            system_prompt=FAQ_PROMPT
        )
        order_agent = create_agent(
            model=llm,
            tools=[get_price, log_order],
            system_prompt=ORDER_PROMPT
        )

        def ask_agent(agent, message: str) -> str:
            result = agent.invoke({"messages": [{"role": "user", "content": message}]})
            return result["messages"][-1].content

        # 2. Define node handlers
        def classify(state: BakeryState) -> dict:
            return {"intent": classify_intent_safe(state["message"])}

        def answer_faq(state: BakeryState) -> dict:
            return {"reply": ask_agent(faq_agent, state["message"])}

        def take_order(state: BakeryState) -> dict:
            return {"reply": ask_agent(order_agent, state["message"])}

        def other(state: BakeryState) -> dict:
            return {"reply": "Hello from Sweet Crumbs! I can help with cakes, prices, orders and our policies."}

        def route(state: BakeryState) -> str:
            return state["intent"]

        # 3. Assemble full multi-agent StateGraph
        builder = StateGraph(BakeryState)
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
            "Do you deliver to my area?",
            "I'm Ravi, book 2 eggless plum cakes for 24 Dec",
            "Good morning!",
            "Is the plum cake nut-free?"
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
