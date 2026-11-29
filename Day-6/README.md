# Day 6: Multi-Agent Orchestration & Workflow Routing with LangGraph StateGraph

## Overview
- **Day Number**: Day 6
- **Title**: Multi-Agent Orchestration, Structured Intent Classification, and LangGraph StateGraph Routing
- **Domain**: PageTurner Online Bookstore Management System
- **Project Structure**: `24B11CS116_DriveReady_OPC_2026/Day-6/`

---

## Objectives
1. Implement structured intent classification using Pydantic models (`Intent`) and LLM structured outputs (`with_structured_output`).
2. Explore foundational workflow routing patterns, contrasting simple procedural Python branching with declarative state machine graphs.
3. Define unified graph execution state schemas using `typing_extensions.TypedDict` (`BookstoreState`).
4. Construct and visualize LangGraph pipelines using `StateGraph`, `START`, and `END`.
5. Implement specialized bookstore sub-agents with narrow domain system prompts (`faq_agent` and `order_agent`).
6. Build a complete multi-agent router using conditional edges (`add_conditional_edges`) to dynamically route incoming requests to specialized agents or conversational fallbacks.
7. Stream state updates and inspect node execution flows in real time.

---

## Topics Covered
- **Structured Output Classification**:
  - Pydantic schema `Intent` with `Literal["order", "faq", "other"]`.
  - `llm.with_structured_output(Intent)`.
- **Procedural vs Graph Routing**:
  - Procedural Python `handle(message)` dispatcher.
  - 2-Node foundational `StateGraph` (`classify` -> `faq`).
- **Graph State Representation**:
  - `BookstoreState(TypedDict)` containing `message`, `intent`, and `reply`.
- **Specialized Domain Sub-Agents**:
  - `FAQ_PROMPT`: Rules, pricing, hours, and ChromaDB FAQ policy retrieval.
  - `ORDER_PROMPT`: Book order taking, quantity validation, and order logging.
- **Conditional Graph Routing**:
  - `builder.add_conditional_edges("classify", route, {"order": "order", "faq": "faq", "other": "other"})`.
- **Graph Visualization**:
  - Mermaid markdown architecture output (`.mmd`) and graphical diagram rendering (`draw_mermaid_png`).
- **Streaming State Updates**:
  - Streaming incremental graph progress via `graph.stream(..., stream_mode="updates")`.

---

## Required Libraries and Dependencies
- `python >= 3.10` (Python 3.12 recommended)
- `langchain`
- `langchain-groq`
- `langchain-core`
- `langgraph`
- `chromadb`
- `pydantic`
- `typing_extensions`
- `python-dotenv`

---

## Installation Instructions

Install all required dependencies using Python 3.12:
```bash
py -3.12 -m pip install langchain langchain-groq langchain-core langgraph chromadb pydantic python-dotenv
```
Or with your default environment:
```bash
pip install langchain langchain-groq langchain-core langgraph chromadb pydantic python-dotenv
```

---

## Environment Setup & API Key Configuration
Set your Groq API key:
- **Windows PowerShell**:
  ```powershell
  $env:GROQ_API_KEY="your_groq_api_key_here"
  ```
- **Windows Command Prompt (CMD)**:
  ```cmd
  set GROQ_API_KEY=your_groq_api_key_here
  ```
- **`.env` file**:
  ```env
  GROQ_API_KEY=your_groq_api_key_here
  ```

---

## Execution Command

Run the script from the project root:
```bash
py -3.12 Day-6/task.py
```
Or with python:
```bash
python Day-6/task.py
```

---

## Multi-Agent Architecture

```mermaid
graph TD;
    __start__([START]) --> classify[classify: Intent Classifier];
    classify -.->|intent = 'order'| order[order: order_agent];
    classify -.->|intent = 'faq'| faq[faq: faq_agent];
    classify -.->|intent = 'other'| other[other: Fallback Handler];
    faq --> __end__([END]);
    order --> __end__([END]);
    other --> __end__([END]);
```

---

## Implementation Details

### 1. Specialized Sub-Agents
- **FAQ Sub-Agent**:
  Equipped with tools `[search_faq, get_book_price, is_open]` and guided by `FAQ_PROMPT` to address operational, return, shipping, and pricing inquiries.
- **Order Sub-Agent**:
  Equipped with tools `[get_book_price, log_order]` and guided by `ORDER_PROMPT` to collect complete order details (name, book title, quantity, delivery address) and persist them to the worksheet.

### 2. State Machine Routing
- Node `classify`: Evaluates customer message using LLM structured output.
- Conditional Edge `route`: Inspects `state["intent"]` and transitions execution to `faq`, `order`, or `other`.
- Node `faq`: Executes `faq_agent` and populates `state["reply"]`.
- Node `order`: Executes `order_agent` and populates `state["reply"]`.
- Node `other`: Populates `state["reply"]` with a polite conversational greeting.

---

## Expected Output

```
============================================================
DAY 6: Multi-Agent Orchestration & LangGraph Routing
============================================================

--- Initializing ChatGroq (openai/gpt-oss-120b) ---

============================================================
SECTION 1: Python-Level Conditional Routing (Cell 65)
============================================================
Sample User Query: 'Do you deliver books to my home address?'
Handler Output: [Routed to FAQ] Answering bookstore policy/pricing inquiry: 'Do you deliver books to my home address?'

============================================================
SECTION 2: Foundational 2-Node LangGraph Pipeline (Cells 66-68)
============================================================
Invoking basic graph for: 'Do you offer free shipping on books?'
Result Reply: We offer free shipping on all book orders above Rs 1,000. Standard delivery is Rs 50 within 2-3 business days.

Streaming Basic Graph Updates:
  Update step: {'classify': {'intent': 'faq'}}
  Update step: {'faq': {'reply': 'We offer free shipping on all book orders above Rs 1,000...'}}

============================================================
SECTION 3: Multi-Agent Architecture with Conditional Graph Routing
============================================================
Initializing specialized domain sub-agents...
[Graph Compiled] Multi-Agent StateGraph is ready.
Graph Mermaid architecture saved to: graph_architecture.mmd

============================================================
RUNNING MULTI-SCENARIO EVALUATION BENCHMARK (Cell 75)
============================================================

Customer Query: "Do you offer free shipping on books?"
  -> Node [classify]: {'intent': 'faq'}
  -> Node [faq]: {'reply': 'Yes, we offer free shipping on all book orders above Rs 1,000!'}

Customer Query: "I'm Ravi, please order 2 copies of Python Programming to Hyderabad"
  -> Node [classify]: {'intent': 'order'}
  -> Node [order]: {'reply': 'Ravi, your order for 2 copies of Python Programming to Hyderabad has been placed! Total: Rs 1,100.'}

Customer Query: "Good morning!"
  -> Node [classify]: {'intent': 'other'}
  -> Node [other]: {'reply': 'Hello from PageTurner Online Bookstore! I can help with book titles, pricing, shipping, orders, and policies.'}

Customer Query: "What is your return policy for damaged books?"
  -> Node [classify]: {'intent': 'faq'}
  -> Node [faq]: {'reply': 'Books can be returned or exchanged within 7 days of delivery if undamaged and in original condition.'}

============================================================
Day 6 tasks completed successfully.
============================================================
```
