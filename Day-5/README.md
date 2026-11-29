# Day 5: Vector Databases (ChromaDB), Semantic FAQ Retrieval (RAG) & LangGraph Checkpointed Memory

## Overview
- **Day Number**: Day 5
- **Title**: ChromaDB Vector Store, Semantic Search (RAG Tool), and Checkpointed Conversational Memory
- **Domain**: PageTurner Online Bookstore Management System
- **Project Structure**: `24B11CS116_DriveReady_OPC_2026/Day-5/`

---

## Objectives
1. Implement local, embedded vector storage using ChromaDB (`chromadb.Client`).
2. Store and index bookstore policy, shipping, returns, and service knowledge documents for semantic retrieval.
3. Construct a Retrieval-Augmented Generation (RAG) tool (`@tool search_faq`) enabling the agent to query the vector database dynamically.
4. Integrate state persistence and multi-turn conversational memory via LangGraph's `InMemorySaver` checkpointer.
5. Demonstrate multi-threaded conversational isolation, ensuring different customer sessions (`thread_id="ravi"` vs `thread_id="sravani"`) do not leak context while retaining history within each thread.

---

## Topics Covered
- **Vector Database Fundamentals**:
  - Creating in-memory collections with ChromaDB (`client.get_or_create_collection`).
  - Indexing structured bookstore policies (`faq.upsert(ids=..., documents=...)`).
  - Direct vector query search (`faq.query(query_texts=[...], n_results=...)`).
- **RAG Tool Design (`search_faq`)**:
  - Encapsulating semantic retrieval within a LangChain `@tool`.
  - Enforcing strict system prompt boundaries ("answer ONLY from what it returns").
- **LangGraph Checkpointing**:
  - Using `InMemorySaver` for thread-level state storage.
  - Parameterizing invocations with `{"configurable": {"thread_id": thread_id}}`.
- **Memory Recall & Thread Isolation**:
  - Recalling customer identity and past book orders within a thread.
  - Keeping multiple client conversations strictly isolated.

---

## Bookstore Policy Knowledge Base (12 Topics)

1. **Shipping**: Free shipping on orders above ₹1,000. Standard delivery ₹50 (2-3 business days).
2. **Payment**: UPI, credit/debit cards, net banking, Cash on Delivery (COD under ₹2,000).
3. **Returns**: 7-day return/replacement window for undamaged books in original condition.
4. **Pre-orders**: Advance booking (20% advance) for upcoming technical editions.
5. **eBooks**: Instant PDF/ePub delivery via email upon payment.
6. **Discounts**: 10% student discount, 15% institutional bulk discount (10+ books).
7. **Packaging**: Weatherproof, bubble-wrapped protective cardboard boxes.
8. **Bookmarks**: Free designer collectible bookmark with every book purchase.
9. **Condition**: 100% brand new, authentic publisher editions (no pirated or used copies).
10. **International**: Global shipping via DHL/FedEx with calculated freight.
11. **Cancellation**: Free cancellation prior to dispatch (within 12 hours).
12. **Store Timings**: Customer support open Mon-Sat 9 am to 8 pm, Sun 11 am to 5 pm.

---

## Required Libraries and Dependencies
- `python >= 3.10` (Python 3.12 recommended)
- `chromadb`
- `langchain`
- `langchain-groq`
- `langchain-core`
- `langgraph`
- `pydantic`
- `python-dotenv`

---

## Installation Instructions

Install dependencies using Python 3.12:
```bash
py -3.12 -m pip install chromadb langchain langchain-groq langchain-core langgraph pydantic python-dotenv
```
Or with your default environment:
```bash
pip install chromadb langchain langchain-groq langchain-core langgraph pydantic python-dotenv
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
py -3.12 Day-5/task.py
```
Or with python:
```bash
python Day-5/task.py
```

---

## Expected Output

```
============================================================
DAY 5: Vector DB (ChromaDB), RAG Tool & Checkpointed Memory
============================================================

--- ChromaDB Knowledge Base Initialization ---
Total bookstore policy facts stored: 12
Testing direct ChromaDB vector search for: 'Do you deliver books to my home address?'
Top Matched Policy: ['We offer free shipping on all book orders above Rs 1,000...', ...]

--- Initializing ChatGroq (openai/gpt-oss-20b) ---
Registered Agent Tools: ['get_book_price', 'is_open', 'log_order', 'search_faq']
[Agent Ready] Compiled LangChain Agent with InMemorySaver Checkpointer.

============================================================
RUNNING MULTI-THREAD CONVERSATIONS (Memory + RAG)
============================================================

[Thread: 'ravi']
Customer: Hi, I'm Ravi. Do you offer free shipping? My book order is about Rs 1,200.
Assistant: Hello Ravi! Yes, we offer free shipping on all book orders above Rs 1,000. Since your order is Rs 1,200, your delivery is completely free!

[Thread: 'ravi']
Customer: What is your return policy if the book is damaged?
Assistant: Books can be returned or exchanged within 7 days of delivery if they are undamaged and in their original condition.

[Thread: 'sravani' (Separate Isolated Session)]
Customer: Can I cancel my order before it ships?
Assistant: Yes, you can cancel your order free of charge before dispatch, as long as it is within 12 hours of placing the order.

[Thread: 'ravi' (Verifying Thread Memory Recall)]
Customer: What's my name, and will I pay for shipping?
Assistant: Your name is Ravi, and no, you will not pay for shipping because your order is over Rs 1,000!

============================================================
Day 5 tasks completed successfully.
============================================================
```
