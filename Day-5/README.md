# Day 5: Vector Databases (ChromaDB), Semantic FAQ Retrieval (RAG) & LangGraph Checkpointed Memory

## Overview
- **Day Number**: Day 5
- **Title**: ChromaDB Vector Store, Semantic Search (RAG Tool), and Checkpointed Conversational Memory
- **Project Structure**: `24B11CS116_DriveReady_OPC_2026/Day-5/`

---

## Objectives
1. Implement local, embedded vector storage using ChromaDB (`chromadb.Client`).
2. Store and index domain FAQ and policy knowledge documents for semantic retrieval.
3. Construct a Retrieval-Augmented Generation (RAG) tool (`@tool search_faq`) enabling the agent to query the vector database dynamically.
4. Integrate state persistence and multi-turn conversational memory via LangGraph's `InMemorySaver` checkpointer.
5. Demonstrate multi-threaded conversational isolation, ensuring different user sessions (`thread_id="ravi"` vs `thread_id="sravani"`) do not leak context while retaining history within each thread.

---

## Topics Covered
- **Vector Database Fundamentals**:
  - Creating in-memory collections with ChromaDB (`client.get_or_create_collection`).
  - Indexing structured FAQs (`faq.upsert(ids=..., documents=...)`).
  - Direct vector query search (`faq.query(query_texts=[...], n_results=...)`).
- **RAG Tool Design (`search_faq`)**:
  - Encapsulating semantic retrieval within a LangChain `@tool`.
  - Enforcing strict system prompt boundaries ("answer ONLY from what it returns").
- **LangGraph Checkpointing**:
  - Using `InMemorySaver` for thread-level state storage.
  - Parameterizing invocations with `{"configurable": {"thread_id": thread_id}}`.
- **Memory Recall & Thread Isolation**:
  - Recalling customer identity and past constraints within a thread.
  - Keeping multiple client conversations strictly isolated.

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

## Implementation Details

### 1. ChromaDB Vector Knowledge Base
Twelve operational facts are indexed into collection `sweet_crumbs_faq`:
- Delivery boundaries, charges, and free delivery thresholds.
- Payment methods and advance payment policies.
- Cancellation and refund conditions.
- Custom/photo cake lead times (48 hours).
- Eggless options, allergen information (nuts/fruits), storage instructions, and candle/message policies.

### 2. RAG Tool (`search_faq`)
```python
@tool
def search_faq(question: str) -> str:
    results = faq_collection.query(query_texts=[question], n_results=3)
    return "\n".join(results["documents"][0])
```

### 3. Checkpointed Agent Memory
- Compiled via `create_agent(model=llm, tools=[get_price, is_open, log_order, search_faq], system_prompt=SYSTEM, checkpointer=InMemorySaver())`.
- Invocations specify `thread_id` to maintain independent conversational histories.

---

## Expected Output

```
============================================================
DAY 5: Vector DB (ChromaDB), RAG Tool & Checkpointed Memory
============================================================

--- ChromaDB Knowledge Base Initialization ---
Total facts stored: 12
Testing direct ChromaDB vector search for: 'Can you send the cake to my house?'
Top Matched Policy: ['We deliver within 5 km of the bakery. Delivery is Rs 50, free for orders above Rs 1,000.', ...]

--- Initializing ChatGroq (openai/gpt-oss-20b) ---
Registered Agent Tools: ['get_price', 'is_open', 'log_order', 'search_faq']
[Agent Ready] Compiled LangChain Agent with InMemorySaver Checkpointer.

============================================================
RUNNING MULTI-THREAD CONVERSATIONS (Memory + RAG)
============================================================

[Thread: 'ravi']
Customer: Hi, I'm Ravi. Do you deliver? My order is about Rs 1,300.
Assistant: Hello Ravi! Yes, we deliver within 5 km of the bakery. Since your order is above Rs 1,000, delivery is completely free!

[Thread: 'ravi']
Customer: Does the plum cake have nuts?
Assistant: Yes, our plum cake contains nuts and dried fruit. Our chocolate cake and cupcakes are nut-free.

[Thread: 'sravani' (Separate Isolated Session)]
Customer: Can I cancel tomorrow morning if I pick up tomorrow evening?
Assistant: Cancellation is free up to 12 hours before pickup. If it is within 12 hours, the advance payment cannot be refunded.

[Thread: 'ravi' (Verifying Thread Memory Recall)]
Customer: What's my name, and will I pay for delivery?
Assistant: Your name is Ravi, and no, you won't pay for delivery because orders over Rs 1,000 qualify for free delivery!

============================================================
Day 5 tasks completed successfully.
============================================================
```
