# Day 2: OpenAI Client with Groq, Python Tooling, Error Handling & Conversational AI

## Overview
- **Day Number**: Day 2
- **Title**: OpenAI SDK with Groq, Tooling, Error Handling, and Resilient Conversational Bot
- **Domain**: PageTurner Online Bookstore Management System
- **Project Structure**: `24B11CS116_DriveReady_OPC_2026/Day-2/`

---

## Objectives
1. Connect the standard `openai` Python SDK to Groq's high-speed inference endpoints using `base_url="https://api.groq.com/openai/v1"`.
2. Master Python fundamentals necessary for building agents: dictionary lookups, safe querying with `.get()`, JSON serialization/deserialization, and custom function tooling (`get_book_price`).
3. Implement Python exception handling (`try / except`) and custom decorators (`@log_call`) for tool instrumentation.
4. Construct a multi-turn conversational chatbot for **PageTurner Online Bookstore** with a rolling history window (`MAX_TURNS`), multilingual capability (English & Telugu), and robust handling of network/rate-limiting errors (`RateLimitError`, `APIConnectionError`).

---

## Topics Covered
- **OpenAI Compatible Client**: Using `OpenAI` client pointing to Groq.
- **System Prompts & Temperature**: Controlling hallucination vs creativity (`temperature=0.2`).
- **Token Usage Inspection**: Reading `response.usage` (prompt tokens, completion tokens, total tokens).
- **Python Data Structures**: Dictionaries for book catalogue, order state, JSON data exchange.
- **Tool Building & Decorators**: Defining `@log_call` to log function inputs and return values.
- **Conversational Windowing**: Slicing the chat history to keep the system prompt plus the last `MAX_TURNS` interactions.
- **Multilingual Support**: Handling Telugu and English customer inquiries.
- **Graceful Error Handling**: Catching `RateLimitError` and `APIConnectionError` with polite user fallback messages.

---

## Book Catalogue & Pricing

| Book Title | Price (INR) |
| :--- | :--- |
| Python Programming | ₹550 |
| Data Structures and Algorithms | ₹650 |
| Artificial Intelligence | ₹750 |
| Machine Learning | ₹800 |
| Deep Learning | ₹900 |

---

## Required Libraries and Dependencies
- `python >= 3.10` (Python 3.12 recommended)
- `openai`
- `python-dotenv`

---

## Installation Instructions

Install dependencies using:
```bash
py -3.12 -m pip install openai python-dotenv
```
Or with your default environment:
```bash
pip install openai python-dotenv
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
py -3.12 Day-2/task.py
```
Or with python:
```bash
python Day-2/task.py
```

---

## Expected Output

```
============================================================
SECTION 1: Python Fundamentals - Dictionaries, JSON & Error Handling
============================================================

--- Book Catalogue & Safe Lookups ---
CATALOGUE: {'python programming': 550, 'data structures and algorithms': 650, 'artificial intelligence': 750, 'machine learning': 800, 'deep learning': 900}
CATALOGUE.get('cloud computing', 'Book not found') -> 'Book not found in catalogue'
Sample Order: {'name': 'Ravi', 'book': 'python programming', 'qty': 2, 'edition': 'paperback'}
Calculated Total for 2x 'python programming': Rs 1100

--- JSON Serialization / Deserialization ---
Serialized JSON string (json.dumps): {"name": "Ravi", "book": "python programming", "qty": 2, "edition": "paperback"}
Deserialized dict (json.loads): {'name': 'Ravi', 'book': 'python programming', 'qty': 2, 'edition': 'paperback'}

--- get_book_price() Function ---
get_book_price_basic('deep learning', 2)         -> Rs 1800
get_book_price_basic('Python Programming')       -> Rs 550

--- Exception Handling (try / except) ---
Caught expected exception: name 'b' is not defined ('b' is not defined)

============================================================
SECTION 2: OpenAI Client via Groq Endpoint
============================================================

--- 1. Persona Prompt: Enthusiastic Librarian ---
Librarian Response:
...

--- 2. Domain Assistant: PageTurner Online Bookstore ---
Assistant Response:
We provide standard delivery in 2-3 business days, so we cannot deliver today evening. We have Deep Learning for Rs 900. Would you like to place an order?

Usage Stats:
CompletionUsage(...)

============================================================
SECTION 3: Conversational Chatbot with History & Error Handling
============================================================
Testing decorated get_book_price tool:
   [log] get_book_price('python programming', 2) -> 1100
   [log] get_book_price('deep learning', 1) -> 900

Running simulated multi-turn conversation (Non-interactive mode):
You: What technical books do you have in stock?
Bot: We have Python Programming (Rs 550), Data Structures and Algorithms (Rs 650), Artificial Intelligence (Rs 750), Machine Learning (Rs 800), and Deep Learning (Rs 900).
You: How much for 2 copies of Python Programming?
Bot: Two copies of Python Programming cost Rs 1,100 (Rs 550 each).
You: quit
Bot: Thank you for visiting PageTurner Books!

============================================================
Day 2 tasks completed successfully.
============================================================
```
