# Day 4: Agentic Tools, Pydantic Structured Output & Bookstore Order Logging

## Overview
- **Day Number**: Day 4
- **Title**: Agentic Tools, Pydantic Validation, and External Order Logging (Google Sheets & Local CSV)
- **Domain**: PageTurner Online Bookstore Management System
- **Project Structure**: `24B11CS116_DriveReady_OPC_2026/Day-4/`

---

## Objectives
1. Build reusable LangChain tools using the `@tool` decorator with full type hints and docstrings.
2. Integrate Pydantic (`BaseModel`, `Field`, `Literal`) to enforce strict data contracts and validation constraints on book orders before performing persistence actions.
3. Configure external system side-effects via book order logging into Google Sheets (`gspread`) with seamless fallback to local CSV storage (`orders_sheet.csv`) for standalone execution.
4. Construct an autonomous function-calling agent using LangChain's `create_agent` parameterized with tools and a bookstore system prompt.
5. Maintain multi-turn conversational memory across invocations and inspect execution traces using `m.pretty_print()`.

---

## Topics Covered
- **LangChain Tool Creation**: Using `@tool` with type-annotated arguments and docstrings for automatic schema generation.
- **Dynamic Calculation & Lookup Tools**:
  - `get_book_price`: Computes total cost dynamically based on book title and quantity.
  - `is_open`: Looks up weekly bookstore operating hours.
- **Data Validation with Pydantic**:
  - `BookOrder` schema validating customer name, allowed book titles (`Literal`), minimum quantity (`ge=1`), delivery address, and edition preference (`hardcover`).
- **External Integration & Order Logging**:
  - `log_order` tool validating order data and appending records to Google Sheets (`ws.append_row`) or local CSV (`orders_sheet.csv`).
- **Agent Initialization**:
  - Using `create_agent(model=llm, tools=[...], system_prompt=SYSTEM)`.
- **Multi-Turn Conversational Memory**:
  - Appending user and AI messages dynamically to `history` across turns.
- **Execution Inspection**:
  - Printing full conversation turns and internal tool calls via `pretty_print()`.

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
- `langchain`
- `langchain-groq`
- `langchain-core`
- `pydantic`
- `gspread`
- `google-auth`
- `python-dotenv`

---

## Installation Instructions

Install all required dependencies using Python 3.12:
```bash
py -3.12 -m pip install langchain langchain-groq langchain-core pydantic gspread google-auth python-dotenv
```
Or with your default environment:
```bash
pip install langchain langchain-groq langchain-core pydantic gspread google-auth python-dotenv
```

---

## Environment Setup & API Key Configuration

1. **Groq API Key**:
   - Set in `.env`:
     ```env
     GROQ_API_KEY=your_groq_api_key_here
     ```
   - Or in PowerShell:
     ```powershell
     $env:GROQ_API_KEY="your_groq_api_key_here"
     ```

2. **Google Sheets Integration (Optional)**:
   - For live Google Sheets logging, place your Google Cloud Service Account JSON key as `service_account.json` in the project root or set `GOOGLE_APPLICATION_CREDENTIALS`.
   - If no credentials file is present, the script automatically logs orders locally to `Day-4/orders_sheet.csv`.

---

## Execution Command

Run the script from the project root:
```bash
py -3.12 Day-4/task.py
```
Or with python:
```bash
python Day-4/task.py
```

---

## Implementation Details

### 1. Tool Definitions (`@tool`)
- `get_book_price(book: str, qty: int = 1)`:
  Validates if the requested title is in `CATALOGUE`. If valid, returns total price: `2 x deep learning = Rs 1800`.
- `is_open(day: str)`:
  Checks `HOURS` dictionary for bookstore operating hours.
- `log_order(name: str, book: str, qty: int, delivery_address: str, hardcover: bool)`:
  Instantiates the Pydantic `BookOrder` model to validate parameters. On success, writes row `[name, book, qty, address, hardcover, total]` to the active sheet and returns confirmation.

### 2. Conversational Agent
- Created via `create_agent(model=llm, tools=[get_book_price, is_open, log_order], system_prompt=SYSTEM)`.
- System prompt instructs the agent to always use tools for book prices and store hours, collect all required order fields before saving, and read back order details with the total.

---

## Expected Output

```
============================================================
DAY 4: Agentic Tools, Pydantic Schema & Order Logging
============================================================
[Storage] Order logging initialized via local CSV: ...\Day-4\orders_sheet.csv

--- Initializing ChatGroq (openai/gpt-oss-20b) ---
Registered tools: ['get_book_price', 'is_open', 'log_order']
[Agent Ready] Successfully compiled LangChain tool agent.

--------------------------------------------------
Customer: Are you open on Sunday? How much are 2 copies of Deep Learning?
Assistant: Yes, we are open on Sunday from 11 am to 5 pm. Two copies of Deep Learning cost Rs 1,800. Would you like to place an order?

--------------------------------------------------
Customer: I'm Ravi. Please order 2 hardcover copies of Deep Learning to Hyderabad.
  [Storage] Appended row to orders_sheet.csv: ['Ravi', 'deep learning', 2, 'Hyderabad', 'yes', 1800]
Assistant: Your order for 2 hardcover copies of Deep Learning to Hyderabad is confirmed for Ravi! Total comes to Rs 1,800. Thank you for choosing PageTurner Books!

============================================================
CONVERSATION EXECUTION TRACE (pretty_print)
============================================================
================================ Human Message =================================
Are you open on Sunday? How much are 2 copies of Deep Learning?
================================== Ai Message ==================================
Tool Calls:
  is_open (call_...)
   Args:
     day: sunday
  get_book_price (call_...)
   Args:
     book: deep learning
     qty: 2
...
============================================================
Day 4 tasks completed successfully.
============================================================
```
