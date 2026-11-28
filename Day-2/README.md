# Day 2: OpenAI Client with Groq, Python Tooling, Error Handling & Conversational AI

## Overview
- **Day Number**: Day 2
- **Title**: OpenAI SDK with Groq, Tooling, Error Handling, and Resilient Conversational Bot
- **Project Structure**: `24B11CS116_DriveReady_OPC_2026/Day-2/`

---

## Objectives
1. Connect the standard `openai` Python SDK to Groq's high-speed inference endpoints using `base_url="https://api.groq.com/openai/v1"`.
2. Master Python fundamentals necessary for building agents: dictionary lookups, safe querying with `.get()`, JSON serialization/deserialization, and custom function tooling (`get_price`).
3. Implement Python exception handling (`try / except`) and custom decorators (`@log_call`) for tool instrumentation.
4. Construct a multi-turn conversational chatbot with a rolling history window (`MAX_TURNS`), multilingual capability (English & Telugu), and robust handling of network/rate-limiting errors (`RateLimitError`, `APIConnectionError`).

---

## Topics Covered
- **OpenAI Compatible Client**: Using `OpenAI` client pointing to Groq.
- **System Prompts & Temperature**: Controlling hallucination vs creativity (`temperature=0.2`).
- **Token Usage Inspection**: Reading `response.usage` (prompt tokens, completion tokens, reasoning tokens).
- **Python Data Structures**: Dictionaries for menus, order state, JSON data exchange.
- **Tool Building & Decorators**: Defining `@log_call` to log function inputs and return values.
- **Conversational Windowing**: Slicing the chat history to keep the system prompt plus the last `MAX_TURNS` interactions.
- **Multilingual Support**: Handling Telugu and English customer inquiries.
- **Graceful Error Handling**: Catching `RateLimitError` and `APIConnectionError` with polite user fallback messages.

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
  Add `GROQ_API_KEY=your_groq_api_key_here` to a `.env` file in the project folder.

---

## How to Execute

Run the script:
```bash
py -3.12 task.py
```
Or:
```bash
python task.py
```

*Note: In an interactive terminal, the script will prompt you with `You:` to chat live. If run without a terminal (e.g. piped or automated script), it automatically executes the notebook's sample conversation turns.*

---

## Detailed Task Explanation

1. **Python Tooling Fundamentals**:
   - `MENU` dictionary mapping bakery goods to unit prices in INR.
   - Safe `.get()` access demonstrating fallback when an item like `"donut"` is queried.
   - JSON serialization (`json.dumps`) and deserialization (`json.loads`) of structured order records.
   - `get_price(item, qty)` function performing input sanitization (`.lower().strip()`).
   - Exception handling demonstration catching undefined variables safely.

2. **OpenAI SDK with Groq Endpoint**:
   - Authenticates using `GROQ_API_KEY`.
   - Queries `openai/gpt-oss-120b` with a humorous joker persona.
   - Queries with the strict Sweet Crumbs Bakery system prompt and inspects token consumption (`response.usage`).

3. **Tool Decorator & Execution Logging**:
   - Defines `@log_call` using `functools.wraps` to trace tool calls and return values.

4. **Multi-turn Conversational Loop**:
   - Maintains a list of message dictionaries `[{"role": ..., "content": ...}]`.
   - Implements a window of `MAX_TURNS = 8` to avoid overflowing the context window.
   - Catches rate limit and connection errors, providing user-friendly fallback responses.

---

## Expected Output (from Original Notebook)

### Joke Persona
```text
Why did the scarecrow become a stand‑up comedian?
Because he was outstanding in his field… and finally got a *crow*d of laughs! 😄
```

### Domain Assistant Response
```text
We need at least 24 hours’ notice for any cake, so we can’t prepare an eggless cake for this evening. Let us know your preferred flavor and we’ll have it ready for you tomorrow!
```

### Multilingual Chat (Telugu & English)
```text
You: what are the languages your are aware of
Bot: We understand and can reply in many languages—English, Telugu, Hindi, Spanish, French, German, Mandarin, and more. Let us know your preferred language, and we’ll chat with you in it!
You: cupcakes unnaya
Bot: అవును, మాకు కప్‌కేక్స్ ఉన్నాయి—ప్రతి ఒక్కటి ₹80. అన్ని కేక్‌లలా ఎగ్‌లెస్ వేరియంట్ కూడా అందుబాటులో ఉంది. దయచేసి 24 గంటల ముందుగా ఆర్డర్ ఇవ్వండి. మీరు ఏ రుచి లేదా పరిమాణం కావాలో చెప్పండి!
You: quit
Bot: Thank you for visiting Sweet Crumbs!
```
