# Day 3: LangChain Chains (LCEL), Automated Testing & Agentic Architecture

## Overview
- **Day Number**: Day 3
- **Title**: LangChain LCEL Chains, Automated Testing / Evaluation Suite, and Agentic AI Architecture
- **Domain**: PageTurner Online Bookstore Management System
- **Project Structure**: `24B11CS116_DriveReady_OPC_2026/Day-3/`

---

## Objectives
1. Build composable conversational pipelines utilizing LangChain Expression Language (LCEL): `prompt | llm | StrOutputParser()`.
2. Manage multi-turn conversational state using `MessagesPlaceholder("history")` and dynamically maintain conversation history.
3. Test conversational memory and context retention across turns (remembering customer identity and book preference).
4. Establish an automated evaluation benchmark (`run_tests`) driven by a dataset (`test.csv`) to test bookstore pricing and rule compliance systematically.
5. Introduce Agentic AI workflows with `create_agent` combining system prompts, models, and ready-to-wire tool interfaces.

---

## Topics Covered
- **LCEL Architecture**: Piping components (`prompt | llm | StrOutputParser`).
- **Prompt Templating with Memory**: Using `ChatPromptTemplate.from_messages` with `MessagesPlaceholder`.
- **Entity & State Recall**: Validating multi-turn memory through entity recognition ("What's my name?").
- **Automated LLM Evaluation**: Unit-testing LLM outputs with keyword verification (`must_include`) from `test.csv`.
- **Agent Initialization**: Configuring `create_agent` with model and system prompt for PageTurner Bookstore.

---

## Evaluation Benchmark Dataset (`test.csv`)

| Question | Must Include Phrase |
| :--- | :--- |
| How much is the Python Programming book? | 550 |
| Do you have Artificial Intelligence books? | Artificial Intelligence |
| Can I get same-day delivery? | days |
| Do you have quantum physics books? | check with the store manager |
| What is the total price for 2 Deep Learning books? | 1800 |

---

## Required Libraries and Dependencies
- `python >= 3.10` (Python 3.12 recommended)
- `langchain`
- `langchain-groq`
- `langchain-core`
- `python-dotenv`

---

## Installation Instructions

Install dependencies using Python 3.12:
```bash
py -3.12 -m pip install langchain langchain-groq langchain-core python-dotenv
```
Or with your default environment:
```bash
pip install langchain langchain-groq langchain-core python-dotenv
```

---

## Environment Setup & API Key Configuration
Configure your Groq API key:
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
py -3.12 Day-3/task.py
```
Or with python:
```bash
python Day-3/task.py
```

---

## Expected Output

```
============================================================
SECTION 1: LCEL Chain with ChatPromptTemplate & Memory
============================================================

--- Multi-turn Memory Test ---
User: Hi, I'm Ravi. Do you have Python Programming in stock?
Assistant: Hello Ravi! Yes, we have Python Programming in stock for Rs 550. Standard delivery takes 2-3 days, and it includes a free bookmark!

User: What's my name, and how much is that book?
Assistant: Your name is Ravi, and Python Programming is Rs 550.

--- Stored Conversation History ---
[human]: Hi, I'm Ravi. Do you have Python Programming in stock?
[ai]: Hello Ravi! Yes, we have Python Programming in stock for Rs 550...
[human]: What's my name, and how much is that book?
[ai]: Your name is Ravi, and Python Programming is Rs 550.

============================================================
SECTION 2: Automated Testing / Evaluation Suite
============================================================
Running evaluation benchmark from '...\Day-3\test.csv'...
PASS | How much is the Python Programming book? -> Python Programming costs Rs 550...
PASS | Do you have Artificial Intelligence books? -> Yes, we stock Artificial Intelligence for Rs 750...
PASS | Can I get same-day delivery? -> We offer standard delivery in 2-3 days...
PASS | Do you have quantum physics books? -> I'll check with the store manager regarding quantum physics...
PASS | What is the total price for 2 Deep Learning books? -> Two copies of Deep Learning cost Rs 1800 (Rs 900 each)...

Result: 5/5 passed (100%)

============================================================
SECTION 3: Agent Creation with LangChain
============================================================
Creating LangChain agent for PageTurner Bookstore (tools=[])...

Agent Query: 'Do you have books on Machine Learning?'
Agent Response:
Yes, we have Machine Learning in stock for Rs 800. Delivery takes 2-3 days with a free bookmark included.

============================================================
Day 3 tasks completed successfully.
============================================================
```
