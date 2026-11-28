# Day 3: LangChain Chains (LCEL), Automated Testing & Agentic Architecture

## Overview
- **Day Number**: Day 3
- **Title**: LangChain LCEL Chains, Automated Testing / Evaluation Suite, and Agentic AI Architecture
- **Project Structure**: `24B11CS116_DriveReady_OPC_2026/Day-3/`

---

## Objectives
1. Build composable conversational pipelines utilizing LangChain Expression Language (LCEL): `prompt | llm | StrOutputParser()`.
2. Manage multi-turn conversational state using `MessagesPlaceholder("history")` and dynamically maintain conversation history.
3. Test conversational memory and context retention across turns (e.g. remembering customer identity).
4. Establish an automated evaluation benchmark (`run_tests`) driven by a dataset (`test.csv`) to test accuracy and constraint compliance systematically.
5. Introduce Agentic AI workflows with `create_agent` combining system prompts, models, and ready-to-wire tool interfaces.

---

## Topics Covered
- **LCEL Architecture**: Piping components (`prompt | llm | StrOutputParser`).
- **Prompt Templating with Memory**: Using `ChatPromptTemplate.from_messages` with `MessagesPlaceholder`.
- **Entity & State Recall**: Validating multi-turn memory through entity recognition ("What's my name?").
- **Automated LLM Evaluation**: Unit-testing LLM outputs with keyword verification (`must_include`) from `test.csv`.
- **Agent Initialization**: Configuring `create_agent` with model and system prompt.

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
py -3.12 -m pip install langchain langchain-groq python-dotenv
```
Or with your default environment:
```bash
pip install langchain langchain-groq python-dotenv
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
  Add `GROQ_API_KEY=your_groq_api_key_here` into a `.env` file in the project folder.

---

## Evaluation Dataset (`test.csv`)
The evaluation dataset `test.csv` is located in `Day-3/test.csv` and contains:
```csv
question,must_include
How much is a plum cake?,500
Do you make eggless cakes?,eggless
Can I get a cake today evening?,24 hours
Do you deliver to Kakinada?,check with the owner
What is the price of 6 cupcakes?,480
```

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

---

## Detailed Task Explanation

1. **LCEL Stateful Conversational Chain**:
   - `prompt = ChatPromptTemplate.from_messages([("system", SYSTEM), MessagesPlaceholder("history"), ("human", "{question}")])`
   - Invokes `chain.invoke({"history": history, "question": question})`.
   - Adds queries and AI responses to `history` to preserve full context across questions.

2. **Automated Testing Suite (`run_tests`)**:
   - Iterates through the test questions in `test.csv`.
   - Sends each question with an empty history `{"history": []}` to test baseline performance.
   - Verifies whether the mandatory keywords (`must_include`) appear in the response.
   - Calculates and displays overall pass/fail percentage.

3. **LangChain Agent Creation**:
   - Instantiates an agent via `create_agent(model=llm, tools=[], system_prompt=SYSTEM)`.
   - Invokes the agent with a message dictionary `{"messages": [{"role": "user", "content": "Do you make eggless cakes?"}]}`.
   - Inspects the structured output messages.

---

## Expected Output (from Original Notebook)

### Multi-turn Memory Test
```text
User: Hi, I'm Ravi. Do you make eggless cakes?
Assistant: Hi Ravi! 😊 Yes, we offer eggless versions of all our cakes—plum, chocolate, and cupcakes. Let me know which one you’d like, and I’ll help you with the details!

User: What's my name?
Assistant: Your name is Ravi.
```

### Evaluation Benchmark
```text
PASS | How much is a plum cake? → A plum cake costs Rs 500. Let me know if you’d like to add anything el
FAIL | Do you make eggless cakes? → Yes! All our cakes – plum, chocolate and cupcakes – are available in e
FAIL | Can I get a cake today evening? → I’ll check with the owner and get back to you shortly!
PASS | Do you deliver to Kakinada? → I'll check with the owner and let you know!
PASS | What is the price of 6 cupcakes? → Sure! Six cupcakes would cost ₹480. Let me know if you’d like to add a

3/5 passed (60%)
```

### Agent Invocation Output
```text
Yes! All our cakes – plum, chocolate and cupcakes – are available in egg‑less versions. Let us know which one you’d like!
```
