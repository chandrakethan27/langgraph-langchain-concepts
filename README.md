# LangChain & LangGraph — Conceptual Learning Repository

A progressive series of Python scripts that explain **LangChain** and **LangGraph** from first principles using simple analogies and runnable examples. Every file is self-contained and heavily commented. Start from `1_` and work your way down.

---

## Prerequisites

- Python 3.10+
- An OpenAI API key

```bash
pip install langchain-openai langchain-core langgraph python-dotenv pydantic fastapi
```

Create a `.env` file in the root directory:

```env
OPENAI_API_KEY="your-key-here"
```

---

## Mental Model

| Concept | Analogy | Framework |
|---------|---------|-----------|
| Linear pipeline | Assembly line (A → B → C) | LangChain (LCEL) |
| State machine with loops | Professional kitchen with tickets | LangGraph |
| Node | A cooking station | Python function |
| State | The order ticket passed between stations | `TypedDict` |
| Conditional edge | Chef routing to next station based on result | `add_conditional_edges` |

---

## Learning Path

### Core Modules

| File | Topic | Key Concepts |
|------|-------|--------------|
| `1_graph_vs_chain.py` | LangChain vs LangGraph | LCEL pipe operator, `StateGraph`, cycles, conditional routing |
| `2_deployment_and_scaling.py` | Async execution | `async def` nodes, `ainvoke`, `asyncio.gather`, FastAPI integration |
| `3_evaluation.py` | LLM-as-a-judge | Structured output, evaluation pipelines, scoring |
| `4_multi_agent_supervisor.py` | Supervisor architecture | Multi-agent teams, shared message state, structured routing |
| `5_persistence_and_human.py` | Memory & human approval | `MemorySaver`, `thread_id`, `interrupt_before`, `update_state` |
| `6_advanced_langgraph_patterns.py` | Advanced patterns | `@tool`, `ToolNode`, `Send` API (map-reduce), subgraphs |
| `7_streaming.py` | Streaming | `stream_mode="values"`, `stream_mode="updates"`, `astream_events` token streaming |
| `8_error_handling.py` | Errors & retries | Try/except in nodes, conditional error routing, retry loops with max attempts |

### Capstone

| File | Description |
|------|-------------|
| `ultimate_kitchen_workflow.py` | Single workflow combining state, cycles, human-in-the-loop, evaluation, and supervisor routing |

### Reference

| File | Description |
|------|-------------|
| `CHEATSHEET.md` | Quick-reference syntax, the 3 core graph functions, mental models |

---

## Key Concepts at a Glance

### LangChain (LCEL)

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

chain = prompt | llm | StrOutputParser()
result = chain.invoke({"input": "Hello"})
```

Use LCEL when the task is linear and predictable (A → B → C).

### LangGraph — The 3 Core Functions

```python
workflow = StateGraph(MyState)

workflow.add_node("node_name", python_function)         # add a worker
workflow.add_edge("node_a", "node_b")                   # always go A → B
workflow.add_conditional_edges("node_a", router_fn)     # fork based on state

app = workflow.compile()
result = app.invoke(initial_state)
```

Use LangGraph when you need **loops**, **decisions**, **parallel branches**, or **human approval**.

### When to use which

| Situation | Use |
|-----------|-----|
| Simple prompt → response | LangChain LCEL |
| Retry if output is bad | LangGraph (cycle) |
| Multiple specialized agents | LangGraph (supervisor) |
| Pause and ask a human | LangGraph (`interrupt_before`) |
| Run tasks in parallel | LangGraph (`Send` API) |
| Stream tokens to frontend | LangGraph (`astream_events`) |

---

## Running the Scripts

```bash
python 1_graph_vs_chain.py
python 2_deployment_and_scaling.py
python 3_evaluation.py
python 4_multi_agent_supervisor.py
python 5_persistence_and_human.py
python 6_advanced_langgraph_patterns.py
python 7_streaming.py
python 8_error_handling.py
python ultimate_kitchen_workflow.py
```
