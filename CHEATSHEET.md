# LangChain & LangGraph Fundamentals Cheat Sheet

It is completely normal to feel like you're forgetting syntax when AI assistants are doing the heavy lifting! To build a strong mental model, stop trying to memorize *every* parameter and instead focus on the **Core Concepts** and the **Vocabulary**.

## 🧠 The Mental Model
*   **LangChain** is the **Worker**. It standardizes how you talk to an LLM, format its prompts, give it tools, and parse its outputs.
*   **LangGraph** is the **Manager**. It routes work between different workers, handles loops (like retrying if an error occurs), and remembers the history (State).

---

## 🔗 LangChain Core (The Building Blocks)

Think of LangChain as a pipeline: **Input -> Prompt -> LLM -> Parser -> Output**

### 1. Models (The Brain)
*   **Packages**: `langchain_openai`, `langchain_anthropic`
*   **Classes to remember**: `ChatOpenAI`, `ChatAnthropic`. 
*   *Tip:* Always use the `Chat*` models (not the legacy LLM ones). They expect a list of messages (System, Human, AI).

### 2. Prompts (The Instructions)
*   **Package**: `langchain_core.prompts`
*   **Classes to remember**: `ChatPromptTemplate`.
*   *Usage:* `ChatPromptTemplate.from_messages([("system", "You are a helpful bot."), ("user", "{input}")])`

### 3. Output Parsers (The Translators)
*   **Package**: `langchain_core.output_parsers`
*   **Classes to remember**: `StrOutputParser`.
*   *Usage:* Converts the bulky LLM message object into a clean Python string.
*   *Tip:* For structured JSON outputs, you rarely use parsers anymore; instead, use `.with_structured_output(PydanticModel)` directly on your model object.

### 4. LCEL (LangChain Expression Language)
The "Pipe" operator (`|`). It ties everything together into a `Runnable`.
```python
chain = prompt | model | parser
result = chain.invoke({"input": "Hello"})
```

---

## 🕸️ LangGraph Core (The Control Flow)

LangGraph is a State Machine. You define a **State**, and **Nodes** (Python functions) modify that state.

### 1. The State (The Global Memory)
*   **`TypedDict`** or **`Pydantic BaseModel`**: You define what data moves through the graph.
*   *Mental Rule:* Every node receives this exact state as input. Whatever dictionary the node *returns* gets merged into this state.

```python
from typing import TypedDict

class GraphState(TypedDict):
    user_input: str
    llm_response: str
    error_count: int
```

### 2. The Core Classes & Constants
*   **`StateGraph(GraphState)`**: The blank canvas you start with.
*   **`START`** and **`END`**: Special nodes you import from `langgraph.graph`.

### 3. The 3 Core Functions to Memorize
When you build a graph, you only use these three builder functions on your `StateGraph` object:

1.  **`graph.add_node("node_name", python_function)`**
    *   Adds a worker to the graph. The `python_function` takes `state` as an argument and returns a dict with updates.
2.  **`graph.add_edge("node_a", "node_b")`**
    *   A straight line. After "node_a" finishes, ALWAYS go to "node_b".
3.  **`graph.add_conditional_edges("node_a", routing_function)`**
    *   A fork in the road. The `routing_function` looks at the state and returns the name of the next node to go to (e.g., if there's an error, return `"fix_error_node"`, else return `END`).

### 4. Compiling & Running
```python
app = graph.compile() # Turns your blueprint into a runnable app
final_state = app.invoke({"user_input": "Start cooking!"}) # Runs it
```

### 5. Async Execution (Crucial for Web Servers)
When putting LangGraph into production (like a FastAPI or Streamlit app with multiple users), you **must** use asynchronous execution. 

*   **Synchronous (`invoke`, `def`)**: The app handles one user at a time. If user A asks a question, the whole server freezes for 3 seconds waiting for OpenAI to respond before it even looks at user B's question. 100 users = 300 seconds of waiting.
*   **Asynchronous (`ainvoke`, `async def`)**: The app multitasks. When user A's request goes to OpenAI, the server says *"I'll await the response"* and immediately starts processing user B's question. 100 users = processed concurrently in ~3 seconds.

**How to use it:**
1.  Make your node functions `async def`.
2.  Use the `a` version of LangChain methods inside the node (e.g., `await llm.ainvoke(...)`).
3.  Run the graph with `await app.ainvoke(...)`.

---

## 🤖 What is an "Agent" in LangGraph?

In LangGraph, an **Agent** is not a magic black box or a special class you import. It is literally just a **cyclic graph (a loop)** that you build yourself.

### The Anatomy of a standard LangGraph Agent
It usually consists of exactly two nodes connected in a loop:

1.  **Node 1 (The Brain / LLM):** Looks at the user's request. It either outputs a final answer, OR it outputs a request to use a tool.
2.  **Node 2 (The Hands / Tool Executor):** A function that takes the LLM's tool request, runs the Python code (e.g., searches Wikipedia), and outputs the result.

**The Routing (Conditional Edges):**
*   **Brain -> Fork in the road:** Did the Brain ask to use a tool?
    *   *Yes:* Route to the **Hands** (Tool node).
    *   *No:* Route to **END** (It has the final answer).
*   **Hands -> Brain:** After the tool runs, the graph ALWAYS routes straight back to the **Brain** so it can read the new data and decide what to do next.

*Why is this better than old LangChain?* Because you own the flowchart! If your agent gets stuck in an infinite loop, you can easily add a conditional edge rule: *"If the loop happens more than 3 times, route to a Human-Help node instead."*

---

## 💡 How to actually remember this stuff?

1.  **Draw it first:** NEVER start coding a LangGraph without drawing boxes and arrows on a piece of paper or Excalidraw. If you can't draw the flowchart visually, you can't code it.
2.  **Write the State First:** Before writing any LLM calls, define your `TypedDict` state. Ask yourself: *"What data needs to survive from the beginning of the graph to the end?"*
3.  **Take back control of the Flow:** Let me (the AI) write the complex Pydantic models, the ugly regex, or the specific API tool calls. But **YOU** should type out the `add_node` and `add_edge` lines. Typing out the structure manually builds muscle memory for the architecture.
4.  **A node is just a function:** Don't get intimidated by "Nodes". A node is literally just a plain Python function that takes a dictionary and returns a dictionary. You can test them completely independently of the graph.
