import os
import random
from typing import TypedDict, Literal
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

load_dotenv()

# ==============================================================================
# Concept 8: Error Handling & Retry Patterns in LangGraph
#
# Real agents fail. APIs time out, LLMs return garbage, tools raise exceptions.
# This file covers three patterns for handling failures gracefully:
#
#   1. Try/Except inside a node — catch errors locally, record them in state.
#   2. Conditional routing on error — route to a "fix" node instead of crashing.
#   3. Retry with max attempts — loop back and retry, but cap the loop.
# ==============================================================================

llm = ChatOpenAI(model="gpt-4o", temperature=0)


# ==============================================================================
# PATTERN 1: Try/Except inside a node
# The node catches its own errors and records them in state.
# The rest of the graph sees a clean state and can decide what to do.
# ==============================================================================

class SafeState(TypedDict):
    query: str
    result: str
    error: str

def flaky_api_node(state: SafeState):
    print("  [Node] Calling a flaky external API...")
    try:
        # Simulate a failure 50% of the time
        if random.random() < 0.5:
            raise ConnectionError("API timeout: service unavailable.")
        return {"result": f"API result for: {state['query']}", "error": ""}
    except Exception as e:
        # Record the error in state instead of crashing the whole graph
        print(f"  [Node] Caught error: {e}")
        return {"result": "", "error": str(e)}

def handle_error_node(state: SafeState):
    print(f"  [Error Handler] Gracefully handling: {state['error']}")
    return {"result": "Fallback: using cached data instead."}

def success_node(state: SafeState):
    print(f"  [Success] Got result: {state['result']}")
    return state

def route_on_error(state: SafeState) -> Literal["handle_error", "success"]:
    if state["error"]:
        return "handle_error"
    return "success"

def build_safe_graph():
    workflow = StateGraph(SafeState)
    workflow.add_node("api_call", flaky_api_node)
    workflow.add_node("handle_error", handle_error_node)
    workflow.add_node("success", success_node)

    workflow.set_entry_point("api_call")
    workflow.add_conditional_edges("api_call", route_on_error)
    workflow.add_edge("handle_error", END)
    workflow.add_edge("success", END)

    return workflow.compile()


# ==============================================================================
# PATTERN 2: Retry with max attempts
# The graph loops back on failure but caps retries to avoid infinite loops.
# This mirrors real-world API retry logic (e.g., exponential backoff).
# ==============================================================================

class RetryState(TypedDict):
    task: str
    result: str
    attempts: int
    last_error: str

MAX_RETRIES = 3

def unreliable_task_node(state: RetryState):
    attempt = state.get("attempts", 0) + 1
    print(f"  [Node] Attempt #{attempt} — running unreliable task...")
    try:
        # Fails on first two attempts, succeeds on the third
        if attempt < 3:
            raise ValueError(f"Transient failure on attempt {attempt}.")
        return {"result": "Task completed successfully!", "attempts": attempt, "last_error": ""}
    except Exception as e:
        print(f"  [Node] Failed: {e}")
        return {"result": "", "attempts": attempt, "last_error": str(e)}

def route_retry(state: RetryState) -> Literal["retry", "give_up", "done"]:
    if state["result"]:
        return "done"
    if state["attempts"] >= MAX_RETRIES:
        print(f"  [Router] Max retries ({MAX_RETRIES}) reached. Giving up.")
        return "give_up"
    print(f"  [Router] Retrying... ({state['attempts']}/{MAX_RETRIES})")
    return "retry"

def give_up_node(state: RetryState):
    print(f"  [Give Up] Could not complete task after {state['attempts']} attempts.")
    print(f"  Last error: {state['last_error']}")
    return {"result": "FAILED after max retries."}

def done_node(state: RetryState):
    print(f"  [Done] {state['result']}")
    return state

def build_retry_graph():
    workflow = StateGraph(RetryState)

    workflow.add_node("task", unreliable_task_node)
    workflow.add_node("give_up", give_up_node)
    workflow.add_node("done", done_node)

    workflow.set_entry_point("task")

    # The conditional router fans out to 3 different destinations
    workflow.add_conditional_edges(
        "task",
        route_retry,
        {
            "retry": "task",      # Loop back to retry
            "give_up": "give_up", # Too many failures
            "done": "done",       # Success
        }
    )
    workflow.add_edge("give_up", END)
    workflow.add_edge("done", END)

    return workflow.compile()


# ==============================================================================
# RUNNING BOTH PATTERNS
# ==============================================================================
if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("Please set OPENAI_API_KEY in .env file.")
        exit(1)

    print("\n" + "="*60)
    print("PATTERN 1: Try/Except + Conditional Error Routing")
    print("="*60)
    safe_graph = build_safe_graph()
    # Run a few times to see both the success and error path
    for i in range(3):
        print(f"\n--- Run {i+1} ---")
        safe_graph.invoke({"query": "sales data for Q1", "result": "", "error": ""})

    print("\n\n" + "="*60)
    print("PATTERN 2: Retry with Max Attempts")
    print("="*60)
    retry_graph = build_retry_graph()
    retry_graph.invoke({"task": "generate monthly report", "result": "", "attempts": 0, "last_error": ""})
