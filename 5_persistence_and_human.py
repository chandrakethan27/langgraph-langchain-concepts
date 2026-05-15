import os
from typing import TypedDict
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage

# LangGraph imports for Persistence and Human-in-the-loop
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

# ==============================================================================
# Summary Concepts: Persistence & Human-in-the-Loop
# 
# 1. Persistence (Long Memory): Using `MemorySaver` checkpointer so the graph 
#    remembers past interactions within a specific "thread".
# 2. Human-in-the-Loop (Control): Pausing the graph to get human approval 
#    before executing a sensitive action.
# ==============================================================================

llm = ChatOpenAI(model="gpt-4o", temperature=0)

class ApprovalState(TypedDict):
    draft_email: str
    approved: bool

# Node 1: Draft the email
def draft_node(state: ApprovalState):
    print("  [Agent] Drafting the email...")
    return {"draft_email": "Subject: Important Update\n\nHello Team, we are deploying today at 5 PM.", "approved": False}

# Node 2: Send the email (Requires approval!)
def send_node(state: ApprovalState):
    if state["approved"]:
        print(f"  [Agent] EMAILING SENT:\n{state['draft_email']}")
    else:
        print("  [Agent] Email was NOT sent because it was not approved.")
    return state

def build_human_in_loop_graph():
    workflow = StateGraph(ApprovalState)
    
    workflow.add_node("draft", draft_node)
    workflow.add_node("send", send_node)
    
    workflow.set_entry_point("draft")
    workflow.add_edge("draft", "send")
    workflow.add_edge("send", END)
    
    # 1. PERSISTENCE: We use MemorySaver to save the state between runs.
    memory = MemorySaver()
    
    # 2. HUMAN-IN-THE-LOOP: We tell the graph to INTERRUPT before the "send" node.
    return workflow.compile(
        checkpointer=memory,
        interrupt_before=["send"]
    )

def run_demo():
    print("\n=== Running Human-in-the-Loop & Persistence Demo ===")
    graph = build_human_in_loop_graph()
    
    # We must provide a thread_id so the checkpointer knows which memory to load.
    config = {"configurable": {"thread_id": "demo_thread_1"}}
    
    print("\n--- PHASE 1: Running the graph (It will pause before sending) ---")
    initial_state = {"draft_email": "", "approved": False}
    
    # The graph runs 'draft', then hits 'interrupt_before=["send"]' and returns.
    graph.invoke(initial_state, config=config)
    
    # Let's check the state stored in memory
    saved_state = graph.get_state(config)
    print("\n[Human] Looking at the paused state...")
    print(f"Drafted Email:\n{saved_state.values['draft_email']}")
    print(f"Next node to execute: {saved_state.next}")
    
    print("\n--- PHASE 2: Human Approves & Resumes ---")
    # The human edits the state to approve it
    graph.update_state(config, {"approved": True})
    
    # We resume the graph by invoking it with None. It picks up exactly where it left off!
    graph.invoke(None, config=config)

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("Please set OPENAI_API_KEY in .env file.")
        exit(1)
        
    run_demo()
