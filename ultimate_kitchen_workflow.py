import os
import time
from typing import TypedDict, Literal, Annotated
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel, Field

load_dotenv()

# ==============================================================================
# THE ULTIMATE KITCHEN WORKFLOW 
# This script combines EVERY concept from Tweets 2-10 into a single workflow.
# ==============================================================================

llm = ChatOpenAI(model="gpt-4o", temperature=0.7)

# --- 1. STATE & PERSISTENCE (Tweet 3 & Tweet 10) ---
# "Saving the current recipe progress so you can resume later"
class KitchenState(TypedDict):
    order: str
    dish_status: str
    taste_score: int
    iterations: int
    feedback: str
    messages: Annotated[list[BaseMessage], add_messages]
    next_action: str

# --- 2. SPECIALIZED NODES / AGENTS (Tweet 2 & Tweet 10) ---
# "Individual cooking stations connected by order tickets"
# "Multiple specialized kitchens collaborating"

def chef_agent(state: KitchenState):
    print("  [Chef Node] Cooking the dish...")
    # Chef cooks or re-cooks based on feedback
    prompt = f"Cook a delicious description of: {state['order']}."
    if state.get("feedback"):
        prompt += f" Make sure to fix this: {state['feedback']}"
    
    dish = llm.invoke(prompt).content
    return {
        "dish_status": dish, 
        "iterations": state.get("iterations", 0) + 1,
        "messages": [AIMessage(content=f"Chef prepared: {dish}", name="chef")]
    }

class TasteTest(BaseModel):
    score: int = Field(description="Score from 1 to 10")
    feedback: str = Field(description="Feedback on how to improve if score is less than 8")

def taster_agent(state: KitchenState):
    print("  [Taster Node] Tasting the dish...")
    prompt = f"Taste this dish description: {state['dish_status']}. Rate it out of 10. If it's less than 8, give feedback."
    
    taster_llm = llm.with_structured_output(TasteTest)
    evaluation = taster_llm.invoke(prompt)
    
    return {
        "taste_score": evaluation.score,
        "feedback": evaluation.feedback,
        "messages": [AIMessage(content=f"Taster scored {evaluation.score}. Feedback: {evaluation.feedback}", name="taster")]
    }

def waiter_agent(state: KitchenState):
    print("  [Waiter Node] Serving the final dish to the customer!")
    return {
        "messages": [AIMessage(content="Enjoy your meal!", name="waiter")]
    }

# --- 3. SUPERVISOR & CONDITIONAL ROUTING (Tweet 4 & Tweet 10) ---
# "Chef deciding next step based on taste test results"
def supervisor_router(state: KitchenState) -> Literal["chef", "taster", "waiter", "head_chef_approval"]:
    # TWEET 5: CYCLES & REFLECTION (Chef tasting -> adjusting -> re-tasting)
    if not state.get("dish_status"):
        return "chef"
        
    if not state.get("taste_score"):
        return "taster"
        
    if state["taste_score"] < 8 and state["iterations"] < 3:
        print("  [Router] Dish needs work! Sending back to Chef (Cycle/Reflection)")
        return "chef"
        
    # TWEET 6: HUMAN-IN-THE-LOOP (Chef pausing to ask head chef for feedback)
    print("  [Router] Dish tastes good! Routing to Head Chef for final approval.")
    return "head_chef_approval"

# A dummy node for the human interruption
def head_chef_approval(state: KitchenState):
    print("  [Head Chef Node] Approval granted! Passing to waiter.")
    return state

# --- 4. BUILD THE GRAPH (Tweet 7: LangGraph vs LangChain) ---
# "Full professional kitchen workflow"
def build_kitchen_graph():
    workflow = StateGraph(KitchenState)
    
    workflow.add_node("chef", chef_agent)
    workflow.add_node("taster", taster_agent)
    workflow.add_node("head_chef_approval", head_chef_approval)
    workflow.add_node("waiter", waiter_agent)
    
    workflow.set_entry_point("chef")
    
    # Conditional Routing (Tweet 4)
    workflow.add_edge("chef", "taster")
    workflow.add_conditional_edges("taster", supervisor_router)
    
    # After head chef approves, the waiter serves it
    workflow.add_edge("head_chef_approval", "waiter")
    workflow.add_edge("waiter", END)
    
    memory = MemorySaver()
    
    # Compile with Human-in-the-Loop (Tweet 6)
    return workflow.compile(
        checkpointer=memory,
        interrupt_before=["head_chef_approval"]
    )

# --- 5. EVALUATION & TRACE LOGGING (Tweet 9) ---
# "Reviewing the full kitchen log for efficiency & quality"
def run_restaurant():
    print("\n=== WELCOME TO THE ULTIMATE LANGGRAPH RESTAURANT ===")
    graph = build_kitchen_graph()
    config = {"configurable": {"thread_id": "table_1_order"}}
    
    initial_state = {
        "order": "A perfectly grilled medium-rare steak",
        "iterations": 0,
        "taste_score": 0,
        "dish_status": "",
        "feedback": ""
    }
    
    start_time = time.time()
    
    # Run until it hits the Human-in-the-Loop interrupt
    print("\n--- Phase 1: Cooking & Tasting ---")
    graph.invoke(initial_state, config=config)
    
    # TWEET 6: Human-in-the-Loop intervention
    paused_state = graph.get_state(config)
    print("\n[SYSTEM] Graph execution PAUSED for Human-in-the-Loop.")
    print(f"Current Dish: {paused_state.values['dish_status']}")
    print("Human Head Chef approves the dish. Resuming...")
    
    # Resume the graph
    print("\n--- Phase 2: Final Service ---")
    final_state = graph.invoke(None, config=config)
    
    # TWEET 9: Evaluation Metrics
    duration = time.time() - start_time
    print("\n=== KITCHEN LOG EVALUATION ===")
    print(f"Time Taken to Cook: {duration:.2f} seconds")
    print(f"Kitchen Cycles (Iterations): {final_state['iterations']}")
    print(f"Final Taste Score: {final_state['taste_score']}/10")
    print("==================================\n")

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("Please set OPENAI_API_KEY in .env file.")
        exit(1)
        
    run_restaurant()
