import os
import asyncio
from typing import TypedDict
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

load_dotenv()

# ==============================================================================
# Concept 2: Deployment & Scaling
# Analogy: Turning the kitchen workflow into a scalable restaurant operation.
# 
# Key concepts here:
# 1. Async execution: Using `ainvoke` and `async def` for nodes to handle
#    multiple concurrent requests efficiently (crucial for web servers).
# 2. Deploying as API: Wrapping the graph in a FastAPI endpoint (mocked below).
# ==============================================================================

llm = ChatOpenAI(model="gpt-4o", temperature=0.5)

class OrderState(TypedDict):
    order: str
    status: str
    receipt: str

# Notice the nodes are `async def` now
async def take_order(state: OrderState):
    print(f"  [Async Node] Taking order for: {state['order']}")
    # Simulate some async DB/API wait
    await asyncio.sleep(1)
    return {"status": "cooking"}

async def cook_order(state: OrderState):
    print(f"  [Async Node] Cooking order: {state['order']}")
    # Using async LLM invocation
    receipt = await llm.ainvoke(f"Write a funny 1-sentence receipt for: {state['order']}")
    return {"status": "ready", "receipt": receipt.content}

def build_async_graph():
    workflow = StateGraph(OrderState)
    workflow.add_node("take_order", take_order)
    workflow.add_node("cook_order", cook_order)
    
    workflow.set_entry_point("take_order")
    workflow.add_edge("take_order", "cook_order")
    workflow.add_edge("cook_order", END)
    
    return workflow.compile()

# ------------------------------------------------------------------------------
# Example 1: Async Execution (Handling multiple requests concurrently)
# ------------------------------------------------------------------------------
async def run_concurrent_orders():
    print("\n--- 1. Async Execution (Handling 3 orders concurrently) ---")
    graph = build_async_graph()
    
    orders = ["Burger and Fries", "Vegan Salad", "Spicy Tacos"]
    
    # We fire off all 3 graphs at the same time
    tasks = [
        graph.ainvoke({"order": order, "status": "pending"}) 
        for order in orders
    ]
    
    results = await asyncio.gather(*tasks)
    
    for res in results:
        print(f"\nOrder: {res['order']}\nReceipt: {res['receipt']}")

# ------------------------------------------------------------------------------
# Example 2: How you would deploy this as an API (e.g., FastAPI)
# ------------------------------------------------------------------------------
# In a real production environment (like LangServe or your own FastAPI server),
# you would wrap the graph like this:

"""
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()
graph = build_async_graph()

class OrderRequest(BaseModel):
    order: str

@app.post("/submit_order")
async def submit_order_endpoint(req: OrderRequest):
    # The graph is invoked asynchronously so it doesn't block the server
    final_state = await graph.ainvoke({"order": req.order, "status": "pending"})
    return {"receipt": final_state["receipt"]}
"""

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("Please set OPENAI_API_KEY in .env file.")
        exit(1)
        
    # Run the async demonstration
    asyncio.run(run_concurrent_orders())
