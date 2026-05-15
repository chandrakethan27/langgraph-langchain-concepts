import os
from typing import TypedDict, Literal, Annotated
import operator
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from pydantic import BaseModel

load_dotenv()

# ==============================================================================
# Concept 10: Multi-Agent LangGraph (Supervisor + Specialized Agents)
# Analogy: Multiple specialized kitchens collaborating.
# 
# We will build a Supervisor that delegates tasks to:
# 1. A Researcher Agent (mocks web search)
# 2. A Calculator Agent (does math)
# ==============================================================================

llm = ChatOpenAI(model="gpt-4o", temperature=0)

# --- 1. The Shared State ---
# All agents share this state. The `messages` field accumulates the conversation.
class TeamState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    next_action: str

# --- 2. Specialized Agent 1: Researcher ---
def researcher_agent(state: TeamState):
    print("  [Researcher] Looking up information...")
    # Mocking a search
    last_msg = state["messages"][-1].content
    response = AIMessage(content=f"Research Result: I found information about '{last_msg}'. Apple's stock price today is roughly $150.")
    return {"messages": [response]}

# --- 3. Specialized Agent 2: Calculator ---
def calculator_agent(state: TeamState):
    print("  [Calculator] Performing calculations...")
    # Simple mock calculator
    response = AIMessage(content="Calculation Result: 150 * 10 = 1500.")
    return {"messages": [response]}

# --- 4. The Supervisor ---
class SupervisorDecision(BaseModel):
    next_node: Literal["researcher", "calculator", "FINISH"]
    reasoning: str

def supervisor_agent(state: TeamState):
    print("  [Supervisor] Deciding who should act next...")
    
    # The supervisor looks at the history and decides the next step
    supervisor_llm = llm.with_structured_output(SupervisorDecision)
    
    prompt = """
    You are a supervisor managing a Researcher and a Calculator.
    Carefully read the conversation history. 
    - If the user asked for information AND the researcher hasn't provided it yet, call 'researcher'.
    - If the information is found but math needs to be done on it, call 'calculator'.
    - If BOTH steps are done and the final answer is provided, call 'FINISH'.
    """
    
    # We pass the conversation history to the supervisor
    decision = supervisor_llm.invoke([{"role": "system", "content": prompt}] + state["messages"])
    print(f"    -> Delegating to: {decision.next_node} (Reason: {decision.reasoning})")
    
    return {"next_action": decision.next_node}

# --- 5. Graph Assembly ---
def build_multi_agent_graph():
    workflow = StateGraph(TeamState)
    
    workflow.add_node("supervisor", supervisor_agent)
    workflow.add_node("researcher", researcher_agent)
    workflow.add_node("calculator", calculator_agent)
    
    # Always start with the supervisor
    workflow.set_entry_point("supervisor")
    
    # The specialized agents always report back to the supervisor when done
    workflow.add_edge("researcher", "supervisor")
    workflow.add_edge("calculator", "supervisor")
    
    # The supervisor's decision routes to the specific agent
    def route_from_supervisor(state: TeamState):
        if state["next_action"] == "FINISH":
            return END
        return state["next_action"]
        
    workflow.add_conditional_edges("supervisor", route_from_supervisor)
    
    return workflow.compile()

def run_multi_agent():
    print("\n=== Running Multi-Agent Workflow ===")
    graph = build_multi_agent_graph()
    
    task = "Find out Apple's stock price and then multiply it by 10."
    print(f"User Request: {task}\n")
    
    initial_state = {"messages": [HumanMessage(content=task)]}
    
    # We will stream the updates to see the back-and-forth
    for s in graph.stream(initial_state):
        pass # The print statements inside the nodes will show us what's happening

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("Please set OPENAI_API_KEY in .env file.")
        exit(1)
        
    run_multi_agent()
