import os
import asyncio
import operator
from typing import TypedDict, Annotated, Literal
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import AnyMessage, HumanMessage

# LangGraph imports
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import Send

load_dotenv()
llm = ChatOpenAI(model="gpt-4o", temperature=0)

# ==============================================================================
# TOPIC 1: TOOL CALLING (The Native Way)
# Instead of a giant if/else block saying "if LLM says search, run search()", 
# we use the official tool calling APIs and LangGraph's prebuilt ToolNode.
# ==============================================================================

# 1. Define tools using the @tool decorator
@tool
def get_weather(location: str) -> str:
    """Get the current weather in a given location."""
    # In a real app, this would call a real weather API
    return f"It is 75°F and sunny in {location}."

@tool
def calculate_math(expression: str) -> str:
    """Evaluate a mathematical expression."""
    return f"The answer to {expression} is 42."

# 2. Bind tools to the LLM so the LLM knows they exist and can ask for them
tools = [get_weather, calculate_math]
llm_with_tools = llm.bind_tools(tools)

# 3. Define state (we use add_messages so it automatically appends new messages)
class ToolState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]

def agent_node(state: ToolState):
    # The LLM will either return a text message OR a tool_call request
    print("  [Agent] Thinking...")
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

# LangGraph provides a prebuilt ToolNode that automatically executes 
# the Python functions requested by the LLM, and formats the output properly.
tool_executor = ToolNode(tools)

def should_continue(state: ToolState) -> Literal["tools", "__end__"]:
    # Look at the very last message from the agent
    last_message = state["messages"][-1]
    
    # If the LLM decided to use a tool, route to the tool executor
    if last_message.tool_calls:
        print(f"  [Router] LLM requested tools: {[t['name'] for t in last_message.tool_calls]}")
        return "tools"
    
    # Otherwise, it has the final answer
    print("  [Router] LLM is finished.")
    return "__end__"

def build_tool_graph():
    workflow = StateGraph(ToolState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", tool_executor)
    
    workflow.set_entry_point("agent")
    
    # Conditional edge: fork in the road based on LLM's decision
    workflow.add_conditional_edges("agent", should_continue)
    
    # After tools run, ALWAYS go back to the agent to interpret the result
    workflow.add_edge("tools", "agent")
    
    return workflow.compile()


# ==============================================================================
# TOPIC 2: THE `Send` API (Dynamic Parallelism / Map-Reduce)
# Scenario: We need to review 3 separate documents. Instead of writing a loop 
# that does them one-by-one, LangGraph can dynamically spawn parallel nodes!
# ==============================================================================

class MapReduceState(TypedDict):
    topics: list[str]
    # operator.add tells LangGraph: "when parallel nodes return results, combine them into a list"
    reviews: Annotated[list[str], operator.add] 

def distributor_node(state: MapReduceState):
    print(f"  [Distributor] Spawning parallel tasks for: {state['topics']}")
    # This node doesn't do the work itself!
    # It returns a list of `Send` objects. Each Send object instantly spawns 
    # a "reviewer" node running on a separate thread simultaneously.
    return [Send("reviewer", {"topic": topic}) for topic in state["topics"]]

def reviewer_node(state: dict):
    # Notice this state isn't the full MapReduceState! 
    # It only receives the specific dictionary from the Send object.
    topic = state["topic"]
    print(f"  [Reviewer] Analyzing '{topic}'...")
    # Simulate work
    return {"reviews": [f"Review complete for {topic}."]}

def build_map_reduce_graph():
    workflow = StateGraph(MapReduceState)
    workflow.add_node("reviewer", reviewer_node)
    
    # We add conditional edges directly from START to dynamically fan-out
    workflow.add_conditional_edges(START, distributor_node)
    
    # Once all parallel reviewers finish, funnel back to the END
    workflow.add_edge("reviewer", END)
    return workflow.compile()


# ==============================================================================
# TOPIC 3: SUBGRAPHS (Nesting Graphs)
# You can use an entire compiled LangGraph as a Node inside another LangGraph!
# This is how enterprise apps stay organized without having 100 nodes in one graph.
# ==============================================================================

class MainState(TypedDict):
    request: str
    tool_result: str

def format_request_node(state: MainState):
    print("  [Main Graph] Formatting request...")
    return state

def final_output_node(state: MainState):
    print(f"  [Main Graph] Final Output received from subgraph: {state['tool_result']}")
    return state

def build_nested_graph():
    # 1. Compile the tool graph we made in Topic 1
    tool_subgraph = build_tool_graph()
    
    # 2. Build the massive main graph
    workflow = StateGraph(MainState)
    workflow.add_node("formatter", format_request_node)
    
    # 3. Add the compiled subgraph as a node!
    # We wrap it in a function just to map the variables between the two states
    def run_subgraph(state: MainState):
        print("  [Main Graph] Sending task into the Subgraph...")
        # The subgraph expects a dict with {"messages": ...}
        result = tool_subgraph.invoke({"messages": [HumanMessage(content=state["request"])]})
        
        # Extract the final AI message from the subgraph and return it to the Main State
        return {"tool_result": result["messages"][-1].content}

    workflow.add_node("agent_subgraph", run_subgraph)
    workflow.add_node("final", final_output_node)
    
    workflow.add_edge(START, "formatter")
    workflow.add_edge("formatter", "agent_subgraph")
    workflow.add_edge("agent_subgraph", "final")
    workflow.add_edge("final", END)
    
    return workflow.compile()


# ==============================================================================
# RUNNING THE EXAMPLES
# ==============================================================================
if __name__ == "__main__":
    print("\n" + "="*60)
    print("1. RUNNING NATIVE TOOL CALLING GRAPH")
    print("="*60)
    tool_app = build_tool_graph()
    inputs = {"messages": [HumanMessage(content="What is the weather in Tokyo?")]}
    result = tool_app.invoke(inputs)
    print(f"\nFinal Answer: {result['messages'][-1].content}")
    
    print("\n\n" + "="*60)
    print("2. RUNNING MAP-REDUCE (SEND API)")
    print("="*60)
    map_reduce_app = build_map_reduce_graph()
    # Notice how the output prints show them executing independently!
    mr_result = map_reduce_app.invoke({"topics": ["Financial Doc", "Legal Doc", "Marketing Doc"]})
    print(f"\nAggregated Reviews:")
    for rev in mr_result['reviews']:
         print(f" - {rev}")

    print("\n\n" + "="*60)
    print("3. RUNNING NESTED SUBGRAPH")
    print("="*60)
    nested_app = build_nested_graph()
    # The Main graph will pass this string into the Subgraph, which will execute the Math tool
    nested_app.invoke({"request": "Calculate 5 * 10"})
