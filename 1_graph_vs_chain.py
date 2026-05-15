import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# LangGraph imports
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated

load_dotenv()

# We will use a simple LLM
llm = ChatOpenAI(model="gpt-4o", temperature=0.7)

# ==============================================================================
# 1. LangChain (LCEL): The "Linear Recipe"
# Good for: Simple, predictable, A -> B -> C tasks.
# ==============================================================================
def run_linear_chain(topic: str):
    print(f"\n--- Running Linear LangChain ---")
    
    # Step 1: Generate a joke
    prompt1 = ChatPromptTemplate.from_template("Tell me a short joke about {topic}.")
    
    # Step 2: Translate the joke (or evaluate it)
    prompt2 = ChatPromptTemplate.from_template("Translate the following joke to French:\n\n{joke}")
    
    # The Chain: prompt1 -> LLM -> string -> prompt2 -> LLM -> string
    chain = (
        {"topic": lambda x: x} 
        | prompt1 
        | llm 
        | StrOutputParser() 
        | (lambda joke: {"joke": joke}) # mapping the output of step 1 to input of step 2
        | prompt2 
        | llm 
        | StrOutputParser()
    )
    
    result = chain.invoke(topic)
    print("Final Output (French Joke):\n", result)


# ==============================================================================
# 2. LangGraph: The "Professional Kitchen Workflow"
# Good for: Decisions, loops, state management, complex routing.
# ==============================================================================
# Let's say we want a workflow: Generate Joke -> Criticize -> If Bad, Regenerate.
# Doing this in pure LCEL is messy (requires external while loops). 
# In LangGraph, it's just a cycle!

class GraphState(TypedDict):
    topic: str
    joke: str
    feedback: str
    iterations: int

def generate_joke(state: GraphState):
    print("  [Node: Generator] Writing a joke...")
    prompt = f"Tell me a short joke about {state['topic']}."
    if state.get("feedback"):
        prompt += f"\n\nMake it better. Previous feedback: {state['feedback']}"
    
    joke = llm.invoke(prompt).content
    return {"joke": joke, "iterations": state.get("iterations", 0) + 1}

def critique_joke(state: GraphState):
    print("  [Node: Critic] Evaluating the joke...")
    prompt = f"Evaluate this joke. If it is genuinely funny, reply with 'PASS'. If it is not funny, reply with a short critique.\n\nJoke: {state['joke']}"
    feedback = llm.invoke(prompt).content
    return {"feedback": feedback}

def route_joke(state: GraphState):
    # If the critic says PASS or we've tried 3 times, we stop.
    if "PASS" in state["feedback"] or state["iterations"] >= 3:
        print("  [Router] Joke is good enough (or max iterations reached). Ending.")
        return END
    print("  [Router] Joke needs work. Routing back to generator.")
    return "generator"

def build_graph():
    workflow = StateGraph(GraphState)
    
    workflow.add_node("generator", generate_joke)
    workflow.add_node("critic", critique_joke)
    
    workflow.set_entry_point("generator")
    workflow.add_edge("generator", "critic")
    workflow.add_conditional_edges("critic", route_joke)
    
    return workflow.compile()

def run_graph(topic: str):
    print(f"\n--- Running LangGraph Workflow ---")
    graph = build_graph()
    initial_state = {"topic": topic, "iterations": 0}
    
    final_state = graph.invoke(initial_state)
    
    print("\nFinal Output (Graph Joke):\n", final_state["joke"])
    print("Total Iterations:\n", final_state["iterations"])

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("Please set OPENAI_API_KEY in .env file.")
        exit(1)
        
    topic = "programmers and bugs"
    
    # 1. Run the simple linear chain
    run_linear_chain(topic)
    
    # 2. Run the graph with a loop
    run_graph(topic)
