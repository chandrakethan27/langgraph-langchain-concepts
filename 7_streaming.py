import os
import asyncio
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AnyMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

load_dotenv()

# ==============================================================================
# Concept 7: Streaming in LangGraph
#
# By default, `invoke` blocks until the entire graph finishes. That means the
# user stares at a blank screen for seconds. Streaming fixes this.
#
# LangGraph supports three streaming modes:
#   1. "values"  — emit the full state after EVERY node runs
#   2. "updates" — emit only the dict returned by each node (the delta)
#   3. "messages"— emit individual LLM tokens as they arrive (live typing effect)
# ==============================================================================

llm = ChatOpenAI(model="gpt-4o", temperature=0.7)

class StoryState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    chapter: int

def write_chapter(state: StoryState):
    print(f"\n  [Node] Writing chapter {state['chapter']}...")
    response = llm.invoke(state["messages"])
    return {
        "messages": [response],
        "chapter": state["chapter"] + 1
    }

def build_story_graph():
    workflow = StateGraph(StoryState)
    workflow.add_node("writer", write_chapter)
    workflow.set_entry_point("writer")
    workflow.add_edge("writer", END)
    return workflow.compile()


# ------------------------------------------------------------------------------
# Mode 1: stream(mode="values")
# Emits the FULL state snapshot after each node completes.
# Use when: you want to display intermediate states in a UI dashboard.
# ------------------------------------------------------------------------------
def demo_stream_values():
    print("\n" + "="*60)
    print("MODE 1: stream(mode='values') — full state after each node")
    print("="*60)
    graph = build_story_graph()
    inputs = {
        "messages": [HumanMessage(content="Write one sentence to start a fantasy story.")],
        "chapter": 1
    }
    for state_snapshot in graph.stream(inputs, stream_mode="values"):
        last_msg = state_snapshot["messages"][-1]
        print(f"  [Snapshot] Chapter {state_snapshot['chapter']} | Last msg: {last_msg.content[:80]}...")


# ------------------------------------------------------------------------------
# Mode 2: stream(mode="updates")
# Emits only the dictionary returned by each node (the delta), not the full state.
# Use when: you only care what each node changed, not the whole state.
# ------------------------------------------------------------------------------
def demo_stream_updates():
    print("\n" + "="*60)
    print("MODE 2: stream(mode='updates') — only the node delta")
    print("="*60)
    graph = build_story_graph()
    inputs = {
        "messages": [HumanMessage(content="Continue: 'The dragon landed on the castle.'")],
        "chapter": 2
    }
    for node_name, update_dict in graph.stream(inputs, stream_mode="updates"):
        print(f"  [Node '{node_name}'] returned keys: {list(update_dict.keys())}")
        if "messages" in update_dict:
            print(f"    New message: {update_dict['messages'][-1].content[:80]}...")


# ------------------------------------------------------------------------------
# Mode 3: astream_events (token-level streaming)
# Streams individual tokens from the LLM as they are generated.
# This is the "live typing" effect you see in ChatGPT.
# Use when: you want to stream tokens to a frontend in real-time.
# ------------------------------------------------------------------------------
async def demo_token_streaming():
    print("\n" + "="*60)
    print("MODE 3: astream_events — token-by-token (live typing effect)")
    print("="*60)
    graph = build_story_graph()
    inputs = {
        "messages": [HumanMessage(content="Describe the hero in one vivid sentence.")],
        "chapter": 3
    }

    print("  [Streaming tokens]: ", end="", flush=True)
    async for event in graph.astream_events(inputs, version="v2"):
        kind = event["event"]
        # "on_chat_model_stream" fires once per token from the LLM
        if kind == "on_chat_model_stream":
            token = event["data"]["chunk"].content
            if token:
                print(token, end="", flush=True)
    print()  # newline after streaming finishes


if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("Please set OPENAI_API_KEY in .env file.")
        exit(1)

    demo_stream_values()
    demo_stream_updates()
    asyncio.run(demo_token_streaming())
