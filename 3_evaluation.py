import os
import time
from typing import TypedDict
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

# LangGraph imports
from langgraph.graph import StateGraph, START, END

load_dotenv()

# ==============================================================================
# Concept 3: Evaluation of Agent Graphs
# Analogy: Reviewing the full kitchen log for efficiency & quality.
# 
# Key concepts here:
# 1. Trace analysis: Tracking time and cost per run.
# 2. Success metrics: Using "LLM-as-a-Judge" to evaluate the agent's output.
# ==============================================================================

llm = ChatOpenAI(model="gpt-4o", temperature=0)

# --- The Agent Being Evaluated ---
class QAState(TypedDict):
    question: str
    answer: str

def answer_question(state: QAState):
    ans = llm.invoke(f"Answer concisely: {state['question']}").content
    return {"answer": ans}

def build_qa_agent():
    workflow = StateGraph(QAState)
    workflow.add_node("answer", answer_question)
    workflow.set_entry_point("answer")
    workflow.add_edge("answer", END)
    return workflow.compile()

# --- The Evaluator ("LLM as a Judge") ---
class EvaluationResult(BaseModel):
    is_correct: bool = Field(description="Is the answer completely correct based on the question?")
    score: int = Field(description="Score out of 10")
    reasoning: str = Field(description="Why this score was given")

def evaluate_run(question: str, generated_answer: str) -> EvaluationResult:
    evaluator_llm = llm.with_structured_output(EvaluationResult)
    prompt = f"""
    You are an expert grader. 
    Question: {question}
    Student's Answer: {generated_answer}
    
    Evaluate the student's answer.
    """
    return evaluator_llm.invoke(prompt)

# --- The Evaluation Pipeline ---
def run_evaluation_suite():
    print("\n=== Running Evaluation Suite ===")
    
    dataset = [
        "What is the capital of France?",
        "Explain the theory of relativity in 5 words or less.",
        "What is 2 + 2?"
    ]
    
    agent = build_qa_agent()
    
    total_score = 0
    
    for i, question in enumerate(dataset):
        print(f"\n[Test Case {i+1}] {question}")
        
        # 1. Trace / Metrics tracking
        start_time = time.time()
        
        # 2. Run the agent
        final_state = agent.invoke({"question": question})
        answer = final_state["answer"]
        
        duration = time.time() - start_time
        
        # 3. Evaluate the output
        eval_result = evaluate_run(question, answer)
        
        print(f"  Agent Answer : {answer}")
        print(f"  Execution Time: {duration:.2f} seconds")
        print(f"  Eval Score   : {eval_result.score}/10")
        print(f"  Correct?     : {'YES' if eval_result.is_correct else 'NO'}")
        print(f"  Eval Reason  : {eval_result.reasoning}")
        
        total_score += eval_result.score
        
    avg_score = total_score / len(dataset)
    print(f"\n=== Evaluation Summary ===")
    print(f"Total test cases: {len(dataset)}")
    print(f"Average Score: {avg_score:.2f} / 10")
    print("Note: In production, you would use tools like LangSmith to automate this tracking!")

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("Please set OPENAI_API_KEY in .env file.")
        exit(1)
        
    run_evaluation_suite()
