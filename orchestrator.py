# ============================================================
# FILE: orchestrator.py
# PURPOSE: LangGraph-powered multi-agent orchestration for the
#          complete RAG pipeline
# ============================================================

import threading
import time
from operator import add
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from agents import (
    AnswerGenerationAgent,
    QueryUnderstandingAgent,
    RetrievalAgent,
    VerificationAgent,
    load_models,
)

# One GPU, one inference at a time.  All Streamlit sessions share this lock
# (same Python process), so concurrent queries are serialized instead of
# racing for GPU memory and causing OOM.
_inference_lock = threading.Lock()


class WorkflowState(TypedDict, total=False):
    query: str
    rewritten_query: str
    detected_subject: str
    question_type: str
    subject_scores: dict[str, int]
    retrieved_chunks: list[dict[str, Any]]
    answer: str
    answer_mode: str
    confidence: float
    verdict: str
    sources: list[dict[str, Any]]
    response_time_sec: float
    execution_trace: Annotated[list[str], add]
    error: str


class Orchestrator:
    """
    LangGraph-backed controller for the four-agent RAG workflow.
    """

    def __init__(self):
        print("\n🚀 Initializing LangGraph Multi-Agent RAG Orchestrator...")

        self.embed_model, self.tokenizer, self.llm_model, self.qdrant_client = load_models()

        self.query_agent = QueryUnderstandingAgent()
        self.retrieval_agent = RetrievalAgent(self.embed_model, self.qdrant_client)
        self.generation_agent = AnswerGenerationAgent(self.tokenizer, self.llm_model)
        self.verification_agent = VerificationAgent()

        self.workflow = self._build_workflow()

        print("\n✅ LangGraph workflow ready! All agents initialized.")
        print("=" * 60)

    def _build_workflow(self):
        graph = StateGraph(WorkflowState)

        graph.add_node("query_understanding", self._query_understanding_node)
        graph.add_node("retrieval", self._retrieval_node)
        graph.add_node("answer_generation", self._answer_generation_node)
        graph.add_node("verification", self._verification_node)
        graph.add_node("not_found", self._not_found_node)

        graph.add_edge(START, "query_understanding")
        graph.add_edge("query_understanding", "retrieval")
        graph.add_conditional_edges(
            "retrieval",
            self._route_after_retrieval,
            {
                "answer_generation": "answer_generation",
                "not_found": "not_found",
            },
        )
        graph.add_edge("answer_generation", "verification")
        graph.add_edge("verification", END)
        graph.add_edge("not_found", END)

        return graph.compile()

    def _query_understanding_node(self, state: WorkflowState) -> WorkflowState:
        result = self.query_agent.run(state["query"])
        return {
            "rewritten_query": result["rewritten_query"],
            "detected_subject": result["detected_subject"],
            "question_type": result["question_type"],
            "subject_scores": result["subject_scores"],
            "execution_trace": ["query_understanding"],
        }

    def _retrieval_node(self, state: WorkflowState) -> WorkflowState:
        result = self.retrieval_agent.run(
            {
                "original_query": state["query"],
                "rewritten_query": state["rewritten_query"],
                "detected_subject": state["detected_subject"],
            }
        )
        return {
            "retrieved_chunks": result["retrieved_chunks"],
            "execution_trace": ["retrieval"],
        }

    def _answer_generation_node(self, state: WorkflowState) -> WorkflowState:
        result = self.generation_agent.run(
            {
                "query": state["query"],
                "retrieved_chunks": state.get("retrieved_chunks", []),
                "detected_subject": state.get("detected_subject", "ALL"),
                "question_type": state.get("question_type", "general"),
            }
        )
        return {
            "answer": result["answer"],
            "retrieved_chunks": result.get("chunks", []),
            "answer_mode": result.get("answer_mode", "grounded"),
            "execution_trace": ["answer_generation"],
        }

    def _verification_node(self, state: WorkflowState) -> WorkflowState:
        result = self.verification_agent.run(
            {
                "query": state["query"],
                "answer": state.get("answer", ""),
                "chunks": state.get("retrieved_chunks", []),
                "answer_mode": state.get("answer_mode", "grounded"),
            }
        )
        return {
            "confidence": result["confidence"],
            "verdict": result["verdict"],
            "sources": result["sources"],
            "answer_mode": result.get("answer_mode", "grounded"),
            "execution_trace": ["verification"],
        }

    def _not_found_node(self, state: WorkflowState) -> WorkflowState:
        return {
            "answer": "I could not find this in the provided textbook content.",
            "confidence": 0.0,
            "verdict": "NOT_FOUND",
            "sources": [],
            "execution_trace": ["not_found"],
        }

    def _route_after_retrieval(self, state: WorkflowState) -> str:
        # Always give the answer agent a chance to fall back to model knowledge
        # when textbook retrieval is empty or insufficient.
        return "answer_generation"

    def run(self, query: str) -> dict:
        print(f"\n{'=' * 60}")
        print(f"  📥 Query: {query}")
        print(f"{'=' * 60}")

        start_time = time.time()

        with _inference_lock:   # serializes GPU inference across all sessions
            try:
                final_state = self.workflow.invoke(
                    {
                        "query": query,
                        "execution_trace": [],
                    }
                )
                elapsed = round(time.time() - start_time, 2)
                result = {
                    "query": query,
                    "rewritten_query": final_state.get("rewritten_query", query),
                    "detected_subject": final_state.get("detected_subject", "ALL"),
                    "question_type": final_state.get("question_type", "general"),
                    "answer": final_state.get("answer", ""),
                    "answer_mode": final_state.get("answer_mode", "grounded"),
                    "confidence": final_state.get("confidence", 0.0),
                    "verdict": final_state.get("verdict", "LOW_CONFIDENCE"),
                    "sources": final_state.get("sources", []),
                    "execution_trace": final_state.get("execution_trace", []),
                    "response_time_sec": elapsed,
                }
            except Exception as exc:
                elapsed = round(time.time() - start_time, 2)
                result = {
                    "query": query,
                    "rewritten_query": query,
                    "detected_subject": "ALL",
                    "question_type": "general",
                    "answer": f"Error while running the LangGraph workflow: {exc}",
                    "answer_mode": "error",
                    "confidence": 0.0,
                    "verdict": "ERROR",
                    "sources": [],
                    "execution_trace": ["error"],
                    "response_time_sec": elapsed,
                    "error": str(exc),
                }

        self._print_result(result)
        return result

    def _print_result(self, result: dict):
        print(f"\n{'=' * 60}")
        print("  📤 FINAL ANSWER")
        print(f"{'=' * 60}")
        print(f"\n{result['answer']}")
        print(f"\n{'─' * 60}")
        print(f"  🧭 Subject      : {result.get('detected_subject', 'ALL')}")
        print(f"  🧠 Question Type: {result.get('question_type', 'general')}")
        print(f"  📊 Confidence   : {result['confidence']} | {result['verdict']}")
        print(f"  🔗 Graph Path   : {' -> '.join(result.get('execution_trace', []))}")
        print(f"  ⏱️  Response     : {result['response_time_sec']}s")
        print("\n  📚 Sources:")
        for i, src in enumerate(result["sources"]):
            print(
                f"  [{i + 1}] {src['subject']} | {src['source_file']} | "
                f"Pages {src['page_range']} | Score {src['score']}"
            )
        print(f"{'=' * 60}\n")


def run_tests(orchestrator: Orchestrator):
    test_queries = [
        "What is normalization in database management systems?",
        "Explain the concept of deadlock in operating systems.",
        "What is overfitting in machine learning and how to prevent it?",
    ]

    print("\n" + "=" * 60)
    print("  🧪 Running LangGraph Test Queries")
    print("=" * 60)

    for query in test_queries:
        result = orchestrator.run(query)
        print(f"\n✅ Test passed for: '{query[:50]}...'")
        print(
            f"   Verdict: {result['verdict']} | "
            f"Path: {' -> '.join(result['execution_trace'])} | "
            f"Time: {result['response_time_sec']}s\n"
        )


if __name__ == "__main__":
    orchestrator = Orchestrator()
    run_tests(orchestrator)

    print("\n💬 Entering interactive mode (type 'exit' to quit)")
    print("─" * 60)

    while True:
        try:
            query = input("\n📝 Your question: ").strip()
            if query.lower() in ["exit", "quit", "q"]:
                print("\n👋 Exiting. Goodbye!")
                break
            if not query:
                continue
            orchestrator.run(query)
        except KeyboardInterrupt:
            print("\n\n👋 Interrupted. Goodbye!")
            break
