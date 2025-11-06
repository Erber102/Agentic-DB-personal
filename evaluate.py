"""
Evaluation Script: Compare V1.0 (Agent-Based) vs V2.0 (Hybrid Scoring) Routing

This script evaluates routing accuracy for both versions of the hybrid router.
"""

import os
import time
from typing import List, Dict, Tuple
from datetime import datetime
from dotenv import load_dotenv

# Import V1 components
from langchain.agents import create_openai_tools_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate

# Import V2 components
from router_v2 import create_router
from llm_provider import router_llm, confidence_llm
from tools import rag_expert_tool, sql_expert_tool
from config import V2Config

load_dotenv()

# Test queries with ground truth labels
# Labels: "rag", "sql", "both", "neither"
TEST_QUERIES = [
    # Clear SQL queries
    ("Who is Pieter Abbeel?", "sql"),
    ("What is Dan Klein's research area?", "sql"),
    ("List all publications from 2023", "sql"),
    ("How many professors are in the database?", "sql"),
    ("Show me all professors", "sql"),
    ("What publications did Pieter Abbeel author?", "sql"),

    # Clear RAG queries
    ("What is Retrieval-Augmented Generation?", "rag"),
    ("Explain the concept of hybrid LLM routing", "rag"),
    ("What are the main ideas in the ICLR 2024 paper?", "rag"),
    ("How does query routing improve cost efficiency?", "rag"),
    ("Describe the RAG architecture", "rag"),
    ("What is the difference between RAG and fine-tuning?", "rag"),

    # Multi-tool queries (both)
    ("What professors published papers about RAG?", "both"),
    ("Tell me about Dan Klein and the NLP research in the papers", "both"),
    ("Which publications from 2023 discuss AI agents?", "both"),
    ("Find professors working on topics mentioned in the papers", "both"),

    # Ambiguous or out-of-scope queries
    ("What is the weather today?", "neither"),
    ("How do I cook pasta?", "neither"),
    ("Tell me a joke", "neither"),
]


class RouterEvaluator:
    """Evaluates routing accuracy for V1 and V2 routers"""

    def __init__(self):
        self.results = {
            "v1": [],
            "v2": []
        }

    def setup_v1_router(self):
        """Setup V1.0 agent-based router"""
        print("Setting up V1.0 router...")

        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful assistant that can answer questions using two specialized tools:

1. RAG Expert Tool - Use for questions about AI concepts, papers, LangChain, RAG techniques, or document content
2. SQL Expert Tool - Use for questions about professors, their research areas, publications, or specific years

Analyze the user's question carefully and select the most appropriate tool."""),
            ("human", "{input}"),
            ("placeholder", "{agent_scratchpad}"),
        ])

        tools = [rag_expert_tool, sql_expert_tool]
        agent = create_openai_tools_agent(router_llm, tools, prompt)

        agent_executor = AgentExecutor(
            agent=agent,
            tools=tools,
            verbose=False,  # Disable verbose for clean evaluation
            handle_parsing_errors=True,
            max_iterations=3
        )

        return agent_executor

    def setup_v2_router(self):
        """Setup V2.0 hybrid scoring router"""
        print("Setting up V2.0 router...")

        # Temporarily disable verbose mode
        original_verbose = V2Config.ROUTER_VERBOSE
        V2Config.ROUTER_VERBOSE = False

        router = create_router(confidence_llm=confidence_llm, verbose=False)

        # Restore original verbose setting
        V2Config.ROUTER_VERBOSE = original_verbose

        return router

    def evaluate_v1(self, agent_executor, query: str) -> Tuple[List[str], float]:
        """
        Evaluate V1 router on a query

        Returns:
            Tuple of (tools_used, response_time)
        """
        start_time = time.time()

        try:
            # Track which tools are called by inspecting agent steps
            result = agent_executor.invoke({"input": query})

            # Parse intermediate steps to see which tools were called
            tools_used = []
            if "intermediate_steps" in result:
                for step in result["intermediate_steps"]:
                    action, observation = step
                    tool_name = action.tool.lower()
                    if "rag" in tool_name and "rag" not in tools_used:
                        tools_used.append("rag")
                    elif "sql" in tool_name and "sql" not in tools_used:
                        tools_used.append("sql")

            # If we couldn't parse, try to infer from the result
            if not tools_used:
                # V1 always uses one tool, so default to best guess
                tools_used = ["unknown"]

        except Exception as e:
            print(f"    V1 Error: {e}")
            tools_used = ["error"]

        elapsed_time = time.time() - start_time
        return tools_used, elapsed_time

    def evaluate_v2(self, router, query: str) -> Tuple[List[str], float, Dict]:
        """
        Evaluate V2 router on a query

        Returns:
            Tuple of (tools_used, response_time, scoring_results)
        """
        start_time = time.time()

        try:
            tools_to_execute, scoring_results = router.route(query)

            if not tools_to_execute:
                tools_used = ["neither"]
            else:
                tools_used = tools_to_execute

        except Exception as e:
            print(f"    V2 Error: {e}")
            tools_used = ["error"]
            scoring_results = {}

        elapsed_time = time.time() - start_time
        return tools_used, elapsed_time, scoring_results

    def normalize_prediction(self, tools: List[str]) -> str:
        """Normalize tool list to match ground truth format"""
        if not tools or "error" in tools or "unknown" in tools:
            return "unknown"

        if "neither" in tools:
            return "neither"

        # Remove duplicates and sort
        tools = sorted(list(set(tools)))

        if len(tools) == 2:
            return "both"
        elif len(tools) == 1:
            return tools[0]
        else:
            return "unknown"

    def calculate_metrics(self, results: List[Dict]) -> Dict:
        """Calculate evaluation metrics"""
        total = len(results)
        correct = sum(1 for r in results if r["correct"])

        # Calculate accuracy
        accuracy = correct / total if total > 0 else 0

        # Calculate per-category accuracy
        category_stats = {}
        for category in ["rag", "sql", "both", "neither"]:
            cat_results = [r for r in results if r["ground_truth"] == category]
            if cat_results:
                cat_correct = sum(1 for r in cat_results if r["correct"])
                category_stats[category] = {
                    "total": len(cat_results),
                    "correct": cat_correct,
                    "accuracy": cat_correct / len(cat_results)
                }

        # Calculate average response time
        avg_time = sum(r["response_time"] for r in results) / total if total > 0 else 0

        return {
            "total_queries": total,
            "correct_predictions": correct,
            "overall_accuracy": accuracy,
            "category_stats": category_stats,
            "avg_response_time": avg_time
        }

    def run_evaluation(self):
        """Run full evaluation comparing V1 and V2"""
        print("\n" + "=" * 80)
        print("ROUTER EVALUATION: V1.0 vs V2.0")
        print("=" * 80)
        print(f"Test Queries: {len(TEST_QUERIES)}")
        print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 80 + "\n")

        # Setup routers
        v1_router = self.setup_v1_router()
        v2_router = self.setup_v2_router()

        print("\nRunning evaluation...\n")

        # Evaluate each query
        for i, (query, ground_truth) in enumerate(TEST_QUERIES, 1):
            print(f"[{i}/{len(TEST_QUERIES)}] Query: '{query}'")
            print(f"         Ground Truth: {ground_truth}")

            # Evaluate V1
            v1_tools, v1_time = self.evaluate_v1(v1_router, query)
            v1_pred = self.normalize_prediction(v1_tools)
            v1_correct = (v1_pred == ground_truth)

            print(f"         V1.0 → {v1_pred} {'✓' if v1_correct else '✗'} ({v1_time:.2f}s)")

            self.results["v1"].append({
                "query": query,
                "ground_truth": ground_truth,
                "prediction": v1_pred,
                "tools": v1_tools,
                "correct": v1_correct,
                "response_time": v1_time
            })

            # Evaluate V2
            v2_tools, v2_time, v2_scores = self.evaluate_v2(v2_router, query)
            v2_pred = self.normalize_prediction(v2_tools)
            v2_correct = (v2_pred == ground_truth)

            # Show scores for V2
            score_str = ""
            if v2_scores:
                rag_score = v2_scores.get("rag", None)
                sql_score = v2_scores.get("sql", None)
                if rag_score and sql_score:
                    score_str = f" [RAG:{rag_score.weighted_score:.2%} SQL:{sql_score.weighted_score:.2%}]"

            print(f"         V2.0 → {v2_pred} {'✓' if v2_correct else '✗'} ({v2_time:.2f}s){score_str}")

            self.results["v2"].append({
                "query": query,
                "ground_truth": ground_truth,
                "prediction": v2_pred,
                "tools": v2_tools,
                "correct": v2_correct,
                "response_time": v2_time,
                "scores": v2_scores
            })

            print()

        # Calculate metrics
        print("\n" + "=" * 80)
        print("EVALUATION RESULTS")
        print("=" * 80 + "\n")

        v1_metrics = self.calculate_metrics(self.results["v1"])
        v2_metrics = self.calculate_metrics(self.results["v2"])

        self.display_metrics("V1.0 (Agent-Based)", v1_metrics)
        print()
        self.display_metrics("V2.0 (Hybrid Scoring)", v2_metrics)

        # Comparison
        print("\n" + "=" * 80)
        print("COMPARISON")
        print("=" * 80)

        acc_diff = v2_metrics["overall_accuracy"] - v1_metrics["overall_accuracy"]
        time_diff = v2_metrics["avg_response_time"] - v1_metrics["avg_response_time"]

        print(f"\nAccuracy Difference: {acc_diff:+.2%}")
        print(f"  → V2.0 is {'better' if acc_diff > 0 else 'worse' if acc_diff < 0 else 'equal'} than V1.0")

        print(f"\nResponse Time Difference: {time_diff:+.2f}s")
        print(f"  → V2.0 is {'slower' if time_diff > 0 else 'faster'} than V1.0")

        # Winner
        print("\n" + "-" * 80)
        if acc_diff > 0:
            print("🏆 WINNER: V2.0 (Higher Accuracy)")
        elif acc_diff < 0:
            print("🏆 WINNER: V1.0 (Higher Accuracy)")
        else:
            print("🤝 TIE: Both versions have equal accuracy")
        print("-" * 80)

        # Save report
        self.save_report(v1_metrics, v2_metrics)

        return v1_metrics, v2_metrics

    def display_metrics(self, version: str, metrics: Dict):
        """Display metrics for a version"""
        print(f"### {version} ###")
        print(f"Overall Accuracy: {metrics['overall_accuracy']:.2%} ({metrics['correct_predictions']}/{metrics['total_queries']})")
        print(f"Avg Response Time: {metrics['avg_response_time']:.2f}s")

        print("\nPer-Category Accuracy:")
        for category, stats in metrics["category_stats"].items():
            print(f"  {category.upper():8s}: {stats['accuracy']:.2%} ({stats['correct']}/{stats['total']})")

    def save_report(self, v1_metrics: Dict, v2_metrics: Dict):
        """Save detailed evaluation report to file"""
        report_path = "evaluation_report.txt"

        with open(report_path, "w") as f:
            f.write("=" * 80 + "\n")
            f.write("ROUTER EVALUATION REPORT: V1.0 vs V2.0\n")
            f.write("=" * 80 + "\n")
            f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total Test Queries: {len(TEST_QUERIES)}\n")
            f.write("=" * 80 + "\n\n")

            # V1 Results
            f.write("V1.0 (Agent-Based) Results\n")
            f.write("-" * 80 + "\n")
            f.write(f"Overall Accuracy: {v1_metrics['overall_accuracy']:.2%}\n")
            f.write(f"Avg Response Time: {v1_metrics['avg_response_time']:.2f}s\n\n")
            f.write("Per-Category Accuracy:\n")
            for category, stats in v1_metrics["category_stats"].items():
                f.write(f"  {category.upper():8s}: {stats['accuracy']:.2%} ({stats['correct']}/{stats['total']})\n")
            f.write("\n")

            # V2 Results
            f.write("V2.0 (Hybrid Scoring) Results\n")
            f.write("-" * 80 + "\n")
            f.write(f"Overall Accuracy: {v2_metrics['overall_accuracy']:.2%}\n")
            f.write(f"Avg Response Time: {v2_metrics['avg_response_time']:.2f}s\n\n")
            f.write("Per-Category Accuracy:\n")
            for category, stats in v2_metrics["category_stats"].items():
                f.write(f"  {category.upper():8s}: {stats['accuracy']:.2%} ({stats['correct']}/{stats['total']})\n")
            f.write("\n")

            # Comparison
            f.write("Comparison\n")
            f.write("-" * 80 + "\n")
            acc_diff = v2_metrics["overall_accuracy"] - v1_metrics["overall_accuracy"]
            time_diff = v2_metrics["avg_response_time"] - v1_metrics["avg_response_time"]
            f.write(f"Accuracy Difference: {acc_diff:+.2%}\n")
            f.write(f"Response Time Difference: {time_diff:+.2f}s\n\n")

            # Detailed Results
            f.write("\n" + "=" * 80 + "\n")
            f.write("DETAILED QUERY RESULTS\n")
            f.write("=" * 80 + "\n\n")

            for i, (query, ground_truth) in enumerate(TEST_QUERIES, 1):
                v1_result = self.results["v1"][i-1]
                v2_result = self.results["v2"][i-1]

                f.write(f"Query {i}: {query}\n")
                f.write(f"Ground Truth: {ground_truth}\n")
                f.write(f"  V1.0: {v1_result['prediction']} {'✓' if v1_result['correct'] else '✗'} ({v1_result['response_time']:.2f}s)\n")
                f.write(f"  V2.0: {v2_result['prediction']} {'✓' if v2_result['correct'] else '✗'} ({v2_result['response_time']:.2f}s)\n")

                if v2_result['scores']:
                    rag_score = v2_result['scores'].get('rag')
                    sql_score = v2_result['scores'].get('sql')
                    if rag_score and sql_score:
                        f.write(f"    V2.0 Scores: RAG={rag_score.weighted_score:.2%}, SQL={sql_score.weighted_score:.2%}\n")

                f.write("\n")

        print(f"\n📄 Detailed report saved to: {report_path}")


if __name__ == "__main__":
    # Validate configuration
    if not V2Config.validate():
        print("Configuration validation failed!")
        exit(1)

    # Run evaluation
    evaluator = RouterEvaluator()
    v1_metrics, v2_metrics = evaluator.run_evaluation()

    print("\n✅ Evaluation complete!")
