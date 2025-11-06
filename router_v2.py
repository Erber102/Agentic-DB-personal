from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from config import V2Config
from confidence_scorer import ConfidenceScorer, RAG_TOOL_DESCRIPTION, SQL_TOOL_DESCRIPTION


@dataclass
class ScoringResult:
    """Result of scoring for a single tool"""
    tool_name: str
    vector_similarity: float  # 0-1
    llm_confidence: float  # 0-1
    weighted_score: float  # 0-1
    reasoning: str


class HybridScoringRouter:
    """
    V2.0 Hybrid Scoring Router

    Combines vector similarity and LLM confidence to route queries:
    - S_rag, S_sql: Vector similarity scores from RAG and SQL schema databases
    - C_rag, C_sql: LLM confidence via high-temperature sampling
    - Final score = α * S + (1 - α) * C
    - Execute tools where Final >= threshold
    """

    def __init__(
        self,
        rag_vector_store: Chroma,
        sql_vector_store: Chroma,
        confidence_llm,
        alpha: float = None,
        threshold: float = None,
        verbose: bool = None
    ):
        """
        Args:
            rag_vector_store: ChromaDB collection for RAG documents
            sql_vector_store: ChromaDB collection for SQL schemas
            confidence_llm: LLM for confidence scoring (high temperature)
            alpha: Weight for vector similarity (default from config)
            threshold: Execution threshold (default from config)
            verbose: Print scoring details (default from config)
        """
        self.rag_vector_store = rag_vector_store
        self.sql_vector_store = sql_vector_store
        self.confidence_scorer = ConfidenceScorer(confidence_llm, verbose=verbose)

        self.alpha = alpha if alpha is not None else V2Config.ALPHA
        self.threshold = threshold if threshold is not None else V2Config.THRESHOLD
        self.verbose = verbose if verbose is not None else V2Config.ROUTER_VERBOSE

    def compute_vector_similarity(self, query: str, vector_store: Chroma, tool_name: str) -> float:
        """
        Compute vector similarity score for a query against a collection.

        Args:
            query: User query
            vector_store: ChromaDB collection to search
            tool_name: Name of the tool (for logging)

        Returns:
            Normalized similarity score (0-1, higher is better)
        """
        try:
            # Get similarity with scores (distance)
            results = vector_store.similarity_search_with_score(query, k=1)

            if not results:
                if self.verbose:
                    print(f"  Warning: No results for {tool_name} vector search")
                return 0.0

            # ChromaDB returns L2 distance (lower is better)
            # We need to convert to similarity score (higher is better)
            doc, distance = results[0]

            # Normalize: distance is typically in range [0, 2] for normalized vectors
            # Convert to similarity: score = 1 / (1 + distance)
            # This gives range (0, 1] with higher = more similar
            similarity = 1 / (1 + distance)

            if self.verbose:
                print(f"  {tool_name} Vector: distance={distance:.4f}, similarity={similarity:.4f}")

            return similarity

        except Exception as e:
            print(f"Error computing vector similarity for {tool_name}: {e}")
            return 0.0

    def calculate_weighted_score(self, vector_sim: float, llm_conf: float) -> float:
        """
        Calculate weighted final score.

        Final = α * S + (1 - α) * C

        Args:
            vector_sim: Vector similarity score (0-1)
            llm_conf: LLM confidence score (0-1)

        Returns:
            Weighted score (0-1)
        """
        return self.alpha * vector_sim + (1 - self.alpha) * llm_conf

    def route(self, query: str) -> Tuple[List[str], Dict[str, ScoringResult]]:
        """
        Route a query to appropriate tools based on hybrid scoring.

        Args:
            query: User query

        Returns:
            Tuple of (tools_to_execute, scoring_results)
            - tools_to_execute: List of tool names ["rag", "sql", "both", or "neither"]
            - scoring_results: Dict mapping tool name to ScoringResult
        """
        if self.verbose:
            print("\n" + "=" * 80)
            print(f"[Hybrid Router V2.0] Query: '{query}'")
            print("=" * 80)

        # Step 1: Compute vector similarities
        if self.verbose:
            print("\n[Step 1: Vector Similarity Scoring]")

        s_rag = self.compute_vector_similarity(query, self.rag_vector_store, "RAG")
        s_sql = self.compute_vector_similarity(query, self.sql_vector_store, "SQL")

        # Step 2: Compute LLM confidences
        c_rag, c_sql = self.confidence_scorer.compute_dual_confidence(
            query,
            RAG_TOOL_DESCRIPTION,
            SQL_TOOL_DESCRIPTION
        )

        # Step 3: Calculate weighted scores
        if self.verbose:
            print("\n[Step 2: Weighted Score Calculation]")
            print(f"Alpha (vector weight): {self.alpha}")
            print(f"Formula: Final = {self.alpha} * S + {1-self.alpha} * C")

        final_rag = self.calculate_weighted_score(s_rag, c_rag)
        final_sql = self.calculate_weighted_score(s_sql, c_sql)

        if self.verbose:
            print(f"\nRAG: {self.alpha}*{s_rag:.3f} + {1-self.alpha}*{c_rag:.3f} = {final_rag:.3f}")
            print(f"SQL: {self.alpha}*{s_sql:.3f} + {1-self.alpha}*{c_sql:.3f} = {final_sql:.3f}")

        # Create scoring results
        rag_result = ScoringResult(
            tool_name="rag",
            vector_similarity=s_rag,
            llm_confidence=c_rag,
            weighted_score=final_rag,
            reasoning=f"Vector: {s_rag:.2%}, Confidence: {c_rag:.2%}, Final: {final_rag:.2%}"
        )

        sql_result = ScoringResult(
            tool_name="sql",
            vector_similarity=s_sql,
            llm_confidence=c_sql,
            weighted_score=final_sql,
            reasoning=f"Vector: {s_sql:.2%}, Confidence: {c_sql:.2%}, Final: {final_sql:.2%}"
        )

        scoring_results = {
            "rag": rag_result,
            "sql": sql_result
        }

        # Step 4: Threshold decision
        if self.verbose:
            print(f"\n[Step 3: Threshold Decision]")
            print(f"Threshold: {self.threshold:.2%}")

        rag_pass = final_rag >= self.threshold
        sql_pass = final_sql >= self.threshold

        if self.verbose:
            print(f"RAG: {final_rag:.2%} {'✓ PASS' if rag_pass else '✗ FAIL'}")
            print(f"SQL: {final_sql:.2%} {'✓ PASS' if sql_pass else '✗ FAIL'}")

        # Determine tools to execute
        tools_to_execute = []

        if rag_pass and sql_pass:
            # Both tools - execute in order of confidence
            if final_rag >= final_sql:
                tools_to_execute = ["rag", "sql"]
            else:
                tools_to_execute = ["sql", "rag"]

            if self.verbose:
                print(f"\n[Decision] Execute BOTH tools (order: {tools_to_execute})")

        elif rag_pass:
            tools_to_execute = ["rag"]
            if self.verbose:
                print(f"\n[Decision] Execute RAG only")

        elif sql_pass:
            tools_to_execute = ["sql"]
            if self.verbose:
                print(f"\n[Decision] Execute SQL only")

        else:
            tools_to_execute = []
            if self.verbose:
                print(f"\n[Decision] No tools meet threshold - use general knowledge")

        if self.verbose:
            print("=" * 80 + "\n")

        return tools_to_execute, scoring_results


def create_router(
    rag_collection_name: str = None,
    schema_collection_name: str = None,
    confidence_llm = None,
    **kwargs
) -> HybridScoringRouter:
    """
    Factory function to create a configured router.

    Args:
        rag_collection_name: RAG collection name (default from config)
        schema_collection_name: SQL schema collection name (default from config)
        confidence_llm: LLM for confidence scoring
        **kwargs: Additional router parameters (alpha, threshold, verbose)

    Returns:
        Configured HybridScoringRouter
    """
    from dotenv import load_dotenv
    load_dotenv()

    # Set up embeddings
    embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

    # Load vector stores
    rag_vector_store = Chroma(
        collection_name=rag_collection_name or V2Config.RAG_COLLECTION,
        embedding_function=embeddings,
        persist_directory=V2Config.CHROMA_PATH
    )

    sql_vector_store = Chroma(
        collection_name=schema_collection_name or V2Config.SCHEMA_COLLECTION,
        embedding_function=embeddings,
        persist_directory=V2Config.CHROMA_PATH
    )

    # Create router
    return HybridScoringRouter(
        rag_vector_store=rag_vector_store,
        sql_vector_store=sql_vector_store,
        confidence_llm=confidence_llm,
        **kwargs
    )


if __name__ == "__main__":
    # Test the router
    from dotenv import load_dotenv
    from langchain_openai import ChatOpenAI

    load_dotenv()

    # Validate config
    if not V2Config.validate():
        exit(1)

    V2Config.display_config()

    # Create confidence LLM
    confidence_llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=V2Config.CONFIDENCE_TEMPERATURE
    )

    # Create router
    print("\nInitializing router...")
    router = create_router(confidence_llm=confidence_llm)

    # Test queries
    test_queries = [
        "Who is Pieter Abbeel?",
        "What is Retrieval-Augmented Generation?",
        "How many publications were there in 2023?",
        "What are the professors' research areas and what papers discuss RAG?"
    ]

    for query in test_queries:
        tools, scores = router.route(query)
        print(f"\n{'='*80}")
        print(f"Result: {tools}")
        print(f"{'='*80}\n")
