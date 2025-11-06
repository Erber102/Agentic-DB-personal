from typing import List
from langchain_core.prompts import ChatPromptTemplate
from config import V2Config


class ConfidenceScorer:
    """
    High-temperature LLM confidence scoring via Monte Carlo sampling.

    Samples the LLM multiple times with high temperature and counts
    how many times it chooses each path (RAG vs SQL).
    """

    def __init__(
        self,
        llm,
        num_iterations: int = None,
        temperature: float = None,
        verbose: bool = None
    ):
        """
        Args:
            llm: LangChain LLM instance (should support temperature)
            num_iterations: Number of samples (default from config)
            temperature: Sampling temperature (default from config)
            verbose: Print sampling details (default from config)
        """
        self.llm = llm
        self.num_iterations = num_iterations or V2Config.NUM_ITERATIONS
        self.temperature = temperature or V2Config.CONFIDENCE_TEMPERATURE
        self.verbose = verbose if verbose is not None else V2Config.ROUTER_VERBOSE

        # Update LLM temperature
        if hasattr(self.llm, 'temperature'):
            self.llm.temperature = self.temperature

    def compute_confidence(self, query: str, tool_name: str, tool_description: str) -> float:
        """
        Compute confidence for a tool via high-temperature sampling.

        Args:
            query: User query
            tool_name: Name of the tool (e.g., "RAG" or "SQL")
            tool_description: Description of when to use this tool

        Returns:
            Confidence score between 0 and 1
        """
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a query classification expert.

Your task is to determine if the given query should use the specified tool.
Answer with ONLY one word: either "YES" or "NO".

Tool: {tool_name}
Tool Description: {tool_description}

Analyze the query carefully and decide if this tool is appropriate."""),
            ("human", "Query: {query}\n\nShould this query use the {tool_name} tool? (YES/NO)")
        ])

        chain = prompt | self.llm

        # Sample multiple times
        decisions = []
        for i in range(self.num_iterations):
            try:
                response = chain.invoke({
                    "query": query,
                    "tool_name": tool_name,
                    "tool_description": tool_description
                })

                # Extract YES/NO decision
                decision_text = response.content.strip().upper()
                decision = "YES" in decision_text

                decisions.append(decision)

                if self.verbose:
                    print(f"  Sample {i+1}/{self.num_iterations}: {decision_text} -> {decision}")

            except Exception as e:
                print(f"Warning: Sampling iteration {i+1} failed: {e}")
                # Don't count failed samples
                continue

        if not decisions:
            print(f"Warning: All sampling iterations failed for {tool_name}")
            return 0.0

        # Calculate confidence as proportion of YES votes
        confidence = sum(decisions) / len(decisions)

        if self.verbose:
            print(f"  → Confidence for {tool_name}: {confidence:.2%} ({sum(decisions)}/{len(decisions)} votes)")

        return confidence

    def compute_dual_confidence(
        self,
        query: str,
        rag_description: str,
        sql_description: str
    ) -> tuple[float, float]:
        """
        Compute confidence for both RAG and SQL tools.

        Args:
            query: User query
            rag_description: Description of RAG tool
            sql_description: Description of SQL tool

        Returns:
            Tuple of (rag_confidence, sql_confidence)
        """
        if self.verbose:
            print("\n[LLM Confidence Scoring]")
            print(f"Temperature: {self.temperature}")
            print(f"Iterations: {self.num_iterations}")

        # Score RAG tool
        if self.verbose:
            print("\nSampling RAG tool:")
        rag_confidence = self.compute_confidence(query, "RAG", rag_description)

        # Score SQL tool
        if self.verbose:
            print("\nSampling SQL tool:")
        sql_confidence = self.compute_confidence(query, "SQL", sql_description)

        return rag_confidence, sql_confidence


# Tool descriptions for confidence scoring
RAG_TOOL_DESCRIPTION = """Use this tool when the query asks about:
- AI concepts, theories, or techniques
- Research papers, publications, or academic content
- LangChain framework or RAG techniques
- Document content or general knowledge from papers
- Conceptual explanations or technical details from literature"""

SQL_TOOL_DESCRIPTION = """Use this tool when the query asks about:
- Professors, researchers, or faculty information
- Their names, research areas, or affiliations
- Publications, papers, or research output
- Specific years, dates, or temporal queries
- Structured data, counts, or database queries
- Relationships between professors and publications"""


if __name__ == "__main__":
    # Test confidence scorer
    from dotenv import load_dotenv
    from langchain_openai import ChatOpenAI

    load_dotenv()

    # Create high-temperature LLM
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=1.0)

    scorer = ConfidenceScorer(llm, num_iterations=5, verbose=True)

    # Test queries
    test_queries = [
        "Who is Pieter Abbeel?",
        "What is Retrieval-Augmented Generation?",
        "How many publications were there in 2023?",
        "Explain the concept of hybrid LLM routing"
    ]

    print("=" * 80)
    print("Testing Confidence Scorer")
    print("=" * 80)

    for query in test_queries:
        print(f"\n\nQuery: '{query}'")
        print("-" * 80)

        rag_conf, sql_conf = scorer.compute_dual_confidence(
            query,
            RAG_TOOL_DESCRIPTION,
            SQL_TOOL_DESCRIPTION
        )

        print(f"\n[Final Results]")
        print(f"RAG Confidence: {rag_conf:.2%}")
        print(f"SQL Confidence: {sql_conf:.2%}")
