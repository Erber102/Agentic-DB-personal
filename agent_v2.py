import os
from dotenv import load_dotenv

# Import V2.0 components
from config import V2Config
from router_v2 import create_router
from llm_provider import router_llm, confidence_llm
from tools import rag_expert_tool, sql_expert_tool

# Import Intent Normalization Layer
from context_manager import ContextManager
from intent_normalizer import IntentNormalizer

load_dotenv()

# Validate configuration
if not V2Config.validate():
    print("\n⚠️ Configuration validation failed. Please check your .env file.")
    exit(1)

# Display configuration
if V2Config.ROUTER_VERBOSE:
    V2Config.display_config()

print("\n🚀 Initializing V2.0 Hybrid Scoring Router...")

# Initialize Intent Normalization Layer
print("\n🔍 Initializing Intent Normalization Layer...")
try:
    context_manager = ContextManager()
    intent_normalizer = IntentNormalizer(context_manager)
    print("✓ Intent Normalization Layer initialized successfully!")
except Exception as e:
    print(f"✗ Error initializing Intent Normalization Layer: {e}")
    exit(1)

try:
    # Create the hybrid router
    router = create_router(confidence_llm=confidence_llm)
    print("✓ Router initialized successfully!")
except Exception as e:
    print(f"✗ Error initializing router: {e}")
    print("\nTroubleshooting:")
    print("1. Make sure you've run 'python ingest_data.py' to create vector stores")
    print("2. Check that 'my_lab.db' exists (run 'python create_db.py')")
    print("3. Verify your .env file has valid API keys")
    exit(1)

print("\n" + "=" * 80)
print("V2.0 Hybrid Router Agent Ready!")
print("=" * 80)
print("📚 RAG Expert: Answers questions about AI concepts, papers, and documents")
print("🗄️  SQL Expert: Answers questions about professors, publications, and data")
print("🎯 Router: Intelligently selects tools based on hybrid scoring")
print("\nFeatures:")
print("  • Vector similarity scoring from document/schema embeddings")
print("  • LLM confidence via high-temperature sampling")
print("  • Weighted score calculation (α={:.1f})".format(V2Config.ALPHA))
print("  • Threshold-based execution (threshold={:.0%})".format(V2Config.THRESHOLD))
print("  • Can execute 0, 1, or 2 tools based on confidence")
print("\n🎯 New Intent Normalization Layer:")
print("  • Intent recognition and classification")
print("  • Query enhancement and optimization")
print("  • Context-aware processing")
print("  • Background information management")
print("\nType 'quit', 'exit', or 'q' to exit")
print("Type 'clear' to clear conversation context")
print("=" * 80 + "\n")

# Interactive loop
while True:
    try:
        text = input("You: ")

        if text.strip().lower() in ["quit", "exit", "q"]:
            print("\n👋 Goodbye!")
            break

        if text.strip().lower() == "clear":
            context_manager.clear_context()
            print("🧹 Conversation context cleared!")
            continue

        if not text.strip():
            continue

        # Process through Intent Normalization Layer
        intent_result = intent_normalizer.process_input(text)
        enhanced_query = intent_result.enhanced_query

        # Route the enhanced query
        tools_to_execute, scoring_results = router.route(enhanced_query)

        # Execute tools based on routing decision
        if not tools_to_execute:
            # No tools meet threshold - use general knowledge
            print("\n🤔 [Router Decision] Confidence too low for specialized tools.")
            print("AI: I don't have enough confidence to answer this question using my specialized tools.")
            print("    This might be a general knowledge question or outside my domain.")
            print("    Please rephrase or ask about professors/publications (SQL) or AI concepts/papers (RAG).\n")
            continue

        # Execute selected tools
        responses = []

        for tool_name in tools_to_execute:
            if tool_name == "rag":
                print(f"\n📚 [Executing RAG Expert] (score: {scoring_results['rag'].weighted_score:.2%})")
                try:
                    result = rag_expert_tool.invoke({"question": enhanced_query})
                    responses.append(("RAG", result))
                except Exception as e:
                    print(f"   ✗ Error: {e}")

            elif tool_name == "sql":
                print(f"\n🗄️  [Executing SQL Expert] (score: {scoring_results['sql'].weighted_score:.2%})")
                try:
                    result = sql_expert_tool.invoke({"question": enhanced_query})
                    responses.append(("SQL", result))
                except Exception as e:
                    print(f"   ✗ Error: {e}")

        # Display results
        print("\n" + "-" * 80)
        if len(responses) == 1:
            # Single tool response
            print(f"AI: {responses[0][1]}")
        else:
            # Multiple tool responses
            print("AI: Here's what I found from multiple sources:\n")
            for i, (source, response) in enumerate(responses, 1):
                print(f"[{source} Expert]")
                print(response)
                if i < len(responses):
                    print()

        print("-" * 80 + "\n")

    except KeyboardInterrupt:
        print("\n\n👋 Goodbye!")
        break
    except Exception as e:
        print(f"\n❌ Error: {str(e)}\n")


# Optional: Show routing statistics
if V2Config.ROUTER_VERBOSE:
    print("\n" + "=" * 80)
    print("Session complete. Thank you for using V2.0 Hybrid Router!")
    print("=" * 80)
