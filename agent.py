import os
from dotenv import load_dotenv
from langchain.agents import create_agent

# Import the router LLM and expert tools
from llm_provider import router_llm
from tools import rag_expert_tool, sql_expert_tool

load_dotenv()

system_prompt_str = """You are a helpful assistant that can answer questions using two specialized tools:

1. RAG Expert Tool - Use for questions about AI concepts, papers, LangChain, RAG techniques, or document content
2. SQL Expert Tool - Use for questions about professors, their research areas, publications, or specific years

Analyze the user's question carefully and select the most appropriate tool.
If the question involves database queries about people or structured data, use the SQL tool.
If the question is about concepts, papers, or general knowledge from documents, use the RAG tool.
"""

tools = [rag_expert_tool, sql_expert_tool]
agent_executor = create_agent(
    model=router_llm,
    tools=tools,
    system_prompt=system_prompt_str,
)

print("🤖 Hybrid Router Agent initialized!")
print("📚 RAG Tool: Ready for AI/paper questions")
print("🗄️  SQL Tool: Ready for professor/publication queries")
print("\nType 'quit', 'exit', or 'q' to exit\n")

# Interactive loop
while True:
    text = input("You: ")
    if text.strip().lower() in ["quit", "exit", "q"]:
        print("Goodbye!")
        break

    if not text.strip():
        continue

    try:
        response = agent_executor.invoke(
            {"messages": [("human", text)]}
        )
        
        final_message = response['messages'][-1]
        print(f"\nAI: {final_message.content}\n")

    except Exception as e:
        print(f"\n❌ Error: {str(e)}\n")