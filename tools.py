import os
from dotenv import load_dotenv
from langchain.tools import tool
# RAG
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import PromptTemplate
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
# SQL
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import create_sql_agent

from llm_provider import tool_llm

# rag component setup
load_dotenv()

embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

vector_store = Chroma(
    collection_name="example_collection",
    embedding_function=embeddings,
    persist_directory="./chroma_db" 
)

retriever = vector_store.as_retriever()

template = """Use the following pieces of context to answer the question at the end.
If you don't know the answer, just say that you don't know, don't try to make up an answer.
Use three sentences maximum and keep the answer as concise as possible.
Always say "thanks for asking!" at the end of the answer.

{context}

Question: {input}

Helpful Answer:"""

custom_rag_prompt = PromptTemplate.from_template(template)

document_chain = create_stuff_documents_chain(tool_llm, custom_rag_prompt) 
rag_chain = create_retrieval_chain(retriever, document_chain)

print("RAG component setup complete.")

# SQL setup

db_path = "sqlite:///my_lab.db"
if not os.path.exists("my_lab.db"):
    print("WARNING: 'my_lab.db' not found. SQL tool will fail.")
    print("Please run 'create_db.py' first.")
    
db = SQLDatabase.from_uri(db_path)

sql_agent_executor = create_sql_agent(
    llm=tool_llm, 
    db=db, 
    agent_type="openai-tools", 
    verbose=True, 
    handle_parsing_errors=True
)

print("SQL component setup complete.")

# tools code

@tool
def rag_expert_tool(question: str) -> str:
    """
    当你需要回答关于AI概念、LangChain、RAG技术细节、
    论文内容(papers)或"Hybrid LLM"等具体文档内容时，
    【必须】使用这个工具。
    """
    response_dict = rag_chain.invoke({"input": question}) 
    
    return response_dict["answer"]


@tool
def sql_expert_tool(question: str) -> str:
    """
    当你需要回答关于教授(professors)、他们的研究领域(research_area)、
    出版物(publications)或具体年份(year)时，【必须】使用这个工具。
    """
    response = sql_agent_executor.invoke({"input": question})
        
    return response["output"]