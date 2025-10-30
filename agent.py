import os
import bs4
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langgraph.graph import START, StateGraph
from typing_extensions import List, TypedDict
from rag import State, retrieve, generate

load_dotenv()

prompt = PromptTemplate.pull("rlm/rag-prompt")

while True:
    text=input("You:")
    if text in ["quit","exit","q"]:
        break

    graph_builder = StateGraph(State).add_sequence([retrieve, generate])
    graph_builder.add_edge(START, "retrieve")
    graph = graph_builder.compile()
    response = graph.invoke({"question": text})
    print("AI:",response["answer"])

