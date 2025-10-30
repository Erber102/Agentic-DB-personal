import os
from dotenv import load_dotenv
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

load_dotenv() 

# initalize vector db
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

vector_store = Chroma(
    collection_name="example_collection",
    embedding_function=embeddings,
    persist_directory="./chroma_db" 
)

directory_path = "./data/"

pdf_files = [f for f in os.listdir(directory_path) if f.endswith('.pdf')]

all_docs = []

for pdf_file in pdf_files:
    pdf_path = os.path.join(directory_path, pdf_file)
    loader = UnstructuredPDFLoader(pdf_path)
    docs = loader.load()
    all_docs.extend(docs)

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

print("Ingesting data into ChromaDB... this may take a moment.")

total_splits = 0
for docs in all_docs:
    splits = text_splitter.split_documents([docs])
    _ = vector_store.add_documents(documents=splits)
    total_splits += len(splits)

print(f"Successfully ingested {total_splits} document chunks into chroma_db.")