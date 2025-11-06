import os
import json
from dotenv import load_dotenv
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document

load_dotenv()

# initalize vector db
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

def load_ai_tutor_data():
    """Load and process ai-tutor JSON data"""
    ai_tutor_path = "./ai-tutor/"
    all_docs = []

    # Process all chapter JSON files
    for i in range(1, 9):
        chapter_file = f"{ai_tutor_path}chapter{i}.json"
        if os.path.exists(chapter_file):
            with open(chapter_file, 'r', encoding='utf-8') as f:
                chapter_data = json.load(f)

            for item in chapter_data:
                if item.get("type") == "text" and item.get("text", "").strip():
                    # Create document with metadata
                    metadata = {
                        "source": f"ai-tutor-chapter{i}",
                        "chapter": i,
                        "page_idx": item.get("page_idx", 0),
                        "text_level": item.get("text_level", 0)
                    }
                    doc = Document(
                        page_content=item["text"],
                        metadata=metadata
                    )
                    all_docs.append(doc)

    print(f"Loaded {len(all_docs)} text blocks from ai-tutor data")
    return all_docs

vector_store = Chroma(
    collection_name="example_collection",
    embedding_function=embeddings,
    persist_directory="./chroma_db" 
)

directory_path = "./data/"

pdf_files = [f for f in os.listdir(directory_path) if f.endswith('.pdf')]

# Load PDF documents
pdf_docs = []
for pdf_file in pdf_files:
    pdf_path = os.path.join(directory_path, pdf_file)
    loader = UnstructuredPDFLoader(pdf_path)
    docs = loader.load()
    pdf_docs.extend(docs)

# Load ai-tutor data
ai_tutor_docs = load_ai_tutor_data()

# Combine all documents
all_docs = pdf_docs + ai_tutor_docs

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

print("Ingesting data into ChromaDB... this may take a moment.")

# Clear existing collection to avoid duplicates
try:
    vector_store.delete_collection()
    print("✓ Cleared existing collection")
except Exception as e:
    print(f"ℹ️ No existing collection to clear: {e}")

# Reinitialize vector store
vector_store = Chroma(
    collection_name="example_collection",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

total_splits = 0
for docs in all_docs:
    splits = text_splitter.split_documents([docs])
    _ = vector_store.add_documents(documents=splits)
    total_splits += len(splits)

print(f"Successfully ingested {total_splits} document chunks into chroma_db.")
print(f"  - PDF documents: {len(pdf_docs)} original documents")
print(f"  - AI-Tutor data: {len(ai_tutor_docs)} text blocks")

# V2.0: Vectorize SQL schemas
print("\n" + "="*60)
print("V2.0: Vectorizing SQL schemas...")
print("="*60)

from schema_vectorizer import SchemaVectorizer

schema_vectorizer = SchemaVectorizer(
    db_path="./my_lab.db",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

try:
    schema_vectorizer.vectorize_schemas()
    print("✓ SQL schemas successfully vectorized!")
except Exception as e:
    print(f"✗ Error vectorizing schemas: {e}")
    print("  V2.0 router may not work correctly without SQL schemas.")

print("\n" + "="*60)
print("Data ingestion complete! Both RAG and SQL schemas ready.")
print("="*60)