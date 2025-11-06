import streamlit as st
import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import json

# Load environment variables
load_dotenv()

# Set page configuration
st.set_page_config(
    page_title="Agentic Database RAG System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "vector_store" not in st.session_state:
    try:
        embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
        st.session_state.vector_store = Chroma(
            collection_name="example_collection",
            embedding_function=embeddings,
            persist_directory="./chroma_db"
        )
        st.session_state.embeddings = embeddings
    except Exception as e:
        st.error(f"Error initializing vector store: {e}")

if "llm" not in st.session_state:
    try:
        st.session_state.llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0.1
        )
    except Exception as e:
        st.error(f"Error initializing LLM: {e}")

# Sidebar
with st.sidebar:
    st.title("🤖 Agentic Database")
    st.markdown("---")

    st.subheader("System Information")
    st.markdown("""
    **Data Sources:**
    - 📚 Academic Papers (PDF)
    - 🎓 AI-Tutor Course Material
    - 💾 SQL Database Schemas
    """)

    st.markdown("---")

    st.subheader("Configuration")

    # Model selection
    model_options = ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"]
    selected_model = st.selectbox(
        "Select LLM Model:",
        model_options,
        index=0
    )

    # Similarity threshold
    similarity_threshold = st.slider(
        "Similarity Threshold:",
        min_value=0.0,
        max_value=1.0,
        value=0.7,
        step=0.05,
        help="Minimum similarity score for relevant documents"
    )

    # Number of results
    num_results = st.slider(
        "Number of Results:",
        min_value=1,
        max_value=10,
        value=3,
        help="Number of relevant documents to retrieve"
    )

    st.markdown("---")

    # System status
    st.subheader("System Status")

    # Check if vector store is available
    if "vector_store" in st.session_state:
        try:
            collection_info = st.session_state.vector_store._collection.count()
            st.success(f"✅ Vector Store: {collection_info} documents")
        except:
            st.error("❌ Vector Store not available")

    if "llm" in st.session_state:
        st.success(f"✅ LLM: {selected_model}")

# Main content
st.title("🤖 Agentic Database RAG System")
st.markdown("""
Ask questions about academic papers, AI-tutor course material, or database schemas.
The system will retrieve relevant information and provide detailed answers.
""")

# Chat interface
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
if prompt := st.chat_input("Ask a question about the data..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate assistant response
    with st.chat_message("assistant"):
        with st.spinner("Searching for relevant information..."):
            try:
                # Retrieve relevant documents
                docs = st.session_state.vector_store.similarity_search(
                    prompt,
                    k=num_results
                )

                # Prepare context from retrieved documents
                context = ""
                for i, doc in enumerate(docs):
                    source = doc.metadata.get("source", "unknown")
                    context += f"\n--- Document {i+1} (Source: {source}) ---\n{doc.page_content}\n"

                # Create prompt template
                prompt_template = ChatPromptTemplate.from_template("""
You are an AI assistant for an academic and educational database system.

Context information from the database:
{context}

User question: {question}

Please provide a comprehensive answer based on the context above. If the context doesn't contain relevant information, say so clearly.
Always cite your sources by mentioning which document(s) you're referencing.

Answer:
""")

                # Create chain
                chain = prompt_template | st.session_state.llm | StrOutputParser()

                # Generate response
                response = chain.invoke({
                    "context": context,
                    "question": prompt
                })

                # Display response
                st.markdown(response)

                # Show retrieved documents in expander
                with st.expander("📚 Retrieved Documents"):
                    for i, doc in enumerate(docs):
                        source = doc.metadata.get("source", "unknown")
                        st.markdown(f"**Document {i+1}** (Source: `{source}`)")
                        st.text_area(
                            f"Content {i+1}",
                            doc.page_content,
                            height=150,
                            key=f"doc_{i}"
                        )

                # Add assistant message to chat history
                st.session_state.messages.append({"role": "assistant", "content": response})

            except Exception as e:
                error_msg = f"Error processing your request: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})

# Footer
st.markdown("---")
st.markdown("""
**System Features:**
- 🔍 **Semantic Search**: Find relevant information across all data sources
- 📚 **Multi-source RAG**: Academic papers + AI-tutor material + Database schemas
- 🤖 **Intelligent Responses**: LLM-powered answers with source citations
- ⚙️ **Configurable**: Adjust similarity thresholds and result counts
""")