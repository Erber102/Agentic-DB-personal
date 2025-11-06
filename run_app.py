#!/usr/bin/env python3
"""
Agentic Database RAG System - Streamlit App Launcher

This script launches the Streamlit web interface for the Agentic Database RAG system.
Make sure you have run ingest_data.py first to populate the vector database.
"""

import subprocess
import sys
import os

def check_dependencies():
    """Check if required dependencies are installed"""
    try:
        import streamlit
        import langchain
        import chromadb
        print("✅ All dependencies are installed")
        return True
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("Please install dependencies with: pip install -r requirements.txt")
        return False

def check_vector_store():
    """Check if vector store exists"""
    if not os.path.exists("./chroma_db"):
        print("❌ Vector store not found. Please run ingest_data.py first.")
        return False

    # Check if chroma_db directory has content
    try:
        import chromadb
        client = chromadb.PersistentClient(path="./chroma_db")
        collections = client.list_collections()
        if not collections:
            print("❌ No collections found in vector store. Please run ingest_data.py first.")
            return False
        print(f"✅ Vector store found with {len(collections)} collections")
        return True
    except Exception as e:
        print(f"❌ Error accessing vector store: {e}")
        return False

def main():
    print("🤖 Agentic Database RAG System - Streamlit App")
    print("=" * 50)

    # Check dependencies
    if not check_dependencies():
        sys.exit(1)

    # Check vector store
    if not check_vector_store():
        print("\nTo set up the vector store, run:")
        print("  python ingest_data.py")
        sys.exit(1)

    print("\n🚀 Starting Streamlit app...")
    print("The app will open in your browser automatically.")
    print("If it doesn't open, visit: http://localhost:8501")
    print("\nPress Ctrl+C to stop the server.")

    # Launch Streamlit app
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run",
            "app.py", "--server.port=8501", "--server.address=0.0.0.0"
        ])
    except KeyboardInterrupt:
        print("\n👋 Server stopped by user")
    except Exception as e:
        print(f"\n❌ Error starting Streamlit app: {e}")

if __name__ == "__main__":
    main()