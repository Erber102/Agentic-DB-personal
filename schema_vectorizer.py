import sqlite3
from typing import Dict, List
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from config import V2Config


class SchemaVectorizer:
    """Vectorizes SQL database schemas for similarity search"""

    def __init__(
        self,
        db_path: str,
        embedding_function,
        persist_directory: str = None,
        collection_name: str = None
    ):
        self.db_path = db_path
        self.embedding_function = embedding_function
        self.persist_directory = persist_directory or V2Config.CHROMA_PATH
        self.collection_name = collection_name or V2Config.SCHEMA_COLLECTION

    def extract_schema(self) -> Dict:
        """Extract schema information from SQLite database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Get all tables
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = cursor.fetchall()

        schema_info = {}

        for (table_name,) in tables:
            # Get table info
            cursor.execute(f"PRAGMA table_info({table_name});")
            columns = cursor.fetchall()

            # Get foreign keys
            cursor.execute(f"PRAGMA foreign_key_list({table_name});")
            foreign_keys = cursor.fetchall()

            schema_info[table_name] = {
                'columns': columns,
                'foreign_keys': foreign_keys
            }

        conn.close()
        return schema_info

    def create_schema_documents(self) -> List[Document]:
        """Create rich document representations of schemas"""
        schema_info = self.extract_schema()
        documents = []

        for table_name, info in schema_info.items():
            # Build rich description
            description_parts = [f"Table: {table_name}"]

            # Add columns
            column_descriptions = []
            for col in info['columns']:
                col_id, col_name, col_type, not_null, default_val, is_pk = col
                col_desc = f"{col_name} ({col_type})"
                if is_pk:
                    col_desc += " PRIMARY KEY"
                if not_null:
                    col_desc += " NOT NULL"
                column_descriptions.append(col_desc)

            description_parts.append(f"Columns: {', '.join(column_descriptions)}")

            # Add relationships
            if info['foreign_keys']:
                relationships = []
                for fk in info['foreign_keys']:
                    fk_id, seq, ref_table, from_col, to_col, on_update, on_delete, match = fk
                    relationships.append(
                        f"{from_col} references {ref_table}({to_col})"
                    )
                description_parts.append(f"Relationships: {'; '.join(relationships)}")

            # Create semantic description for better matching
            semantic_desc = self._generate_semantic_description(table_name, info)
            description_parts.append(f"Purpose: {semantic_desc}")

            full_description = "\n".join(description_parts)

            doc = Document(
                page_content=full_description,
                metadata={
                    "table_name": table_name,
                    "type": "sql_schema"
                }
            )
            documents.append(doc)

        return documents

    def _generate_semantic_description(self, table_name: str, info: Dict) -> str:
        """Generate semantic description for better query matching"""
        column_names = [col[1] for col in info['columns']]

        # Heuristic-based semantic descriptions
        descriptions = []

        if 'professor' in table_name.lower():
            descriptions.append(
                "Contains information about professors, including their names and research areas. "
                "Use this for queries about faculty, researchers, or academic staff."
            )

        if 'publication' in table_name.lower():
            descriptions.append(
                "Contains information about publications, papers, and research output. "
                "Use this for queries about papers, articles, research works, or publication years."
            )

        if 'name' in column_names:
            descriptions.append("Supports queries about names and identities.")

        if 'year' in column_names or 'date' in column_names:
            descriptions.append("Supports queries about time, dates, or temporal information.")

        if any('id' in col.lower() for col in column_names):
            descriptions.append("Can be used for specific record lookups.")

        return " ".join(descriptions) if descriptions else f"Table storing {table_name} data."

    def vectorize_schemas(self) -> Chroma:
        """Vectorize schemas and store in ChromaDB"""
        documents = self.create_schema_documents()

        # Create or load vector store
        vector_store = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embedding_function,
            persist_directory=self.persist_directory
        )

        # Check if schemas already exist
        existing_docs = vector_store.get()
        if existing_docs and len(existing_docs['ids']) > 0:
            print(f"Clearing existing schemas from '{self.collection_name}'...")
            vector_store.delete_collection()
            vector_store = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embedding_function,
                persist_directory=self.persist_directory
            )

        # Add documents
        vector_store.add_documents(documents=documents)

        print(f"Vectorized {len(documents)} SQL schemas into '{self.collection_name}' collection.")

        return vector_store

    def get_schema_store(self) -> Chroma:
        """Get existing schema vector store"""
        return Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embedding_function,
            persist_directory=self.persist_directory
        )


# Utility function for quick setup
def setup_schema_vectorization(db_path: str = None) -> Chroma:
    """Quick setup for schema vectorization"""
    from dotenv import load_dotenv
    load_dotenv()

    db_path = db_path or V2Config.DB_PATH
    embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

    vectorizer = SchemaVectorizer(
        db_path=db_path,
        embedding_function=embeddings
    )

    return vectorizer.vectorize_schemas()


if __name__ == "__main__":
    # Test schema vectorization
    print("Starting SQL schema vectorization...")
    vector_store = setup_schema_vectorization()
    print("Schema vectorization complete!")

    # Test similarity search
    test_query = "Who are the professors?"
    results = vector_store.similarity_search(test_query, k=2)
    print(f"\nTest query: '{test_query}'")
    print("Top matches:")
    for i, doc in enumerate(results, 1):
        print(f"\n{i}. {doc.metadata.get('table_name', 'Unknown')}")
        print(f"   {doc.page_content[:200]}...")
