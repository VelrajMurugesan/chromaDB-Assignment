"""
Simple ChromaDB + LangChain + Hugging Face Embedding Demo
Model: all-MiniLM-L6-v2
Indexes: 3 texts
"""

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

# ------------------------------------------------
# STEP 1: Initialize Hugging Face Embedding Model
# ------------------------------------------------
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ------------------------------------------------
# STEP 2: Prepare Sample Documents (3 Indexes)
# ------------------------------------------------
documents = [
    Document(
        page_content="Artificial Intelligence helps automate repetitive tasks and improve decision making.",
        metadata={"id": "doc_1"}
    ),
    Document(
        page_content="LangChain is a framework for building applications with large language models.",
        metadata={"id": "doc_2"}
    ),
    Document(
        page_content="ChromaDB is a vector database optimized for embedding-based search.",
        metadata={"id": "doc_3"}
    ),
]

# ------------------------------------------------
# STEP 3: Create / Load ChromaDB Vector Store
# ------------------------------------------------
vector_db = Chroma.from_documents(
    documents=documents,
    embedding=embedding_model,
    persist_directory="./chroma_db"
)

# Persist data to disk
vector_db.persist()

print("✅ Vector database created and persisted successfully")

# ------------------------------------------------
# STEP 4: Perform Similarity Search
# ------------------------------------------------
query = "What is LangChain used for?"

results = vector_db.similarity_search_with_score(query, k=1)

# ------------------------------------------------
# STEP 5: Display Results
# ------------------------------------------------
print("\n🔍 Query:", query)
print("\n🏆 Top Match:")

for doc, score in results:
    print("-" * 50)
    print("Content :", doc.page_content)
    print("Metadata:", doc.metadata)
    print("Score   :", score)
