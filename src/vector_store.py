import chromadb
from chromadb.config import Settings

class VectorStore:
    def __init__(self, collection_name="documents"):
        self.client = chromadb.PersistentClient(path="./data/chroma_db")
        self.collection = self.client.get_or_create_collection(name=collection_name)
    
    def add_documents(self, chunks: list, embeddings: list, metadata: list = None):
        """Add documents to the vector store."""
        ids = [f"chunk_{i}" for i in range(len(chunks))]
        if metadata is None:
            metadata = [{"source": "unknown"} for _ in chunks]
        self.collection.add(
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadata,
            ids=ids
        )
    
    def search(self, query_embedding: list, n_results: int = 3):
        """Search for similar documents."""
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )
        return results['documents'][0], results['metadatas'][0]