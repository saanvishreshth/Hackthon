import openai
import os
from dotenv import load_dotenv
from .document_ingestion import load_document
from .chunking import chunk_text
from .embedding import get_embedding, embed_chunks
from .vector_store import VectorStore

load_dotenv()
openai.api_key = os.getenv('OPENAI_API_KEY')

class RAGPipeline:
    def __init__(self):
        self.vector_store = VectorStore()
    
    def ingest_document(self, file_path: str):
        """Ingest a document into the system."""
        text = load_document(file_path)
        chunks = chunk_text(text)
        embeddings = embed_chunks(chunks)
        metadata = [{"source": file_path} for _ in chunks]
        self.vector_store.add_documents(chunks, embeddings, metadata)
    
    def ask_question(self, question: str, k: int = 3) -> dict:
        """Answer a question using RAG."""
        query_emb = get_embedding(question)
        relevant_chunks, metadata = self.vector_store.search(query_emb, k)
        
        context = "\n".join(relevant_chunks)
        prompt = f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
        
        response = openai.ChatCompletion.create(
            model='gpt-4',
            messages=[
                {"role": "system", "content": "You are a helpful assistant. Answer based on the provided context."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=200
        )
        answer = response['choices'][0]['message']['content'].strip()
        
        return {
            "answer": answer,
            "sources": relevant_chunks,
            "metadata": metadata
        }