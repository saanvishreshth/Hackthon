import os
import numpy as np
import faiss
import openai
from flask import Flask, request, jsonify

# Set your API key
openai.api_key = 'YOUR_OPENAI_API_KEY'

app = Flask(__name__)

# Initialize global variables
index = None
chunks = []

# Function to split text into chunks
def chunk_text(text, max_tokens=300):
    sentences = text.split('.')
    chunks = []
    current_chunk = ""
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(current_chunk) + len(sentence) + 1 < max_tokens:
            current_chunk += sentence + ". "
        else:
            chunks.append(current_chunk.strip())
            current_chunk = sentence + ". "
    if current_chunk:
        chunks.append(current_chunk.strip())
    return chunks

# Function to get embedding
def get_embedding(text):
    response = openai.Embedding.create(
        input=text,
        model='text-embedding-ada-002'
    )
    return response['data'][0]['embedding']

# Function to initialize the vector store
def build_vector_store(document_text):
    global index, chunks
    chunks = chunk_text(document_text)
    embeddings = [np.array(get_embedding(chunk)).astype('float32') for chunk in chunks]
    dimension = len(embeddings[0])

    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))
    print("Vector store built with {} chunks.".format(len(chunks)))

# Load a sample document
def load_sample_document():
    # You can load from a file or define directly
    sample_text = """
    Machine Learning for Beginners
    Supervised learning involves labeled data and teaches the model using input-output pairs.
    Unsupervised learning deals with unlabeled data and finds hidden patterns or groupings.
    """
    build_vector_store(sample_text)

@app.route('/ask', methods=['POST'])
def ask():
    global index, chunks
    data = request.json
    question = data.get('question', '')
    if not question:
        return jsonify({"error": "No question provided."}), 400
    
    # Embed question
    q_emb = np.array(get_embedding(question)).astype('float32')

    # Retrieve top-k relevant chunks
    k = 3
    distances, indices = index.search(np.array([q_emb]), k)
    relevant_chunks = [chunks[idx] for idx in indices[0]]

    # Prepare context for LLM
    context = "\n".join(relevant_chunks)

    # Generate answer from GPT
    prompt = f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    response = openai.ChatCompletion.create(
        model='gpt-4',
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ],
        max_tokens=200
    )
    answer = response['choices'][0]['message']['content'].strip()

    return jsonify({
        "answer": answer,
        "sources": relevant_chunks
    })

if __name__ == '__main__':
    load_sample_document()
    app.run(host='0.0.0.0', port=5000)