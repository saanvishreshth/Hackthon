import streamlit as st
import os
from .rag_pipeline import RAGPipeline

# Initialize RAG pipeline
if 'rag' not in st.session_state:
    st.session_state.rag = RAGPipeline()

st.title("Intelligent Q&A System")

# File upload
uploaded_file = st.file_uploader("Upload a document (PDF, MD, HTML)", type=['pdf', 'md', 'html'])

if uploaded_file is not None:
    # Save uploaded file
    file_path = os.path.join("data", uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    # Ingest document
    st.session_state.rag.ingest_document(file_path)
    st.success(f"Document {uploaded_file.name} ingested successfully!")

# Question input
question = st.text_input("Ask a question about the uploaded documents:")

if st.button("Ask") and question:
    with st.spinner("Generating answer..."):
        result = st.session_state.rag.ask_question(question)
    
    st.subheader("Answer:")
    st.write(result["answer"])
    
    st.subheader("Sources:")
    for i, source in enumerate(result["sources"]):
        st.write(f"**Source {i+1}:** {source[:200]}...")  # Truncate for display