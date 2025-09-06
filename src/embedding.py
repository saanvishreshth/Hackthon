import openai
import os
from dotenv import load_dotenv

load_dotenv()
openai.api_key = os.getenv('OPENAI_API_KEY')

def get_embedding(text: str) -> list:
    """Get embedding for text using OpenAI."""
    response = openai.Embedding.create(
        input=text,
        model='text-embedding-ada-002'
    )
    return response['data'][0]['embedding']

def embed_chunks(chunks: list) -> list:
    """Embed a list of text chunks."""
    return [get_embedding(chunk) for chunk in chunks]