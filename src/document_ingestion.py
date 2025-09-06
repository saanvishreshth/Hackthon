import pdfplumber
import markdown
from bs4 import BeautifulSoup
import os

def extract_text_from_pdf(file_path):
    """Extract text from PDF file."""
    text = ""
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            text += page.extract_text() + "\n"
    return text

def extract_text_from_markdown(file_path):
    """Extract text from Markdown file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        md_content = f.read()
    # Convert to HTML first, then extract text
    html = markdown.markdown(md_content)
    soup = BeautifulSoup(html, 'html.parser')
    return soup.get_text()

def extract_text_from_html(file_path):
    """Extract text from HTML file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        html_content = f.read()
    soup = BeautifulSoup(html_content, 'html.parser')
    return soup.get_text()

def load_document(file_path):
    """Load document based on file extension."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == '.pdf':
        return extract_text_from_pdf(file_path)
    elif ext == '.md':
        return extract_text_from_markdown(file_path)
    elif ext == '.html':
        return extract_text_from_html(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")