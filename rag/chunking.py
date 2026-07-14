"""
chunking.py — Extract text from PDF/DOCX files and split into chunks.

This module handles two things:
1. Reading text out of uploaded files (PDF or DOCX)
2. Splitting that text into smaller, overlapping chunks for embedding

Why chunk? LLMs and embedding models work best with shorter text passages.
A 50-page PDF would be too long to embed as one piece, so we break it into
~500-character chunks with some overlap so we don't cut sentences in half.
"""

import PyPDF2
import docx
import io


def extract_text_from_pdf(file_bytes, filename):
    """
    Extract text from a PDF file, page by page.
    
    Args:
        file_bytes: Raw bytes of the uploaded PDF file
        filename: Original filename (used for metadata)
    
    Returns:
        List of dicts, each with 'text', 'page_number', and 'source' keys.
        One entry per page that has text.
    """
    pages = []
    reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
    
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if text and text.strip():  # skip blank pages
            pages.append({
                "text": text.strip(),
                "page_number": page_num,
                "source": filename,
            })
    
    return pages


def extract_text_from_docx(file_bytes, filename):
    """
    Extract text from a DOCX file.
    
    DOCX files don't have a simple "page number" concept (that depends on
    rendering), so we just return all paragraphs as one block with page=None.
    
    Args:
        file_bytes: Raw bytes of the uploaded DOCX file
        filename: Original filename (used for metadata)
    
    Returns:
        List with a single dict containing all the document text.
    """
    doc = docx.Document(io.BytesIO(file_bytes))
    
    # Join all paragraphs into one big text block
    full_text = "\n".join([para.text for para in doc.paragraphs if para.text.strip()])
    
    if not full_text.strip():
        return []
    
    return [{
        "text": full_text.strip(),
        "page_number": None,
        "source": filename,
    }]


def chunk_text(text, chunk_size=500, overlap=50):
    """
    Split text into fixed-size chunks with overlap.
    
    This is the simplest chunking strategy. We just take a sliding window
    of `chunk_size` characters and move it forward by `chunk_size - overlap`
    each step. The overlap helps avoid cutting important sentences in half.
    
    Example with chunk_size=10, overlap=3:
        "Hello world, how are you today?"
        Chunk 1: "Hello worl"  (chars 0-9)
        Chunk 2: "orld, how "  (chars 7-16)  — overlaps by 3 chars
        ...
    
    Args:
        text: The full text to chunk
        chunk_size: Maximum characters per chunk (default 500)
        overlap: How many characters to overlap between chunks (default 50)
    
    Returns:
        List of text strings, each up to chunk_size characters.
    """
    if not text or not text.strip():
        return []
    
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        
        if chunk.strip():  # don't add empty/whitespace-only chunks
            chunks.append(chunk.strip())
        
        # Move forward by (chunk_size - overlap) characters
        start += chunk_size - overlap
    
    return chunks


def process_document(file_bytes, filename):
    """
    Full pipeline: extract text from a file, then chunk it.
    
    This is the main function other modules call. Give it a file and its name,
    and it returns a list of chunks ready to be embedded and stored.
    
    Args:
        file_bytes: Raw bytes of the uploaded file
        filename: Original filename (e.g. "report.pdf")
    
    Returns:
        List of dicts, each with:
            - 'text': the chunk text
            - 'chunk_id': unique ID like "report.pdf_chunk_0"
            - 'source': original filename
            - 'page_number': page number (for PDFs) or None (for DOCX)
    """
    # Step 1: Detect file type and extract text
    if filename.lower().endswith(".pdf"):
        pages = extract_text_from_pdf(file_bytes, filename)
    elif filename.lower().endswith(".docx"):
        pages = extract_text_from_docx(file_bytes, filename)
    else:
        return []  # unsupported file type
    
    # Step 2: Chunk each page's text and attach metadata
    all_chunks = []
    chunk_counter = 0
    
    for page in pages:
        page_chunks = chunk_text(page["text"])
        
        for chunk_text_str in page_chunks:
            all_chunks.append({
                "text": chunk_text_str,
                "chunk_id": f"{filename}_chunk_{chunk_counter}",
                "source": filename,
                "page_number": page.get("page_number"),
            })
            chunk_counter += 1
    
    return all_chunks
