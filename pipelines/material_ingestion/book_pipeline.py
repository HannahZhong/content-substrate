import os
import re
import sys
import uuid
import glob
from pathlib import Path
from typing import List, Dict, Any, Optional

import ebooklib
from ebooklib import epub
from bs4 import BeautifulSoup
import fitz  # PyMuPDF

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from lib.db.table_client import create_client, Client
from config_v2.settings import settings
from pipelines.material_ingestion.embedding import get_embeddings

from dotenv import load_dotenv
load_dotenv()

def get_db_client() -> Client:
    """Get database client."""
    # Use local database URL from environment
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        raise ValueError("DATABASE_URL not found in environment")
    
    import psycopg
    from psycopg.rows import dict_row
    
    class LocalDBClient:
        def __init__(self, conn_str):
            self.conn_str = conn_str
            
        def table(self, table_name):
            class TableProxy:
                def __init__(self, conn_str, table):
                    self.conn_str = conn_str
                    self.table = table
                    
                def upsert(self, data, on_conflict=None, ignore_duplicates=False):
                    class UpsertProxy:
                        def __init__(self, conn_str, table, data, on_conflict):
                            self.conn_str = conn_str
                            self.table = table
                            self.data = data
                            self.on_conflict = on_conflict
                            
                        def execute(self):
                            if not self.data:
                                return
                                
                            with psycopg.connect(self.conn_str, row_factory=dict_row) as conn:
                                with conn.cursor() as cur:
                                    # Get columns from first dict
                                    cols = list(self.data[0].keys())
                                    col_str = ", ".join(cols)
                                    val_str = ", ".join([f"%({c})s" for c in cols])
                                    
                                    conflict_clause = f"ON CONFLICT ({self.on_conflict}) DO NOTHING"
                                    
                                    query = f"INSERT INTO {self.table} ({col_str}) VALUES ({val_str}) {conflict_clause}"
                                    cur.executemany(query, self.data)
                                    conn.commit()
                    return UpsertProxy(self.conn_str, self.table, data, on_conflict)
            return TableProxy(self.conn_str, table_name)
            
    return LocalDBClient(db_url)

def clean_text(text: str) -> str:
    """Clean text by removing excessive whitespace."""
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def extract_phrases(text: str) -> List[str]:
    """Extract example phrases from text based on common patterns."""
    phrases = []
    
    # Common prefixes for phrases in these types of books
    prefixes = [
        r'Example Phrase:\s*',
        r'Try saying:\s*',
        r'Script:\s*',
        r'Say:\s*',
        r'Instead of.*?say:\s*',
        r'Phrase:\s*'
    ]
    
    for prefix in prefixes:
        # Look for the prefix followed by the phrase (often in quotes)
        pattern = re.compile(prefix + r'["\']?(.*?)["\']?(?:\.|$|\n)', re.IGNORECASE)
        for match in pattern.finditer(text):
            phrase = match.group(1).strip()
            if len(phrase) > 5:  # Ignore very short matches
                phrases.append(phrase)
                
    # Also look for standalone quoted sentences that might be examples
    # This is more risky but useful for books that just list quotes
    lines = text.split('\n')
    for line in lines:
        line = line.strip()
        # Many books use typographic quotes “ ” or ' '
        if (line.startswith('"') and line.endswith('"')) or \
           (line.startswith("'") and line.endswith("'")) or \
           (line.startswith('“') and line.endswith('”')):
            phrase = line[1:-1].strip()
            if 10 < len(phrase) < 200:  # Reasonable length for a phrase
                phrases.append(phrase)
                
    return list(set(phrases))  # Deduplicate

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="ebooklib")
warnings.filterwarnings("ignore", category=FutureWarning, module="ebooklib")

def parse_epub(file_path: str) -> List[Dict[str, Any]]:
    """Parse EPUB file into hierarchical chunks."""
    book = epub.read_epub(file_path)
    
    title = book.get_metadata('DC', 'title')[0][0] if book.get_metadata('DC', 'title') else Path(file_path).stem
    creator = book.get_metadata('DC', 'creator')[0][0] if book.get_metadata('DC', 'creator') else "Unknown"
    
    chunks = []
    
    # State tracking for hierarchy
    current_h1 = "Introduction"
    current_h2 = ""
    current_h3 = ""
    
    current_content = []
    
    def save_chunk():
        nonlocal current_content
        if not current_content:
            return
            
        content_text = "\n".join(current_content).strip()
        if len(content_text) < 20:  # Skip very short chunks
            current_content = []
            return
            
        # Extract phrases
        phrases = extract_phrases(content_text)
        
        # Determine if it's high value based on presence of phrases
        is_high_value = len(phrases) > 0
        
        chunks.append({
            "book_title": title,
            "author": creator,
            "chapter_name": current_h1,
            "category": current_h2,
            "sub_category": current_h3,
            "chunk_content": content_text,
            "example_phrases": phrases,
            "is_high_value": is_high_value
        })
        current_content = []

    for item in book.get_items():
        if item.get_type() == ebooklib.ITEM_DOCUMENT:
            soup = BeautifulSoup(item.get_content(), 'html.parser')
            
            # Print tags found to debug hierarchy
            # print([tag.name for tag in soup.find_all(['h1', 'h2', 'h3', 'h4', 'p', 'li'])][:10])
            
            # Process elements in order
            for elem in soup.find_all(['h1', 'h2', 'h3', 'h4', 'p', 'li', 'div']):
                # Some EPUBs use div with classes instead of h1/h2
                text = clean_text(elem.get_text())
                if not text:
                    continue
                    
                if elem.name == 'h1':
                    save_chunk()
                    current_h1 = text
                    current_h2 = ""
                    current_h3 = ""
                elif elem.name == 'h2':
                    save_chunk()
                    current_h2 = text
                    current_h3 = ""
                elif elem.name == 'h3':
                    save_chunk()
                    current_h3 = text
                elif elem.name in ['p', 'li', 'h4']:
                    current_content.append(text)
                    
            # Save at the end of each document
            save_chunk()
            
    return chunks

def parse_pdf(file_path: str) -> List[Dict[str, Any]]:
    """Parse PDF file into hierarchical chunks."""
    doc = fitz.open(file_path)
    
    title = doc.metadata.get('title') or Path(file_path).stem
    creator = doc.metadata.get('author') or "Unknown"
    
    chunks = []
    
    current_h1 = "Introduction"
    current_h2 = ""
    current_h3 = ""
    
    current_content = []
    
    def save_chunk():
        nonlocal current_content
        if not current_content:
            return
            
        content_text = "\n".join(current_content).strip()
        if len(content_text) < 20:
            current_content = []
            return
            
        phrases = extract_phrases(content_text)
        is_high_value = len(phrases) > 0
        
        chunks.append({
            "book_title": title,
            "author": creator,
            "chapter_name": current_h1,
            "category": current_h2,
            "sub_category": current_h3,
            "chunk_content": content_text,
            "example_phrases": phrases,
            "is_high_value": is_high_value
        })
        current_content = []

    for page in doc:
        blocks = page.get_text("dict").get("blocks", [])
        for b in blocks:
            if "lines" not in b:
                continue
            
            max_size = 0
            block_text = ""
            for l in b["lines"]:
                for s in l["spans"]:
                    if s["size"] > max_size:
                        max_size = s["size"]
                    block_text += s["text"] + " "
                block_text += "\n"
            
            block_text = clean_text(block_text)
            if not block_text:
                continue
                
            # Heuristics for PDF headings based on font size
            if max_size > 18:
                save_chunk()
                current_h1 = block_text
                current_h2 = ""
                current_h3 = ""
            elif max_size > 14:
                save_chunk()
                current_h2 = block_text
                current_h3 = ""
            elif max_size > 12:
                save_chunk()
                current_h3 = block_text
            else:
                current_content.append(block_text)
                
    save_chunk()
    return chunks

def process_book(file_path: str, test_mode: bool = False):
    """Process a single book."""
    print(f"Processing {file_path}...")
    
    if file_path.endswith('.epub'):
        chunks = parse_epub(file_path)
    elif file_path.endswith('.pdf'):
        chunks = parse_pdf(file_path)
    else:
        print(f"Skipping {file_path} - unsupported format.")
        return
    print(f"Generated {len(chunks)} chunks.")
    
    if not chunks:
        print("No chunks generated. Check parsing logic.")
        return
        
    if test_mode:
        print("\nSample chunk:")
        import json
        # Find a chunk with example phrases if possible
        sample = chunks[0]
        for c in chunks:
            if c["example_phrases"]:
                sample = c
                break
                
        sample_copy = sample.copy()
        sample_copy.pop("embedding", None)
        if len(sample_copy.get("chunk_content", "")) > 500:
            sample_copy["chunk_content"] = sample_copy["chunk_content"][:500] + "... [TRUNCATED]"
        print(json.dumps(sample_copy, indent=2, ensure_ascii=False))
        return
        
    # Process in batches for embeddings and DB insertion
    db = get_db_client()
    batch_size = 50
    
    print("Vectorizing and inserting chunks...")
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i+batch_size]
        
        # Prepare text for embedding (content + phrases)
        texts_to_embed = []
        for c in batch:
            embed_text = c["chunk_content"]
            if c["example_phrases"]:
                embed_text += "\nExample phrases:\n" + "\n".join(c["example_phrases"])
            
            # Truncate to avoid OpenAI 8192 token limit (approx 32000 chars)
            if len(embed_text) > 25000:
                embed_text = embed_text[:25000]
                
            texts_to_embed.append(embed_text)
            
        # Get embeddings
        try:
            embeddings = get_embeddings(texts_to_embed)
            
            # Add embeddings to batch
            for j, chunk in enumerate(batch):
                chunk["embedding"] = embeddings[j]
                
            # Insert into DB
            db.table("book_chunks").upsert(
                batch, 
                on_conflict="book_title,chapter_name,category,sub_category",
                ignore_duplicates=True
            ).execute()
            print(f"Processed batch {i//batch_size + 1}/{(len(chunks)-1)//batch_size + 1}")
        except Exception as e:
            print(f"Error processing batch: {e}")

def process_all_books(directory: str, test_mode: bool = False):
    """Process all EPUB and PDF books in a directory."""
    files = []
    files.extend(glob.glob(os.path.join(directory, "*.epub")))
    files.extend(glob.glob(os.path.join(directory, "*.pdf")))
    
    if not files:
        print(f"No EPUB or PDF files found in {directory}")
        return
        
    print(f"Found {len(files)} book files.")
    for file_path in files:
        process_book(file_path, test_mode)

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Book ingestion: EPUB/PDF -> hierarchical chunks -> vectors"
    )
    parser.add_argument(
        "--input", "-i",
        default="examples/input/books",
        help="Directory of .epub/.pdf books (default: bundled examples/input/books)",
    )
    parser.add_argument(
        "--test", action="store_true",
        help="Dry run: parse + chunk + print a sample chunk, no embeddings, no DB writes",
    )
    args = parser.parse_args()
    process_all_books(args.input, test_mode=args.test)
