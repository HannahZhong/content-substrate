import os
import re
import sys
import uuid
import subprocess
from pathlib import Path
from typing import List, Dict, Any, Optional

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
    
    # Extract connection info from postgresql URL
    # Format: postgresql://user:password@host:port/dbname
    import urllib.parse
    parsed = urllib.parse.urlparse(db_url)
    
    # Create the client using the local connection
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

def extract_text_from_doc(file_path: str) -> str:
    """Extract plain text from a transcript source.

    Plain-text/subtitle sources (.txt/.vtt/.srt) are read directly; legacy
    macOS Word (.doc) is converted via `textutil`. This adapter layer is what
    lets the same downstream logic (scene detection -> sliding window) run over
    heterogeneous real-world inputs.
    """
    if file_path.lower().endswith((".txt", ".vtt", ".srt")):
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    result = subprocess.run(
        ["textutil", "-convert", "txt", file_path, "-stdout"],
        capture_output=True,
        text=True,
        check=True
    )
    return result.stdout

def is_scene_boundary(line: str) -> bool:
    """Detect if a line represents a scene boundary."""
    line_upper = line.upper()
    if re.search(r'\b(INT|EXT)[.\-]', line_upper) or "[INT" in line_upper or "[EXT" in line_upper:
        return True
    if "CUT TO:" in line_upper or "PAN TO:" in line_upper or "FADE TO:" in line_upper:
        return True
    if "SCENE" in line_upper and re.search(r'\bSCENE\b', line_upper):
        return True
    if "(V.O.)" in line_upper or "NARRATOR:" in line_upper:
        return True
    if line.startswith('[') and line.endswith(']'):
        return True
    return False

def parse_transcript(text: str) -> List[Dict[str, Any]]:
    """Parse transcript text into structured scenes and lines."""
    scenes = []
    current_scene = []
    
    season = 1
    episode = 1
    
    lines = text.split('\n')
    
    # Updated regex to support lowercase names and parentheses (e.g. "Gabrielle (to John):")
    speaker_pattern = re.compile(r'^\s*([A-Z][a-zA-Z0-9 .\'\-()]{1,40})\s*:{1,2}\s*(.+)$')
    # Regex for season/episode: "1X01: PILOT"
    ep_pattern = re.compile(r'^\s*(\d+)[xX](\d+)')
    
    empty_line_count = 0
    
    for line in lines:
        line = line.strip()
        
        if not line:
            empty_line_count += 1
            if empty_line_count >= 2 and current_scene:
                # Double empty line is a scene break
                scenes.append({
                    "season": season,
                    "episode": episode,
                    "lines": current_scene
                })
                current_scene = []
            continue
            
        empty_line_count = 0
        
        # Check for season/episode header
        ep_match = ep_pattern.match(line)
        if ep_match:
            # Save previous scene BEFORE updating season/episode
            if current_scene:
                scenes.append({
                    "season": season,
                    "episode": episode,
                    "lines": current_scene
                })
                current_scene = []
            season = int(ep_match.group(1))
            episode = int(ep_match.group(2))
            continue
            
        # Check for scene boundary
        if is_scene_boundary(line):
            if current_scene:
                scenes.append({
                    "season": season,
                    "episode": episode,
                    "lines": current_scene
                })
                current_scene = []
            continue
            
        # Check for speaker line
        # Ignore stage directions fully enclosed in parentheses
        if line.startswith('(') and line.endswith(')'):
            continue
            
        # Sometimes stage directions are mixed with speaker, but let's try to extract speaker
        speaker_match = speaker_pattern.match(line)
        if speaker_match:
            speaker = speaker_match.group(1).strip()
            # Normalize speaker name (e.g., BREE -> Bree)
            speaker = speaker.title()
            spoken_text = speaker_match.group(2).strip()
            
            # Remove inline stage directions like "MARY ALICE: (sighs) Hello."
            spoken_text = re.sub(r'\(.*?\)', '', spoken_text).strip()
            
            if spoken_text:
                current_scene.append({
                    "speaker": speaker,
                    "text": spoken_text
                })
                
    if current_scene:
        scenes.append({
            "season": season,
            "episode": episode,
            "lines": current_scene
        })
        
    return scenes

def is_too_short(text: str) -> bool:
    """Check if text is just a short filler word."""
    text = re.sub(r'[^a-zA-Z]', '', text).lower()
    fillers = {'oh', 'ah', 'hmm', 'um', 'yeah', 'yes', 'no', 'ok', 'okay', 'wow', 'hey'}
    return text in fillers or len(text) < 3

def generate_chunks(scenes: List[Dict[str, Any]], show_name: str = "Example Show") -> List[Dict[str, Any]]:
    """Generate sliding window chunks from scenes."""
    chunks = []
    
    # Track scene ID per episode
    scene_counters = {}
    
    for scene in scenes:
        season = scene["season"]
        episode = scene["episode"]
        lines = scene["lines"]
        
        if not lines:
            continue
            
        ep_key = f"S{season:02d}E{episode:02d}"
        if ep_key not in scene_counters:
            scene_counters[ep_key] = 1
        else:
            scene_counters[ep_key] += 1
            
        scene_id = f"{ep_key}_Scene_{scene_counters[ep_key]:02d}"
        
        # If scene is very short (< 3 lines), make it a single chunk
        if len(lines) < 3:
            full_text = "\n".join([f"{l['speaker']}: {l['text']}" for l in lines])
            target_speaker = lines[0]["speaker"]
            target_text = lines[0]["text"]
            
            if not is_too_short(target_text):
                chunks.append({
                    "show_name": show_name,
                    "season": season,
                    "episode": episode,
                    "scene_id": scene_id,
                    "target_speaker": target_speaker,
                    "context_text": "",
                    "target_text": target_text,
                    "reaction_text": "",
                    "full_chunk": full_text
                })
            continue
            
        # Sliding window
        for i, target_line in enumerate(lines):
            target_text = target_line["text"]
            
            if is_too_short(target_text):
                continue
                
            # Context: 3-5 lines before
            context_start = max(0, i - 4)
            context_lines = lines[context_start:i]
            context_text = "\n".join([f"{l['speaker']}: {l['text']}" for l in context_lines])
            
            # Reaction: 1-2 lines after
            reaction_end = min(len(lines), i + 3)
            reaction_lines = lines[i+1:reaction_end]
            reaction_text = "\n".join([f"{l['speaker']}: {l['text']}" for l in reaction_lines])
            
            # Full chunk
            full_lines = context_lines + [target_line] + reaction_lines
            full_chunk = "\n".join([f"{l['speaker']}: {l['text']}" for l in full_lines])
            
            chunks.append({
                "show_name": show_name,
                "season": season,
                "episode": episode,
                "scene_id": scene_id,
                "target_speaker": target_line["speaker"],
                "context_text": context_text,
                "target_text": target_text,
                "reaction_text": reaction_text,
                "full_chunk": full_chunk
            })
            
    return chunks

def process_transcript(file_path: str, test_mode: bool = False, show_name: str = "Example Show"):
    """Main pipeline function."""
    print(f"Extracting text from {file_path}...")
    text = extract_text_from_doc(file_path)
    
    if test_mode:
        text = "\n".join(text.split('\n')[:1000])
        print("TEST MODE: Only processing first 1000 lines.")
    
    print("Parsing scenes...")
    scenes = parse_transcript(text)
    print(f"Found {len(scenes)} scenes.")
    
    print("Generating chunks...")
    chunks = generate_chunks(scenes, show_name=show_name)
    print(f"Generated {len(chunks)} chunks.")
    
    if test_mode:
        print("\nSample chunk with context:")
        import json
        for chunk in chunks:
            if chunk["context_text"]:
                sample = chunk.copy()
                sample.pop("embedding", None)
                print(json.dumps(sample, indent=2, ensure_ascii=False))
                break
        return
        
    # Process in batches for embeddings and DB insertion
    db = get_db_client()
    batch_size = 100
    
    print("Vectorizing and inserting chunks...")
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i+batch_size]
        
        # Get embeddings
        texts_to_embed = [c["full_chunk"] for c in batch]
        embeddings = get_embeddings(texts_to_embed)
        
        # Add embeddings to batch
        for j, chunk in enumerate(batch):
            chunk["embedding"] = embeddings[j]
            
        # Insert into DB
        try:
            db.table("transcript_chunks").upsert(
                batch, 
                on_conflict="show_name,season,episode,scene_id,target_text",
                ignore_duplicates=True
            ).execute()
            print(f"Processed batch {i//batch_size + 1}/{(len(chunks)-1)//batch_size + 1}")
        except Exception as e:
            print(f"Error inserting batch: {e}")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Transcript ingestion: script/subtitle -> scene chunks -> vectors"
    )
    parser.add_argument(
        "--input", "-i",
        default="examples/input/transcript_sample.txt",
        help="Path to a .doc/.txt transcript (default: bundled synthetic sample)",
    )
    parser.add_argument(
        "--show-name", default="Example Show",
        help="Value stored in transcript_chunks.show_name (default: 'Example Show')",
    )
    parser.add_argument(
        "--test", action="store_true",
        help="Dry run: parse + chunk + print a sample chunk, no embeddings, no DB writes",
    )
    args = parser.parse_args()
    process_transcript(args.input, test_mode=args.test, show_name=args.show_name)
