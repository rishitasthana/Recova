import argparse
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recova.rag import build_index

parser = argparse.ArgumentParser(description="Build ReCova's offline policy index")
parser.add_argument("--embedder", default=None)
args = parser.parse_args()
count = build_index(embedder_name=args.embedder)
print(f"Indexed {count} policy clauses with {args.embedder or os.getenv('EMBEDDER', 'hashing-tfidf')}")
