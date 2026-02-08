from datasets import load_dataset
import json

# Load a clean subset of ArXiv papers
print("Downloading ArXiv CS papers...")
# This dataset is ~150MB, perfect size.
dataset = load_dataset("ccdv/arxiv-classification", split="train")

print(f"Writing {len(dataset)} papers to arxiv.jsonl...")

with open("arxiv.jsonl", "w") as f:
    for paper in dataset:
        # We map 'text' (the abstract) to 'body' to match your Rust struct
        json_obj = {
            "title": paper["text"][:100].split('\n')[0], # Use first line as title if title is missing
            "body": paper["text"] # The full abstract/text
        }
        
        # Some datasets have explicit titles, this one puts it all in 'text'.
        # Let's clean it up slightly to ensure we don't break JSON
        if len(json_obj["body"]) > 50:
            f.write(json.dumps(json_obj) + "\n")

print("Done! Ready for indexing.")