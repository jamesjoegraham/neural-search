from datasets import load_dataset
import json

# SWITCH 1: Use 'wikimedia/wikipedia' instead of 'wikipedia'
# SWITCH 2: Use the date-stamp format '20231101.simple'
print("Downloading Simple Wikipedia (Wikimedia version)...")
dataset = load_dataset("wikimedia/wikipedia", "20231101.simple", split="train")

print(f"Writing {len(dataset)} articles to wiki.jsonl...")

with open("wiki.jsonl", "w") as f:
    for article in dataset:
        # The structure is standard: 'title' and 'text'
        json_obj = {
            "title": article["title"],
            "body": article["text"]
        }
        f.write(json.dumps(json_obj) + "\n")

print("Done!")