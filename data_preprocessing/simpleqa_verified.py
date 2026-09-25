import csv
import json
import random
import urllib.request
import zipfile
from pathlib import Path


def main():
    random.seed(42)
    urllib.request.urlretrieve(
        "https://www.kaggle.com/api/v1/datasets/download/deepmind/simpleqa-verified",
        "data/simpleqa_verified.zip",
    )

    with zipfile.ZipFile("data/simpleqa_verified.zip", "r") as zip_ref:
        zip_ref.extractall("data/")
        
    dataset = []
    with open("data/simpleqa_verified.csv", "r") as fp:
        reader = csv.DictReader(fp)
        for entry in reader:
            dataset.append({
                "index": entry["original_index"],
                "question": entry["problem"],
                "answer": entry["answer"],
                "domain": entry["topic"],
                "answer_type": entry["answer_type"], 
            })
    
    print(f"num test samples: {len(dataset)}")
    with open("data/simpleqa_verified.json", "w") as fp:
        json.dump(dataset, fp)
    
    Path("data/simpleqa_verified.zip").unlink()
    Path("data/simpleqa_verified.csv").unlink()


if __name__ == "__main__":
    main()
