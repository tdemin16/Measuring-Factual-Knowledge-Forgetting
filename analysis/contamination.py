from __future__ import annotations

import argparse
from pathlib import Path

import pyarrow.dataset as ds


def print_contaminated_entries(directory: Path) -> int:
    dataset = ds.dataset(directory, format="parquet")
    scanner = dataset.scanner(columns=["entity", "answer", "messages"])

    total = 0
    unique_subject_objects = set()
    for batch in scanner.to_batches():
        for row in batch.to_pylist():
            total += 1
            unique_subject_objects.add((row["entity"], row["answer"]))
            print(f"Entry {total}")
            print(f"Entity: {row['entity']}")
            print(f"Answer: {row['answer']}")
            print("Messages:")
            for message in row["messages"]:
                print(f"[{message['role']}]")
                print(message["content"])
            print()

    print(f"Total contaminated entries: {total}")
    print(
        "Unique subject-object contaminated entries: "
        f"{len(unique_subject_objects)}"
    )
    return total


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="List contaminated facts and conversations from Parquet output."
    )
    parser.add_argument("--directory", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print_contaminated_entries(args.directory)


if __name__ == "__main__":
    main()
