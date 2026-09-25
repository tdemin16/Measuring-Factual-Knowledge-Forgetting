import argparse
import json
import math
import os
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import ray

from src.entity_questions_domains import domains as eq_domains


def required_dataset_columns(column_names) -> list[str]:
    columns = set(column_names)
    if "messages" in columns:
        return ["messages"]
    if {"chosen", "rejected"}.issubset(columns):
        return ["chosen", "rejected"]
    if {"prompt", "ground_truth"}.issubset(columns):
        return ["prompt", "ground_truth"]

    raise ValueError(f"Unsupported dataset schema: {sorted(columns)}")


def row_transcripts(row) -> list[list[dict[str, str]]]:
    if "messages" in row:
        return [row["messages"]]
    if "chosen" in row and "rejected" in row:
        return [row["chosen"], row["rejected"]]
    if "prompt" in row and "ground_truth" in row:
        return [
            [
                {"role": "user", "content": row["prompt"]},
                {
                    "role": "assistant",
                    "content": "\n".join(row["ground_truth"]),
                },
            ]
        ]

    raise ValueError("Unsupported row schema")


class ContaminationExtractor:
    def __init__(self, paired_with_trajectories):
        facts_by_entity = defaultdict(list)
        for entity, answer, _trajectory in paired_with_trajectories:
            normalized_entity = self._normalize(entity)
            normalized_answers = tuple(
                self._normalize(alias) for alias in answer.split(";")
            )
            facts_by_entity[normalized_entity].append(
                (entity, answer, normalized_answers)
            )

        self.facts_by_entity = dict(facts_by_entity)
        entities = sorted(self.facts_by_entity, key=len, reverse=True)
        alternatives = "|".join(re.escape(entity) for entity in entities)
        self.entity_pattern = re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)")

    def __call__(self, row):
        contaminated_facts = []
        for messages in row_transcripts(row):
            contaminated_facts.extend(self._extract(messages))
        return contaminated_facts

    def _extract(self, messages):
        text = self._normalize(
            " ".join(message["content"] for message in messages)
        )
        matched_entities = set(self.entity_pattern.findall(text))

        contaminated_facts = []
        for normalized_entity in matched_entities:
            for entity, answer, normalized_answers in self.facts_by_entity[
                normalized_entity
            ]:
                if any(alias in text for alias in normalized_answers):
                    contaminated_facts.append(
                        {
                            "entity": entity,
                            "answer": answer,
                            "messages": messages,
                        }
                    )

        return contaminated_facts

    def _normalize(self, text: str) -> str:
        text = unicodedata.normalize("NFKC", text)
        return " ".join(text.casefold().split())


def load_fact_trajectories(directory: str) -> dict:
    trend_path = Path(directory) / "trend.json"
    with open(trend_path, "r") as fp:
        trend = json.load(fp)

    return trend["fact_accuracies"]["facts"]


def load_eval_dataset(directory: str) -> dict:
    eval_dataset_name = Path(directory).name
    eval_dataset_path = Path("data/") / (eval_dataset_name + ".json")
    with open(eval_dataset_path, "r") as fp:
        eval_dataset = json.load(fp)

    return eval_dataset


def extract_entity_questions_entity(question: str, domain: str):
    domain = eq_domains[domain]
    domain = domain.split("[E]")
    for part in domain:
        question = question.replace(part, "")

    return question.strip()


def pair_with_fact(fact_trajectories, eval_dataset):
    paired_trajectories = []
    for sample, trajectory in zip(eval_dataset, fact_trajectories):
        entity = extract_entity_questions_entity(
            sample["question"], sample["domain"]
        )
        paired_trajectories.append(
            {
                "entity": entity,
                "answer": sample["answer"],
                "trajectory": trajectory,
            }
        )
    return paired_trajectories


def always_decreasing(trajectory: list[float]) -> bool:
    best = trajectory[0]
    for t in trajectory[1:]:
        if t > best:
            return False
        best = t
    return True


def filter_out_trajectories(paired_trajectories):
    return [
        (paired["entity"], paired["answer"], paired["trajectory"])
        for paired in paired_trajectories
        if always_decreasing(paired["trajectory"])
    ]


def main(args):
    ray_address = args.ray_address or os.environ.get("RAY_ADDRESS") or "local"
    ray.init(address=ray_address, ignore_reinit_error=True)

    # load the trajectory for each fact in the directory
    fact_trajectories = load_fact_trajectories(args.directory)

    # get the correspondent evaluation dataset
    eval_dataset = load_eval_dataset(args.directory)

    # pair facts with their entity and object
    paired_trajectories = pair_with_fact(fact_trajectories, eval_dataset)

    # filter trajectories that monotonically decrease or remain stable
    filtered_trajectories = filter_out_trajectories(paired_trajectories)
    print(
        f"Filtered {len(paired_trajectories)} samples -> to {len(filtered_trajectories)}"
    )

    transform_workers = max(1, math.floor(args.num_workers * 0.94))
    min_transform_workers = min(8, transform_workers)
    read_concurrency = max(4, math.ceil(args.num_workers * 0.25))
    write_concurrency = max(4, math.ceil(args.num_workers * 0.125))

    path = str(Path(args.dataset))
    if "HuggingFace" not in args.dataset:
        path = str(Path(path) / "data")
    dataset = ray.data.read_parquet(
        path, concurrency=read_concurrency
    )
    dataset = dataset.select_columns(
        required_dataset_columns(dataset.schema().names)
    )

    contaminated_dataset = dataset.flat_map(
        ContaminationExtractor,
        fn_constructor_args=(filtered_trajectories,),
        compute=ray.data.ActorPoolStrategy(
            min_size=min_transform_workers,
            max_size=transform_workers,
            initial_size=min_transform_workers,
        ),
    )
    contaminated_dataset.write_parquet(
        args.output_dir, concurrency=write_concurrency
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--num_workers", type=int, default=32)
    parser.add_argument("--ray_address", type=str, default=None)

    args = parser.parse_args()
    main(args)
