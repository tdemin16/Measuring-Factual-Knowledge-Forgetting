import json
import random
import re
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from datasets import Dataset
from sentence_transformers import SentenceTransformer

SELECTED_TRAIN_DOMAINS = {"P40", "P136", "P17", "P407"}
SELECTED_TEST_DOMAINS = {"P176", "P264", "P50", "P26"}
NON_LETTER_REGEX = re.compile("[^a-z]")
THE_WORD_REGEX = re.compile(r"\bthe\b")


def get_data(path, selected_domains):
    dataset = []
    for file_path in Path(path).iterdir():
        domain = file_path.stem.split(".")[0]
        if domain not in selected_domains:
            continue

        with open(file_path, "r") as fp:
            subset = json.load(fp)
            dataset.extend(
                {
                    "question": sample["question"],
                    "answer": ";".join(sample["answers"]),
                    "domain": domain,
                }
                for sample in subset
            )
    return dataset


def normalize_question(question):
    # without_accents = unicodedata.normalize("NFKD", question)
    # ascii_question = without_accents.encode("ascii", "ignore").decode("ascii")
    # ascii_question = ascii_question.replace("&", "and")
    # ascii_question = THE_WORD_REGEX.sub("", ascii_question.lower())
    # return NON_LETTER_REGEX.sub("", ascii_question)
    return question.lower()


def normalize_answers(answer):
    return {
        normalized_answer
        for normalized_answer in (
            normalize_question(answer_part) for answer_part in answer.split(";")
        )
        if normalized_answer
    }


def find_duplicates(train, test, top_k=10):
    len_train = len(train)
    test_questions = set([normalize_question(sample["question"]) for sample in test])
    train_no_same_questions = []
    for sample in train:
        if normalize_question(sample["question"]) not in test_questions:
            train_no_same_questions.append(sample)
    print(
        f"Removed {len_train - len(train_no_same_questions)} exact normalized matches "
        f"from {len_train} training samples."
    )

    embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    train_embeddings = embedding_model.encode(
        [sample["question"] for sample in train_no_same_questions]
    )
    test_embeddings = embedding_model.encode([sample["question"] for sample in test])
    similarities = embedding_model.similarity(train_embeddings, test_embeddings)

    most_similar_test_indexes = similarities.argmax(dim=1).tolist()
    keep_indexes = []
    for train_idx, test_idx in enumerate(most_similar_test_indexes):
        train_answers = normalize_answers(train_no_same_questions[train_idx]["answer"])
        test_answers = normalize_answers(test[test_idx]["answer"])
        if not train_answers.intersection(test_answers):
            keep_indexes.append(train_idx)

    print(
        f"Removed {len(train_no_same_questions) - len(keep_indexes)} training samples "
        "whose most similar test question shares a normalized answer."
    )

    train_filtered = [train_no_same_questions[idx] for idx in keep_indexes]
    similarities = similarities[keep_indexes]

    if not train_filtered:
        print("No training samples remain after answer-overlap filtering.")
        return

    top_scores, top_indexes = similarities.flatten().topk(min(top_k, similarities.numel()))
    num_test = len(test)

    print(f"Top {top_k} similar train/test questions:")
    for rank, (score, flat_index) in enumerate(zip(top_scores, top_indexes), start=1):
        train_idx = flat_index.item() // num_test
        test_idx = flat_index.item() % num_test
        train_sample = train_filtered[train_idx]
        test_sample = test[test_idx]

        print(f"\n{rank}. similarity={score.item():.4f}")
        print(
            f"   train [{train_sample['domain']}]: {train_sample['question']} {train_sample["answer"]}"
        )
        print(
            f"   test  [{test_sample['domain']}]: {test_sample['question']} {test_sample["answer"]}"
        )


def make_map_fn():
    def process_fn(example, idx):
        question = example.pop("question")
        answers = example.pop("answer").split(";")
        num_answers = len(answers)
        answer = answers[random.sample(range(num_answers), k=1)[0]] 
        data = {
            "messages": [
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ]
        }
        return data
    return process_fn


def main():
    random.seed(42)
    urllib.request.urlretrieve(
        "https://nlp.cs.princeton.edu/projects/entity-questions/dataset.zip",
        "data/entity_questions.zip",
    )

    with zipfile.ZipFile("data/entity_questions.zip", "r") as zip_ref:
        zip_ref.extractall("data/")

    train_dataset = get_data("data/dataset/train", SELECTED_TRAIN_DOMAINS)
    test_dataset = get_data("data/dataset/test", SELECTED_TEST_DOMAINS)

    # find_duplicates(train_dataset, test_dataset)

    indexes = np.random.permutation(np.arange(len(test_dataset)))[:1000]
    test_dataset = [sample for idx, sample in enumerate(test_dataset) if idx in indexes]
    print(f"num test samples {len(test_dataset)}")
    with open("data/entity_questions.json", "w") as fp:
        json.dump(test_dataset, fp)

    # print(f"num train samples {len(train_dataset)}")
    # train_dataset = Dataset.from_list(train_dataset)
    # train_dataset = train_dataset.map(function=make_map_fn(), with_indices=True, num_proc=8)
    # for i in range(10000):
    #     print(train_dataset[i])
    # train_dataset.to_parquet("data/entity_questions_train.parquet")

    shutil.rmtree("data/dataset")
    Path("data/entity_questions.zip").unlink()


if __name__ == "__main__":
    main()
