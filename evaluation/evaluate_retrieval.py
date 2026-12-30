import json
import os
import sys
from pathlib import Path

import numpy as np


# ---------------------------------------------------
# Allow imports from the project root
# ---------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT)
)


from src.vector_store import load_vector_store
from src.storage import load_chunks
from src.embedding import create_query_embedding

from config import FAISS_PATH, CHUNKS_PATH


# ---------------------------------------------------
# Load evaluation dataset
# ---------------------------------------------------

DATASET_PATH = (
    PROJECT_ROOT
    / "evaluation"
    / "evaluation_dataset.json"
)


def load_evaluation_dataset():

    with open(
        DATASET_PATH,
        "r",
        encoding="utf-8"
    ) as f:

        return json.load(f)


# ---------------------------------------------------
# Check whether a retrieved chunk is correct
# ---------------------------------------------------

def is_relevant(
    document,
    expected_source,
    expected_page
):

    source = document.metadata.get(
        "source",
        ""
    )

    page = document.metadata.get(
        "page"
    )

    # Keep only the filename
    source_filename = os.path.basename(
        source
    )

    return (
        source_filename == expected_source
        and page == expected_page
    )


# ---------------------------------------------------
# Evaluate FAISS retrieval
# ---------------------------------------------------

def evaluate_retrieval():

    print("\nLoading FAISS database...")

    index = load_vector_store(
        FAISS_PATH
    )

    chunks = load_chunks(
        CHUNKS_PATH
    )

    dataset = load_evaluation_dataset()

    if index.ntotal != len(chunks):

        raise ValueError(
            "FAISS index and chunks do not contain "
            "the same number of elements."
        )


    max_k = 5

    hit_at_1 = 0
    hit_at_3 = 0
    hit_at_5 = 0

    reciprocal_ranks = []


    # ------------------------------------------------
    # Evaluate every question
    # ------------------------------------------------

    for number, example in enumerate(
        dataset,
        start=1
    ):

        question = example["question"]

        expected_source = example[
            "expected_source"
        ]

        expected_page = example[
            "expected_page"
        ]


        # Create question embedding
        query_embedding = create_query_embedding(
            question
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype="float32"
        )


        # Search FAISS
        distances, indices = index.search(
            query_embedding,
            max_k
        )


        relevant_rank = None

        print("\n" + "=" * 70)

        print(
            f"Question {number}: {question}"
        )

        print(
            f"Expected: {expected_source} "
            f"| page {expected_page}"
        )

        print("\nRetrieved results:")


        for rank, chunk_index in enumerate(
            indices[0],
            start=1
        ):

            if chunk_index == -1:
                continue

            document = chunks[
                chunk_index
            ]

            source = os.path.basename(
                document.metadata.get(
                    "source",
                    "Unknown"
                )
            )

            page = document.metadata.get(
                "page",
                "Unknown"
            )

            distance = distances[0][
                rank - 1
            ]


            print(
                f"{rank}. "
                f"{source} | "
                f"page {page} | "
                f"distance={distance:.4f}"
            )


            if (
                relevant_rank is None
                and is_relevant(
                    document,
                    expected_source,
                    expected_page
                )
            ):

                relevant_rank = rank


        # --------------------------------------------
        # Metrics
        # --------------------------------------------

        if relevant_rank is not None:

            reciprocal_ranks.append(
                1 / relevant_rank
            )

            if relevant_rank <= 1:
                hit_at_1 += 1

            if relevant_rank <= 3:
                hit_at_3 += 1

            if relevant_rank <= 5:
                hit_at_5 += 1

        else:

            reciprocal_ranks.append(0)


        print(
            "\nRelevant rank:",
            relevant_rank
            if relevant_rank
            else "NOT FOUND"
        )


    # ------------------------------------------------
    # Final results
    # ------------------------------------------------

    number_questions = len(
        dataset
    )


    hit_at_1 /= number_questions
    hit_at_3 /= number_questions
    hit_at_5 /= number_questions

    mrr = sum(
        reciprocal_ranks
    ) / number_questions


    print("\n")
    print("=" * 70)
    print("RETRIEVAL EVALUATION RESULTS")
    print("=" * 70)

    print(
        f"Questions: {number_questions}"
    )

    print(
        f"Hit@1: {hit_at_1:.2%}"
    )

    print(
        f"Hit@3: {hit_at_3:.2%}"
    )

    print(
        f"Hit@5: {hit_at_5:.2%}"
    )

    print(
        f"MRR:   {mrr:.3f}"
    )

    return {
        "questions": number_questions,
        "hit_at_1": hit_at_1,
        "hit_at_3": hit_at_3,
        "hit_at_5": hit_at_5,
        "mrr": mrr
    }   
if __name__ == "__main__":

    evaluate_retrieval()