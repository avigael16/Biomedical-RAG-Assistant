import json
import os
from datetime import datetime


EVALUATION_LOG = "evaluation/evaluation_candidates.json"


def log_evaluation_candidate(question, sources):

    os.makedirs(
        os.path.dirname(EVALUATION_LOG),
        exist_ok=True
    )

    if os.path.exists(EVALUATION_LOG):

        with open(
            EVALUATION_LOG,
            "r",
            encoding="utf-8"
        ) as f:

            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = []

    else:
        data = []


    retrieved_sources = []

    for rank, doc in enumerate(
        sources,
        start=1
    ):

        retrieved_sources.append(
            {
                "rank": rank,
                "source": os.path.basename(
                    doc.metadata.get(
                        "source",
                        "Unknown"
                    )
                ),
                "page": doc.metadata.get(
                    "page",
                    None
                )
            }
        )


    example = {
        "question": question,
        "retrieved_sources": retrieved_sources,
        "validated": False,
        "expected_source": None,
        "expected_page": None,
        "created_at": datetime.now().isoformat()
    }


    data.append(example)


    with open(
        EVALUATION_LOG,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            data,
            f,
            indent=4,
            ensure_ascii=False
        )