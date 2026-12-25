"""Empirical threshold sweep for semantic caching (paraphrases vs hard negatives).

Evaluates ``LocalHashEmbedder`` + ``extract_signature`` / ``is_compatible``
across cosine thresholds to verify precision against similar-looking prompts
that require different answers.
"""

from __future__ import annotations

import asyncio

from llm_gateway.cache import extract_signature, is_compatible
from llm_gateway.embeddings import LocalHashEmbedder, cosine_similarity

ANCHOR_CASES: list[tuple[str, list[str], list[str]]] = [
    (
        "What is the capital of France?",
        ["what is the capital of france", "Which city is the capital of France?"],
        ["What is the capital of Germany?", "what is the capital of germany?"],
    ),
    (
        "How do I reset my password?",
        ["how do i reset my password", "How do I reset my password!"],
        ["How do I delete my password?", "How do I NOT reset my password?"],
    ),
    (
        "Status of order 1042",
        ["status of order 1042"],
        ["Status of order 1043", "Status of order 2042"],
    ),
    (
        "How do I enable dark mode?",
        ["how do i enable dark mode"],
        ["How do I disable dark mode?"],
    ),
    (
        "What is a Kubernetes liveness probe?",
        ["what is a kubernetes liveness probe"],
        ["What is a Kubernetes readiness probe?"],
    ),
    (
        "Write quicksort in Python",
        ["Show me quicksort code in Python", "write quicksort in python"],
        ["Write quicksort in Rust", "Write mergesort in Python"],
    ),
]

UNRELATED = [
    "What is the weather in Tokyo tomorrow?",
    "How many calories are in a banana?",
    "Suggest a vegetarian dinner recipe.",
]


async def main() -> None:
    embedder = LocalHashEmbedder()
    anchors = []
    for anchor, paraphrases, hard_negs in ANCHOR_CASES:
        anchors.append(
            (
                anchor,
                await embedder.embed(anchor),
                extract_signature(anchor),
                paraphrases,
                hard_negs,
            )
        )

    print("threshold | paraphrase_hits | hard_neg_fp | unrelated_fp")
    print("----------+-----------------+-------------+-------------")
    for threshold in (0.75, 0.80, 0.85, 0.90, 0.95):
        p_hits = 0
        p_total = 0
        hn_fp = 0
        hn_total = 0
        un_fp = 0

        for _, _, _, paraphrases, hard_negs in anchors:
            for q in paraphrases:
                p_total += 1
                qv = await embedder.embed(q)
                qs = extract_signature(q)
                matched = any(
                    is_compatible(qs, a_sig) and cosine_similarity(qv, a_vec) >= threshold
                    for _, a_vec, a_sig, _, _ in anchors
                )
                if matched:
                    p_hits += 1
            for q in hard_negs:
                hn_total += 1
                qv = await embedder.embed(q)
                qs = extract_signature(q)
                matched = any(
                    is_compatible(qs, a_sig) and cosine_similarity(qv, a_vec) >= threshold
                    for _, a_vec, a_sig, _, _ in anchors
                )
                if matched:
                    hn_fp += 1

        for q in UNRELATED:
            qv = await embedder.embed(q)
            qs = extract_signature(q)
            if any(
                is_compatible(qs, a_sig) and cosine_similarity(qv, a_vec) >= threshold
                for _, a_vec, a_sig, _, _ in anchors
            ):
                un_fp += 1

        print(
            f"{threshold:9.2f} | {p_hits:2d}/{p_total:<12d} | "
            f"{hn_fp:2d}/{hn_total:<8d} | {un_fp}/{len(UNRELATED)}"
        )


if __name__ == "__main__":
    asyncio.run(main())
