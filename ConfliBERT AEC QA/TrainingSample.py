"""
TrainingSample.py — Stratified 5-Fold Splitter for ConfliBERT QA

Generates deterministic, multi-attribute stratified folds that balance:
  1. Answerability (HasAns vs NoAns)
  2. Document length  (Short <300 / Medium 300-800 / Long >800 words)

The folds are written once to evaluation/data/splits.json and reused
everywhere (training, calibration, evaluation).

Helpers (shorten_json, finetuned_shorten_json) are kept for
backward compatibility but marked deprecated.
"""

import os
import sys
import json
import random
from collections import defaultdict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SPLITS_PATH = os.path.abspath(
    os.path.join(SCRIPT_DIR, "..", "evaluation", "data", "splits.json")
)
GT_DIR = os.path.abspath(
    os.path.join(SCRIPT_DIR, "..", "evaluation", "data", "groundtruth")
)


# STRATIFIED FOLD GENERATION
def compute_doc_stratum(doc):
    """Assigns each document a compound stratum key: (has_ans, length_tier)."""
    has_ans = bool(doc.get("answer_labels"))
    text = doc.get("source_article") or doc.get("context") or ""
    word_count = len(str(text).split())
    if word_count < 300:
        len_tier = "short"
    elif word_count <= 800:
        len_tier = "medium"
    else:
        len_tier = "long"
    return f"ans_{has_ans}__len_{len_tier}"


def generate_stratified_folds(gt_q1_path, gt_q2_path, output_path, n_splits=5, seed=42):
    """
    Build stratified folds from both Q1 and Q2 ground truth files.

    Strategy:
    - Build a union of all document IDs across Q1 and Q2.
    - Stratify using Q1 answerability (since Q1 has the richer HasAns/NoAns
      split at 80/20), combined with document length tiers.
    - For IDs that exist only in Q2 (rare), stratify on Q2 answerability.
    - The same fold assignment is used for both Q1 and Q2 inference so that
      a document's train/test membership is consistent across questions.

    Returns the splits dict (also written to output_path).
    """
    with open(gt_q1_path, "r", encoding="utf-8") as f:
        q1_data = json.load(f)
    with open(gt_q2_path, "r", encoding="utf-8") as f:
        q2_data = json.load(f)

    # Index all docs by ID
    q1_by_id = {str(d["id"]): d for d in q1_data}
    q2_by_id = {str(d["id"]): d for d in q2_data}
    all_ids = sorted(set(q1_by_id) | set(q2_by_id))

    # Assign strata — prefer Q1 doc for stratification (larger HasAns pool)
    strata = defaultdict(list)
    for doc_id in all_ids:
        doc = q1_by_id.get(doc_id) or q2_by_id[doc_id]
        key = compute_doc_stratum(doc)
        strata[key].append(doc_id)

    # Round-robin assignment within each stratum
    rng = random.Random(seed)
    folds = {f"fold_{i}": [] for i in range(n_splits)}
    stratum_stats = {}

    for stratum_key in sorted(strata):
        ids = strata[stratum_key]
        rng.shuffle(ids)
        stratum_stats[stratum_key] = len(ids)
        for idx, doc_id in enumerate(ids):
            folds[f"fold_{idx % n_splits}"].append(doc_id)

    # Sort each fold for reproducibility
    for fold in folds.values():
        fold.sort()

    splits = {
        "metadata": {
            "n_splits": n_splits,
            "seed": seed,
            "total_docs": len(all_ids),
            "q1_docs": len(q1_by_id),
            "q2_docs": len(q2_by_id),
            "strata": stratum_stats,
        },
        "folds": folds,
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)

    # Print summary
    print(f"\n{'='*60}")
    print(f"Stratified {n_splits}-fold splits written to: {output_path}")
    print(f"  Total unique docs: {len(all_ids)}")
    print(f"  Q1 docs: {len(q1_by_id)}, Q2 docs: {len(q2_by_id)}")
    print(f"  Strata: {stratum_stats}")
    for i in range(n_splits):
        print(f"  Fold {i}: {len(folds[f'fold_{i}'])} docs")
    print(f"{'='*60}\n")

    return splits


def load_splits(splits_path):
    """Load and return the splits.json file."""
    with open(splits_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_fold_doc_ids(splits, test_fold):
    """
    Given loaded splits and a test fold index, return (train_ids, test_ids).

    train_ids = union of all folds except the test fold.
    """
    folds = splits["folds"]
    n_splits = splits["metadata"]["n_splits"]
    test_key = f"fold_{test_fold}"
    if test_key not in folds:
        raise ValueError(f"Fold {test_fold} not found in splits (available: 0-{n_splits-1})")

    test_ids = set(folds[test_key])
    train_ids = set()
    for i in range(n_splits):
        if i != test_fold:
            train_ids.update(folds[f"fold_{i}"])

    return train_ids, test_ids


def write_fold_subset(gt_path, doc_ids, output_path):
    """
    Filter a ground truth JSON to only the documents whose IDs are in doc_ids,
    and write the result to output_path.
    """
    with open(gt_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    subset = [d for d in data if str(d["id"]) in doc_ids]
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(subset, f, ensure_ascii=False, indent=2)
    return len(subset)


def write_fold_data(splits_file, test_fold, question, data_dir=None):
    """
    Write train/test JSON subsets for a given fold and question.

    Args:
        splits_file: Path to splits.json.
        test_fold:   Integer index of the held-out test fold.
        question:    1 or 2.
        data_dir:    Root data directory (default: evaluation/data/).

    Returns:
        (train_path, test_path)
    """
    if data_dir is None:
        data_dir = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "evaluation", "data"))

    gt_dir = os.path.join(data_dir, "groundtruth")
    gt_path = os.path.join(gt_dir, f"ground_truth_q{question}.json")

    splits = load_splits(splits_file)
    train_ids, test_ids = get_fold_doc_ids(splits, test_fold)

    fold_dir = os.path.join(data_dir, "fold_data", f"fold_{test_fold}")
    os.makedirs(fold_dir, exist_ok=True)

    train_path = os.path.join(fold_dir, f"train_q{question}.json")
    test_path = os.path.join(fold_dir, f"test_q{question}.json")

    n_train = write_fold_subset(gt_path, train_ids, train_path)
    n_test = write_fold_subset(gt_path, test_ids, test_path)

    print(f"  Fold {test_fold} Q{question}: {n_train} train, {n_test} test docs")
    return train_path, test_path


# DEPRECATED — kept for backward compatibility only
def shorten_json(input_path, output_path, n=100):
    """DEPRECATED: Naive first-N slicing. Use generate_stratified_folds() instead."""
    import warnings
    warnings.warn("shorten_json() is deprecated — use generate_stratified_folds()", DeprecationWarning, stacklevel=2)
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    subset = data[:n]
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(subset, f, ensure_ascii=False, indent=4)


def finetuned_shorten_json(input_path, output_path, n_answers=75, n_no_answers=25, seed=42):
    """DEPRECATED: Fixed-size stratified subset. Use generate_stratified_folds() instead."""
    import warnings
    warnings.warn("finetuned_shorten_json() is deprecated — use generate_stratified_folds()", DeprecationWarning, stacklevel=2)
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    with_answers = [doc for doc in data if doc.get("answer_labels")]
    without_answers = [doc for doc in data if not doc.get("answer_labels")]
    rng = random.Random(seed)
    subset = rng.sample(with_answers, n_answers) + rng.sample(without_answers, n_no_answers)
    rng.shuffle(subset)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(subset, f, ensure_ascii=False, indent=4)
    print(f"Wrote {len(subset)} documents ({n_answers} with answer_labels, "
          f"{n_no_answers} with no_answer) to {output_path}")


if __name__ == "__main__":
    generate_stratified_folds(
        gt_q1_path=os.path.join(GT_DIR, "ground_truth_q1.json"),
        gt_q2_path=os.path.join(GT_DIR, "ground_truth_q2.json"),
        output_path=DEFAULT_SPLITS_PATH,
        n_splits=5,
        seed=42,
    )
