import argparse
import csv
import json
from tempfile import NamedTemporaryFile
from pathlib import Path

QA_DIR = Path(__file__).resolve().parent
OUTPUT = QA_DIR.parent / "evaluation" / "extractive_thresholds.csv"
SCORE_COLUMNS = {
    "validation_hasans_token_f1": "hasans_token_f1",
    "validation_noans_accuracy": "no_answer_accuracy",
    "validation_weighted_score": "balanced_score",
}


def saved_settings(root):
    for question in ("q1", "q2"):
        yield from (root / "original_tuning" / question).glob("*.json")
        checkpoints = root / "finetuned_checkpoints" / question
        yield from checkpoints.glob("*/tuned_params.json")


def threshold_row(path):
    params = json.loads(path.read_text(encoding="utf-8"))
    question = params["question"]
    if path.name == "tuned_params.json":
        variant = "fine-tuned"
        info = json.loads(path.with_name("finetune_info.json").read_text(encoding="utf-8"))
        model = info["base_model"]
    else:
        variant = "pretrained"
        model = params["model"]
    return {
        "question": str(question),
        "model": model,
        "variant": variant,
        "alpha": params["alpha"],
        "tau": params["tau"],
        **{column: params[key] for column, key in SCORE_COLUMNS.items()},
        "tuning_objective": params.get("objective", ""),
        "dataset_sha256": params.get("dataset_sha256", ""),
    }


def row_key(row):
    return row["question"], row["model"], row["variant"]


def merge_thresholds(paths, output):
    updates = {}
    for path in paths:
        row = threshold_row(path)
        updates[row_key(row)] = row
    if not updates:
        raise ValueError("No saved threshold settings found.")

    fields = ["question", "model", "variant", "alpha", "tau", *SCORE_COLUMNS,
              "tuning_objective", "dataset_sha256"]
    rows = {}
    if output.exists():
        with output.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            fields.extend(field for field in (reader.fieldnames or []) if field not in fields)
            rows = {row_key(row): row for row in reader}
    for key, row in updates.items():
        rows.setdefault(key, {}).update(row)

    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=output.parent,
                                suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows[key] for key in sorted(rows))
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return len(updates)


def main():
    parser = argparse.ArgumentParser(description="Export saved extractive QA thresholds")
    parser.add_argument("--checkpoint-root", type=Path, default=QA_DIR)
    parser.add_argument("--settings", type=Path, action="append", help="Export only this settings file (repeatable)")
    args = parser.parse_args()
    paths = args.settings if args.settings is not None else sorted(saved_settings(args.checkpoint_root))
    if not paths:
        parser.error("No saved threshold settings found.")
    updated = merge_thresholds(paths, OUTPUT)
    print(f"Updated {updated} rows in {OUTPUT}")


if __name__ == "__main__":
    main()
