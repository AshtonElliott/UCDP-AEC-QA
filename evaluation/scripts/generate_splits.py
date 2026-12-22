import argparse
import json
import random
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluation.scripts.dataset_splits import (SPLITS_PATH, dataset_path,
    dataset_fingerprint, validate_split)


def create_split(records, seed=42, percentages=(10, 10, 80)):
    train_pct, val_pct, _ = percentages
    ids = {str(row['id']) for row in records}
    rng = random.Random(seed)
    answerable = [str(row['id']) for row in records if row.get('answer_labels')]
    no_answer = [str(row['id']) for row in records if not row.get('answer_labels')]
    n_dev = round(len(records) * (train_pct + val_pct) / 100)
    n_val = round(len(records) * val_pct / 100)
    n_dev_answers = round(n_dev * len(answerable) / len(records))
    development = rng.sample(answerable, n_dev_answers) + rng.sample(no_answer, n_dev - n_dev_answers)
    development = set(development)
    yes = sorted(development & set(answerable))
    no = sorted(development & set(no_answer))
    rng.shuffle(yes)
    rng.shuffle(no)
    n_val_answers = round(n_val * len(yes) / n_dev)
    val = set(yes[:n_val_answers] + no[:n_val - n_val_answers])
    train, test = development - val, ids - development
    split = dict(seed=seed, dataset_sha256=dataset_fingerprint(records),
                 train_ids=sorted(train), val_ids=sorted(val), test_ids=sorted(test))
    validate_split(records, split)
    return split


def main():
    parser = argparse.ArgumentParser(description="Create or validate the shared QA splits")
    parser.add_argument("--regenerate", action="store_true",
                        help="Replace the saved splits using the current ground truth")
    parser.add_argument("--split", type=int, nargs=3, metavar=("TRAIN", "VAL", "TEST"),
                        help="Train, validation, and test percentages (default: 10 10 80)")
    args = parser.parse_args()
    percentages = args.split if args.split is not None else (10, 10, 80)
    if min(percentages) <= 0 or sum(percentages) != 100:
        parser.error("--split requires three positive percentages that add up to 100")
    if args.split is not None and SPLITS_PATH.exists() and not args.regenerate:
        parser.error("--split requires --regenerate when splits.json already exists")
    existing = json.loads(SPLITS_PATH.read_text(encoding='utf-8')) if SPLITS_PATH.exists() else None
    rebuild = args.regenerate or existing is None
    result = {}
    for question in (1, 2):
        records = json.loads(dataset_path(question).read_text(encoding='utf-8'))
        saved = existing[f'q{question}'] if existing is not None else None
        if rebuild:
            seed = saved['seed'] if saved is not None else 42
            split = create_split(records, seed=seed, percentages=percentages)
        else:
            split = saved
            validate_split(records, split)
        result[f'q{question}'] = split
        print(f"Q{question}: {len(split['train_ids'])} train, {len(split['val_ids'])} validation, {len(split['test_ids'])} test")
    if rebuild:
        temporary = None
        try:
            with NamedTemporaryFile(mode='w', encoding='utf-8', dir=SPLITS_PATH.parent,
                                    delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(json.dumps(result, indent=2) + '\n')
            temporary.replace(SPLITS_PATH)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        print(f'Saved {SPLITS_PATH}')
    else:
        print('Existing splits validated; no IDs changed.')


if __name__ == '__main__':
    main()
