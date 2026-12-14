import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.scripts.dataset_splits import (SPLITS_PATH, dataset_path,
    dataset_fingerprint, validate_split)


def create_split(records, seed=42):
    ids = {str(row['id']) for row in records}
    rng = random.Random(seed)
    answerable = [str(row['id']) for row in records if row.get('answer_labels')]
    no_answer = [str(row['id']) for row in records if not row.get('answer_labels')]
    n_dev = round(len(records) * .20)
    n_val = round(len(records) * .10)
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
    existing = json.loads(SPLITS_PATH.read_text(encoding='utf-8')) if SPLITS_PATH.exists() else None
    result = {}
    for question in (1, 2):
        records = json.loads(dataset_path(question).read_text(encoding='utf-8'))
        if existing is not None:
            split = existing[f'q{question}']
            validate_split(records, split)
        else:
            split = create_split(records)
        result[f'q{question}'] = split
        print(f"Q{question}: {len(split['train_ids'])} train, {len(split['val_ids'])} validation, {len(split['test_ids'])} test")
    if existing is None:
        SPLITS_PATH.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
        print(f'Saved {SPLITS_PATH}')
    else:
        print('Existing splits validated; no IDs changed.')


if __name__ == '__main__':
    main()
