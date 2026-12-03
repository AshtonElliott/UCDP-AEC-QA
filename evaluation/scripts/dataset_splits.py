"""Shared, fixed document splits for QA training and evaluation."""
import hashlib
import json
from pathlib import Path

from .evaluation_split import article_hash

REPO_ROOT = Path(__file__).resolve().parents[2]
SPLITS_PATH = REPO_ROOT / 'ConfliBERT-AEC-QA' / 'splits.json'


def dataset_path(question):
    return REPO_ROOT / 'evaluation/data/groundtruth' / f'ground_truth_q{question}.json'


def dataset_fingerprint(records):
    ordered = sorted(records, key=lambda row: str(row['id']))
    return hashlib.sha256(json.dumps(ordered, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()


def validate_split(records, split):
    ids = [str(row['id']) for row in records]
    if len(set(ids)) != len(ids):
        raise ValueError('Dataset contains duplicate document IDs.')
    groups = {}
    for name in ('train', 'val', 'test'):
        values = split[f'{name}_ids']
        if not isinstance(values, list) or not values or any(not isinstance(v, str) for v in values):
            raise ValueError(f'{name}_ids must be a nonempty list of string IDs.')
        if len(set(values)) != len(values):
            raise ValueError(f'Duplicate IDs in {name}_ids.')
        groups[name] = set(values)
    if any(groups[a] & groups[b] for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test'))):
        raise ValueError('Train, validation and test IDs overlap.')
    if set.union(*groups.values()) != set(ids):
        raise ValueError('Split IDs do not cover exactly the current dataset.')
    if split['dataset_sha256'] != dataset_fingerprint(records):
        raise ValueError('Dataset changed since splits.json was saved. Review the split before proceeding.')
    seen = {}
    for row in records:
        doc_id = str(row['id'])
        group = next(name for name, values in groups.items() if doc_id in values)
        context = row.get('source_article', row.get('context', row.get('data', {}).get('source_article', '')))
        if not context or not context.strip():
            raise ValueError(f'Missing article text for {doc_id}.')
        digest = article_hash(context)
        if digest in seen and seen[digest] != group:
            raise ValueError('Duplicate article text crosses dataset splits.')
        seen[digest] = group
    return groups


def load_split(question, records=None, path=None):
    path = Path(path) if path is not None else SPLITS_PATH
    with path.open(encoding='utf-8') as f:
        split = json.load(f)[f'q{question}']
    if records is None:
        with dataset_path(question).open(encoding='utf-8') as f:
            records = json.load(f)
    validate_split(records, split)
    return split


def require_checkpoint_split(info, split):
    development = set(split['train_ids']) | set(split['val_ids'])
    if ({str(v) for v in info.get('development_document_ids', [])} != development
            or {str(v) for v in info.get('held_out_document_ids', [])} != set(split['val_ids'])):
        raise ValueError('Checkpoint split does not match splits.json. Use matching checkpoints.')
