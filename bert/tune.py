import os
import sys
import json
import argparse
import math
import tempfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.scripts.core import EvaluationEngine
from evaluation.scripts.timings import timed
from qa_inference import QA_MAX_BATCH

TUNING_OBJECTIVE = "hasans_token_f1_70_no_answer_accuracy_30"


def select_validation_records(records, info, question):
    if info.get('question') != question:
        raise ValueError("Checkpoint question does not match the tuning question.")
    from evaluation.scripts.dataset_splits import load_split, require_checkpoint_split
    split = load_split(question, records)
    require_checkpoint_split(info, split)
    validation_ids = set(split['val_ids'])
    development_ids = set(split['train_ids']) | validation_ids
    if not validation_ids or not validation_ids <= development_ids:
        raise ValueError("Checkpoint must contain saved validation and development IDs.")
    selected = [row for row in records if str(row.get('id')) in validation_ids]
    if len(selected) != len(validation_ids) or {str(row['id']) for row in selected} != validation_ids:
        raise ValueError("Validation documents are missing or duplicated in the input data.")
    from evaluation.scripts.evaluation_split import article_hash
    training_ids = development_ids - validation_ids
    training_articles = {article_hash(str(row.get('source_article', row.get('context', ''))))
                         for row in records if str(row.get('id')) in training_ids}
    saved_articles = set(info.get('development_article_hashes', []))
    for row in selected:
        context = row.get('source_article', row.get('context', ''))
        prompt = (row.get('question', row.get('question1', '')) if question == 1
                  else row.get('question2', row.get('question', '')))
        if not context or not prompt:
            raise ValueError(f"Validation document {row['id']} has no article or question.")
        signature = article_hash(str(context))
        if signature not in saved_articles or signature in training_articles:
            raise ValueError(f"Validation article {row['id']} changed or overlaps training data.")
        if any(not isinstance(a.get('text'), str) or not a['text'].strip()
               for a in row.get('answer_labels', [])):
            raise ValueError(f"Invalid validation answer in document {row['id']}.")
    return selected


def tune_balanced(cache_records, gold_dict, max_answers=0):
    gold = {str(key): value for key, value in gold_dict.items()}
    cache = {str(row['id']): row for row in cache_records}
    if not gold or not gold.keys() <= cache.keys():
        raise ValueError("Every validation document needs cached predictions.")
    ids = sorted(gold)
    has_answer = [i for i, key in enumerate(ids) if gold[key]]
    no_answer = [i for i, key in enumerate(ids) if not gold[key]]
    if not has_answer or not no_answer:
        raise ValueError("Balanced tuning needs answerable and no-answer validation documents.")
    diffs = [float(cache[key]['null_diff']) for key in ids]
    if not all(math.isfinite(value) for value in diffs):
        raise ValueError("Validation null scores must be finite.")
    tau_grid = sorted(set(diffs + [0.0, math.nextafter(min(diffs), -math.inf)]))
    alpha_grid = [i / 50 for i in range(51)]
    abstention = [0.0 if gold[key] else 1.0 for key in ids]
    scores = {alpha: [] for alpha in alpha_grid}
    for key in ids:
        candidates = cache[key].get('candidates', [])
        top = candidates[0]['score'] if candidates else 0.0
        seen = {}
        for alpha in alpha_grid:
            predictions = tuple(c.get('text', c.get('answer', '')) for c in candidates
                                if c['score'] >= top * alpha)
            if max_answers:
                predictions = predictions[:max_answers]
            if predictions not in seen:
                seen[predictions] = EvaluationEngine.evaluate_span_and_token_f1(gold[key], list(predictions))[3]
            scores[alpha].append(seen[predictions])
    best, best_rank = None, (-1.0, -1.0)
    for tau in tau_grid:
        for alpha in alpha_grid:
            values = [abstention[i] if diffs[i] > tau else scores[alpha][i] for i in range(len(ids))]
            has_f1 = sum(values[i] for i in has_answer) / len(has_answer)
            no_accuracy = sum(values[i] for i in no_answer) / len(no_answer)
            balanced = 0.7 * has_f1 + 0.3 * no_accuracy
            overall = sum(values) / len(values)
            if (balanced, overall) > best_rank:
                best_rank = (balanced, overall)
                best = {'tau': tau, 'alpha': alpha, 'balanced_score': balanced,
                        'hasans_token_f1': has_f1, 'no_answer_accuracy': no_accuracy,
                        'overall_token_f1': overall}
    return best


def sweep_thresholds(app, question, name, validation):
    from tqdm import tqdm

    gold = {str(row['id']): [a['text'] for a in row.get('answer_labels', [])] for row in validation}
    if not any(gold.values()) or all(gold.values()):
        raise ValueError("Validation needs both answerable and no-answer documents; increase the validation sample.")
    details = dict(workflow="extractive", question=question, model=name, articles=len(validation),
                   variant="finetuned" if name.endswith(" [fine-tuned]") else "original")
    with timed("validation_inference", batch_size=QA_MAX_BATCH, **details):
        model, tokenizer = app.get_qa_model(name)
        if model is None or tokenizer is None:
            raise ValueError(f"Could not load {name}")
        extract = app.qa_extract_answers if question == 1 else app._qa_extract_spans
        cache = []
        for row in tqdm(validation, desc=f"Q{question} validation: {name}"):
            context = str(row.get('source_article', row.get('context', '')))
            prompt = (row.get('question', row.get('question1', '')) if question == 1
                      else row.get('question2', row.get('question', '')))
            extracted = extract(context, str(prompt), model, tokenizer, return_raw=True)
            if not isinstance(extracted, tuple) or len(extracted) != 3:
                raise ValueError(f"No raw candidates returned for validation document {row['id']}")
            _, null_diff, candidates = extracted
            cache.append({'id': str(row['id']), 'null_diff': null_diff, 'candidates': candidates})
    max_answers = app.QA_MAX_ANSWERS
    with timed("threshold_sweep", **details):
        return tune_balanced(cache, gold, max_answers=max_answers)


def save_params(path, result):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         suffix='.tmp', delete=False) as f:
            temporary = Path(f.name)
            json.dump(result, f, indent=2, allow_nan=False)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def print_result(question, name, result):
    print(f"Q{question} {name}: tau={result['tau']:.4f}, alpha={result['alpha']:.2f}; "
          f"weighted score={result['balanced_score']:.3f}, HasAns F1={result['hasans_token_f1']:.3f}, "
          f"NoAns accuracy={result['no_answer_accuracy']:.3f}, overall F1={result['overall_token_f1']:.3f}")


def tune_finetuned_models(finetuned_dir, question, model_spec='all', data_path=None):
    from evaluation.scripts.dataset_splits import dataset_fingerprint
    from finetuneQA import get_app, register_finetuned_dir, checkpoint_signature
    app = get_app(question)
    registered = register_finetuned_dir(str(finetuned_dir), question=question, app=app)
    if model_spec.lower() == 'all':
        names = list(registered.values())
    else:
        names = []
        for token in model_spec.split(','):
            base = app.MODEL_KEY_TO_NAME.get(token.strip(), token.strip())
            if base not in registered:
                raise ValueError(f"No fine-tuned model for {base!r} in {finetuned_dir}")
            names.append(registered[base])
    if not names:
        raise ValueError(f"No fine-tuned models found in {finetuned_dir}")
    data_path = Path(data_path) if data_path else REPO_ROOT / 'evaluation/data/groundtruth' / f'ground_truth_q{question}.json'
    with data_path.open(encoding='utf-8') as f:
        records = json.load(f)
    dataset_sha256 = dataset_fingerprint(records)
    for name in names:
        model_dir = Path(app.QA_MODELS[name])
        signature = checkpoint_signature(model_dir)
        with (model_dir / 'finetune_info.json').open(encoding='utf-8') as f:
            info = json.load(f)
        validation = select_validation_records(records, info, question)
        result = sweep_thresholds(app, question, name, validation)
        max_answers = app.QA_MAX_ANSWERS
        gold_ids = sorted(str(row['id']) for row in validation)
        if checkpoint_signature(model_dir) != signature:
            raise ValueError("Checkpoint changed during tuning; rerun tuning.")
        result.update(question=question, objective=TUNING_OBJECTIVE,
                      validation_document_ids=gold_ids, checkpoint_signature=signature,
                      dataset_sha256=dataset_sha256,
                      max_answers=max_answers)
        save_params(model_dir / 'tuned_params.json', result)
        print_result(question, name, result)


def tune_original_models(output_dir, question, model_spec, data_path=None):
    from evaluation.scripts.dataset_splits import dataset_path, load_split
    from finetuneQA import expand_base_models, get_app

    app = get_app(question)
    path = Path(data_path) if data_path else dataset_path(question)
    records = json.loads(path.read_text(encoding="utf-8"))
    split = load_split(question, records)
    validation_ids = set(split["val_ids"])
    validation = [row for row in records if str(row["id"]) in validation_ids]
    output_dir.mkdir(parents=True, exist_ok=True)
    for key in expand_base_models(app, model_spec):
        if key not in app.MODEL_KEY_TO_NAME:
            raise ValueError(f"Unknown original model ID: {key}")
        name = app.MODEL_KEY_TO_NAME[key]
        result = sweep_thresholds(app, question, name, validation)
        result.update(question=question, model=app.QA_MODELS[name], objective=TUNING_OBJECTIVE,
                      dataset_sha256=split["dataset_sha256"],
                      validation_document_ids=sorted(validation_ids))
        save_params(output_dir / f"{key}.json", result)
        print_result(question, name, result)


def main():
    parser = argparse.ArgumentParser(description="Tune alpha and tau on the checkpoint validation split")
    parser.add_argument("--q", type=int, required=True, choices=(1, 2))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--finetuned-dir", help="Directory containing fine-tuned checkpoints")
    mode.add_argument("--original-tuning-dir", type=Path, help="Output directory for original model thresholds")
    parser.add_argument("--model", default="all", help="Base model key(s), such as '2' or '2,3'")
    parser.add_argument("--data", help="Ground-truth JSON containing the saved validation documents")
    args = parser.parse_args()
    if args.original_tuning_dir is not None:
        tune_original_models(args.original_tuning_dir, args.q, args.model, args.data)
    else:
        tune_finetuned_models(SCRIPT_DIR / args.finetuned_dir, args.q, args.model, args.data)


if __name__ == "__main__":
    main()
