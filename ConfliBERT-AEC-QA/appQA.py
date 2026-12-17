# ============================================================================
# ConfliBERT - Conflict & Political Violence NLP Toolkit
# University of Texas at Dallas | Event Data Lab
# ============================================================================

import os
import time
import json
import argparse
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import torch
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.scripts.timings import record_prediction, test_scope, timed

from qa_inference import QA_MAX_BATCH, handle_error, iter_qa_logits, make_qa_model_loader, masked_softmax, qa_context_mask

import numpy as np

# ============================================================================
# CONFIGURATION
# ============================================================================

if torch.cuda.is_available():
    device = torch.device('cuda')
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')

# ConfliBERT-QA is a BERT-base architecture: 512 learned position embeddings is a
# hard ceiling per forward pass. Longer contexts are handled by sliding overlapping
# QA_WINDOW-sized windows across the context and keeping the best-scoring span.
QA_WINDOW = 512
QA_STRIDE = 128
QA_MAX_ANSWER_LENGTH = 50

# Multi-answer extraction. The model assigns a probability to every possible
# span, so it has no notion of "finding" a fixed number of answers: the length
# of the returned list is governed by QA_ANSWER_MIN_RATIO and by overlap
# suppression, not by a top-k cutoff. Lower the ratio to retrieve more.
QA_ANSWER_MIN_RATIO = 0.10      # keep answers scoring >= this fraction of the best
QA_MAX_ANSWERS = 0              # 0 = unlimited; positive values cap the list
QA_CANDIDATES_PER_WINDOW = 200  # spans pulled from each window before merging

# SQuAD 2.0 abstention. The model signals "no answer" by scoring the [CLS] token
# highly. A question is abstained on when the [CLS] logit sum exceeds the best
# span's logit sum by more than this margin. Raise it to abstain less often,
# lower it (negative values allowed) to abstain more often.
QA_NULL_THRESHOLD = 0.0

# SQuAD 2.0 fine-tunes selectable with --model. All are BERT-base, so the
# QA_WINDOW / abstention settings apply to every one of them.
QA_MODELS = {
    "ConfliBERT scr-cased (SQuAD 2.0)": "shreyasmeher/ConfliBERT-scr-cased-squad2",
    "ConfliBERT scr-uncased (SQuAD 2.0)": "shreyasmeher/ConfliBERT-scr-uncased-squad2",
    "ConfliBERT cont-cased (SQuAD 2.0)": "shreyasmeher/ConfliBERT-cont-cased-squad2",
    "ConfliBERT cont-uncased (SQuAD 2.0)": "shreyasmeher/ConfliBERT-cont-uncased-squad2",
    "BERT Base Cased (SQuAD 2.0)": "shreyasmeher/BERT-base-cased-squad2",
    "BERT Base Uncased (SQuAD 2.0)": "shreyasmeher/BERT-base-uncased-squad2",
}
# Each model is ~420 MB; older ones are evicted beyond this many.
QA_MODEL_CACHE_SIZE = 2

MODEL_KEY_TO_NAME = {
    "1": "ConfliBERT scr-uncased (SQuAD 2.0)",
    "2": "ConfliBERT scr-cased (SQuAD 2.0)",
    "3": "ConfliBERT cont-uncased (SQuAD 2.0)",
    "4": "ConfliBERT cont-cased (SQuAD 2.0)",
    "5": "BERT Base Cased (SQuAD 2.0)",
    "6": "BERT Base Uncased (SQuAD 2.0)",
}

MODEL_FILE_SLUGS_Q1 = {
    "ConfliBERT scr-uncased (SQuAD 2.0)": "ConfliBERT-scr-uncased-squad2_results.json",
    "ConfliBERT scr-cased (SQuAD 2.0)": "ConfliBERT-scr-cased-squad2_results.json",
    "ConfliBERT cont-uncased (SQuAD 2.0)": "ConfliBERT-cont-uncased-squad2_results.json",
    "ConfliBERT cont-cased (SQuAD 2.0)": "ConfliBERT-cont-cased-squad2_results.json",
    "BERT Base Cased (SQuAD 2.0)": "BERT-base-cased-squad2_results.json",
    "BERT Base Uncased (SQuAD 2.0)": "BERT-base-uncased-squad2_results.json",
}

# Per-model tuned defaults (calibrated via 5-fold CV to maximize Token F1).
# Overridden if --tau or --alpha flags are passed explicitly on the CLI.
MODEL_TUNED_DEFAULTS_Q1 = {
    "ConfliBERT scr-uncased (SQuAD 2.0)": {"tau": -1.28, "alpha": 0.02},
    "ConfliBERT scr-cased (SQuAD 2.0)": {"tau": 1.95, "alpha": 0.02},
    "ConfliBERT cont-uncased (SQuAD 2.0)": {"tau": 1.60, "alpha": 0.02},
    "ConfliBERT cont-cased (SQuAD 2.0)": {"tau": -2.75, "alpha": 0.02},
    "BERT Base Cased (SQuAD 2.0)": {"tau": 0.89, "alpha": 0.02},
    "BERT Base Uncased (SQuAD 2.0)": {"tau": 0.73, "alpha": 0.02},
    "BERT-base-cased-ft-squad2": {"tau": -4.3, "alpha": 0.02},
    "BERT-base-uncased-ft-squad2": {"tau": -5.05, "alpha": 0.02},
    "ConfliBERT-cont-cased-ft-squad2": {"tau": -7.38, "alpha": 0.02},
    "ConfliBERT-cont-uncased-ft-squad2": {"tau": -2.4, "alpha": 0.04},
    "ConfliBERT-scr-cased-ft-squad2": {"tau": 0.0, "alpha": 0.02},
    "ConfliBERT-scr-uncased-ft-squad2": {"tau": -3.5, "alpha": 0.02},
}


# ============================================================================
# PRETRAINED MODEL LOADING
# ============================================================================

get_qa_model = make_qa_model_loader(QA_MODELS, device, QA_MODEL_CACHE_SIZE)


def qa_extract_answers(context, question, qa_model, qa_tokenizer,
                       tau=QA_NULL_THRESHOLD, alpha=QA_ANSWER_MIN_RATIO,
                       return_raw=False):
    """Extract sufficiently-confident answer spans, best first.

    If return_raw=True, returns (answers, null_diff, raw_candidates).
    """
    is_tf = not isinstance(qa_model, torch.nn.Module)
    # 'only_second' keeps the question intact and windows the context alone.
    inputs = qa_tokenizer(
        question, context,
        return_tensors='tf' if is_tf else 'pt',
        truncation='only_second',
        max_length=QA_WINDOW,
        stride=QA_STRIDE,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding='max_length',
    )
    input_ids = np.asarray(inputs['input_ids'])
    attention_mask = np.asarray(inputs['attention_mask'])
    offsets = np.asarray(inputs['offset_mapping'])

    # Restrict spans to end >= start and no longer than QA_MAX_ANSWER_LENGTH.
    width = input_ids.shape[1]
    ones = np.ones((width, width), dtype=bool)
    span_band = np.triu(ones) & np.tril(ones, QA_MAX_ANSWER_LENGTH - 1)

    # Following the SQuAD 2.0 convention, the null score is the lowest [CLS]
    # score over all windows: one window confidently containing the answer is
    # enough, even if the windows that miss it all vote for "no answer".
    min_null, best_span = np.inf, -np.inf
    candidates = []
    for i, start_logits, end_logits in iter_qa_logits(qa_model, inputs, device):
        mask = qa_context_mask(inputs, i, input_ids, attention_mask, qa_tokenizer)
        if not mask.any():
            continue
        min_null = min(min_null, float(start_logits[0] + end_logits[0]))
        valid = span_band & mask[:, None] & mask[None, :]
        pair = start_logits[:, None] + end_logits[None, :]
        best_span = max(best_span, float(pair[valid].max()))

        starts = masked_softmax(start_logits, mask)
        ends = masked_softmax(end_logits, mask)
        scores = np.where(span_band, starts[:, None] * ends[None, :], 0.0)

        flat = scores.ravel()
        keep = min(QA_CANDIDATES_PER_WINDOW, flat.size)
        for idx in np.argpartition(flat, -keep)[-keep:]:
            score = float(flat[idx])
            if score <= 0.0:
                continue
            start, end = divmod(int(idx), width)
            # Character offsets make spans comparable across overlapping windows.
            char_start, char_end = int(offsets[i][start][0]), int(offsets[i][end][1])
            if char_end <= char_start:
                continue
            candidates.append((score, char_start, char_end))

    null_diff = float(min_null - best_span) if (min_null < np.inf and best_span > -np.inf) else 999.0

    if not candidates:
        if return_raw:
            return [], null_diff, []
        return []

    candidates.sort(key=lambda c: -c[0])
    raw_candidates = []
    raw_spans = []
    for score, char_start, char_end in candidates:
        if any(char_start < e and s < char_end for s, e in raw_spans):
            continue
        text = context[char_start:char_end].strip()
        if not text:
            continue
        raw_spans.append((char_start, char_end))
        raw_candidates.append({
            'answer': text,
            'start': char_start,
            'end': char_end,
            'score': round(float(score), 5),
            'label': 'Answer',
        })

    # Abstention check
    if null_diff > tau:
        answers = []
    else:
        cutoff = raw_candidates[0]['score'] * alpha if raw_candidates else 0.0
        answers = [c for c in raw_candidates if c['score'] >= cutoff]
        if QA_MAX_ANSWERS and len(answers) > QA_MAX_ANSWERS:
            answers = answers[:QA_MAX_ANSWERS]

    if return_raw:
        return answers, null_diff, raw_candidates
    return answers


# ============================================================================
# JSON BATCH PROCESSING
# ============================================================================

def process_json_qa(input_path, output_path=None, model_display_name=None,
                    tau=QA_NULL_THRESHOLD, alpha=QA_ANSWER_MIN_RATIO, test_ids=None):
    """Run QA inference on canonical JSON data."""
    if not model_display_name:
        raise ValueError("model_display_name is required (no default model).")
    from tqdm import tqdm
    start = time.perf_counter()
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if test_ids is not None:
        data = [row for row in data if str(row["id"]) in test_ids]

    details = dict(workflow="extractive", model=model_display_name, question=1,
                   variant="finetuned" if model_display_name.endswith(" [fine-tuned]") else "original")
    with timed("model_load", **details):
        qa_model, qa_tokenizer = get_qa_model(model_display_name)
        if qa_model is None or qa_tokenizer is None:
            raise RuntimeError(f"Could not load {model_display_name}")

    results = []

    with timed("inference", articles=len(data), batch_size=QA_MAX_BATCH, **details):
        for item in tqdm(data, desc=f"QA: {model_display_name}"):
            context = item.get('source_article', item.get('context', ''))
            question = item.get('question', item.get('question1', ''))

            if not context or not question:
                rec = {k: v for k, v in item.items() if k != 'answer_labels'}
                rec['no_answer'] = "No arms or methods mentioned (Geniune No Answer)"
                results.append(rec)
                continue

            try:
                found = qa_extract_answers(
                    str(context), str(question), qa_model, qa_tokenizer,
                    tau=tau, alpha=alpha,
                )
            except Exception as e:
                rec = {k: v for k, v in item.items() if k != 'answer_labels'}
                rec['error'] = handle_error(e)
                rec['no_answer'] = "No arms or methods mentioned (Geniune No Answer)"
                results.append(rec)
                continue

            rec = {k: v for k, v in item.items() if k != 'answer_labels'}
            if found:
                rec.pop('no_answer', None)
                rec['answer_labels'] = [
                    {
                        'text': a['answer'],
                        'start': a['start'],
                        'end': a['end'],
                        'labels': ['Answer'],
                    }
                    for a in found
                ]
            else:
                rec['no_answer'] = "No arms or methods mentioned (Geniune No Answer)"
                rec.pop('answer_labels', None)
            results.append(rec)

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"Results saved to: {output_path} ({len(results)} records)")

    runtime = time.perf_counter() - start
    print(f"Model {model_display_name} finished in {runtime:.1f}s ({runtime / 60:.1f} min)")
    return output_path


# ============================================================================
# COMMAND LINE
# ============================================================================

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_input = os.path.abspath(os.path.join(script_dir, "..", "evaluation", "data", "groundtruth", "ground_truth_q1.json"))
    default_output_dir = os.path.abspath(os.path.join(script_dir, "..", "evaluation", "data", "predictions", "extractive"))

    parser = argparse.ArgumentParser(description="ConfliBERT QA Inference (Question 1: Weapons & Methods)")
    parser.add_argument("--model", type=str, default="all",
                        help="Model to run: 'all' (default), 1-7, or exact model name")
    parser.add_argument("--tau", type=float, default=None,
                        help="Null threshold (default: model-specific tuned default)")
    parser.add_argument("--alpha", type=float, default=None,
                        help="Answer confidence ratio (default: model-specific tuned default)")
    parser.add_argument("--finetuned-dir", type=str, default=None,
                        help="Run the fine-tuned models saved by finetuneQA.py in this folder "
                             "instead of the originals (--model then picks which base models)")

    parser.add_argument("--original-tuning-dir", help="Load validation-tuned thresholds for original models")
    parser.add_argument("--test-only", action="store_true", help="Predict the held-out test articles only")
    args = parser.parse_args()
    split = None
    test_ids = None
    if args.test_only:
        from evaluation.scripts.dataset_splits import load_split

        split = load_split(1)
        test_ids = set(split["test_ids"])

    # Determine models to run (all 7 models)
    if args.model.lower() == "all":
        models_to_run = list(QA_MODELS.keys())
    elif args.model in MODEL_KEY_TO_NAME:
        models_to_run = [MODEL_KEY_TO_NAME[args.model]]
    elif args.model in QA_MODELS:
        models_to_run = [args.model]
    else:
        # Check comma separated
        keys = [k.strip() for k in args.model.split(",")]
        models_to_run = [MODEL_KEY_TO_NAME.get(k, k) for k in keys if MODEL_KEY_TO_NAME.get(k, k) in QA_MODELS]
        if not models_to_run:
            print(f"Error: Unknown model '{args.model}'. Choose from 1-7, 'all', or: {list(QA_MODELS.keys())}")
            exit(1)

    if args.finetuned_dir:
        import sys
        from finetuneQA import register_finetuned_dir
        finetuned_dir = os.path.join(script_dir, args.finetuned_dir)
        finetuned = register_finetuned_dir(finetuned_dir, question=1, app=sys.modules[__name__])
        if args.model.lower() == "all":
            models_to_run = list(finetuned.values())
        else:
            for name in models_to_run:
                if name not in finetuned:
                    print(f"[Warning] No fine-tuned version of '{name}' in {finetuned_dir}; skipping.")
            models_to_run = [finetuned[name] for name in models_to_run if name in finetuned]
        if not models_to_run:
            print(f"Error: No fine-tuned models to run in {finetuned_dir}")
            exit(1)

    print(f"Starting Q1 QA inference (Models: {len(models_to_run)})")

    original_thresholds = {}
    if args.original_tuning_dir and (args.alpha is None or args.tau is None):
        from finetuneQA import load_original_thresholds
        selected_keys = {key: name for key, name in MODEL_KEY_TO_NAME.items() if name in models_to_run}
        original_thresholds = load_original_thresholds(args.original_tuning_dir, 1, selected_keys, QA_MODELS)

    for model_name in models_to_run:
        slug = MODEL_FILE_SLUGS_Q1[model_name]
        if args.finetuned_dir:
            from finetuneQA import load_tuned_params
            saved = (load_tuned_params(QA_MODELS[model_name], 1)
                     if args.tau is None or args.alpha is None else None)
            tuned = saved or {"tau": QA_NULL_THRESHOLD, "alpha": QA_ANSWER_MIN_RATIO}
        else:
            tuned = original_thresholds.get(model_name) or MODEL_TUNED_DEFAULTS_Q1.get(model_name, {"tau": QA_NULL_THRESHOLD, "alpha": QA_ANSWER_MIN_RATIO})
        model_tau = args.tau if args.tau is not None else tuned["tau"]
        model_alpha = args.alpha if args.alpha is not None else tuned["alpha"]

        output_file = os.path.join(default_output_dir, slug)

        inference = process_json_qa
        if args.finetuned_dir:
            from functools import partial
            from evaluation.scripts.evaluation_split import run_finetuned_inference
            inference = partial(run_finetuned_inference, process_json_qa,
                                QA_MODELS[model_name], question=1)

        print(f"  -> Model '{model_name}': using tau={model_tau}, alpha={model_alpha}")
        with timed("prediction", workflow="extractive", model=model_name,
                   question=1, variant="finetuned" if args.finetuned_dir else "original",
                   batch_size=QA_MAX_BATCH) as timing:
            result = inference(
                input_path=default_input,
                test_ids=test_ids,
                output_path=output_file,
                model_display_name=model_name,
                tau=model_tau,
                alpha=model_alpha,
            )
            if result is None:
                raise RuntimeError(f"No predictions were produced for {model_name}")
            predictions = json.loads(Path(result).read_text(encoding="utf-8"))
            if any(row.get("error") for row in predictions):
                timing["status"] = "failed"
            record_prediction(timing, result, len(predictions), test_scope(split) if split else "")

