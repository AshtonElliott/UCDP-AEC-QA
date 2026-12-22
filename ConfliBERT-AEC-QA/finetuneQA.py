# ============================================================================
# ConfliBERT QA Fine-tuning (Q1: Weapons & Methods, Q2: Damaged Infrastructure)
#
# Fine-tunes one of the PyTorch SQuAD 2.0 checkpoints from appQA.py / appQAQ2.py
# on your own labelled data, using the same windowing (QA_WINDOW / stride) and
# the same [CLS]-as-null convention that the inference code uses for abstention.
#
# Input: canonical JSON, the same format process_json_qa reads:
#   [{"id": ..., "source_article" | "context": "...",
#     "question1" | "question2" | "question": "...",
#     "answer_labels": [{"text": "...", "start": 12, "end": 30, "labels": [...]}],
#     "no_answer": "..."}   # genuine no-answer records have no answer_labels
#   ]
#
# Only the QA (span extraction) model is fine-tuned. The Q2 infrastructure
# labels ('Energy', 'Water', ...) are assigned afterwards by appQAQ2's lexicon +
# zero-shot classifier; the "labels" in your ground truth are ignored here.
#
# Usage:
#   python finetuneQA.py --q 1 --train-data q1_labels.json --model all
#   python finetuneQA.py --q 2 --train-data q2_labels.json --model all
#
# With several base models ('all' = 2-7, or a list like '2,3,5') each one is
# saved to its own subfolder, e.g. finetuned_checkpoints/q1/ConfliBERT-scr-uncased-squad2.
#
# Afterwards, call register_finetuned_model(<output dir>, question=1|2) before
# running inference, then re-tune tau/alpha with tune.py: the defaults in the
# app modules were calibrated for the original checkpoints, not yours.
# ============================================================================

import gc
import os
import re
import sys
import json
import inspect
import argparse
import importlib
import hashlib
import math
from pathlib import Path

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForQuestionAnswering,
    TrainingArguments,
    Trainer,
    default_data_collator,
)

# ============================================================================
# PER-QUESTION CONFIGURATION
# ============================================================================

# Each question maps to the app module that runs inference for it, the JSON
# keys that module reads the question from (first present wins, mirroring its
# process_json_qa), and the names of its per-model tables.
QUESTION_CONFIG = {
    1: {
        'module': 'appQA',
        'question_keys': ('question', 'question1'),
        'slugs': 'MODEL_FILE_SLUGS_Q1',
        'defaults': 'MODEL_TUNED_DEFAULTS_Q1',
        'slug_suffix': '_q1_finetuned.json',
    },
    2: {
        'module': 'appQAQ2',
        'question_keys': ('question2', 'question'),
        'slugs': 'MODEL_FILE_SLUGS_Q2',
        'defaults': 'MODEL_TUNED_DEFAULTS_Q2',
        'slug_suffix': '_q2_finetuned.json',
    },
}


def get_app(question):
    """Import and return the inference module for question 1 or 2."""
    if int(question) not in QUESTION_CONFIG:
        raise ValueError(f"question must be one of {sorted(QUESTION_CONFIG)}, got {question!r}")
    return importlib.import_module(QUESTION_CONFIG[int(question)]['module'])


# ============================================================================
# DATA LOADING
# ============================================================================

def load_training_docs(path, question_keys, allowed_ids=None):
    """Canonical JSON -> list of documents with their gold answer spans.

    Each document is {'id', 'context', 'question', 'spans': [(start, end), ...]}.
    Text-only labels are matched exactly against the context (all occurrences).
    Only records without answer labels are negative (no-answer) documents.
    """
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    docs, recovered_labels = [], 0
    for n, item in enumerate(data):
        if allowed_ids is not None and str(item.get('id')) not in allowed_ids:
            continue
        context = item.get('source_article', item.get('context', ''))
        question = ''
        for key in question_keys:
            if item.get(key):
                question = item[key]
                break
        if not context or not question:
            continue
        context, question = str(context), str(question)

        spans = set()
        for s in item.get('answer_labels') or []:
            start, end = s.get('start'), s.get('end')
            if start is None and end is None:
                text = s.get('text')
                matches = (list(re.finditer(re.escape(text), context))
                           if isinstance(text, str) and text.strip() else [])
                if not matches:
                    raise ValueError(
                        f"Document {item.get('id', n)!r}: answer text {text!r} "
                        "cannot be located exactly in its context. Fix the annotation."
                    )
                spans.update((m.start(), m.end()) for m in matches)
                recovered_labels += 1
                continue
            if (not isinstance(start, int) or not isinstance(end, int)
                    or not 0 <= start < end <= len(context)):
                raise ValueError(
                    f"Document {item.get('id', n)!r}: invalid answer offsets "
                    f"({start!r}, {end!r}). Fix the annotation."
                )
            spans.add((start, end))
        docs.append({'id': str(item.get('id', n)), 'context': context,
                     'question': question, 'spans': sorted(spans)})

    if recovered_labels:
        print(f"Recovered character offsets for {recovered_labels} text-only answer label(s).")
    return docs


# ============================================================================
# FEATURE CREATION
# ============================================================================

class QAFeatures(Dataset):
    def __init__(self, features):
        self.features = features

    def __len__(self):
        return len(self.features)

    def __getitem__(self, i):
        return {k: torch.tensor(v) for k, v in self.features[i].items()}


def _window_stride(app, tokenizer, question):
    """Stride used at inference for this question, or None if it cannot be windowed.

    appQAQ2 shrinks the stride when a long question leaves little room for
    context, and refuses questions that leave less than QA_MIN_CONTEXT. appQA
    uses a fixed QA_STRIDE. Training mirrors whichever applies.
    """
    min_context = getattr(app, 'QA_MIN_CONTEXT', None)
    if min_context is None:
        return app.QA_STRIDE
    n_special = tokenizer.num_special_tokens_to_add(pair=True)
    n_question = len(tokenizer(question, add_special_tokens=False)['input_ids'])
    room = app.QA_WINDOW - n_question - n_special
    if room < min_context:
        return None
    return min(app.QA_STRIDE, room // 2)


def build_features(docs, tokenizer, app):
    """Tokenize documents into windowed training features with start/end labels.

    For each window, every gold span that fits fully inside it becomes one
    feature (label = that span's first/last token). A window containing no gold
    span gets a single [CLS] feature (index 0), the same position the inference
    code reads as the null score. A window is never labelled null when it holds
    a gold span, which matters for multi-answer documents: otherwise the span
    that lives in another window would teach the model to abstain on windows
    that contain a different, perfectly valid answer.
    """
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer is required (offset mappings are used).")

    features, skipped_docs = [], 0
    keep_keys = ('input_ids', 'attention_mask', 'token_type_ids')
    for doc in docs:
        stride = _window_stride(app, tokenizer, doc['question'])
        if stride is None:
            skipped_docs += 1
            continue
        enc = tokenizer(
            doc['question'], doc['context'],
            truncation='only_second',
            max_length=app.QA_WINDOW,
            stride=stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding='max_length',
        )
        for i, offsets in enumerate(enc['offset_mapping']):
            seq_ids = enc.sequence_ids(i)
            ctx_tokens = [t for t, s in enumerate(seq_ids) if s == 1]
            if not ctx_tokens:
                continue
            first, last = ctx_tokens[0], ctx_tokens[-1]
            base = {k: enc[k][i] for k in keep_keys if k in enc}

            labels = []
            for s_char, e_char in doc['spans']:
                if offsets[first][0] <= s_char and offsets[last][1] >= e_char:
                    ts, te = first, last
                    while ts <= te and offsets[ts][0] <= s_char:
                        ts += 1
                    while te >= first and offsets[te][1] >= e_char:
                        te -= 1
                    labels.append((ts - 1, te + 1))
            for start_pos, end_pos in (labels or [(0, 0)]):
                features.append({**base, 'start_positions': start_pos,
                                 'end_positions': end_pos})

    if skipped_docs:
        print(f"[Warning] Skipped {skipped_docs} document(s) whose question leaves "
              f"under {app.QA_MIN_CONTEXT} tokens of context per window.")
    return QAFeatures(features)


# ============================================================================
# TRAINING
# ============================================================================

def _resolve_base_model(app, base_model):
    """Accept '1'-'7', a QA_MODELS display name, a HF id, or a local path."""
    name = app.MODEL_KEY_TO_NAME.get(str(base_model), base_model)
    model_id = app.QA_MODELS.get(name, name)
    return name, model_id


def expand_base_models(app, spec):
    """'all', a comma-separated list, or a single model -> list of base model specs.

    'all' means every PyTorch model in MODEL_KEY_TO_NAME (2-7); model 1 is
    TensorFlow-only. A single spec is returned unchanged so HF ids and local
    paths that happen to contain commas are not split.
    """
    spec = str(spec).strip()
    if spec.lower() == 'all':
        return [k for k, name in app.MODEL_KEY_TO_NAME.items()]
    if spec in app.MODEL_KEY_TO_NAME or spec in app.QA_MODELS or ',' not in spec:
        return [spec]
    return [s.strip() for s in spec.split(',') if s.strip()]


def model_dir_name(app, base_model):
    """Folder-safe name for a base model, e.g. 'ConfliBERT-scr-uncased-squad2'."""
    _, model_id = _resolve_base_model(app, base_model)
    name = os.path.basename(str(model_id).rstrip('/\\'))
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)


def finetune_qa(train_json, base_model, output_dir, question=1, epochs=3, lr=3e-5,
                batch_size=8, grad_accum=2, seed=42,
                warmup_ratio=0.1, weight_decay=0.01, timing=None):
    """Fine-tune a QA model for question 1 or 2 and save it to output_dir."""
    app = get_app(question)
    cfg = QUESTION_CONFIG[int(question)]
    base_name, base_id = _resolve_base_model(app, base_model)
    print(f"Question {question} | base model: {base_name} ({base_id})")

    from evaluation.scripts.dataset_splits import load_split
    with open(train_json, encoding='utf-8') as f:
        split = load_split(question, json.load(f))
    train_ids, val_ids = set(split['train_ids']), split['val_ids']
    if timing is not None:
        timing["articles"] = len(train_ids)
    development_ids = train_ids | set(val_ids)
    docs = load_training_docs(train_json, cfg['question_keys'], allowed_ids=development_ids)
    if {str(d['id']) for d in docs} != development_ids:
        raise ValueError('Some split documents could not be loaded for training.')
    train_docs = [d for d in docs if str(d['id']) in train_ids]
    val_docs = [d for d in docs if str(d['id']) in set(val_ids)]
    n_neg = sum(not d['spans'] for d in train_docs)
    n_spans = sum(len(d['spans']) for d in train_docs)
    print(f"Documents: {len(train_docs)} train ({n_neg} no-answer, {n_spans} gold spans), "
          f"{len(val_docs)} validation")

    tokenizer = AutoTokenizer.from_pretrained(base_id)
    model = AutoModelForQuestionAnswering.from_pretrained(base_id)

    train_ds = build_features(train_docs, tokenizer, app)
    val_ds = build_features(val_docs, tokenizer, app) if val_docs else None
    print(f"Features (windows): {len(train_ds)} train, {len(val_ds) if val_ds else 0} validation")

    # transformers 4.40-4.x argument names changed across minor versions.
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    eval_key = 'eval_strategy' if 'eval_strategy' in ta_params else 'evaluation_strategy'
    args_kwargs = dict(
        output_dir=output_dir,
        num_train_epochs=epochs,
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        gradient_accumulation_steps=grad_accum,
        weight_decay=weight_decay,
        fp16=torch.cuda.is_available(),
        save_strategy='epoch',
        save_total_limit=1,
        logging_steps=25,
        seed=seed,
        report_to='none',
    )
    # Transformers 5 uses fractional warmup_steps instead of warmup_ratio.
    if 'warmup_ratio' in ta_params:
        args_kwargs['warmup_ratio'] = warmup_ratio
    else:
        args_kwargs['warmup_steps'] = warmup_ratio
    if val_ds is not None:
        args_kwargs[eval_key] = 'epoch'
        args_kwargs['load_best_model_at_end'] = True
        args_kwargs['metric_for_best_model'] = 'eval_loss'
        args_kwargs['greater_is_better'] = False
    training_args = TrainingArguments(**args_kwargs)

    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=default_data_collator,
    )
    if 'processing_class' in inspect.signature(Trainer.__init__).parameters:
        trainer_kwargs['processing_class'] = tokenizer
    else:
        trainer_kwargs['tokenizer'] = tokenizer
    trainer = Trainer(**trainer_kwargs)
    Path(output_dir, 'tuned_params.json').unlink(missing_ok=True)
    trainer.train()
    state = trainer.state
    best_epoch = None
    if state.best_model_checkpoint:
        best_step = int(Path(state.best_model_checkpoint).name.rsplit("-", 1)[-1])
        best_epoch = next(
            (entry["epoch"] for entry in reversed(state.log_history)
             if entry.get("step") == best_step and "eval_loss" in entry),
            None,
        )

    os.makedirs(output_dir, exist_ok=True)
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    from evaluation.scripts.evaluation_split import development_manifest
    info = {
        'question': int(question),
        'base_model': base_id,
        'train_data': os.path.abspath(train_json),
        'epochs': epochs, 'learning_rate': lr, 'batch_size': batch_size,
        'best_epoch': best_epoch, 'best_validation_loss': state.best_metric,
        'grad_accum': grad_accum, 'seed': seed, 'split_seed': split['seed'],
        'dataset_sha256': split['dataset_sha256'],
        'window': app.QA_WINDOW, 'stride': app.QA_STRIDE,
        'held_out_document_ids': val_ids,
        **development_manifest(docs),
    }
    with open(os.path.join(output_dir, 'finetune_info.json'), 'w', encoding='utf-8') as f:
        json.dump(info, f, indent=2)
    print(f"Fine-tuned model saved to: {output_dir}")
    print("Training and validation documents are recorded in finetune_info.json "
          "and excluded from final evaluation.")
    return output_dir


# ============================================================================
# USING THE FINE-TUNED MODEL WITH appQA.py / appQAQ2.py
# ============================================================================

def checkpoint_signature(model_dir):
    folder = Path(model_dir)
    digest = hashlib.sha256((folder / 'finetune_info.json').read_bytes())
    weights = sorted(set(folder.glob('*.safetensors')) | set(folder.glob('pytorch_model*.bin')))
    if not weights:
        raise ValueError(f"No saved model weights in {folder}")
    for path in weights:
        stat = path.stat()
        digest.update(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


def load_tuned_params(model_dir, question):
    path = Path(model_dir) / 'tuned_params.json'
    if not path.exists():
        return None
    with path.open(encoding='utf-8') as f:
        params = json.load(f)
    if params.get('question') != question or params.get('checkpoint_signature') != checkpoint_signature(model_dir):
        raise ValueError(f"Tuned parameters do not match this checkpoint: {path}. Rerun tuning.")
    tau, alpha = params.get('tau'), params.get('alpha')
    if not isinstance(tau, (int, float)) or not math.isfinite(tau):
        raise ValueError(f"Invalid tau in {path}")
    if not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError(f"Invalid alpha in {path}")
    return {'tau': float(tau), 'alpha': float(alpha)}


def load_original_thresholds(directory, question, model_names, models):
    from evaluation.scripts.dataset_splits import load_split

    paths = {name: Path(directory) / f"{key}.json" for key, name in model_names.items()}
    paths = {name: path for name, path in paths.items() if path.is_file()}
    if not paths:
        return {}
    split = load_split(question)
    expected_ids = sorted(split["val_ids"])
    thresholds = {}
    for name, path in paths.items():
        params = json.loads(path.read_text(encoding="utf-8"))
        tau, alpha = params.get("tau"), params.get("alpha")
        if (params.get("question") != question or params.get("model") != models[name]
                or params.get("dataset_sha256") != split["dataset_sha256"]
                or params.get("validation_document_ids") != expected_ids
                or not isinstance(tau, (int, float)) or not math.isfinite(tau)
                or not isinstance(alpha, (int, float)) or not 0 <= alpha <= 1):
            raise ValueError(f"{path}: thresholds do not match the active model and split. Rerun tuning.")
        thresholds[name] = params
    return thresholds


def register_finetuned_model(model_dir, question=1, display_name=None,
                             tau=None, alpha=None, app=None, results_file=None):
    """Make a saved model selectable in appQA (question=1) or appQAQ2 (question=2).

    Call before get_qa_model / process_json_qa of that module. tau and alpha are
    placeholders (the module's untuned defaults) until you tune them with
    tune.py for this model. Pass app=sys.modules['__main__'] when calling
    from appQA / appQAQ2 run as a script: importing them by name would register
    into a second copy of the module. Returns the display name to pass as
    model_display_name.
    """
    app = app or get_app(question)
    cfg = QUESTION_CONFIG[int(question)]
    display_name = display_name or f"ConfliBERT Q{int(question)} fine-tuned"
    if results_file is None:
        slug = "".join(c if c.isalnum() or c in "-_" else "-" for c in display_name.lower()).replace("_", "-")
        results_file = f"{slug}{cfg['slug_suffix']}"
    app.QA_MODELS[display_name] = os.path.abspath(model_dir)
    getattr(app, cfg['slugs'])[display_name] = results_file
    getattr(app, cfg['defaults'])[display_name] = {
        "tau": app.QA_NULL_THRESHOLD if tau is None else tau,
        "alpha": app.QA_ANSWER_MIN_RATIO if alpha is None else alpha,
    }
    return display_name


def find_finetuned_models(finetuned_dir):
    """Model folders under finetuned_dir: the folder itself and/or its subfolders."""
    candidates = [finetuned_dir] + [
        os.path.join(finetuned_dir, name) for name in sorted(os.listdir(finetuned_dir))
        if not name.startswith('checkpoint-')
    ]
    return [d for d in candidates
            if os.path.isfile(os.path.join(d, 'config.json'))]


def finetuned_result_filename(filename):
    return filename.removesuffix('_original.json') + '_finetuned.json'


def register_finetuned_dir(finetuned_dir, question=1, app=None):
    """Register every fine-tuned model under finetuned_dir with appQA / appQAQ2.

    Each model is named '<original display name> [fine-tuned]' and writes its
    results next to the original's with the fine-tuned variant suffix, e.g.
    conflibert-scr-uncased_q1_finetuned.json, which the evaluation
    pipeline picks up as a separate model. Returns {base model display name
    (or base model id when it is not one of QA_MODELS): fine-tuned display name}.
    """
    app = app or get_app(question)
    cfg = QUESTION_CONFIG[int(question)]
    original_slugs = getattr(app, cfg['slugs'])
    id_to_name = {model_id: name for name, model_id in app.QA_MODELS.items()}

    registered = {}
    for model_dir in find_finetuned_models(finetuned_dir):
        base_id = None
        info_path = os.path.join(model_dir, 'finetune_info.json')
        if os.path.isfile(info_path):
            with open(info_path, 'r', encoding='utf-8') as f:
                base_id = json.load(f).get('base_model')
        base_name = id_to_name.get(base_id)
        folder = os.path.basename(os.path.abspath(model_dir))
        if base_name:
            display_name = f"{base_name} [fine-tuned]"
            results_file = finetuned_result_filename(original_slugs[base_name])
        else:
            display_name = f"{folder} [fine-tuned]"
            results_file = f"{folder.lower().replace('_', '-').removesuffix('-squad2')}{cfg['slug_suffix']}"
        register_finetuned_model(model_dir, question=question, display_name=display_name,
                                 app=app, results_file=results_file)
        registered[base_name or base_id or folder] = display_name
    return registered


# ============================================================================
# COMMAND LINE
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune ConfliBERT QA on labelled JSON data")
    parser.add_argument("--q", type=int, choices=sorted(QUESTION_CONFIG), default=1,
                        help="1 = Weapons & Methods (appQA), 2 = Damaged Infrastructure (appQAQ2)")
    parser.add_argument("--train-data", required=True,
                        help="Full ground-truth JSON matching splits.json")
    parser.add_argument("--model", default="2",
                        help="1-7, 'all' (2-7), a comma-separated list such as '2,3,5', "
                             "a QA_MODELS name, a HF model id, or a local path (default: 2). "
                             "Model 1 is TensorFlow-only and not supported.")
    parser.add_argument("--output-dir", default=None,
                        help="Where to save the model (default: finetuned_checkpoints/q<question>). With "
                             "several base models, each is saved to a subfolder of this directory.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2,
                        help="Gradient accumulation steps (effective batch = batch-size x this)")
    parser.add_argument("--seed", type=int, default=42)
    cli = parser.parse_args()

    app = get_app(cli.q)
    base_models = expand_base_models(app, cli.model)
    out_root = cli.output_dir or os.path.join(SCRIPT_DIR, "finetuned_checkpoints", f"q{cli.q}")

    results = {}
    from evaluation.scripts.timings import timed

    for i, base_model in enumerate(base_models, 1):
        if len(base_models) > 1:
            print(f"\n=== [{i}/{len(base_models)}] base model {base_model} ===")
        try:
            output_dir = (out_root if len(base_models) == 1
                          else os.path.join(out_root, model_dir_name(app, base_model)))
            with timed("training", workflow="extractive", model=_resolve_base_model(app, base_model)[0],
                       question=cli.q, variant="finetuned", batch_size=cli.batch_size,
                       epochs=cli.epochs) as timing:
                results[base_model] = finetune_qa(
                    train_json=cli.train_data,
                    base_model=base_model,
                    output_dir=output_dir,
                    question=cli.q,
                    epochs=cli.epochs,
                    lr=cli.lr,
                    batch_size=cli.batch_size,
                    grad_accum=cli.grad_accum,
                    seed=cli.seed,
                    timing=timing,
                )
        except Exception as e:
            if len(base_models) == 1:
                raise
            print(f"[Error] Fine-tuning {base_model} failed: {e}")
            results[base_model] = None
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if len(base_models) > 1:
        print("\n=== Summary ===")
        for base_model, output_dir in results.items():
            print(f"  {base_model}: {output_dir or 'FAILED'}")
        if not all(results.values()):
            sys.exit(1)
