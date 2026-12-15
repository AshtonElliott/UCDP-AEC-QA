import gc
import os
import re
import threading
from collections import OrderedDict

import numpy as np
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer


try:
    QA_MAX_BATCH = int(os.environ.get("QA_MAX_BATCH", "8"))
    if QA_MAX_BATCH < 1:
        raise ValueError
except ValueError as exc:
    raise ValueError("QA_MAX_BATCH must be a positive integer.") from exc


def iter_qa_logits(model, inputs, device):
    model_inputs = {
        key: inputs[key] for key in ("input_ids", "attention_mask", "token_type_ids")
        if key in inputs
    }
    is_torch = isinstance(model, torch.nn.Module)
    for offset in range(0, len(inputs["input_ids"]), QA_MAX_BATCH):
        batch = {key: value[offset:offset + QA_MAX_BATCH] for key, value in model_inputs.items()}
        if is_torch:
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.no_grad():
                outputs = model(**batch)
            starts = outputs.start_logits.float().cpu().numpy()
            ends = outputs.end_logits.float().cpu().numpy()
        else:
            outputs = model(batch)
            starts = np.asarray(outputs.start_logits)
            ends = np.asarray(outputs.end_logits)
        for index, (start, end) in enumerate(zip(starts, ends), offset):
            yield index, start, end


def make_qa_model_loader(models, device, cache_size):
    cache = OrderedDict()
    lock = threading.Lock()

    def get_qa_model(display_name):
        """Return (model, tokenizer) for a model name, loading it if needed."""
        if display_name not in models:
            raise ValueError(
                f"Unknown model: '{display_name}'. Valid options are:\n  "
                + "\n  ".join(f"- {k}" for k in models)
            )
        with lock:
            if display_name in cache:
                cache.move_to_end(display_name)
                return cache[display_name]
            model_id = models[display_name]
            model = AutoModelForQuestionAnswering.from_pretrained(model_id).to(device)
            model.eval()
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            cache[display_name] = (model, tokenizer)
            while len(cache) > cache_size:
                cache.popitem(last=False)
                gc.collect()
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
            return model, tokenizer

    return get_qa_model


def handle_error(e):
    msg = str(e)
    match = re.search(
        r"The size of tensor a \((\d+)\) must match the size of tensor b \((\d+)\)", msg
    )
    if match:
        return f"Error: Input ({match.group(1)} tokens) exceeds model limit ({match.group(2)})"
    match_qa = re.search(r"indices\[0,(\d+)\] = \d+ is not in \[0, (\d+)\)", msg)
    if match_qa:
        return f"Error: Input too long for model (limit: {match_qa.group(2)} tokens)"
    return f"Error: {msg}"

def qa_context_mask(encoding, index, input_ids, attention_mask, tokenizer):
    """Boolean mask of positions that belong to the context, not the question."""
    try:
        seq_ids = encoding.sequence_ids(index)
    except (AttributeError, ValueError):
        seq_ids = None
    if seq_ids is not None:
        return np.array([s == 1 for s in seq_ids], dtype=bool)
    # Slow tokenizers expose no sequence_ids; token_type_ids marks the context as 1.
    token_type_ids = encoding.get('token_type_ids')
    if token_type_ids is None:
        return attention_mask[index].astype(bool)
    types = np.asarray(token_type_ids[index])
    mask = (types == 1) & attention_mask[index].astype(bool)
    mask &= input_ids[index] != tokenizer.sep_token_id
    return mask


def masked_softmax(logits, mask):
    """Softmax restricted to mask; positions outside it receive probability 0."""
    scores = np.where(mask, logits, -np.inf)
    scores = scores - scores.max()
    probs = np.exp(scores)
    total = probs.sum()
    return probs / total if total > 0 else probs
