import os

import numpy as np
import torch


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
