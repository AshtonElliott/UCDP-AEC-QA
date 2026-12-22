"""Track development documents and exclude them from final model comparisons."""
import hashlib
import json
import os
import tempfile
from pathlib import Path


def article_hash(context):
    # Also catch the same article under a different ID or with changed whitespace.
    return hashlib.sha256(" ".join(context.split()).encode("utf-8")).hexdigest()


def development_manifest(docs):
    return {
        "development_document_ids": sorted({str(d["id"]) for d in docs}),
        "development_article_hashes": sorted({article_hash(d["context"]) for d in docs}),
    }


def load_manifest(info, info_path, question):
    if info.get("question") != question:
        raise ValueError(f"Wrong question in split metadata: {info_path}")
    required = ("development_document_ids", "development_article_hashes")
    if any(not isinstance(info.get(key), list) or not info[key] for key in required):
        raise ValueError(f"Missing saved development-document list in {info_path}. "
                         "Use a checkpoint created by the current fine-tuning script.")
    ids = {str(x) for x in info["development_document_ids"]}
    hashes = set(info["development_article_hashes"])
    return ids, hashes


def prediction_hash(filepath):
    content = Path(filepath).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


def run_finetuned_inference(process, model_dir, question, **kwargs):
    """Publish exclusions only after successful inference, bound to its output."""
    info_path = Path(model_dir) / "finetune_info.json"
    with info_path.open(encoding="utf-8") as f:
        info = json.load(f)
    ids, hashes = load_manifest(info, info_path, question)
    result = process(**kwargs)
    if result is None:
        return None
    output = Path(result)
    manifest = {"question": question, "development_document_ids": sorted(ids),
                "development_article_hashes": sorted(hashes),
                "prediction_sha256": prediction_hash(output)}
    sidecar = output.with_suffix(".evaluation.json")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=sidecar.parent,
                                         prefix=sidecar.name + ".", suffix=".tmp",
                                         delete=False) as f:
            temporary = Path(f.name)
            json.dump(manifest, f, indent=2)
        os.replace(temporary, sidecar)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return result


def evaluation_exclusions(model_files, question):
    """Exclude the saved development sets from every compared model."""
    ids, hashes = set(), set()
    for filepath in model_files.values():
        filepath = Path(filepath)
        sidecar = filepath.with_suffix(".evaluation.json")
        name = filepath.stem.lower()
        if not sidecar.is_file() and not name.endswith("_finetuned"):
            continue
        if not sidecar.is_file():
            raise ValueError(f"Missing evaluation manifest for {filepath.name}. "
                             "Generate predictions with the current inference script.")
        with sidecar.open(encoding="utf-8") as f:
            info = json.load(f)
        if info.get("prediction_sha256") != prediction_hash(filepath):
            raise ValueError(f"Predictions and evaluation manifest do not match for {filepath.name}. "
                             "Rerun inference before evaluating.")
        excluded_ids, excluded_hashes = load_manifest(info, sidecar, question)
        ids.update(excluded_ids)
        hashes.update(excluded_hashes)
    return ids, hashes


def scope_name(ids, hashes):
    if not ids and not hashes:
        return "full_dataset"
    fingerprint = hashlib.sha256(json.dumps([sorted(ids), sorted(hashes)]).encode()).hexdigest()
    return "unseen_documents:" + fingerprint
