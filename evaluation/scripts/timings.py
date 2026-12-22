"""Wall-clock measurements shared by prediction, training, and evaluation."""

import csv
import os
import platform
import shutil
import subprocess
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from time import perf_counter

from .evaluation_split import prediction_hash

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "evaluation/data/evaluation_results"
TIMINGS_PATH = RESULTS / "timings.csv"
RUN_ID = "UCDP_TIMING_RUN_ID"
FIELDS = (
    "stage", "model", "question", "variant", "elapsed_seconds", "articles", "hardware",
    "epochs", "batch_size", "prompt", "thinking", "concurrency", "workflow",
    "run_id", "started_at", "prediction_file", "prediction_sha256", "test_scope", "status",
)
RUNTIME_HEADING = "## Prediction runtime"


@lru_cache
def hardware():
    executable = shutil.which("nvidia-smi")
    if executable:
        try:
            result = subprocess.check_output(
                [executable, "--query-gpu=name", "--format=csv,noheader"],
                text=True, stderr=subprocess.DEVNULL, timeout=5,
            )
            names = result.splitlines()
            if names:
                return ", ".join(dict.fromkeys(names))
        except (OSError, subprocess.SubprocessError):
            pass
    return platform.processor() or platform.machine()


def write_timing(row):
    TIMINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with os.fdopen(os.open(TIMINGS_PATH, os.O_RDWR | os.O_CREAT),
                   "r+", encoding="utf-8", newline="") as stream:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        header = next(csv.reader(stream), [])
        if not header:
            writer.writeheader()
        elif tuple(header) != FIELDS:
            rows = list(csv.DictReader(stream, fieldnames=header))
            stream.seek(0)
            writer.writeheader()
            writer.writerows(rows)
            stream.truncate()
        stream.seek(0, os.SEEK_END)
        if row.get("workflow") == "extractive" and row.get("model"):
            model = row["model"].removesuffix(" [fine-tuned]").removesuffix(" (SQuAD 2.0)")
            row = {**row, "model": model}
        writer.writerow(row)
        stream.flush()


@contextmanager
def timed(stage, **metadata):
    row = {
        "run_id": os.environ.get(RUN_ID) or uuid.uuid4().hex,
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stage": stage,
        "hardware": hardware(),
        **metadata,
    }
    started = perf_counter()
    status = "failed"
    try:
        yield row
        status = row.get("status", "ok")
    finally:
        row.update(elapsed_seconds=f"{perf_counter() - started:.6f}", status=status)
        try:
            write_timing(row)
        except OSError as error:
            import sys

            print(f"Unable to save {stage} timing: {error}", file=sys.stderr)


@contextmanager
def timed_run(workflow):
    if RUN_ID in os.environ:
        yield
        return
    os.environ[RUN_ID] = uuid.uuid4().hex
    try:
        with timed("total", workflow=workflow):
            yield
    finally:
        del os.environ[RUN_ID]


def test_scope(split):
    import hashlib

    ids = "\n".join(sorted(split["test_ids"]))
    return hashlib.sha256(f"{split['dataset_sha256']}\n{ids}".encode()).hexdigest()


def record_prediction(row, path, count, scope):
    path = Path(path).resolve()
    filename = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)
    row.update(articles=count, prediction_file=filename, prediction_sha256=prediction_hash(path),
               test_scope=scope)


def format_duration(seconds):
    if seconds < 59.95:
        return f"{seconds:.1f} s"
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours} h {minutes} min {seconds} s"
    return f"{minutes} min {seconds} s"


def runtime_section():
    from .dataset_splits import SPLITS_PATH
    from .report_generator import report_model_and_method

    if not TIMINGS_PATH.is_file() or not SPLITS_PATH.is_file():
        return ""
    import json

    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    scopes = {key[1:]: test_scope(split) for key, split in splits.items()}
    latest = {}
    stages = {}
    with TIMINGS_PATH.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            stage = row["stage"]
            run_key = (row["run_id"], row["question"], row["model"], row["variant"])
            if row["workflow"] == "extractive" and stage in (
                "training", "validation_inference", "threshold_sweep",
            ):
                stages[(*run_key, stage)] = (
                    float(row["elapsed_seconds"]) if row["status"] == "ok" else None
                )
            if (row.get("stage") != "prediction" or row.get("status") != "ok"
                    or not row.get("test_scope") or row["test_scope"] != scopes.get(row["question"])):
                continue
            path = ROOT / row["prediction_file"]
            if not path.is_file() or prediction_hash(path) != row["prediction_sha256"]:
                continue
            key = tuple(row[field] for field in ("question", "model", "variant", "prompt", "thinking"))
            preparation = []
            if row["workflow"] == "extractive":
                preparation.extend(stages.get((*run_key, stage)) for stage in (
                    "validation_inference", "threshold_sweep",
                ))
                if row["variant"] == "finetuned":
                    preparation.append(stages.get((*run_key, "training")))
            latest[key] = row, preparation
    if not latest:
        return ""
    devices = {row["hardware"] for row, _ in latest.values()}
    mixed_hardware = len(devices) > 1
    caption = "Prediction time covers the current held-out articles."
    if not mixed_hardware:
        caption += f" Hardware: {next(iter(devices))}."
    header = "| Model | Q | Method | Test articles | Prediction time | Articles/sec | Workflow time |"
    separator = "|---|---:|---|---:|---:|---:|---:|"
    if mixed_hardware:
        header += " Hardware |"
        separator += "---|"
    lines = [RUNTIME_HEADING, "", caption, "", header, separator]
    for key in sorted(latest):
        row, preparation = latest[key]
        elapsed, articles = float(row["elapsed_seconds"]), int(row["articles"])
        rate = f"{articles / elapsed:.2f}" if elapsed else "—"
        method = "Extractive QA"
        if row["prompt"]:
            thinking = {"on": "T", "off": "NT"}.get(row["thinking"], row["thinking"])
            method = f"{row['prompt'].title()} ({thinking})"
        total = (format_duration(elapsed + sum(preparation))
                 if row["workflow"] == "extractive" and all(seconds is not None for seconds in preparation) else "—")
        model = row["model"]
        if row["workflow"] == "generative":
            from .run_eval import GENERATIVE_REPORT_NAMES
            model = GENERATIVE_REPORT_NAMES.get(model, model)
        model, method = report_model_and_method(model, method, row["variant"])
        fields = [model, row["question"], method, str(articles),
                  format_duration(elapsed), rate, total]
        if mixed_hardware:
            fields.append(row["hardware"])
        lines.append("| " + " | ".join(field.replace("|", "/") for field in fields) + " |")
    lines.extend(["", "Workflow time adds the recorded durations for training, validation "
                      "tuning, and prediction from the same run, where applicable."])
    return "\n".join(lines) + "\n"
