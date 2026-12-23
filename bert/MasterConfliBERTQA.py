import subprocess
import sys
import argparse
import os
from pathlib import Path

script_dir = Path(__file__).resolve().parent
eval_project_dir = script_dir.parent / "evaluation"

sys.path.insert(0, str(script_dir.parent))
from evaluation.scripts.timings import timed, timed_run


def main():
    parser = argparse.ArgumentParser(description="Run the ConfliBERT QA workflow or a single stage.")
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("run", "train", "tune", "predict", "evaluate"):
        command = actions.add_parser(action)
        command.add_argument("--q", choices=("1", "2", "both"), default="both")
        command.add_argument("--model", required=True, help="Model ID, comma-separated IDs, or all")
        if action != "evaluate":
            command.add_argument("--checkpoint-root", type=Path, default=script_dir,
                                 help="Parent directory for checkpoints and original model thresholds")
        if action in ("run", "train"):
            command.add_argument("--epochs", type=int)
            command.add_argument("--lr", type=float)
            command.add_argument("--batch-size", type=int)
        if action in ("run", "tune", "predict"):
            command.add_argument("--qa-batch-size", type=int, help="Maximum QA windows per inference pass")
        if action in ("run", "predict"):
            command.add_argument("--alpha", type=float)
            command.add_argument("--tau", type=float)
        if action in ("run", "tune", "predict", "evaluate"):
            command.add_argument("--original", action="store_true", help="Use original QA models")
        if action in ("run", "evaluate"):
            command.add_argument("--report", action="store_true", help="Update the shared report")
    args = parser.parse_args()
    stages = ("train", "tune", "predict", "evaluate") if args.action == "run" else (args.action,)
    original = getattr(args, "original", False)
    if original and args.action == "run":
        if any(getattr(args, option) is not None for option in ("epochs", "lr", "batch_size")):
            parser.error("Training options cannot be used with --original")
        stages = stages[1:]
    if getattr(args, "epochs", None) is not None and args.epochs < 1:
        parser.error("--epochs must be positive")
    if getattr(args, "batch_size", None) is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive")

    qa_batch_size = getattr(args, "qa_batch_size", None)
    if qa_batch_size is not None:
        if qa_batch_size < 1:
            parser.error("--qa-batch-size must be positive")
        os.environ["QA_MAX_BATCH"] = str(qa_batch_size)

    from finetuneQA import QUESTION_CONFIG, finetuned_result_filename, get_app, register_finetuned_dir
    questions = (1, 2) if args.q == "both" else (int(args.q),)
    apps = {q: get_app(q) for q in questions}
    keys = apps[questions[0]].MODEL_KEY_TO_NAME
    selected = list(keys) if args.model.lower() == "all" else list(dict.fromkeys(
        value.strip() for value in args.model.split(",")))
    if any(key not in app.MODEL_KEY_TO_NAME for app in apps.values() for key in selected):
        parser.error(f"--model must use IDs from {', '.join(keys)}, or all")
    selection = ",".join(selected)
    checkpoint_root = getattr(args, "checkpoint_root", script_dir).resolve()
    datasets = {q: eval_project_dir / "data" / "groundtruth" / f"ground_truth_q{q}.json" for q in questions}
    for path in datasets.values():
        if not path.is_file():
            parser.error(f"Ground truth file missing: {path}")

    tuned_settings = []
    for stage in stages:
        for q, app in apps.items():
            checkpoint_dir = checkpoint_root / "finetuned_checkpoints" / f"q{q}"
            original_tuning_dir = checkpoint_root / "original_tuning" / f"q{q}"
            cwd = script_dir
            if stage in ("tune", "predict") and not original:
                if not checkpoint_dir.is_dir():
                    parser.error(f"Checkpoint directory missing: {checkpoint_dir}")
                registered = register_finetuned_dir(checkpoint_dir, question=q, app=app)
                missing = [key for key in selected if app.MODEL_KEY_TO_NAME[key] not in registered]
                if missing:
                    parser.error(f"Q{q} checkpoints missing for model IDs: {', '.join(missing)}")
            if stage == "train":
                cmd = ["finetuneQA.py", "--q", str(q), "--model", selection,
                       "--train-data", str(datasets[q]), "--output-dir", str(checkpoint_dir)]
                for option in ("epochs", "lr", "batch_size"):
                    value = getattr(args, option, None)
                    if value is not None:
                        cmd.extend(["--" + option.replace("_", "-"), str(value)])
            elif stage == "tune":
                cmd = ["tune.py", "--q", str(q), "--model", selection]
                if original:
                    cmd.extend(["--original-tuning-dir", str(original_tuning_dir)])
                    tuned_settings.extend(original_tuning_dir / f"{key}.json" for key in selected)
                else:
                    cmd.extend(["--finetuned-dir", str(checkpoint_dir)])
                    for key in selected:
                        name = registered[app.MODEL_KEY_TO_NAME[key]]
                        tuned_settings.append(Path(app.QA_MODELS[name]) / "tuned_params.json")
            elif stage == "predict":
                cmd = [QUESTION_CONFIG[q]["module"] + ".py", "--model", selection, "--test-only"]
                if original:
                    cmd.extend(["--original-tuning-dir", str(original_tuning_dir)])
                else:
                    cmd.extend(["--finetuned-dir", str(checkpoint_dir)])
                for option in ("alpha", "tau"):
                    value = getattr(args, option, None)
                    if value is not None:
                        cmd.extend(["--" + option, str(value)])
            else:
                cwd = eval_project_dir
                cmd = ["main.py", "--pipeline", "--bert", "--q", str(q)]
                slugs = getattr(app, QUESTION_CONFIG[q]["slugs"])
                for key in selected:
                    filename = slugs[app.MODEL_KEY_TO_NAME[key]]
                    cmd.extend(["--prediction-file", filename if original else finetuned_result_filename(filename)])
                if args.report and q == questions[-1]:
                    cmd.append("--report")
            if stage == "evaluate":
                subprocess.run([sys.executable, *cmd], cwd=cwd, check=True)
            else:
                with timed(stage, workflow="extractive", question=q,
                           variant="original" if original else "finetuned"):
                    subprocess.run([sys.executable, *cmd], cwd=cwd, check=True)
        if stage == "tune":
            export_cmd = [sys.executable, "export_thresholds.py"]
            for path in tuned_settings:
                export_cmd.extend(["--settings", str(path)])
            with timed("threshold_export", workflow="extractive"):
                subprocess.run(export_cmd, cwd=script_dir, check=True)


if __name__ == "__main__":
    with timed_run("extractive"):
        main()
