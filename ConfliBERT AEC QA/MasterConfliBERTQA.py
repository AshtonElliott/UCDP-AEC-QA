import subprocess
import sys
import os
import json
import argparse

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "evaluation"))
DATA_DIR = os.path.join(EVAL_DIR, "data")
GT_DIR = os.path.join(DATA_DIR, "groundtruth")
RESULTS_DIR = os.path.join(DATA_DIR, "ConfliBERT Results")
DEFAULT_SPLITS = os.path.join(DATA_DIR, "splits.json")


# CLI
def build_parser():
    parser = argparse.ArgumentParser(
        description="Master Runner: ConfliBERT QA Training, Inference, and Evaluation Pipeline"
    )

    # Question filter (harmonized with evaluation/main.py --q)
    parser.add_argument(
        "-q", "--question", type=int, choices=[1, 2], default=None,
        help="Run Question 1 (Weapons) or Question 2 (Damage) only. Default: both"
    )

    # Model selector
    parser.add_argument(
        "--model", type=str, default="all",
        help="BERT model to run ('all', 1-7, or comma-separated e.g. '2,5'). Default: 'all'"
    )

    # Fine-tuning modes 
    parser.add_argument(
        "--finetune", action="store_true",
        help="Train models on training folds before inference. Default: False"
    )
    parser.add_argument(
        "--use-finetuned", action="store_true",
        help="Run inference on existing fine-tuned weights in finetuned_q1/q2 without retraining."
    )
    parser.add_argument(
        "--inference-only", action="store_true",
        help="Alias for --use-finetuned."
    )

    # Cross-validation control 
    parser.add_argument(
        "--fold", type=str, default="all",
        help="Which test fold to run: 'all' (0-4 complete OOF), or '0'..'4' for a single fold. Default: 'all'"
    )

    # Data paths
    parser.add_argument(
        "--splits-file", type=str, default=DEFAULT_SPLITS,
        help="Path to stratified splits JSON file. Default: evaluation/data/splits.json"
    )

    # Pipeline controls 
    parser.add_argument(
        "--cache-raw", action="store_true",
        help="Dump raw candidate logits for offline tuning and skip evaluation."
    )
    parser.add_argument(
        "--eval-mode", type=str, choices=["all", "bert", "generative"], default="all",
        help="Evaluation scope in evaluation/main.py: 'all' (Generative LLMs + BERT, default), 'bert', or 'generative'."
    )
    parser.add_argument(
        "--skip-eval", action="store_true",
        help="Skip running the downstream evaluation pipeline at the end."
    )
    parser.add_argument(
        "--report-only", action="store_true",
        help="Skip all BERT work. Just regenerate evaluation_report.md from existing data."
    )

    return parser


def parse_args():
    parser = build_parser()
    args = parser.parse_args()

    # Normalize aliases
    if args.inference_only:
        args.use_finetuned = True

    # Mutual exclusion checks
    if args.finetune and args.use_finetuned:
        parser.error("--finetune and --use-finetuned are mutually exclusive.")
    if args.report_only and (args.finetune or args.use_finetuned):
        parser.error("--report-only cannot be combined with --finetune or --use-finetuned.")

    # cache-raw implies skip-eval
    if args.cache_raw:
        args.skip_eval = True

    return args


# FOLD / SPLIT HELPERS
def ensure_splits_exist(splits_file):
    """Generate splits.json directly if it doesn't exist yet."""
    if os.path.isfile(splits_file):
        return
    print(f"[MasterRunner] splits.json not found at {splits_file}, generating...")
    sys.path.insert(0, SCRIPT_DIR)
    from TrainingSample import generate_stratified_folds
    gt_q1 = os.path.join(GT_DIR, "ground_truth_q1.json")
    gt_q2 = os.path.join(GT_DIR, "ground_truth_q2.json")
    generate_stratified_folds(gt_q1, gt_q2, splits_file)


def resolve_folds(fold_arg, splits_file):
    """
    Returns a list of fold indices to run.
    'all' -> [0, 1, 2, 3, 4], 'N' -> [N]
    """
    with open(splits_file, "r", encoding="utf-8") as f:
        splits = json.load(f)
    n_splits = splits["metadata"]["n_splits"]

    if fold_arg.lower() == "all":
        return list(range(n_splits))
    else:
        try:
            fold = int(fold_arg)
            if fold < 0 or fold >= n_splits:
                raise ValueError
            return [fold]
        except ValueError:
            print(f"[Error] Invalid --fold value '{fold_arg}'. Must be 'all' or 0-{n_splits-1}.")
            sys.exit(1)


def write_fold_data(splits_file, test_fold, question):
    """Delegates to TrainingSample.write_fold_data()."""
    sys.path.insert(0, SCRIPT_DIR)
    from TrainingSample import write_fold_data as _write_fold_data
    return _write_fold_data(splits_file, test_fold, question, data_dir=DATA_DIR)


# EXECUTION STEPS
def run_finetune(question, model, train_data_path, fold_idx):
    """Fine-tune BERT model(s) on training data for a given fold."""
    output_dir = os.path.join(SCRIPT_DIR, f"finetuned_q{question}", f"fold_{fold_idx}")
    cmd = [
        sys.executable, "finetuneQA.py",
        "--question", str(question),
        "--train-data", train_data_path,
        "--base-model", model,
        "--output-dir", output_dir,
        "--val-frac", "0",  # No internal val split — the fold IS the held-out test
    ]
    print(f"\n--- Fine-tuning Q{question} model={model} fold={fold_idx} ---")
    subprocess.run(cmd, cwd=SCRIPT_DIR, check=True)
    return output_dir


def run_inference(question, model, finetuned_dir=None, cache_raw=False, input_path=None, output_dir=None, output_file=None):
    """Run inference via appQA.py or appQAQ2.py."""
    app_script = "appQA.py" if question == 1 else "appQAQ2.py"
    cmd = [sys.executable, app_script, "--model", model]

    if finetuned_dir:
        cmd.extend(["--finetuned-dir", finetuned_dir])
    if cache_raw:
        cmd.append("--cache-raw")
    if input_path:
        cmd.extend(["--input", input_path])
    if output_dir:
        cmd.extend(["--output-dir", output_dir])
    if output_file:
        cmd.extend(["--output-file", output_file])

    print(f"\n--- Inference Q{question} model={model} finetuned={finetuned_dir or 'base'} input={input_path or 'default'} ---")
    subprocess.run(cmd, cwd=SCRIPT_DIR, check=True)


def run_evaluation(question=None, eval_mode="all"):
    """Run the evaluation pipeline (evaluation/main.py)."""
    # Ensure master_evaluation_artifact.json exists so generative LLM metrics are preserved
    target_art = os.path.join(EVAL_DIR, "data", "evaluation_results", "master_evaluation_artifact.json")
    source_art = os.path.join(EVAL_DIR, "data", "evaluation_results", "master_evaluation_artifact_bert+generative.json")
    if not os.path.exists(target_art) and os.path.exists(source_art):
        import shutil
        shutil.copyfile(source_art, target_art)
        print(f"[MasterRunner] Seeded master_evaluation_artifact.json from existing baseline artifact.")

    cmd = [sys.executable, "main.py", "--pipeline", "--report"]
    if eval_mode == "bert":
        cmd.append("--bert")
    elif eval_mode == "generative":
        cmd.append("--generative")

    if question:
        cmd.extend(["--q", str(question)])
    print(f"\n=== Running Evaluation Pipeline (mode={eval_mode}) ===")
    subprocess.run(cmd, cwd=EVAL_DIR, check=True)


def merge_oof_predictions(folds):
    """
    Concatenate per-fold test predictions from fold_data/fold_{k}/
    into the master results files in evaluation/data/ConfliBERT Results/.
    """
    if not folds:
        return

    fold_0_dir = os.path.join(DATA_DIR, "fold_data", f"fold_{folds[0]}")
    if not os.path.isdir(fold_0_dir):
        return

    # Find all result JSONs generated in fold 0
    result_files = [f for f in sorted(os.listdir(fold_0_dir)) if f.endswith("_results.json") or f.endswith("_results2.json")]

    for fname in result_files:
        merged_docs = []
        found_folds = 0
        for fold_idx in folds:
            fpath = os.path.join(DATA_DIR, "fold_data", f"fold_{fold_idx}", fname)
            if os.path.isfile(fpath):
                with open(fpath, "r", encoding="utf-8") as fh:
                    merged_docs.extend(json.load(fh))
                found_folds += 1

        out_path = os.path.join(RESULTS_DIR, fname)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(merged_docs, fh, indent=2, ensure_ascii=False)
        print(f"\n[OOF Assembly] Merged {len(merged_docs)} predictions across {found_folds} folds -> {out_path}")


def main():
    args = parse_args()

    # Report-only mode: just regenerate the evaluation report 
    if args.report_only:
        run_evaluation(question=args.question, eval_mode=args.eval_mode)
        return

    # Determine which questions to run  
    questions = [args.question] if args.question else [1, 2]

    # Determine execution mode 
    if args.finetune:
        # Full fine-tuning + inference with cross-validation
        ensure_splits_exist(args.splits_file)
        folds = resolve_folds(args.fold, args.splits_file)

        print(f"\n{'='*60}")
        print(f"MODE: Fine-tune + Inference")
        print(f"  Models: {args.model}")
        print(f"  Questions: {questions}")
        print(f"  Folds: {folds}")
        print(f"  Splits: {args.splits_file}")
        print(f"{'='*60}")

        for fold_idx in folds:
            print(f"\n{'='*40} FOLD {fold_idx} {'='*40}")
            fold_dir = os.path.join(DATA_DIR, "fold_data", f"fold_{fold_idx}")
            for q in questions:
                train_path, test_path = write_fold_data(args.splits_file, fold_idx, q)
                ft_dir = run_finetune(q, args.model, train_path, fold_idx)

                if len(folds) == 1:
                    # Single fold test: output directly to ConfliBERT Results
                    run_inference(
                        q, args.model,
                        finetuned_dir=ft_dir,
                        cache_raw=args.cache_raw,
                        input_path=test_path,
                    )
                else:
                    # Multi-fold: output per-fold predictions to fold_dir, then merge
                    run_inference(
                        q, args.model,
                        finetuned_dir=ft_dir,
                        cache_raw=args.cache_raw,
                        input_path=test_path,
                        output_dir=fold_dir,
                    )

        # If multi-fold, merge all fold predictions into standard results files
        if len(folds) > 1 and not args.cache_raw:
            merge_oof_predictions(folds)

    elif args.use_finetuned:
        # Inference-only using existing checkpoints
        print(f"\n{'='*60}")
        print(f"MODE: Inference on existing fine-tuned weights")
        print(f"  Models: {args.model}")
        print(f"  Questions: {questions}")
        print(f"{'='*60}")

        for q in questions:
            ft_dir = os.path.join(SCRIPT_DIR, f"finetuned_q{q}")
            if not os.path.isdir(ft_dir):
                print(f"[Warning] Fine-tuned dir not found: {ft_dir} — skipping Q{q}")
                continue
            run_inference(q, args.model, finetuned_dir=ft_dir, cache_raw=args.cache_raw)

    else:
        # Default: base model inference (no training, no fine-tuned weights)
        print(f"\n{'='*60}")
        print(f"MODE: Base model inference")
        print(f"  Models: {args.model}")
        print(f"  Questions: {questions}")
        print(f"{'='*60}")

        for q in questions:
            run_inference(q, args.model, cache_raw=args.cache_raw)

    # Run evaluation pipeline 
    if not args.skip_eval:
        run_evaluation(question=args.question, eval_mode=args.eval_mode)
    else:
        print("\n[Skipped] Evaluation pipeline (--skip-eval or --cache-raw)")


if __name__ == "__main__":
    main()
