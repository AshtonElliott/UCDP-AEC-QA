import subprocess
import sys
import os
import argparse

script_dir = os.path.dirname(os.path.abspath(__file__))
eval_project_dir = os.path.abspath(os.path.join(script_dir, "..", "evaluation"))

parser = argparse.ArgumentParser(description="Master Runner: ConfliBERT QA Pipeline")
parser.add_argument("--model", type=str, default="all", help="Model to run ('all' or specific model)")
parser.add_argument("--base-model", type=str, default="all", help="Model to run Finetuning ('all' or specific model)")
parser.add_argument("--tau", type=float, default=None, help="Null threshold override")
parser.add_argument("--alpha", type=float, default=None, help="Answer confidence ratio override")
parser.add_argument("--cache-raw", action="store_true", help="Cache raw candidate pools")
parser.add_argument("--skip-eval", action="store_true", help="Skip running evaluation pipeline at the end")
parser.add_argument("--finetuned-dir", type=str, default=None,
                        help="Run the fine-tuned models saved by finetuneQA.py in this folder "
                             "instead of the originals (--model then picks which base models)")
parser.add_argument("--run-finetuning", type=int, default=0, help="Choose whether to run finetuning. 0 turns off finetuning and 1 turns it on.")                 
parser.add_argument("--tune", action="store_true", help="Calibrate alpha/tau on validation after fine-tuning")
args = parser.parse_args()
if args.tune and args.run_finetuning != 1:
    parser.error("--tune requires --run-finetuning 1; use tune_cv.py to tune existing checkpoints.")

if args.run_finetuning == 1:
    qa_f_cmd = [sys.executable, 'finetuneQA.py', '--question', '1', '--train-data', os.path.join(eval_project_dir, 'data', 'groundtruth', 'ground_truth_q1.json'), '--base-model', args.base_model]
    qaq2_f_cmd = [sys.executable, 'finetuneQA.py', '--question', '2', '--train-data', os.path.join(eval_project_dir, 'data', 'groundtruth', 'ground_truth_q2.json'), '--base-model', args.base_model]
    
    subprocess.run(qa_f_cmd,cwd=script_dir, check=True)
    subprocess.run(qaq2_f_cmd,cwd=script_dir, check=True)

if args.tune:
    for question in (1, 2):
        subprocess.run([sys.executable, 'tune_cv.py', '--q', str(question),
                        '--finetuned-dir', f'finetuned_q{question}', '--model', args.model],
                       cwd=script_dir, check=True)

qa_cmd = [sys.executable, 'appQA.py', '--model', args.model]
qa2_cmd = [sys.executable, 'appQAQ2.py', '--model', args.model]

qa_fr_cmd = [sys.executable, 'appQA.py',  '--finetuned-dir', 'finetuned_q1', '--model', args.model]
qa2_fr_cmd = [sys.executable, 'appQAQ2.py',  '--finetuned-dir', 'finetuned_q2', '--model', args.model]

for command in (qa_cmd, qa2_cmd, qa_fr_cmd, qa2_fr_cmd):
    if args.tau is not None:
        command.extend(['--tau', str(args.tau)])
    if args.alpha is not None:
        command.extend(['--alpha', str(args.alpha)])
    if args.cache_raw:
        command.append('--cache-raw')

# Step 1: Question 1
print("\n=== Running ConfliBERT QA (Question 1) ===")
if args.run_finetuning == 1:
    subprocess.run(qa_fr_cmd, cwd=script_dir, check=True)
else:
    subprocess.run(qa_cmd, cwd=script_dir, check=True)

# Step 2: Question 2
print("\n=== Running ConfliBERT QA (Question 2) ===")
if args.run_finetuning == 1:
    subprocess.run(qa2_fr_cmd, cwd=script_dir, check=True)
else:
    subprocess.run(qa2_cmd, cwd=script_dir, check=True)

# Step 3: Run Eval Pipeline (if not caching and not skipped)
if not args.cache_raw and not args.skip_eval:
    print("\n=== Running Evaluation Pipeline ===")
    subprocess.run(
        [sys.executable, 'main.py', '--pipeline', '--report'],
        cwd=eval_project_dir,
        check=True,
    )
