# ConfliBERT-QA AEC
As BERT architectures aren't supported on Ollama, we will instead utilized the ConfliBERT architecture from the ConfliBERT GUI v3 on Huggingface found here:
https://huggingface.co/spaces/eventdata-utd/ConfliBERT-GUI-v3

The one found in this repo has had its QA modified specifically for our needs.

## QA Preparation
 In order to use the QA, you must clone this github repository. This can be done with the following code:
 
```bash
  git clone https://github.com/AshtonElliott/UCDP-AEC-QA
```
Then, navigate to this section of the cloned repo.

In order to use the QA here, your document must be in a json or csv format. If your files are in JSONL, we have JSONL to json conversion script in the main section of this repo.

The script assumes you have two JSON files, train.json and train2.json.

Use the shared environment defined in `../evaluation/pyproject.toml` and
`../evaluation/uv.lock` for training, prediction, and evaluation. Install uv once:

```powershell
python -m pip install uv
```

## Dataset splits

Keep the full datasets in `../evaluation/data/groundtruth/ground_truth_q1.json`
and `ground_truth_q2.json`. From this folder, create or validate the shared split:

```powershell
python -m uv run --project ..\evaluation python TrainingSample.py
```

`splits.json` stores train, validation and test IDs plus the seed and dataset
fingerprint. On first creation, it selects approximately 10% training, 5% validation
and 85% test, stratified by answerability, using seed 42. Later runs validate the saved split without changing it.
Training and tuning use the saved train and validation IDs; final evaluation uses
only test IDs for every model. Changed data, overlapping IDs, and duplicate article
text across sets cause an error. The old `_sample.json` files are no longer used.
After creating a new split, retrain the models and regenerate predictions and evaluation results.
Model 1 is scratch uncased; model 2 is scratch cased.

## Running ConfliBERT-QA

From the `ConfliBERT-AEC-QA` folder, train and run model 1 for both questions,
then evaluate all saved results:

```powershell
python -m uv run --project ..\evaluation python MasterConfliBERTQA.py --run-finetuning 1 --tune
```

uv selects and synchronizes the project environment once. Every child process
uses that same Python through `sys.executable`; the master does not launch uv
again. GPU support comes from the project's CUDA-enabled PyTorch dependency.

To run the original model 1 without fine-tuning, omit `--run-finetuning 1`.
To generate predictions with saved fine-tuned checkpoints without retraining:

```powershell
python -m uv run --project ..\evaluation python appQA.py --finetuned-dir finetuned_q1 --model 1
python -m uv run --project ..\evaluation python appQAQ2.py --finetuned-dir finetuned_q2 --model 1
```

To rerun evaluation only:

```powershell
python -m uv run --project ..\evaluation python ..\evaluation\main.py --pipeline --report
```

This script runs both the QA and Eval pipeline. It has a number of arguments that can be used. These include:
```bash
parser.add_argument("--model", type=str, default="all", help="Model to run ('all' or specific model)")
parser.add_argument("--tau", type=float, default=None, help="Null threshold override")
parser.add_argument("--alpha", type=float, default=None, help="Answer confidence ratio override")
parser.add_argument("--cache-raw", action="store_true", help="Cache raw candidate pools")
parser.add_argument("--skip-eval", action="store_true", help="Skip running evaluation pipeline at the end")
parser.add_argument("--tune", action="store_true", help="Calibrate alpha/tau on validation after fine-tuning")
```
After running the script, you can find the eval results within /evaluation/evaluation_report.md. We also have graphs to further illustrate the results which can be found in /evaluation/assets.

## Running ConfliBERT-QA HPC 

Running ConfliBERT-QA on the HPC is mostly the same as a regular computer with a couple additional steps.

After installing uv, you will need to direct the uv cache to the same folder as the scripts. This can be accomplished with the following code:

```powershell
export UV_CACHE_DIR=$PWD/.uv-cache
```

Then, regardless of which commands you want to use, swap all windows pathing to unix pathing like below:

```powershell
python -m uv run --project ../evaluation python MasterConfliBERTQA.py --base-model 1 --model 1 --run-finetuning 1
```

