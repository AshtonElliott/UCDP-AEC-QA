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

In order to use the QA here, your document must be in JSON format. If your files are in JSONL, we have JSONL to json conversion script in the main section of this repo.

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
fingerprint. On first creation, it selects approximately 10% training, 10% validation
and 80% test, stratified by answerability, using seed 42. Later runs validate the saved split without changing it.
Add `--regenerate` to rebuild both splits from the current ground truth.
To change the percentages, use `--regenerate --split 10 5 85`.
Training and tuning use the saved train and validation IDs; final evaluation uses
only test IDs for every model. Changed data, overlapping IDs, and duplicate article
text across sets cause an error. The old `_sample.json` files are no longer used.
After creating a new split, retrain the models and regenerate predictions and evaluation results.
Model 1 is scratch uncased; model 2 is scratch cased.

## Running ConfliBERT-QA

From the `ConfliBERT-AEC-QA` folder, train, tune, predict, and evaluate:

```powershell
uv run --project ..\evaluation python MasterConfliBERTQA.py run --q both --model all --epochs 5 --report
```

Use `--q 1` or `--q 2` for a single question, and `--model 1`
or `--model 2,3` for selected models. If uv is available only as a Python module,
use `python -m uv` in place of `uv`.

Use `train`, `tune`, `predict`, or `evaluate` in place of `run` to run just
that stage. Pass `--report` to `run` or `evaluate` to update the shared report.
For example, resume Q1 model 4 after training and tuning:

```powershell
uv run --project ..\evaluation python MasterConfliBERTQA.py predict --q 1 --model 4
uv run --project ..\evaluation python MasterConfliBERTQA.py evaluate --q 1 --model 4 --report
```

uv selects and synchronizes the project environment once. Every child process
uses that same Python through `sys.executable`; the master does not launch uv
again. GPU support comes from the project's CUDA-enabled PyTorch dependency.

Use `--qa-batch-size` with `run`, `tune`, or `predict` to set the maximum number
of QA windows per inference pass. The default is 8 unless `QA_MAX_BATCH` is set.

Use `run --original` to tune the pretrained QA models on the same validation
split, then predict and evaluate on the same test split. It skips weight training.

```powershell
uv run --project ..\evaluation python MasterConfliBERTQA.py run --original --q both --model all --report
```

Use `tune --original`, `predict --original`, or `evaluate --original` to run
one stage. Prediction uses the saved thresholds when available and falls back
to the model defaults for models that have yet to be tuned.
Use `--checkpoint-root` to read or write checkpoints under a different parent
directory. Fine-tuned checkpoints are stored under `finetuned_checkpoints/q1/` and
`finetuned_checkpoints/q2/` within that directory. Run an action with `--help` for its options.

The report is written to `../evaluation/evaluation_report.md`, with plots in
`../evaluation/assets`.


## Running ConfliBERT-QA HPC 

Running ConfliBERT-QA on the HPC is mostly the same as a regular computer with a couple additional steps.

After installing uv, you will need to direct the uv cache to the same folder as the scripts. This can be accomplished with the following code:

```powershell
export UV_CACHE_DIR=$PWD/.uv-cache
```

Then, regardless of which commands you want to use, swap all windows pathing to unix pathing like below:

```powershell
uv run --project ../evaluation python MasterConfliBERTQA.py run --q both --model 1 --epochs 5 --report
```

## Export tuned thresholds

The runner refreshes `../evaluation/extractive_thresholds.csv` after successful
tuning for pretrained or fine-tuned models. It updates only the rows tuned in
that run and preserves all other rows. To refresh it manually from saved
settings, run `python export_thresholds.py` from this folder. Older settings without a saved tuning fingerprint leave
the `dataset_sha256` column blank.
