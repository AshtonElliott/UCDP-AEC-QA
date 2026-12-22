# LLM prediction runner

From the repository root, list configurations or run one. The selected model
must be available on the configured Ollama server.

```bash
uv run llm/run.py --list
uv run llm/run.py --model mistral-7b --q 2 --prompt cookbook --thinking off
```

On Windows, use `python -m uv` in place of `uv` if needed.

Each run uses only the selected question's validated test IDs from
`ConfliBERT-AEC-QA/splits.json`. Predictions are written to the corresponding
`evaluation/data/predictions/` subfolder after every test article succeeds.
A successful rerun replaces the prediction file for that model and variant.

Q1 Raw uses zero examples and temperature 0. Q2 Raw uses three examples and
temperature 0.1. Cookbook prompts and settings vary by model and question.
GPT-OSS 20B uses `--thinking low` or `--thinking high` for Raw and Cookbook
on both questions. The report labels those settings LT and HT.

## Evaluate and report

From the repository root, score the saved LLM predictions and update
`evaluation/evaluation_report.md`:

```bash
uv run --project evaluation python evaluation/main.py --pipeline --llm --report
```

To rebuild the report from saved scores:

```bash
uv run --project evaluation python evaluation/main.py --report
```
