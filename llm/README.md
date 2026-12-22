# LLM prediction runner

From the repository root, list configurations or run all models on both
questions. The selected models must be available on the configured Ollama server.

```bash
uv run python llm/run.py --list
uv run python llm/run.py run --q both --model all --report
```

Use `predict` to generate predictions only or `evaluate` to score saved
predictions. `run` does both. Add `--report` to `run` or `evaluate` to update
the report. Use `--q 1` or `--q 2` for one question, `--model` for one or
more comma-separated model IDs, and `--prompt` or `--thinking` to filter
variants. With these actions, omitted filters include every matching configuration.

```bash
uv run python llm/run.py predict --model mistral-7b --q 2 --prompt cookbook --thinking off
uv run python llm/run.py evaluate --model mistral-7b --q 2 --prompt cookbook --thinking off --report
```

On Windows, use `python -m uv` in place of `uv` if needed.

Each run uses only the selected question's validated test IDs from
`evaluation/data/splits.json`. Predictions are written to the corresponding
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
uv run python llm/run.py evaluate --q both --model all --report
```

To rebuild the report from saved scores:

```bash
uv run python evaluation/main.py --report
```
