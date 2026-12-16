# LLM prediction runner

From the repository root, list the available configurations and run one.

```bash
uv run llm/run.py --list
uv run llm/run.py --model mistral-7b --q 2 --prompt cookbook --thinking off
```

On Windows, use `python -m uv` in place of `uv` if needed. The runner connects to
the configured Ollama server. Make sure the selected model is available there.

Each run uses only the selected question's validated test IDs from
`ConfliBERT-AEC-QA/splits.json`. Predictions are written to the corresponding
`evaluation/data/predictions/` subfolder after every test article succeeds.
A successful rerun replaces the prediction file for that model and variant.

The available configurations retain the prompts and request options from the
root and advanced runners, including their current raw and cookbook labels.
Some prompts labeled raw already include examples. The Gemma 3 Q1 raw command
uses the advanced prompt by default. Add `--profile root` to use the original
root script's prompt and options for that configuration.
