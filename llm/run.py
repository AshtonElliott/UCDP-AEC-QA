"""Run LLM prediction and evaluation on the shared held-out QA split."""

import argparse
import asyncio
import json
import re
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.scripts.dataset_splits import dataset_path, load_split
from evaluation.scripts.timings import record_prediction, test_scope, timed, timed_run

CONFIG = Path(__file__).resolve().parent
PREDICTIONS = ROOT / "evaluation/data/predictions"
NO_ANSWER = "Losolnachtnuma"
CONCURRENCY = 5
FIELDS_TO_CLEAR = {"answer_labels", "model_spans", "no_answer", "error"}
THINKING_MODES = {
    "nonthinking": ("off", "NT"),
    "thinking": ("on", "T"),
    "low-thinking": ("low", "LT"),
    "high-thinking": ("high", "HT"),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_articles(question):
    records = read_json(dataset_path(question))
    split = load_split(question, records)
    by_id = {str(row["id"]): row for row in records}
    return [by_id[doc_id] for doc_id in split["test_ids"]], test_scope(split)


def render_messages(template, context, question):
    values = {"ARTICLE": context, "QUESTION": question}
    return [
        {"role": message["role"], "content": re.sub(
            r"<(ARTICLE|QUESTION)>", lambda match: values[match[1]], message["content"]
        )}
        for message in template
    ]


def parse_answer(content, question, validator, profile):
    if profile.get("clean_extra_brace"):
        content = re.sub(r"\]\}\s*\}$", "]}", content.strip())
    data = json.loads(content)
    if validator is not None:
        validator.validate(data)
    if isinstance(data, dict):
        data = data.get("extractions")
    if not isinstance(data, list):
        raise ValueError("Expected an extractions list")

    spans = []
    for item in data:
        if isinstance(item, str) and question == 1 and validator is None:
            word = item
        elif isinstance(item, dict) and isinstance(item.get("word"), str):
            word = item["word"]
        else:
            raise ValueError("Invalid extraction item")
        word = word.strip()
        if word == NO_ANSWER:
            return {"no_answer": "Genuine no answer"}
        if word:
            spans.append({
                "text": [word],
                "labels": ["Answer" if question == 1 else item["category"]],
                "start": "N/A",
                "end": "N/A",
            })
    if not spans and profile.get("empty_is_no_answer"):
        return {"no_answer": "Genuine no answer"}
    return {"answer_labels": spans}


async def predict(client, rows, question, profile, template, schema=None):
    request = {key: profile[key] for key in ("model", "options", "think", "format") if key in profile}
    validator = None
    if schema is not None:
        from jsonschema import Draft202012Validator

        request["format"] = schema
        validator = Draft202012Validator(schema)
    semaphore = asyncio.Semaphore(CONCURRENCY)

    async def process(row):
        prompt = row.get("question" if question == 1 else "question2")
        if not prompt:
            raise ValueError(f"Missing question for test article {row['id']}")
        output = {key: value for key, value in row.items() if key not in FIELDS_TO_CLEAR}
        messages = render_messages(template, row["source_article"], prompt)
        try:
            async with semaphore:
                response = await client.chat(messages=messages, **request)
            output.update(parse_answer(response["message"]["content"], question, validator, profile))
        except Exception as error:
            raise ValueError(f"{profile['model']} Q{question} test article {row['id']}: {error}") from error
        return output

    return await asyncio.gather(*(process(row) for row in rows))


def save_predictions(path, predictions):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(predictions, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


async def predict_configurations(configurations):
    from ollama import AsyncClient

    prompts = read_json(CONFIG / "prompts.json")
    schemas = read_json(CONFIG / "schemas.json")
    questions = sorted({question for question, _, _ in configurations})
    articles = {question: test_articles(question) for question in questions}
    client = AsyncClient()

    for question, profile, output in configurations:
        rows, scope = articles[question]
        template = prompts[profile["prompt"]]
        schema = schemas[profile["schema"]] if "schema" in profile else None
        print(f"Generating {len(rows)} Q{question} test predictions for {output.stem}", flush=True)
        model = output.stem.split("_", 1)[0]
        prompt, thinking = output.parent.name.split("_")
        with timed("prediction", workflow="generative", question=question, model=model,
                   prompt=prompt, thinking=thinking, concurrency=CONCURRENCY,
                   hardware="Ollama server (hardware unrecorded)") as timing:
            predictions = await predict(client, rows, question, profile, template, schema)
            save_predictions(output, predictions)
            record_prediction(timing, output, len(predictions), scope)
        print(f"Saved {len(predictions)} predictions to {output}", flush=True)


def main():
    profiles = read_json(CONFIG / "models.json")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("run", "predict", "evaluate"))
    parser.add_argument("--list", action="store_true", help="List available run configurations")
    parser.add_argument("--model", help="Model ID, comma-separated IDs, or all")
    parser.add_argument("--q", choices=("1", "2", "both"))
    parser.add_argument("--prompt", choices=("raw", "cookbook"))
    parser.add_argument("--thinking", choices=("on", "off", "low", "high"))
    parser.add_argument("--report", action="store_true", help="Update the evaluation report")
    args = parser.parse_args()
    if args.list:
        print("\n".join(sorted(profiles)))
        return

    action = args.action or "predict"
    question_filter = args.q or "both"
    thinking_filter = args.thinking
    if args.action is None:
        if not all((args.model, args.q in ("1", "2"), args.prompt)):
            parser.error("Choose run, predict, or evaluate, or specify --model, --q, and --prompt")
        thinking_filter = thinking_filter or ("low" if args.model == "gpt-oss-20b" else "off")
    if args.report and action == "predict":
        parser.error("--report requires run or evaluate")

    available_models = {stem.split("_", 1)[0] for stem in profiles}
    models = (available_models if args.model in (None, "all")
              else {model.strip() for model in args.model.split(",")})
    if unknown := models - available_models:
        parser.error(f"Unknown model IDs: {', '.join(sorted(unknown))}. Use --list.")

    configurations = []
    for stem, profile in sorted(profiles.items()):
        model, question, variant = stem.split("_")
        prompt, mode = variant.split("-", 1)
        thinking, label = THINKING_MODES[mode]
        if (model not in models or question_filter not in ("both", question[1:])
                or args.prompt not in (None, prompt) or thinking_filter not in (None, thinking)):
            continue
        output = PREDICTIONS / f"{prompt}_{label}" / f"{stem}.json"
        configurations.append((int(question[1:]), profile, output))
    if not configurations:
        parser.error("No configurations match these filters. Use --list.")

    with timed_run("generative"):
        if action in ("run", "predict"):
            asyncio.run(predict_configurations(configurations))
        if action in ("run", "evaluate"):
            command = [sys.executable, str(ROOT / "evaluation/main.py"), "--pipeline", "--llm"]
            for _, _, output in configurations:
                command.extend(("--prediction-file", output.name))
            if args.report:
                command.append("--report")
            subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
