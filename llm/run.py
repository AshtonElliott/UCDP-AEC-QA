# /// script
# requires-python = ">=3.13"
# dependencies = ["ollama", "jsonschema"]
# ///

"""Generate LLM predictions on the shared held-out QA split."""

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.scripts.dataset_splits import dataset_path, load_split

CONFIG = Path(__file__).resolve().parent
PREDICTIONS = ROOT / "evaluation/data/predictions"
NO_ANSWER = "Losolnachtnuma"
FIELDS_TO_CLEAR = {"answer_labels", "model_spans", "no_answer", "error"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_articles(question):
    records = read_json(dataset_path(question))
    split = load_split(question, records)
    by_id = {str(row["id"]): row for row in records}
    return [by_id[doc_id] for doc_id in split["test_ids"]]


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
    semaphore = asyncio.Semaphore(5)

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


def main():
    profiles = read_json(CONFIG / "models.json")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List available run configurations")
    parser.add_argument("--model", help="Model ID, such as mistral-7b")
    parser.add_argument("--q", type=int, choices=(1, 2))
    parser.add_argument("--prompt", choices=("raw", "cookbook"))
    parser.add_argument("--thinking", choices=("on", "off"), default="off")
    parser.add_argument("--profile", choices=("advanced", "root"), default="advanced",
                        help="Use the root Q1 Gemma raw prompt instead of the advanced variant")
    args = parser.parse_args()
    if args.list:
        print("\n".join(sorted(profiles)))
        return
    if not all((args.model, args.q, args.prompt)):
        parser.error("--model, --q, and --prompt are required")
    mode = "thinking" if args.thinking == "on" else "nonthinking"
    stem = f"{args.model}_q{args.q}_{args.prompt}-{mode}"
    key = f"{stem}:root" if args.profile == "root" else stem
    if key not in profiles:
        parser.error(f"Unknown run configuration: {key}. Use --list to see available configurations.")
    profile = profiles[key]
    template = read_json(CONFIG / "prompts.json")[profile["prompt"]]
    schema = read_json(CONFIG / "schemas.json")[profile["schema"]] if "schema" in profile else None
    rows = test_articles(args.q)
    from ollama import AsyncClient

    folder = f"{args.prompt}_{'T' if args.thinking == 'on' else 'NT'}"
    output = PREDICTIONS / folder / f"{stem}.json"
    print(f"Generating {len(rows)} Q{args.q} test predictions with {profile['model']}", flush=True)
    predictions = asyncio.run(predict(AsyncClient(), rows, args.q, profile, template, schema))
    save_predictions(output, predictions)
    print(f"Saved {len(predictions)} predictions to {output}")


if __name__ == "__main__":
    main()
