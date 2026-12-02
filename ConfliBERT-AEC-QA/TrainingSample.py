import json
import os
import random


def shorten_json(input_path, output_path, development_frac=0.15, seed=42):
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if not 0 < development_frac < 1:
        raise ValueError("development_frac must be between 0 and 1.")
    n = round(len(data) * development_frac)
    if not 2 <= n < len(data):
        raise ValueError("The split needs at least two development documents and one test document.")
    with_answers = [doc for doc in data if doc.get('answer_labels')]
    without_answers = [doc for doc in data if not doc.get('answer_labels')]
    n_answers = round(n * len(with_answers) / len(data))
    rng = random.Random(seed)
    subset = rng.sample(with_answers, n_answers) + rng.sample(without_answers, n - n_answers)
    rng.shuffle(subset)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(subset, f, ensure_ascii=False, indent=4)
    print(f"Wrote {len(subset)} documents ({n_answers} with answers, "
          f"{n - n_answers} without answers) to {output_path}")


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    for question in (1, 2):
        shorten_json(
            os.path.join(script_dir, f'ground_truth_q{question}.json'),
            os.path.join(script_dir, f'ground_truth_q{question}_sample.json'),
        )
