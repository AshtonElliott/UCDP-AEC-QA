import sys
import json
import time
import re
import pandas as pd
from pathlib import Path

from scripts.visualization import (
    plot_prompt_engineering_impact,
    plot_hallucination_and_verbosity,
    plot_classification_accuracy_drop,
    plot_reasoning_vs_prompting_comparison,
    plot_bert_pretraining_impact,
    plot_bert_casing_impact,
    plot_head_to_head_showdown
)

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / 'data' / 'evaluation_results'
EXTRACTIVE_METHODS = {"Pretrained", "Fine-tuned"}
FIGURES_HEADING = "## Part 3: Graphical Diagnostics"

def report_model_and_method(model, method, variant=""):
    match = re.fullmatch(
        r"(ConfliBERT|BERT[- ]base)[- ](.*?)(-ft| \[fine-tuned\]| \[pretrained\])?",
        model, re.IGNORECASE,
    )
    if not match:
        return model, method
    family, name, suffix = match.groups()
    family = "ConfliBERT" if family.casefold() == "conflibert" else "BERT Base"
    name = name.removesuffix(" (SQuAD 2.0)").lower()
    if method not in ("Pretrained", "Fine-tuned"):
        method = ("Fine-tuned" if variant == "finetuned" or suffix in ("-ft", " [fine-tuned]")
                  else "Pretrained")
    return f"{family} {name}", method


def report_tables(text):
    lines = text.splitlines()
    heading, tables, i = '', {}, 0
    while i < len(lines):
        if lines[i].startswith('#'):
            heading = lines[i]
        if lines[i].lstrip().startswith('| Model') and i + 1 < len(lines) and '---' in lines[i + 1]:
            start = i
            i += 2
            while i < len(lines) and lines[i].lstrip().startswith('|'):
                i += 1
            tables[heading] = (start, i, lines[start:i])
        else:
            i += 1
    return lines, tables


def table_rows(table):
    model = ''
    for line in table[2:]:
        cells = [cell.strip() for cell in line.strip().strip('|').split('|')]
        model = cells[0] or model
        cells[0], cells[1] = report_model_and_method(model, cells[1])
        yield (cells[0].casefold(), cells[1].casefold()), cells


def report_model_keys(text, question=None):
    _, tables = report_tables(text)
    label = 'Global Benchmark Leaderboard' if question is None else f'Question {question}'
    return {key for heading, (_, _, table) in tables.items()
            if label in heading for key, _ in table_rows(table)}


def report_columns(table):
    return [cell.strip().removesuffix(" (Overall / HasAns)")
            for cell in table[0].strip().strip('|').split('|')]


def sort_report_table(table):
    columns = report_columns(table)
    df = pd.DataFrame([cells for _, cells in table_rows(table)], columns=columns)
    if df.empty or 'BERTScore' not in df:
        return table
    df['Model_Raw'] = df['Model']
    df['Strategy_Raw'] = df['Method'].str.split(' (', regex=False).str[0].str.lower()
    df['Thinking_Raw'] = df['Method'].str.extract(r'\((T|NT|LT|HT)\)', expand=False).fillna('N/A')
    df['HasAns BERTScore'] = df['BERTScore'].str.rsplit('/', n=1).str[-1].astype(float)
    ordered = sort_paired_leaderboard(df)
    return format_grouped_table_for_display(ordered, columns).to_markdown(index=False, disable_numparse=True).splitlines()


def merge_report(existing, updated):
    if not existing.strip():
        return updated
    delimiter = f"\n---\n\n{FIGURES_HEADING}\n"
    figures = updated.partition(delimiter)[2]
    if figures:
        existing = existing.partition(delimiter)[0]
    lines, old_tables = report_tables(existing)
    _, new_tables = report_tables(updated)
    for heading, (start, end, old_table) in reversed(list(old_tables.items())):
        if heading not in new_tables:
            lines[start:end] = sort_report_table(old_table)
            continue
        _, _, new_table = new_tables.pop(heading)
        if report_columns(old_table) != report_columns(new_table):
            raise ValueError(f'Report columns changed in {heading}; existing scores were not overwritten.')
        updates = {key: cells for key, cells in table_rows(new_table)}
        merged = old_table[:2]
        for key, old_cells in table_rows(old_table):
            cells = updates.pop(key, old_cells)
            merged.append('| ' + ' | '.join(cells) + ' |')
        merged.extend('| ' + ' | '.join(cells) + ' |' for cells in updates.values())
        lines[start:end] = sort_report_table(merged)
    for heading, (_, _, table) in new_tables.items():
        lines.extend(['', heading, '', *sort_report_table(table)])
    result = '\n'.join(lines) + '\n'
    if figures:
        result = result.rstrip() + "\n" + delimiter + figures
    count = len({model for model, _ in report_model_keys(result)})
    return re.sub(r'(\*\*Total Models Evaluated:\*\*) \d+', lambda m: f'{m[1]} {count}', result)

def aggregate_squad2_metrics(df, group_cols):
    """Aggregate metrics including Precision and Recall for diagnostic analysis."""
    if df.empty:
        return pd.DataFrame()

    agg_data = []
    for name, group in df.groupby(group_cols):
        has_ans_group = group[group['has_ans'] == True]
        no_ans_group = group[group['has_ans'] == False]

        has_ans_n = len(has_ans_group)
        no_ans_n = len(no_ans_group)

        # Calculate Abstention and Missed Rate.
        no_ans_acc = round(no_ans_group['set_text_f1'].mean(), 4) if no_ans_n > 0 else 0.0
        missed_answer_rate = round((~has_ans_group['has_pred']).mean(), 4) if has_ans_n > 0 else 0.0

        # Calculate Span F1, Precision, and Recall.
        overall_set_text_f1 = round(group['set_text_f1'].mean(), 4)
        has_ans_set_text_f1 = round(has_ans_group['set_text_f1'].mean(), 4) if has_ans_n > 0 else 0.0
        has_ans_set_text_p = round(has_ans_group['set_text_p'].mean(), 4) if has_ans_n > 0 else 0.0
        has_ans_set_text_r = round(has_ans_group['set_text_r'].mean(), 4) if has_ans_n > 0 else 0.0

        # Calculate Labeled Span F1, Precision, and Recall.
        overall_label_f1 = round(group['label_f1'].mean(), 4)
        has_ans_label_f1 = round(has_ans_group['label_f1'].mean(), 4) if has_ans_n > 0 else 0.0
        has_ans_label_p = round(has_ans_group['label_p'].mean(), 4) if has_ans_n > 0 else 0.0
        has_ans_label_r = round(has_ans_group['label_r'].mean(), 4) if has_ans_n > 0 else 0.0

        # Calculate Token F1.
        overall_token_f1 = round(group['token_f1'].mean(), 4)
        has_ans_token_f1 = round(has_ans_group['token_f1'].mean(), 4) if has_ans_n > 0 else 0.0

        # Calculate Standard BERTScore.
        overall_std_bert = round(group['bertscore_f1'].mean(), 4)
        has_ans_std_bert = round(has_ans_group['bertscore_f1'].mean(), 4) if has_ans_n > 0 else 0.0

        model_raw = name[group_cols.index('model')] if isinstance(name, tuple) and 'model' in group_cols else (name[0] if isinstance(name, tuple) else name)
        strategy_raw = name[group_cols.index('strategy')] if isinstance(name, tuple) and 'strategy' in group_cols else 'raw'
        thinking_raw = name[group_cols.index('thinking')] if isinstance(name, tuple) and 'thinking' in group_cols else 'NT'

        if strategy_raw == 'extractive' or any(b in str(model_raw).lower() for b in ['bert', 'confli']):
            display_strategy = "Extractive QA"
        else:
            display_strategy = f"{strategy_raw.title()} ({thinking_raw})"

        model, display_strategy = report_model_and_method(model_raw, display_strategy)
        res = {
            "Model": model,
            "Method": display_strategy,
            "Model_Raw": model_raw,          
            "Strategy_Raw": strategy_raw,
            "Thinking_Raw": thinking_raw,
            "Doc Count": len(group),
            "NoAns Acc": no_ans_acc,
            "Missed Answer Rate Num": missed_answer_rate,
            "HasAns Span F1": has_ans_set_text_f1,
            "HasAns Span P": has_ans_set_text_p,
            "HasAns Span R": has_ans_set_text_r,
            "HasAns Token F1": has_ans_token_f1,
            "HasAns BERTScore": has_ans_std_bert,
            "HasAns Labeled Span F1": has_ans_label_f1,
            "HasAns Labeled P": has_ans_label_p,
            "HasAns Labeled R": has_ans_label_r,
            
            "Abstention (NoAns)": f"{no_ans_acc:.2f}",
            "Missed Answer Rate": f"{missed_answer_rate:.2f}",
            "Span F1": f"{overall_set_text_f1:.2f} / {has_ans_set_text_f1:.2f}",
            "Labeled Span F1": f"{overall_label_f1:.2f} / {has_ans_label_f1:.2f}",
            "SQuAD Token F1": f"{overall_token_f1:.2f} / {has_ans_token_f1:.2f}",
            "BERTScore": f"{overall_std_bert:.2f} / {has_ans_std_bert:.2f}"
        }
        
        if isinstance(name, tuple) and 'question' in group_cols:
            res["Question"] = int(name[group_cols.index('question')])

        agg_data.append(res)

    return pd.DataFrame(agg_data)

def sort_paired_leaderboard(df):
    """Rank model groups by their highest HasAns BERTScore within each question."""
    if df.empty:
        return df

    question = ['Question'] if 'Question' in df.columns else []
    df = df.copy()
    score = 'HasAns BERTScore'
    extractive_variant = df['Method'].where(df['Method'].isin(EXTRACTIVE_METHODS), '')
    df['Sort_Key'] = df.groupby([*question, 'Model', extractive_variant])[score].transform('max')
    return df.sort_values(
        by=[*question, 'Sort_Key', 'Model', score, 'Strategy_Raw', 'Thinking_Raw'],
        ascending=[True] * len(question) + [False, True, False, False, False],
    )


def format_grouped_table_for_display(df, display_cols):
    """
    Remove repeating Model names for consecutive paired method rows.
    Preserve standalone models that lack cookbook variants.
    """
    table_df = df[display_cols].copy()
    methods = df['Method']
    repeated = df['Model'].eq(df['Model'].shift())
    generative_pair = ~methods.isin(EXTRACTIVE_METHODS) & ~methods.shift().isin(EXTRACTIVE_METHODS)
    table_df.loc[repeated & generative_pair, 'Model'] = ""
    return table_df

def generate_full_report(mode="all", previous_report=""):
    report_start_time = time.time()
    artifact_path = RESULTS_DIR / "master_evaluation_artifact.json"
    
    if not artifact_path.exists():
        print("[ERROR] No artifact found. Run the compute pipeline first.", file=sys.stderr)
        return

    with artifact_path.open("r", encoding="utf-8") as f:
        all_records = json.load(f)
        
    df = pd.DataFrame(all_records)
    if df.empty: 
        print("\n[FATAL] Artifact is empty.", file=sys.stderr)
        return

    # Ensure model_type column exists
    if 'model_type' not in df.columns:
        df['model_type'] = df['model'].apply(lambda m: 'bert' if any(b in str(m).lower() for b in ['bert', 'confli']) else 'generative')

    # Enforce type consistency for question numbers and strategy.
    if 'question' in df.columns:
        df['question'] = pd.to_numeric(df['question'], errors='coerce').fillna(0).astype(int)
        
    if 'strategy' not in df.columns:
        df['strategy'] = 'raw'
    else:
        df['strategy'] = df['strategy'].replace({'standard': 'raw', 'zero-shot': 'raw'})
        
    if 'thinking' not in df.columns:
        df['thinking'] = 'NT'

    # Filter by mode
    if mode == "bert":
        df = df[df['model_type'] == 'bert'].copy()
        report_title = "# ConfliBERT & BERT Evaluation Report"
    elif mode == "generative":
        df = df[df['model_type'] == 'generative'].copy()
        report_title = "# LLM Generative Evaluation Report"
    else:
        report_title = "# Master Evaluation Report: Generative LLMs vs. Domain-Adapted Encoders"

    if df.empty:
        print(f"[FATAL] No records found for mode '{mode}'. Try running the pipeline for this model type.", file=sys.stderr)
        return

    display_cols = [
        "Model", "Method", "Doc Count", "Abstention (NoAns)", "Missed Answer Rate",
        "Span F1", "Labeled Span F1",
        "SQuAD Token F1", "BERTScore"
    ]

    # Global aggregation
    g_agg = aggregate_squad2_metrics(df, group_cols=['model', 'strategy', 'thinking'])
    g_agg = sort_paired_leaderboard(g_agg)

    print(report_title)
    if 'evaluation_scope' in df.columns and df['evaluation_scope'].fillna('').str.startswith('unseen_documents:').any():
        print("> Evaluation uses held-out articles. Saved scores may cover different test sets.\n")
    print(f"**Total Models Evaluated:** {df['model'].nunique()}")

    # Part 1 Table
    print("## Part 1: Global Benchmark Leaderboard (SQuAD 2.0 Evaluation)")
    print("> Leaderboards rank by HasAns BERTScore. Paired scores are shown as Overall / HasAns (answerable articles).\n")
    print(format_grouped_table_for_display(g_agg, display_cols).to_markdown(index=False))

    # Part 2 Table (Per-Question)
    q_agg = aggregate_squad2_metrics(df, group_cols=['model', 'strategy', 'thinking', 'question'])

    if 'Question' in q_agg.columns:
        unique_qs = sorted(q_agg['Question'].unique())
        
        if len(unique_qs) > 0:
            print("\n---\n")
            print("## Part 2: Task Complexity Breakdown")

            for q in unique_qs:
                q_num = int(q)
                title_suffix = "Weapon & Force Extraction" if q_num == 1 else "Infrastructure Damage & Categorization"
                print(f"\n### Question {q_num} Leaderboard ({title_suffix})")
                q_subset = sort_paired_leaderboard(q_agg[q_agg['Question'] == q_num].copy())
                print(format_grouped_table_for_display(q_subset, display_cols).to_markdown(index=False))

    for question in (None, 1, 2):
        scores = g_agg if question is None else q_agg[q_agg['Question'] == question]
        available = {(str(row['Model']).casefold(), str(row['Method']).casefold())
                     for _, row in scores.iterrows()}
        # A fresh GPT-OSS reasoning level can replace its legacy variant in the figures.
        for prompt in ("raw", "cookbook"):
            for legacy, current in (("nt", "lt"), ("t", "ht")):
                if ("gpt-oss 20b", f"{prompt} ({current})") in available:
                    available.add(("gpt-oss 20b", f"{prompt} ({legacy})"))
        if not report_model_keys(previous_report, question) <= available:
            return

    print("\n---\n")
    print(f"{FIGURES_HEADING}\n")

    if mode == "all":
        # Section 3.1: Cross-Paradigm Comparisons
        print("### Section 3.1: Overall Comparisons (LLMs vs. Extractive Encoders)\n")

        print("> Compares the best setup of each model architecture (ConfliBERT, BERT-base, and generative LLMs), ranked by extraction quality (BERTScore F1).\n")
        plot_head_to_head_showdown(g_agg)
        print("![Figure 1: Overall Ranking: ConfliBERT vs. Generative LLMs](./assets/fig5_head_to_head_showdown.png)\n")

        print("> Left: Accuracy vs. knowing when to abstain on empty texts (avoiding hallucinations). Right: Does extracting more spans improve quality?\n")
        plot_hallucination_and_verbosity(g_agg, df, mode=mode)
        print("![Figure 2: Model Reliability and Output Length](./assets/fig2_hallucination_and_verbosity.png)\n")

        if 'Question' in q_agg.columns and 2 in q_agg['Question'].values:

            print("> Shows how accuracy drops when models must not only extract the text span, but also assign its correct category.\n")
            plot_classification_accuracy_drop(q_agg, mode=mode)
            print("![Figure 3: Question 2: Finding Text vs. Labeling Categories](./assets/fig3_classification_accuracy_drop.png)\n")

        # Section 3.2: Generative LLM Analysis
        print("### Section 3.2: LLM Prompting & Reasoning\n")

        print("> Compares Raw against Cookbook prompts at matching NT or LT settings.\n")
        plot_prompt_engineering_impact(g_agg)
        print("![Figure 4: Prompt Strategy Impact: Raw vs. Cookbook](./assets/fig1_prompt_engineering_impact.png)\n")

        if 'Thinking_Raw' in q_agg.columns and q_agg['Thinking_Raw'].isin(['T', 'LT', 'HT']).any():

            print("> Compares whether reasoning tokens (Thinking mode) or prompt strategy (Raw vs. Cookbook) help more on Q1 (simpler) vs. Q2 (complex).\n")
            plot_reasoning_vs_prompting_comparison(q_agg)
            print("![Figure 5: Thinking Models vs. Prompt Strategy](./assets/fig4_reasoning_vs_prompting.png)\n")

        # Section 3.3: Extractive ConfliBERT & BERT Analysis
        print("### Section 3.3: ConfliBERT & BERT Diagnostics\n")

        print("> Compares general-domain BERT-base against conflict-pretrained ConfliBERT (Continual & Scratch) on Question 1 and Question 2.\n")
        plot_bert_pretraining_impact(q_agg)
        print("![Figure 6: Pretraining Impact: General BERT vs. Conflict ConfliBERT](./assets/fig_b1_pretraining_impact.png)\n")

        print("> Shows whether preserving letter case (acronyms and proper nouns) improves exact text match (Span F1) over lowercase-only models.\n")
        plot_bert_casing_impact(q_agg)
        print("![Figure 7: Case Sensitivity: Cased vs. Uncased Models](./assets/fig_b2_casing_impact.png)\n")

    elif mode == "generative":
        print("### Section 3.1: Reliability and Output Length\n")

        print("> Left: Accuracy vs. knowing when to abstain on empty texts (avoiding hallucinations). Right: Does extracting more spans improve quality?\n")
        plot_hallucination_and_verbosity(g_agg, df, mode=mode)
        print("![Figure 1: Model Reliability and Output Length](./assets/fig2_hallucination_and_verbosity.png)\n")

        if 'Question' in q_agg.columns and 2 in q_agg['Question'].values:

            print("> Shows how accuracy drops when models must not only extract the text span, but also assign its correct category.\n")
            plot_classification_accuracy_drop(q_agg, mode=mode)
            print("![Figure 2: Question 2: Finding Text vs. Labeling Categories](./assets/fig3_classification_accuracy_drop.png)\n")

        print("### Section 3.2: LLM Prompting & Reasoning\n")

        print("> Compares Raw against Cookbook prompts at matching NT or LT settings.\n")
        plot_prompt_engineering_impact(g_agg)
        print("![Figure 3: Prompt Strategy Impact: Raw vs. Cookbook](./assets/fig1_prompt_engineering_impact.png)\n")

        if 'Thinking_Raw' in q_agg.columns and q_agg['Thinking_Raw'].isin(['T', 'LT', 'HT']).any():

            print("> Compares whether reasoning tokens (Thinking mode) or prompt strategy (Raw vs. Cookbook) help more on Q1 (simpler) vs. Q2 (complex).\n")
            plot_reasoning_vs_prompting_comparison(q_agg)
            print("![Figure 4: Thinking Models vs. Prompt Strategy](./assets/fig4_reasoning_vs_prompting.png)\n")

    elif mode == "bert":
        print("### Section 3.1: Reliability and Output Length\n")

        print("> Left: Accuracy vs. knowing when to abstain on empty texts (avoiding hallucinations). Right: Does extracting more spans improve quality?\n")
        plot_hallucination_and_verbosity(g_agg, df, mode=mode)
        print("![Figure 1: Model Reliability and Output Length](./assets/fig2_hallucination_and_verbosity.png)\n")

        if 'Question' in q_agg.columns and 2 in q_agg['Question'].values:

            print("> Shows how accuracy drops when models must not only extract the text span, but also assign its correct category.\n")
            plot_classification_accuracy_drop(q_agg, mode=mode)
            print("![Figure 2: Question 2: Finding Text vs. Labeling Categories](./assets/fig3_classification_accuracy_drop.png)\n")

        print("### Section 3.2: ConfliBERT & BERT Diagnostics\n")

        print("> Compares general-domain BERT-base against conflict-pretrained ConfliBERT (Continual & Scratch) on Question 1 and Question 2.\n")
        plot_bert_pretraining_impact(q_agg)
        print("![Figure 3: Pretraining Impact: General BERT vs. Conflict ConfliBERT](./assets/fig_b1_pretraining_impact.png)\n")

        print("> Shows whether preserving letter case (acronyms and proper nouns) improves exact text match (Span F1) over lowercase-only models.\n")
        plot_bert_casing_impact(q_agg)
        print("![Figure 4: Case Sensitivity: Cased vs. Uncased Models](./assets/fig_b2_casing_impact.png)\n")

    total_time = round(time.time() - report_start_time, 2)
    print(f"\n[Report System] Report rendering completed in {total_time} seconds", file=sys.stderr)

if __name__ == "__main__":
    generate_full_report()