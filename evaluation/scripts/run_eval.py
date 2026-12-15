import sys
import json
import hashlib
import re
import time
import warnings
import numpy as np
from collections import defaultdict
from pathlib import Path
from scipy.optimize import linear_sum_assignment


from scripts.core import EvaluationEngine
from scripts.evaluation_split import article_hash, development_manifest, evaluation_exclusions, prediction_hash, scope_name
from scripts.dataset_splits import load_split

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / 'data'
RESULTS_DIR = DATA_DIR / 'evaluation_results'

# Event fields copied from the UCDP metadata onto each evaluation row.
UCDP_EVENT_FIELDS = (
    "id",
    "end_date",
    "deaths_low",
    "start_date",
    "deaths_high",
    "side_a_name",
    "side_b_name",
    "source_date",
    "deaths_side_a",
    "deaths_side_b",
    "deaths_unknown",
    "deaths_civilian",
    "location_adm1_name",
    "location_adm2_name",
    "location_root_name",
    "location_where_name",
)

def discover_llm_files(data_dir, model_filter="all"):
    llm_files_by_question = defaultdict(dict)
    
    # Check generative LLM files
    if model_filter in ["generative", "all"]:
        subdirs = ["raw_NT", "raw_T", "cookbook_NT", "cookbook_T"]
        for subdir in subdirs:
            dir_path = data_dir / "predictions" / subdir
            if not dir_path.exists(): continue
            
            for filepath in sorted(dir_path.glob("*.json")):
                match = re.search(r"^(.*?)_results(\d*)(_cb)?(_NT|_T)?\.json$", filepath.name, re.IGNORECASE)
                if match:
                    raw_model_name = match.group(1).replace("_", " ").replace("-", " ").title() 
                    q_num = int(match.group(2)) if match.group(2) else 1 
                    
                    strategy = "cookbook" if "cookbook" in subdir else "raw"
                    thinking = "T" if subdir.endswith("_T") else "NT"
                    model_type = "generative"
                    
                    llm_files_by_question[q_num][(raw_model_name, strategy, thinking, model_type)] = filepath

    # Check BERT model files
    if model_filter in ["bert", "all"]:
        bert_dir = data_dir / "predictions" / "extractive"
        if bert_dir.exists():
            for filepath in sorted(bert_dir.glob("*.json")):
                match = re.search(r"^(BERT|ConfliBERT)[-_](.*?)[-_](squad[12])_results(\d*)\.json$", filepath.name, re.IGNORECASE)
                if match:
                    prefix = "ConfliBERT" if "confli" in match.group(1).lower() else "BERT"
                    variant = match.group(2).lower().replace("_", "-")
                    canonical_model_name = f"{prefix}-{variant}"
                    q_num = int(match.group(4)) if match.group(4) else 1
                    
                    strategy = "extractive"
                    thinking = "N/A"
                    model_type = "bert"
                    
                    llm_files_by_question[q_num][(canonical_model_name, strategy, thinking, model_type)] = filepath
                    
    return llm_files_by_question

def load_ground_truth_map(filepath):
    with filepath.open('r', encoding='utf-8') as f: 
        gt_list = json.load(f)
    gt_map = {}
    for entry in gt_list:
        article_text = entry.get('source_article', entry.get('data', {}).get('source_article', '')).strip()
        if not article_text: continue
        gold_spans = entry.get('answer_labels', [])
        if not gold_spans and 'annotations' in entry:
            for anno in entry['annotations']:
                for res in anno.get('result', []):
                    text = res.get('value', {}).get('text', '').strip()
                    if text:
                        gold_spans.append({'text': text, 'labels': res['value'].get('labels', [])})
        gt_map[article_text] = {
            "answer_labels": gold_spans,
            "event": {field: entry.get(field) for field in UCDP_EVENT_FIELDS},
        }
    return gt_map

def evaluate_models_globally(model_files, gt_map, q_num, exclusions=None, *, require_full_coverage=False):
    if exclusions is None:
        exclusions = evaluation_exclusions(model_files, q_num)
    excluded_ids, excluded_hashes = exclusions
    evaluation_scope = scope_name(excluded_ids, excluded_hashes)
    gt_map = {
        article: entry for article, entry in gt_map.items()
        if str(entry["event"].get("id")) not in excluded_ids
        and article_hash(article) not in excluded_hashes
    }
    if not gt_map:
        raise ValueError(f"No unseen evaluation documents remain for Q{q_num}.")
    print(f"    -> Q{q_num}: {len(gt_map)} eligible documents ({evaluation_scope.split(':')[0]}).",
          file=sys.stderr)
    master_records = []
    
    bert_queue_std = []
    std_cross_pairs = []
    
    for key, filepath in model_files.items():
        if not filepath.exists():
            if require_full_coverage:
                raise FileNotFoundError(filepath)
            continue
        
        model_name, strategy, thinking = key[0], key[1], key[2]
        model_type = key[3] if len(key) > 3 else ("bert" if any(b in model_name.lower() for b in ['bert', 'confli']) else "generative")
        
        try:
            with filepath.open('r', encoding='utf-8') as f: 
                predictions = json.load(f)
        except (json.JSONDecodeError, ValueError) as e:
            if require_full_coverage:
                raise ValueError(f"Invalid predictions in {filepath.name}") from e
            print(f"\n[CRITICAL WARNING] Skipping malformed file {str(filepath)}: {str(e)}", file=sys.stderr)
            continue
            
        seen_ids = set()
        for pred_entry in predictions:
            article_text = pred_entry.get('source_article', '').strip()
            
            # Rigorous match check - Skip extra inferences that don't belong in the consensus GT set
            if article_text not in gt_map: continue
            if str(pred_entry.get("id")) in excluded_ids or article_hash(article_text) in excluded_hashes:
                continue
            
            gt_entry = gt_map[article_text]
            if require_full_coverage:
                doc_id = str(gt_entry["event"]["id"])
                if str(pred_entry.get("id")) != doc_id or doc_id in seen_ids:
                    raise ValueError(f"{filepath.name}: mismatched or duplicate prediction for test ID {doc_id}.")
                seen_ids.add(doc_id)
            if pred_entry.get("error"):
                doc_id = gt_entry["event"].get("id")
                raise ValueError(
                    f"{filepath.name}: inference failed for Q{q_num} test document {doc_id}: "
                    f"{pred_entry['error']}. Rerun inference before evaluating."
                )
            gold_spans = gt_entry["answer_labels"]
            pred_spans = pred_entry.get('answer_labels', pred_entry.get('model_spans', [])) 

            def _get_text_str(span):
                t = span.get('text', '')
                if isinstance(t, list):
                    return " ".join(str(x) for x in t) if t else ""
                return str(t)

            g_texts = [_get_text_str(g).strip() for g in gold_spans if _get_text_str(g).strip()]
            p_texts = [_get_text_str(p).strip() for p in pred_spans if _get_text_str(p).strip()]
            # Measure extracted spans before adding any scoring-only sentinel.
            spans_generated = len(p_texts)
            
            # Restore Hallucination Penalty: If the pipeline flagged a Non-Genuine (hallucinated) output
            no_ans_flag = pred_entry.get("no_answer", "")
            if "Non-Geniune" in no_ans_flag or "Non-Genuine" in no_ans_flag:
                p_texts = ["<HALLUCINATED_TEXT>"]
            
            has_ans = len(g_texts) > 0
            has_pred = len(p_texts) > 0
            
            rec_id = len(master_records)
            record = {
                **gt_entry["event"],
                "model": model_name, "strategy": strategy, "thinking": thinking, "model_type": model_type, "question": q_num, "article": article_text,
                "evaluation_scope": evaluation_scope,
                "has_ans": has_ans, "has_pred": has_pred,
                "g_texts": g_texts, "p_texts": p_texts,
                "g_labels": [str(g.get('labels', [])) for g in gold_spans],
                "p_labels": [str(p.get('labels', [])) for p in pred_spans],
                "spans_generated": spans_generated,
                "set_text_p": 0.0, "set_text_r": 0.0, "set_text_f1": 0.0, 
                "token_f1": 0.0, "bertscore_f1": 0.0, 
                "label_p": 0.0, "label_r": 0.0, "label_f1": 0.0,
                "cat_stats": {}
            }

            # Q2 Category Match Logic (Strict Tuple Extraction for Grid)
            g_tups = set()
            for g in gold_spans:
                t = EvaluationEngine.normalize_answer(_get_text_str(g))
                if not t: continue
                ls = g.get('labels', [])
                if isinstance(ls, list):
                    for l in ls:
                        lbl = str(l).strip()
                        g_tups.add((t, lbl.title() if lbl.lower() != "no_label" else "no_label"))
                elif isinstance(ls, str):
                    lbl = ls.strip()
                    g_tups.add((t, lbl.title() if lbl.lower() != "no_label" else "no_label"))
                else:
                    g_tups.add((t, "no_label"))
                    
            p_tups = set()
            for p in pred_spans:
                t = EvaluationEngine.normalize_answer(_get_text_str(p))
                if not t: continue
                ls = p.get('labels', [])
                if isinstance(ls, list):
                    for l in ls:
                        lbl = str(l).strip()
                        p_tups.add((t, lbl.title() if lbl.lower() != "no_label" else "no_label"))
                elif isinstance(ls, str):
                    lbl = ls.strip()
                    p_tups.add((t, lbl.title() if lbl.lower() != "no_label" else "no_label"))
                else:
                    p_tups.add((t, "no_label"))
                    
            cat_stats = defaultdict(lambda: {"TP": 0, "FP": 0, "FN": 0})
            for t, l in g_tups:
                if (t, l) in p_tups: cat_stats[l]["TP"] += 1
                else: cat_stats[l]["FN"] += 1
            for t, l in p_tups:
                if (t, l) not in g_tups: cat_stats[l]["FP"] += 1
            
            record["cat_stats"] = dict(cat_stats)

            # SQuAD 2.0 Logic Routing
            if not has_ans and not has_pred:
                record["set_text_p"], record["set_text_r"], record["set_text_f1"] = 1.0, 1.0, 1.0
                record["label_p"], record["label_r"], record["label_f1"] = 1.0, 1.0, 1.0
                record["token_f1"], record["bertscore_f1"] = 1.0, 1.0
            elif not has_ans and has_pred:
                record["set_text_p"], record["set_text_r"], record["set_text_f1"] = 0.0, 0.0, 0.0
                record["label_p"], record["label_r"], record["label_f1"] = 0.0, 0.0, 0.0
                record["token_f1"], record["bertscore_f1"] = 0.0, 0.0
            elif (has_ans and not has_pred) or (p_texts == ["<HALLUCINATED_TEXT>"]):
                record["set_text_p"], record["set_text_r"], record["set_text_f1"] = 0.0, 0.0, 0.0
                record["label_p"], record["label_r"], record["label_f1"] = 0.0, 0.0, 0.0
                record["token_f1"], record["bertscore_f1"] = 0.0, 0.0
            else:
                set_p, set_r, set_f1, tok_f1 = EvaluationEngine.evaluate_span_and_token_f1(g_texts, p_texts)
                record["set_text_p"] = set_p
                record["set_text_r"] = set_r
                record["set_text_f1"] = set_f1
                record["token_f1"] = tok_f1

                # Labeled Span metrics (text + category tuples)
                lbl_p, lbl_r, lbl_f1 = EvaluationEngine.evaluate_label_f1(gold_spans, pred_spans)
                record["label_p"] = lbl_p
                record["label_r"] = lbl_r
                record["label_f1"] = lbl_f1

                # Queue Pairs for BERTScore
                norm_p = [EvaluationEngine.normalize_answer(p) for p in p_texts]
                norm_g = [EvaluationEngine.normalize_answer(g) for g in g_texts]
                
                norm_p = [p for p in norm_p if p]
                norm_g = [g for g in norm_g if g]
                
                start_std = len(std_cross_pairs)
                std_cross_pairs.extend(zip([p for p in norm_p for g in norm_g], [g for p in norm_p for g in norm_g]))
                bert_queue_std.append((rec_id, start_std, len(norm_p), len(norm_g)))

            master_records.append(record)

        if require_full_coverage and len(seen_ids) != len(gt_map):
            raise ValueError(f"{filepath.name}: scored {len(seen_ids)} of {len(gt_map)} test articles.")

    print(f"    -> Pushing batched matrix to GPU...", file=sys.stderr, flush=True)
    global_f1_std = EvaluationEngine.run_global_bertscore_backend([x[0] for x in std_cross_pairs], [x[1] for x in std_cross_pairs]) if std_cross_pairs else []
    
    # Process BERTScore
    for rec_id, start, num_p, num_g in bert_queue_std:
        if num_p == 0 and num_g == 0:
            master_records[rec_id]["bertscore_f1"] = 1.0
            continue
        if num_p == 0 or num_g == 0:
            master_records[rec_id]["bertscore_f1"] = 0.0
            continue

        flat = global_f1_std[start : start + (num_p * num_g)]
        mat = np.array([flat[r * num_g : (r + 1) * num_g] for r in range(num_p)])
        
        row_ind, col_ind = linear_sum_assignment(mat, maximize=True)
        matched_scores = mat[row_ind, col_ind]
        soft_tp = matched_scores[matched_scores > 0].sum()
        
        mp = float(np.clip(soft_tp / num_p if num_p > 0 else 0.0, 0.0, 1.0))
        mr = float(np.clip(soft_tp / num_g if num_g > 0 else 0.0, 0.0, 1.0))
        master_records[rec_id]["bertscore_f1"] = float(np.clip(round(2 * (mp * mr) / (mp + mr) if (mp + mr) > 0 else 0.0, 4), 0.0, 1.0))
            
    return master_records

def model_result_key(record):
    return (str(record['question']), record['model'],
            record.get('strategy', 'raw'), record.get('thinking', 'NT'))


def run_evaluation_pipeline(question_filter=None, model_filter="all", prediction_files=None):
    pipeline_start_time = time.time()
    llm_files = discover_llm_files(DATA_DIR, model_filter=model_filter)
    if prediction_files is not None:
        requested = set(prediction_files)
        llm_files = {
            q: {key: path for key, path in files.items() if path.name in requested}
            for q, files in llm_files.items() if question_filter in (None, q)
        }
        llm_files = {q: files for q, files in llm_files.items() if files}
        found = {path.name for files in llm_files.values() for path in files.values()}
        if missing := requested - found:
            raise ValueError(f"Missing requested predictions: {', '.join(sorted(missing))}")
    
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (BASE_DIR / "assets").mkdir(parents=True, exist_ok=True)
    
    artifact_path = RESULTS_DIR / "master_evaluation_artifact.json"
    meta_path = RESULTS_DIR / "pipeline_metadata.json"
    existing_records = json.loads(artifact_path.read_text(encoding='utf-8')) if artifact_path.exists() else []
    metadata = json.loads(meta_path.read_text(encoding='utf-8')) if meta_path.exists() else {}
    signatures = metadata.get('input_signatures', {})
    existing_keys = {model_result_key(record) for record in existing_records}
    all_records = []
    # Keep exclusions consistent across model-type filters.
    all_model_files = discover_llm_files(DATA_DIR, model_filter="all")

    for q_num, model_files in sorted(llm_files.items()):
        if question_filter is not None and q_num != question_filter: continue
        print(f"\n--- Computing Metrics for Question {q_num} (Mode: {model_filter}) ---", file=sys.stderr)
        
        gt_paths = [
            DATA_DIR / 'raw_inputs' / f'ground_truth_q{q_num}.json',
            DATA_DIR / 'groundtruth' / f'ground_truth_q{q_num}.json',
            DATA_DIR / 'groundtruth' / f'groundtruth_q{q_num}.json',
            DATA_DIR / 'groundtruth' / 'groundtruth.json',
        ]
        
        found_path = next((p for p in gt_paths if p.exists()), None)
        if not found_path:
            print(f"  [ERROR] No ground truth file found for Q{q_num}.", file=sys.stderr)
            continue
            
        with found_path.open(encoding='utf-8') as f:
            split_records = json.load(f)
        split = load_split(q_num, split_records)
        test_ids = set(split['test_ids'])
        gt_map = load_ground_truth_map(found_path)
        gt_map = {article: entry for article, entry in gt_map.items()
                  if str(entry['event'].get('id')) in test_ids}
        if prediction_files is not None:
            mapped_ids = {str(entry['event'].get('id')) for entry in gt_map.values()}
            if mapped_ids != test_ids:
                raise ValueError(f"Q{q_num}: ground truth matches {len(mapped_ids)} of {len(test_ids)} test IDs.")
        if not gt_map: continue
        
        exclusion_files = model_files if prediction_files is not None else all_model_files.get(q_num, model_files)
        exclusions = evaluation_exclusions(exclusion_files, q_num)
        if exclusions[0] & test_ids:
            raise ValueError('Evaluation predictions were trained on saved test documents.')
        development = set(split['train_ids']) | set(split['val_ids'])
        manifest_docs = [{'id': row['id'], 'context': row.get('source_article', row.get('context', ''))}
                         for row in split_records if str(row['id']) in development]
        hashes = set(development_manifest(manifest_docs)['development_article_hashes'])
        exclusions = (exclusions[0] | development, exclusions[1] | hashes)
        if prediction_files is not None and any(article_hash(article) in exclusions[1] for article in gt_map):
            raise ValueError(f"Q{q_num}: a test article matches excluded development text.")
        scope = scope_name(*exclusions)
        changed_files, changed_signatures = {}, {}
        for identity, path in model_files.items():
            model, strategy, thinking, _ = identity
            key = (str(q_num), model, strategy, thinking)
            signature_key = json.dumps(key)
            signature_inputs = [prediction_hash(path), split['dataset_sha256'], scope,
                                prediction_files is not None, "reject_inference_errors"]
            digest = hashlib.sha256(json.dumps(signature_inputs).encode()).hexdigest()
            if key not in existing_keys or signatures.get(signature_key) != digest:
                changed_files[identity] = path
                changed_signatures[key] = digest
        if changed_files:
            options = {"require_full_coverage": True} if prediction_files is not None else {}
            records = evaluate_models_globally(changed_files, gt_map, q_num, exclusions, **options)
            all_records.extend(records)
            for key in {model_result_key(record) for record in records}:
                signatures[json.dumps(key)] = changed_signatures[key]
    
    if not all_records:
        print("No new evaluation results; saved model scores are unchanged.", file=sys.stderr)
        return

    updated_keys = {model_result_key(record) for record in all_records}
    kept_records = [record for record in existing_records if model_result_key(record) not in updated_keys]
    all_records = kept_records + all_records
    print(f"Preserved {len(kept_records)} records; updated {len(updated_keys)} model/question results.", file=sys.stderr)

    with artifact_path.open("w", encoding="utf-8") as f:
        json.dump(all_records, f, indent=4)
        
    total_time = round(time.time() - pipeline_start_time, 2)
    
    # Save the pipeline execution time to a meta file so the report generator can pull it
    metadata.update(compute_time_seconds=total_time, input_signatures=signatures)
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)
        
    print(f"[Compute Complete] GPU Pipeline Execution Time: {total_time} seconds", file=sys.stderr)

if __name__ == "__main__":
    run_evaluation_pipeline()
