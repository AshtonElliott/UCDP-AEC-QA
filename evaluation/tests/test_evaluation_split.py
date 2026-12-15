import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluation_split import (development_manifest, evaluation_exclusions,
                                      run_finetuned_inference)
from scripts import run_eval
from scripts.dataset_splits import dataset_fingerprint


class EvaluationSplitTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.development = [{"id": "train", "context": "training article"},
                            {"id": "validation", "context": "validation article"}]

    def save(self, path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def publish(self, path, records, question=1, docs=None):
        folder = self.root / ("model-" + path.stem)
        self.save(folder / "finetune_info.json",
                  dict(question=question, **development_manifest(docs or self.development)))
        def predict(output_path):
            return str(self.save(Path(output_path), records))
        run_finetuned_inference(predict, folder, question, output_path=str(path))
        return folder

    def test_development_excluded_equally_for_all_models(self):
        for question in (1, 2):
            with self.subTest(question=question):
                suffix = "_results.json" if question == 1 else "_results2.json"
                entries = [
                    {"id": "train", "source_article": "training article"},
                    {"id": "validation", "source_article": "validation article"},
                    {"id": "duplicate", "source_article": "training   article"},
                    {"id": "train", "source_article": "changed training text"},
                    {"id": "other", "source_article": "other development article"},
                    {"id": "test", "source_article": "unseen article"},
                ]
                ft = self.root / ("ConfliBERT-scr-uncased-ft-squad2" + suffix)
                second = self.root / ("BERT-base-cased-ft-squad2" + suffix)
                original = self.save(self.root / ("BERT-base-cased-squad2" + suffix), entries)
                self.assertEqual(evaluation_exclusions({"original": original}, question), (set(), set()))
                self.publish(ft, entries, question)
                self.publish(second, entries, question,
                             [{"id": "other", "context": "other development article"}])
                files = {(name, "extractive", "N/A", "bert"): path
                         for name, path in [("FT", ft), ("FT2", second), ("Original", original)]}
                gt = {d["source_article"]: {"event": {"id": d["id"]}, "answer_labels": []}
                      for d in entries}
                records = run_eval.evaluate_models_globally(files, gt, question)
                self.assertEqual([(r["model"], r["id"]) for r in records],
                                 [("FT", "test"), ("FT2", "test"), ("Original", "test")])
                self.assertEqual(len({r["evaluation_scope"] for r in records}), 1)

    def test_missing_or_incorrect_metadata_stops_evaluation(self):
        pred = self.root / "ConfliBERT-scr-uncased-ft-squad2_results.json"
        folder = self.publish(pred, [])
        sidecar = pred.with_suffix(".evaluation.json")
        valid = json.loads(sidecar.read_text(encoding="utf-8"))
        (folder / "finetune_info.json").unlink()
        self.assertEqual(evaluation_exclusions({"ft": pred}, 1)[0], {"train", "validation"})
        for case, change in [
            ("missing file", None),
            ("wrong question", {"question": 2}),
            ("missing IDs", {"development_document_ids": []}),
            ("missing articles", {"development_article_hashes": []}),
            ("wrong predictions", {"prediction_sha256": "incorrect"}),
        ]:
            with self.subTest(case=case):
                if change is None:
                    sidecar.unlink()
                else:
                    self.save(sidecar, {**valid, **change})
                with self.assertRaises(ValueError):
                    evaluation_exclusions({"ft": pred}, 1)

    def test_failed_rerun_cannot_mix_predictions_and_metadata(self):
        pred = self.root / "ConfliBERT-scr-uncased-ft-squad2_results.json"
        folder = self.publish(pred, [{"id": "old", "source_article": "old prediction"}])
        sidecar = pred.with_suffix(".evaluation.json")
        old_predictions, old_metadata = pred.read_bytes(), sidecar.read_bytes()
        self.save(folder / "finetune_info.json", dict(question=1,
                  **development_manifest([{"id": "new", "context": "new training article"}])))
        def fail_before_writing(**kwargs):
            raise RuntimeError("inference failed")
        with self.assertRaises(RuntimeError):
            run_finetuned_inference(fail_before_writing, folder, 1, output_path=str(pred))
        self.assertEqual(pred.read_bytes(), old_predictions)
        self.assertEqual(sidecar.read_bytes(), old_metadata)
        self.assertEqual(evaluation_exclusions({"ft": pred}, 1)[0], {"train", "validation"})
        self.assertIsNone(run_finetuned_inference(lambda **kwargs: None, folder, 1))
        self.assertEqual(sidecar.read_bytes(), old_metadata)
        def fail_after_writing(output_path):
            self.save(Path(output_path), [{"id": "new", "source_article": "new prediction"}])
            raise RuntimeError("interrupted output")
        with self.assertRaises(RuntimeError):
            run_finetuned_inference(fail_after_writing, folder, 1, output_path=str(pred))
        with self.assertRaises(ValueError):
            evaluation_exclusions({"ft": pred}, 1)
        def succeed(output_path):
            return str(self.save(Path(output_path), [{"id": "new", "source_article": "new output"}]))
        with patch("scripts.evaluation_split.os.replace", side_effect=OSError("save failed")):
            with self.assertRaises(OSError):
                run_finetuned_inference(succeed, folder, 1, output_path=str(pred))
        self.assertEqual(sidecar.read_bytes(), old_metadata)
        self.assertFalse(list(self.root.glob("*.tmp")))
        with self.assertRaises(ValueError):
            evaluation_exclusions({"ft": pred}, 1)
        run_finetuned_inference(succeed, folder, 1, output_path=str(pred))
        self.assertEqual(evaluation_exclusions({"ft": pred}, 1)[0], {"new"})

    def test_rerun_updates_only_changed_models_and_preserves_previous_scores(self):
        data = self.root / "evaluation/data"
        pred = data / "predictions/extractive/ConfliBERT-scr-uncased-ft-squad2_results.json"
        self.publish(pred, [{"id": "test", "source_article": "unseen article"}])
        self.save(data / "groundtruth/ground_truth_q1.json", [
            {"id": "train", "source_article": "training article"},
            {"id": "validation", "source_article": "validation article"},
            {"id": "test", "source_article": "unseen article"}])
        dataset = json.loads((data / "groundtruth/ground_truth_q1.json").read_text())
        split_path = self.save(self.root / 'splits.json', {'q1': {
            'train_ids': ['train'], 'val_ids': ['validation'], 'test_ids': ['test'],
            'dataset_sha256': dataset_fingerprint(dataset)}})
        artifact = self.save(data / "evaluation_results/master_evaluation_artifact.json", [
            {"model": "Old LLM", "question": 1},
            {"model": "Untouched Q2", "question": 2},
            {"model": "ConfliBERT-scr-uncased-ft", "question": 1,
             "strategy": "extractive", "thinking": "N/A", "id": "obsolete"}])
        with patch.object(run_eval, "BASE_DIR", self.root / "evaluation"), \
             patch.object(run_eval, "DATA_DIR", data), \
             patch.object(run_eval, "RESULTS_DIR", data / "evaluation_results"), \
             patch('scripts.dataset_splits.SPLITS_PATH', split_path):
            run_eval.run_evaluation_pipeline(question_filter=1, model_filter="bert")
            first_run = artifact.read_bytes()
            with patch.object(run_eval, 'evaluate_models_globally') as evaluate:
                run_eval.run_evaluation_pipeline()
                evaluate.assert_not_called()
            self.assertEqual(artifact.read_bytes(), first_run)
            self.publish(pred, [{"id": "test", "source_article": "unseen article", "no_answer": "updated"}])
            with patch.object(run_eval, 'evaluate_models_globally', wraps=run_eval.evaluate_models_globally) as evaluate:
                run_eval.run_evaluation_pipeline()
                self.assertEqual(evaluate.call_count, 1)
        records = json.loads(artifact.read_text(encoding="utf-8"))
        self.assertEqual({r["model"] for r in records}, {"Old LLM", "Untouched Q2", "ConfliBERT-scr-uncased-ft"})
        self.assertEqual([r["id"] for r in records if r["model"] == "ConfliBERT-scr-uncased-ft"], ["test"])


if __name__ == "__main__":
    unittest.main()
