import contextlib
import io
import json
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

QA_DIR = Path(__file__).resolve().parents[2] / 'ConfliBERT-AEC-QA'
sys.path.insert(0, str(QA_DIR))
sys.path.insert(0, str(QA_DIR.parent / 'evaluation'))
import finetuneQA
import tune
from scripts.evaluation_split import development_manifest
from evaluation.scripts.dataset_splits import dataset_fingerprint


class QATuningTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        timing_path = patch('evaluation.scripts.timings.TIMINGS_PATH', self.root / 'timings.csv')
        timing_path.start()
        self.addCleanup(timing_path.stop)
        timing_hardware = patch('evaluation.scripts.timings.hardware', return_value='test')
        timing_hardware.start()
        self.addCleanup(timing_hardware.stop)
        split_path = patch('evaluation.scripts.dataset_splits.SPLITS_PATH', self.root / 'splits.json')
        split_path.start()
        self.addCleanup(split_path.stop)
        data_path = patch('evaluation.scripts.dataset_splits.dataset_path',
                          side_effect=lambda q: self.root / f'dataset_q{q}.json')
        data_path.start()
        self.addCleanup(data_path.stop)

    def save(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding='utf-8')
        return path

    def checkpoint(self, question):
        model = self.root / f'q{question}'
        docs = [{'id': 'train', 'context': 'training article'},
                {'id': 'yes', 'context': 'gun in validation article'},
                {'id': 'no', 'context': 'quiet validation article'}]
        info = dict(question=question, held_out_document_ids=['yes', 'no'],
                    **development_manifest(docs))
        self.save(model / 'finetune_info.json', info)
        (model / 'model.safetensors').write_bytes(b'weights')
        records = [dict(id=d['id'], source_article=d['context'], question='what?', question2='what?',
                        answer_labels=[{'text': 'gun'}] if d['id'] == 'yes' else []) for d in docs]
        records.append(dict(id='test', source_article='test article', question='what?',
                            question2='what?', answer_labels=[{'text': 'never use this'}]))
        self.save(self.root / f'dataset_q{question}.json', records)
        self.save(self.root / 'splits.json', {f'q{question}': {
            'train_ids': ['train'], 'val_ids': ['yes', 'no'], 'test_ids': ['test'],
            'dataset_sha256': dataset_fingerprint(records)}})
        return model, info, records

    def test_balanced_objective_does_not_reward_always_abstaining(self):
        gold = {'yes': ['gun'], **{f'no{i}': [] for i in range(9)}}
        cache = [{'id': 'yes', 'null_diff': 2., 'candidates': [
            {'answer': 'gun', 'score': 1.}, {'answer': 'noise', 'score': .1}]}]
        cache += [{'id': f'no{i}', 'null_diff': 1. if i < 2 else 3.,
                   'candidates': [{'answer': 'noise', 'score': 1.}]} for i in range(9)]
        result = tune.tune_balanced(cache, gold)
        self.assertEqual(result['tau'], 2.)
        self.assertGreater(result['alpha'], .1)
        self.assertEqual(result['hasans_token_f1'], 1.)
        self.assertAlmostEqual(result['no_answer_accuracy'], 7 / 9)
        self.assertAlmostEqual(result['balanced_score'], 0.7 + 0.3 * (7 / 9))
        self.assertAlmostEqual(result['overall_token_f1'], .8)
        extra = {'id': 'test', 'null_diff': -9999., 'candidates': [{'answer': 'test', 'score': 1.}]}
        self.assertEqual(tune.tune_balanced(cache + [extra], gold), result)
        with self.assertRaises(ValueError):
            tune.tune_balanced(cache[1:], gold)
        with self.assertRaises(ValueError):
            tune.tune_balanced(cache, {f'no{i}': [] for i in range(9)})

    def test_only_saved_validation_documents_are_used_for_each_question(self):
        for question in (1, 2):
            with self.subTest(question=question):
                model, info, records = self.checkpoint(question)
                data = self.save(self.root / f'input{question}.json', records)
                visited = []
                def extract(context, prompt, qa_model, tokenizer, **kwargs):
                    visited.append(context)
                    candidates = [{'answer': 'gun', 'score': 1.}] if 'gun' in context else []
                    return [], 1., candidates
                app = SimpleNamespace(MODEL_KEY_TO_NAME={'2': 'base'}, QA_MODELS={'fine': str(model)},
                                      get_qa_model=lambda name: (object(), object()), QA_MAX_ANSWERS=0,
                                      qa_extract_answers=extract, _qa_extract_spans=extract)
                with patch.object(finetuneQA, 'get_app', return_value=app), \
                     patch.object(finetuneQA, 'register_finetuned_dir', return_value={'base': 'fine'}), \
                     contextlib.redirect_stdout(io.StringIO()):
                    tune.tune_finetuned_models(model, question, '2', data)
                self.assertEqual(set(visited), {'gun in validation article', 'quiet validation article'})
                params = json.loads((model / 'tuned_params.json').read_text(encoding='utf-8'))
                self.assertEqual(params['validation_document_ids'], ['no', 'yes'])
                self.assertEqual(params['balanced_score'], 1.)
                selected = tune.select_validation_records(records, info, question)
                self.assertEqual({r['id'] for r in selected}, {'yes', 'no'})
                with self.assertRaises(ValueError):
                    tune.select_validation_records(records[:-2], info, question)
                with self.assertRaises(ValueError):
                    tune.select_validation_records(records, {**info, 'held_out_document_ids': ['train']}, question)

    def test_saved_settings_match_checkpoint_and_changed_weights_are_rejected(self):
        model, _, _ = self.checkpoint(1)
        self.assertIsNone(finetuneQA.load_tuned_params(model, 1))
        params = {'question': 1, 'tau': 2., 'alpha': .2,
                  'checkpoint_signature': finetuneQA.checkpoint_signature(model)}
        path = self.save(model / 'tuned_params.json', params)
        self.assertEqual(finetuneQA.load_tuned_params(model, 1), {'tau': 2., 'alpha': .2})
        for change in ({'question': 2}, {'tau': float('nan')}, {'alpha': 1.1}):
            self.save(path, {**params, **change})
            with self.assertRaises(ValueError):
                finetuneQA.load_tuned_params(model, 1)
        self.save(path, params)
        (model / 'model.safetensors').write_bytes(b'different weights')
        with self.assertRaises(ValueError):
            finetuneQA.load_tuned_params(model, 1)

    def test_master_tunes_after_training_before_prediction_and_forwards_overrides(self):
        master = QA_DIR / 'MasterConfliBERTQA.py'
        argv = [str(master), 'run', '--q', '2', '--model', '2',
                '--epochs', '5', '--tau', '1.5', '--alpha', '.2', '--report']
        app = SimpleNamespace(MODEL_KEY_TO_NAME={'2': 'base'}, QA_MODELS={'fine': str(self.root)},
                              MODEL_FILE_SLUGS_Q2={'base': 'BERT-base-cased-squad2_results2.json'})
        with patch.object(sys, 'argv', argv), patch.object(subprocess, 'run') as run, \
             patch.object(finetuneQA, 'get_app', return_value=app), \
             patch.object(finetuneQA, 'register_finetuned_dir', return_value={'base': 'fine'}), \
             patch.object(Path, 'is_file', return_value=True), patch.object(Path, 'is_dir', return_value=True):
            runpy.run_path(str(master), run_name='__main__')
        train, tune, export, predict, evaluate = [call.args[0][1:] for call in run.call_args_list]
        self.assertEqual([cmd[0] for cmd in (train, tune, export, predict, evaluate)],
                         ['finetuneQA.py', 'tune.py', 'export_thresholds.py', 'appQAQ2.py', 'main.py'])
        self.assertEqual(train[train.index('--epochs') + 1], '5')
        self.assertEqual(tune[tune.index('--model') + 1], '2')
        self.assertEqual(export[1:], ['--settings', str(self.root / 'tuned_params.json')])
        self.assertIn('--test-only', predict)
        self.assertEqual(predict[predict.index('--tau') + 1], '1.5')
        self.assertEqual(predict[predict.index('--alpha') + 1], '0.2')
        self.assertEqual(evaluate[evaluate.index('--prediction-file') + 1],
                         'BERT-base-cased-ft-squad2_results2.json')
        self.assertIn('--report', evaluate)


if __name__ == '__main__':
    unittest.main()
