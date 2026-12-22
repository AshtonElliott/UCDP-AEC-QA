import json
import tempfile
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.dataset_splits import validate_split

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'ConfliBERT-AEC-QA'))
from scripts.generate_splits import create_split


class DatasetSplitTests(unittest.TestCase):
    def test_test_annotations_are_not_parsed_for_training(self):
        from finetuneQA import load_training_docs
        records = [dict(id='train', source_article='a gun', question='what?',
                        answer_labels=[{'text': 'gun'}]),
                   dict(id='test', source_article='quiet article', question='what?',
                        answer_labels=[{'text': 'invalid annotation'}])]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'ground_truth.json'
            path.write_text(json.dumps(records), encoding='utf-8')
            docs = load_training_docs(path, ('question',), allowed_ids={'train'})
        self.assertEqual([doc['id'] for doc in docs], ['train'])

    def test_split_ids_do_not_overlap(self):
        records = [{'id': str(i), 'source_article': f'article {i}', 'answer_labels': []}
                   for i in range(100)]
        split = create_split(records)
        groups = [set(split[f'{name}_ids']) for name in ('train', 'val', 'test')]
        for a, b in ((0, 1), (0, 2), (1, 2)):
            self.assertTrue(groups[a].isdisjoint(groups[b]))
        split['train_ids'].append(split['test_ids'][0])
        with self.assertRaisesRegex(ValueError, 'overlap'):
            validate_split(records, split)


if __name__ == '__main__':
    unittest.main()
