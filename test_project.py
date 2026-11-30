"""Optional checks: python -m unittest test_project -v (no downloads)."""
import csv
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from run import score_document, decoding_options, save_json, file_hash
from evaluate import repetition, diversity, evaluate

ROOT = Path(__file__).resolve().parent


class Checks(unittest.TestCase):
    def test_loss_and_window_coverage(self):
        import torch
        class Uniform:
            def __call__(self, input_ids, use_cache=False):
                return SimpleNamespace(logits=torch.zeros(1, input_ids.shape[1], 4))
        for length in [1, 2, 7, 8, 9, 20, 33]:
            for stride in [1, 3, 7]:
                loss, n = score_document(Uniform(), [0]*length, "cpu", 8, stride)
                self.assertEqual(n, length-1)
                self.assertAlmostEqual(loss, n*math.log(4), places=5)

    def test_causal_shift(self):
        import torch
        from transformers import GPT2Config, GPT2LMHeadModel
        torch.set_num_threads(2)
        model = GPT2LMHeadModel(GPT2Config(vocab_size=8, n_positions=16, n_embd=8, n_layer=1, n_head=2)).eval()
        ids = torch.tensor([[1, 2, 3, 4, 5]])
        with torch.inference_mode():
            expected = model(ids, labels=ids).loss.item()*4
        loss, n = score_document(model, ids[0].tolist(), "cpu", 16, 8)
        self.assertEqual(n, 4)
        self.assertAlmostEqual(loss, expected, places=5)

    def test_decoders(self):
        self.assertEqual(decoding_options("nucleus")["top_k"], 0)
        self.assertEqual(decoding_options("beam")["num_beams"], 3)
        self.assertFalse(decoding_options("greedy")["do_sample"])

    def test_repetition(self):
        self.assertEqual(repetition("a b c a b c"), .25)
        self.assertEqual(repetition("short"), 0)

    def test_diversity(self):
        a = [{"id": "a", "continuation": "a b c"}]
        b = [{"id": "a", "continuation": "d e f"}]
        self.assertIsNone(diversity([a]))
        self.assertEqual(diversity([a, a]), 0)
        self.assertEqual(diversity([a, b]), 1)

    def test_packaged_samples(self):
        info = json.loads((ROOT/'data/source_info.json').read_text())
        for name, expected in info['packaged_files'].items():
            self.assertEqual(file_hash(ROOT/'data'/name), expected)
        dev = [json.loads(s) for s in (ROOT/'data/creative_dev.jsonl').read_text().splitlines()]
        test = [json.loads(s) for s in (ROOT/'data/creative_test.jsonl').read_text().splitlines()]
        self.assertEqual((len(dev), len(test)), (10, 40))
        self.assertFalse({r['premise'] for r in dev} & {r['premise'] for r in test})

    def test_blank_ratings_and_preservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_json(root/'settings.json', {'status':'complete','quick_check':True,'prompt_ids':['a']})
            row = {'id':'a','prompt':'story','continuation':'a b c','method':'greedy','seed':42,
                   'seconds':.1,'tokens':3,'hit_limit':False}
            (root/'greedy_seed42.jsonl').write_text(json.dumps(row)+'\n')
            first = evaluate(root)
            self.assertIsNone(first[0]['relevance_1_to_5'])
            sheet = root/'human_ratings.csv'
            before = sheet.read_text()
            evaluate(root)
            self.assertEqual(sheet.read_text(), before)
            with sheet.open(newline='') as f:
                rows = list(csv.DictReader(f))
            self.assertNotIn('method', rows[0])
            rows[0]['relevance_1_to_5'] = '4'
            from run import write_csv
            write_csv(sheet, rows)
            self.assertEqual(evaluate(root)[0]['relevance_1_to_5'], 4)

    def test_refuses_incomplete_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            save_json(Path(tmp)/'settings.json', {'status':'running'})
            with self.assertRaises(ValueError):
                evaluate(tmp)


if __name__ == '__main__':
    unittest.main()
