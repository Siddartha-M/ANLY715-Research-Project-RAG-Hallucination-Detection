"""Regression checks for matching upstream generator metadata to development rows."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from experiments.validation_inputs import generator_metadata


class MetadataTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "responses.jsonl"
        generators = ["gpt-4-0613", "gpt-3.5-turbo-0613", "mistral-7B-instruct",
                      "llama-2-13b-chat", "llama-2-70b-chat", "llama-2-7b-chat"]
        self.rows = [dict(id=str(i), source_id="S", model=model, labels=[], quality="good", split="train")
                     for i, model in enumerate(generators)]
        self.paired = pd.DataFrame({"response_id": [r["id"] for r in self.rows],
                                    "source_id": "S", "target": 0})

    def check(self, rows):
        self.path.write_text("\n".join(map(json.dumps, rows)))
        digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        return generator_metadata(self.paired, self.path, digest)

    def test_reordered_metadata(self):
        result = self.check(self.rows[::-1])
        self.assertEqual(result.generator.tolist(), [row["model"] for row in self.rows])

    def test_corruption(self):
        for rows in [self.rows[:-1], self.rows + self.rows[:1],
                     *[[dict(self.rows[0], **change), *self.rows[1:]] for change in
                       ({"labels": [{}]}, {"source_id": "other"}, {"model": None},
                        {"split": "test"}, {"quality": "truncated"})]]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.check(rows)

    def test_reject_unpinned_input(self):
        self.check(self.rows)
        with self.assertRaisesRegex(ValueError, "checksum"):
            generator_metadata(self.paired, self.path, "wrong")
