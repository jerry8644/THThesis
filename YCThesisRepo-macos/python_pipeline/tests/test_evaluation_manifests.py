from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from python_pipeline.formal.evaluation_manifests import (
    build_lambada_manifest,
    build_ptb_manifest,
    build_wikitext_manifest,
    validate_manifest,
)


class EvaluationManifestTests(unittest.TestCase):
    def test_wikitext_manifest_reproduces_ycrepo_filtering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "wiki.test.raw"
            source.write_text(
                "\n= Heading =\nfirst evaluation sentence\n"
                "   \nsecond evaluation sentence\n",
                encoding="utf-8",
            )

            manifest = build_wikitext_manifest(
                source,
                dataset_revision="fixture-revision",
            )

            self.assertEqual(manifest["sample_count"], 2)
            self.assertEqual(
                [sample["source_line_index"] for sample in manifest["samples"]],
                [2, 4],
            )
            self.assertEqual(
                [sample["text"] for sample in manifest["samples"]],
                ["first evaluation sentence", "second evaluation sentence"],
            )
            self.assertEqual(validate_manifest(manifest), manifest)

    def test_lambada_manifest_is_deterministic_and_preserves_target(self):
        rows = [
            {"text": "alpha beta gamma", "domain": "fixture"},
            {"text": "alpha beta gamma", "domain": "duplicate"},
            {"text": "one two final", "domain": "fixture"},
        ]

        manifest = build_lambada_manifest(
            rows,
            max_samples=2,
            min_chars=1,
            dataset_revision="fixture-revision",
            dataset_fingerprint="fixture-fingerprint",
        )

        self.assertEqual(manifest["sample_count"], 2)
        self.assertEqual(
            [sample["target"] for sample in manifest["samples"]],
            ["gamma", "final"],
        )
        self.assertEqual(
            [sample["prompt"] for sample in manifest["samples"]],
            ["alpha beta", "one two"],
        )
        self.assertEqual(
            [sample["source_row_index"] for sample in manifest["samples"]],
            [0, 2],
        )
        self.assertEqual(validate_manifest(manifest), manifest)

    def test_validation_rejects_modified_or_duplicate_samples(self):
        manifest = build_lambada_manifest(
            [{"text": "alpha beta gamma"}, {"text": "one two final"}],
            max_samples=2,
            min_chars=1,
            dataset_revision="fixture-revision",
            dataset_fingerprint="fixture-fingerprint",
        )

        changed = json.loads(json.dumps(manifest))
        changed["samples"][0]["text"] = "changed beta gamma"
        with self.assertRaisesRegex(ValueError, "text_sha256"):
            validate_manifest(changed)

        duplicated = json.loads(json.dumps(manifest))
        duplicated["samples"][1]["sample_id"] = duplicated["samples"][0][
            "sample_id"
        ]
        with self.assertRaisesRegex(ValueError, "duplicate sample_id"):
            validate_manifest(duplicated)

    def test_ptb_manifest_has_seeded_stable_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "ptb.test.txt"
            source.write_text(
                "\n".join(f"sentence number {index}" for index in range(20)),
                encoding="utf-8",
            )
            first = build_ptb_manifest(
                source,
                max_samples=10,
                selection_seed=19,
                dataset_revision="fixture",
            )
            second = build_ptb_manifest(
                source,
                max_samples=10,
                selection_seed=19,
                dataset_revision="fixture",
            )
            changed = build_ptb_manifest(
                source,
                max_samples=10,
                selection_seed=20,
                dataset_revision="fixture",
            )
            self.assertEqual(first, second)
            self.assertNotEqual(
                first["samples_sha256"], changed["samples_sha256"]
            )
            self.assertEqual(validate_manifest(first), first)


if __name__ == "__main__":
    unittest.main()
