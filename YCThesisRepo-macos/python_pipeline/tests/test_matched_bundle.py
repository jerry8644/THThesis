from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from python_pipeline.formal.assemble_matched_study import (
    STAGE_ARTIFACTS,
    run_assemble_matched_study,
)


class MatchedBundleTests(unittest.TestCase):
    def test_mixed_protocol_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for relative in STAGE_ARTIFACTS.values():
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(
                    json.dumps({"protocol_sha256": "wrong"}),
                    encoding="utf-8",
                )
            with self.assertRaisesRegex(ValueError, "another protocol"):
                run_assemble_matched_study(
                    {"budgets": [512, 8192, 32768]},
                    "expected",
                    root,
                )

    def test_production_bundle_rejects_fixture_proof_timings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            identity = "expected"
            protocol = {
                "budgets": [512, 8192, 32768],
                "corpora": {"wiki": {}, "lambada": {}, "ptb": {}},
                "proof_cost": {"warm_repetitions": 0},
            }
            values = {
                "controlled_activation": {
                    "protocol_sha256": identity,
                    "activations": {
                        activation: {
                            "budgets": {
                                str(budget): {}
                                for budget in protocol["budgets"]
                            }
                        }
                        for activation in ("gelu_erf", "silu")
                    },
                },
                "model_evaluation": {
                    "protocol_sha256": identity,
                    "execution_kind": "production",
                    "cells": [
                        {
                            "model": model,
                            "corpus": corpus,
                            "budget": budget,
                        }
                        for model in ("gpt2", "llama2")
                        for corpus in protocol["corpora"]
                        for budget in protocol["budgets"]
                    ],
                },
                "factorial_mlp": {
                    "protocol_sha256": identity,
                    "arms": [
                        "gelu_mlp",
                        "silu_mlp",
                        "geglu",
                        "swiglu",
                    ],
                    "designs": [
                        "parameter_matched",
                        "width_matched",
                    ],
                },
                "up_branch": {"protocol_sha256": identity},
                "signed_bias": {"protocol_sha256": identity},
                "proof_cost": {
                    "protocol_sha256": identity,
                    "measurement_mode": "fixture",
                    "records": [
                        {
                            "activation": activation,
                            "budget": budget,
                            "repetition": 0,
                            "independent_verifier": "passed",
                        }
                        for activation in ("gelu_erf", "silu")
                        for budget in protocol["budgets"]
                    ],
                },
                "budget_frontier": {
                    "protocol_sha256": identity,
                    "rows": [
                        {"budget": budget}
                        for budget in protocol["budgets"]
                    ],
                },
            }
            for name, relative in STAGE_ARTIFACTS.items():
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(
                    json.dumps(values[name]),
                    encoding="utf-8",
                )
            with self.assertRaisesRegex(
                ValueError, "fixture proof timings"
            ):
                run_assemble_matched_study(protocol, identity, root)


if __name__ == "__main__":
    unittest.main()
