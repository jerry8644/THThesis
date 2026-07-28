from __future__ import annotations

import unittest

from python_pipeline.formal.qualify_llama_swiglu_performance import (
    summarize_paired_trials,
)


def _trial(corpus_id: str, trial: int) -> dict:
    return {
        "corpus_id": corpus_id,
        "trial": trial,
        "reference_seconds": 20.0,
        "candidate_seconds": 10.0,
        "budgets": {
            str(budget): {
                "reference_seconds": 6.0,
                "candidate_seconds": 3.0,
            }
            for budget in (512, 8192, 32768)
        },
        "research_result_invariance": True,
    }


class PerformanceQualificationTests(unittest.TestCase):
    def test_summary_covers_both_corpora_and_all_budgets_with_ci95(self):
        trials = [
            _trial(corpus_id, trial)
            for trial in range(3)
            for corpus_id in ("wikitext2", "lambada1000")
        ]

        summary = summarize_paired_trials(
            trials,
            bootstrap_repetitions=200,
            seed=17,
        )

        self.assertEqual(summary["corpora"], ["lambada1000", "wikitext2"])
        self.assertEqual(summary["budgets"], ["512", "8192", "32768"])
        self.assertEqual(summary["pair_count"], 6)
        self.assertEqual(summary["overall"]["median_speedup"], 2.0)
        self.assertEqual(summary["overall"]["speedup_ci95"], [2.0, 2.0])
        self.assertEqual(
            summary["per_budget"]["8192"]["speedup_ci95"],
            [2.0, 2.0],
        )
        self.assertEqual(summary["claim_scope"], "execution cost only")

    def test_missing_formal_arm_or_invariance_failure_is_rejected(self):
        missing = [_trial("wikitext2", 0), _trial("lambada1000", 0)]
        del missing[0]["budgets"]["32768"]
        with self.assertRaisesRegex(ValueError, "three formal budgets"):
            summarize_paired_trials(missing)

        drifted = [_trial("wikitext2", 0), _trial("lambada1000", 0)]
        drifted[1]["research_result_invariance"] = False
        with self.assertRaisesRegex(ValueError, "invariance"):
            summarize_paired_trials(drifted)


if __name__ == "__main__":
    unittest.main()
