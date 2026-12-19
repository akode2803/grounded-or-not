from __future__ import annotations

import json
import unittest

from grounded import check_answer
from grounded.cli import EXAMPLES
from grounded.text import split_sentences


class Examples(unittest.TestCase):
    def test_cases(self) -> None:
        cases = json.loads((EXAMPLES / "cases.json").read_text())
        self.assertEqual(len(cases), 7)
        for case in cases:
            with self.subTest(case=case["id"]):
                ref = case["reference"]
                if ref.startswith("@"):
                    ref = (EXAMPLES / ref[1:]).read_text()
                result = check_answer(ref, case["answer"], required_facts=case.get("required_facts"))
                self.assertEqual(result.overall_verdict, case["expected_overall"])
                self.assertEqual([c.verdict for c in result.claims], case["expected_claim_verdicts"])
                self.assertEqual(bool(result.missing_required_facts), case["expect_missing_facts"])
                if case["id"] == "missing_required":
                    self.assertGreaterEqual(len(result.missing_required_facts), 3)
                for c in result.claims:
                    self.assertTrue(c.reason)
                    self.assertEqual(c.evidence, [split_sentences(ref)[i] for i in c.evidence_indices])
                    if c.verdict in ("SUPPORTED", "CONTRADICTED"):
                        self.assertTrue(c.evidence)
