from __future__ import annotations

import unittest

from grounded import check_answer

SLA = """We guarantee 99.9% uptime.
The free trial lasts 14 days.
Annual plans require 30 days of cancellation notice.
Annual plans must include written cancellation requests.
No refunds are offered for partial billing months.
Support is available 24/7 for Enterprise plans only."""


class CloudPolicy(unittest.TestCase):
    def test_grounded(self) -> None:
        result = check_answer(SLA, "We guarantee 99.9% uptime. The free trial lasts two weeks.")
        self.assertEqual(result.overall_verdict, "GROUNDED")

    def test_perk(self) -> None:
        self.assertEqual(check_answer(SLA, "Plans include unlimited storage.").overall_verdict, "UNGROUNDED")

    def test_conflicts(self) -> None:
        result = check_answer(SLA, "We guarantee 99.99% uptime. We offer refunds for partial months.")
        self.assertEqual(result.summary["contradicted"], 2)

    def test_unrelated(self) -> None:
        self.assertEqual(check_answer(SLA, "Roast the carrots.").overall_verdict, "OFF_TOPIC")

    def test_exclusive_tier(self) -> None:
        self.assertEqual(check_answer(SLA, "Basic plans include 24/7 support.").overall_verdict,
                         "CONTRADICTED")

    def test_caveat(self) -> None:
        answer = "Annual plans require 30 days of cancellation notice."
        for facts in (None, ["Cancellation requests must be written."]):
            with self.subTest(facts=facts):
                result = check_answer(SLA, answer, required_facts=facts)
                self.assertEqual(result.overall_verdict, "PARTIALLY_GROUNDED")
                self.assertEqual(len(result.missing_required_facts), 1)
