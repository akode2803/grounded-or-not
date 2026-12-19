"""Pin mistakes so a future change can measure and document improvements."""
from __future__ import annotations

import unittest

from grounded import check_answer


class Limitations(unittest.TestCase):
    def test_role_swap(self) -> None:
        # Token sets lose the direction of a payment.
        result = check_answer("Customers pay vendors.", "Vendors pay customers.")
        self.assertEqual(result.overall_verdict, "GROUNDED")

    def test_paraphrase(self) -> None:
        # The synonym table cannot link dispatch with sending parcels.
        result = check_answer("Orders ship at dawn.", "Orders are dispatched at sunrise.")
        self.assertEqual(result.claims[0].verdict, "UNSUPPORTED")

    def test_coreference(self) -> None:
        # No link from 'these items' back to helmets.
        result = check_answer("We sell helmets. Parking is available. These items are washable.",
                              "Helmets are washable.")
        self.assertEqual(result.claims[0].verdict, "UNSUPPORTED")

    def test_arithmetic(self) -> None:
        # A discount and a list price do not yield an inferred net price.
        result = check_answer("Tickets cost $50 with a 20% discount.", "Tickets cost $40.")
        self.assertEqual(result.claims[0].verdict, "CONTRADICTED")
