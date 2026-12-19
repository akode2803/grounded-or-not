from __future__ import annotations

import unittest

from grounded import check_answer
from grounded.extract import detect_negated_targets, extract_quantities, has_negation
from grounded.text import content_tokens, split_claims, split_sentences

TIERS = ("Express shipping costs $19.99 and takes 2 business days. "
         "Standard shipping costs $5.99 and takes 5 to 7 business days.")


class Checker(unittest.TestCase):
    def verify(self, ref: str, answer: str, expected: str = "CONTRADICTED") -> None:
        verdict = check_answer(ref, answer).claims[0]
        self.assertEqual(verdict.verdict, expected, verdict)

    def test_number_forms(self) -> None:
        self.assertEqual(extract_quantities("One-time offer"), [])
        for raw, expected in [("two hundred", 200), ("eighty nine", 89), ("$1,200.50", 1200.5),
                              ("twenty-four hours", 1), ("86400 seconds", 1)]:
            self.assertEqual([q.value for q in extract_quantities(raw)], [expected])
        for text in ("between 5 and 7 days", "5 to 7 business days"):
            q, = extract_quantities(text)
            self.assertEqual((q.value, q.value_max), (5, 7))
            self.assertTrue(extract_quantities("5 to 6 days")[0].matches(q))
            self.assertFalse(extract_quantities("6 to 8 days")[0].matches(q))

    def test_clause_variety(self) -> None:
        text = "Standard check-in begins at 3 p.m. and checkout is at 11 a.m."
        self.assertEqual(split_sentences(text), [text])
        text = ("Medical absences require a signed note submitted within 7 days, "
                "and students forfeit attendance points immediately.")
        self.assertEqual(len(split_claims(text)), 2)

    def test_sentences(self) -> None:
        parts = ["Dr. Lee pays $7.99, e.g. in the U.S. office.",
                 "Visit https://a.example/x?q=3.5 or email me@foo.org.",
                 "Acme Inc. pays 3.5% vs. 1.5%, i.e. more."]
        self.assertEqual(split_sentences(" ".join(parts)), parts)
        self.assertEqual(split_sentences("- A\n* B\n• C\n1. D"), list("ABCD"))

    def test_clauses(self) -> None:
        self.assertEqual(split_claims("Visa, Mastercard, and Amex"), ["Visa, Mastercard, and Amex"])
        self.assertEqual(len(split_claims("We accept unused items with original tags and receipt.")), 1)
        clauses = ["We ship all orders", "you can cancel orders", "we offer free returns"]
        self.assertEqual(split_claims("; ".join(clauses)), clauses)
        self.assertEqual(split_claims("Sure, we ship all orders, but you can cancel orders."),
                         ["we ship all orders", "you can cancel orders."])

    def test_greetings(self) -> None:
        self.assertEqual(check_answer("We offer refunds.", "Hi! Happy to help. Yes, we offer refunds.").overall_verdict,
                         "GROUNDED")
        self.assertEqual(check_answer("We offer refunds.", "Hi! Thanks for reaching out.").overall_verdict,
                         "OFF_TOPIC")

    def test_negation(self) -> None:
        self.verify("We offer refunds.", "No, we do not offer refunds.")
        self.verify("We don't offer refunds.", "We offer refunds.")
        self.verify("Tickets are non-transferable.", "Tickets are transferable.")
        self.verify("Final sale items are non-refundable and cannot be returned.",
                    "Final sale items cannot be returned.", "SUPPORTED")
        self.assertTrue(has_negation("You can't cancel."))
        self.assertIn("refund", detect_negated_targets("Non-refundable"))
        self.assertEqual(content_tokens("Proof of purchase"), {"receipt"})

    def test_duration(self) -> None:
        self.verify("Delivery takes 30 days.", "Delivery takes 300 days.")
        self.verify("Delivery takes 14 days.", "Delivery takes 2 weeks.", "SUPPORTED")
        self.verify("7 days", "7 hours")
        self.verify("5 business days", "5 calendar days")
        self.verify("Delivery takes 24 hours.", "Delivery takes one day.", "SUPPORTED")

    def test_currency(self) -> None:
        self.verify("$50", "€50")
        self.verify("$50", "50%")
        for symbol, code in zip("$€£₹", ["USD", "EUR", "GBP", "INR"]):
            with self.subTest(code=code):
                self.assertEqual(extract_quantities(symbol + "50")[0].currency_code, code)
                self.verify(f"Rent costs {symbol}50.", f"Rent costs {code} 50.", "SUPPORTED")

    def test_subject(self) -> None:
        claim = check_answer(TIERS, "Standard shipping costs $19.99.").claims[0]
        self.assertEqual(claim.verdict, "CONTRADICTED")
        self.assertIn("Standard shipping costs $5.99", claim.reason)
        self.assertEqual(claim.evidence_indices, [1])
        self.verify(TIERS, "Express shipping takes 2 business days.", "SUPPORTED")
        self.verify(TIERS, "Standard shipping takes 5 business days.", "SUPPORTED")
        self.verify(TIERS, "Standard shipping costs $5.99 and takes 2 business days.")
        self.verify("Basic plans include storage. Enterprise plans cost $50.",
                    "Basic plans include storage and cost $50.", "UNSUPPORTED")
        self.verify("Annual plans cost $80. Monthly plans cost $8.", "Annual plans cost $8.")

    def test_conditions(self) -> None:
        self.verify("Unused items with original tags may be returned within 30 days.",
                    "All items can be returned within 30 days, regardless of condition.")
        self.verify("Returns require a receipt.", "Returns are allowed even without a receipt.")
        self.verify("Only unused items can be returned.", "Any item can be returned.")

    def test_fees(self) -> None:
        ref = "Return shipping costs $7.99 unless the item arrived damaged or defective."
        self.verify(ref, "Return shipping is free if the item arrived damaged.", "SUPPORTED")
        self.verify(ref, "Return shipping is free for all returns.")
        self.verify("Shipping is free.", "Shipping costs $10.")
        self.verify("Shipping costs $8.", "There is no charge for shipping.")
        self.verify("Shipping is free.", "Shipping is not free.")
        self.verify("Shipping is free.", "There is no charge for shipping.", "SUPPORTED")

    def test_comparators(self) -> None:
        self.verify("Orders under $50.", "Orders over $50.")
        self.verify("Refunds go only to the original payment method.", "Refunds go to any payment method.")
        self.verify("Refunds go only to the original payment method.", "Refunds go to cash.")

    def test_explicit(self) -> None:
        ref = "Returns require a receipt."
        for answer, n in [(ref, 0), ("Returns are accepted.", 1), ("Returns do not require a receipt.", 1)]:
            result = check_answer(ref, answer, required_facts=[ref], check_omissions=False)
            self.assertEqual(len(result.missing_required_facts), n)
        self.assertFalse(check_answer(ref, "Returns are accepted.", required_facts=[]).missing_required_facts)

    def test_empty(self) -> None:
        result = check_answer("Policy.", "  \n ")
        self.assertEqual(result.overall_verdict, "UNGROUNDED")
        self.assertEqual(result.claims, [])
        self.verify("", "Some text.", "OFF_TOPIC")

    def test_format(self) -> None:
        self.verify("Shipping costs $7.99.", "   SHIPPING   costs   $7.99!!  ", "SUPPORTED")

    def test_union(self) -> None:
        result = check_answer("Plans cover storage. Accounts include backups.",
                              "Plans cover storage and accounts include backups.")
        self.assertEqual(result.claims[0].evidence_indices, [0, 1])
        self.assertEqual(result.overall_verdict, "GROUNDED")

    def test_precedence(self) -> None:
        ref = "Parking costs $10."
        self.assertEqual(check_answer(ref, ref + " Grow tomatoes.").overall_verdict, "PARTIALLY_GROUNDED")
        self.assertEqual(check_answer(ref, ref + " Parking costs $20.").overall_verdict, "CONTRADICTED")
