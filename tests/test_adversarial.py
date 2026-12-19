from __future__ import annotations

import unittest

from grounded import check_answer
from grounded.extract import has_universal_scope


class Adversarial(unittest.TestCase):
    def expect(self, ref: str, answer: str, expected: str = "CONTRADICTED") -> None:
        result = check_answer(ref, answer)
        self.assertEqual(result.overall_verdict, expected, result)

    def test_grouped_price(self) -> None:
        self.expect("Enterprise licenses cost $1,200 per year.", "Enterprise licenses cost $1 per year.")

    def test_free_negation(self) -> None:
        self.expect("Free parking is available after midnight.", "Free parking is not available after midnight.")

    def test_exception_scope(self) -> None:
        ref = "Cancellations incur a $40 fee unless canceled at least 48 hours ahead."
        self.expect(ref, "Cancellations are free if not canceled 48 hours ahead.")
        self.expect(ref, "Cancellations are free if canceled at least 48 hours ahead or requested online.")

    def test_novel_content(self) -> None:
        ref = "Pets are permitted in ground-floor rooms for a $30 nightly fee."
        self.expect(ref, ref, "GROUNDED")
        self.expect(ref, ref[:-1] + " with treats.", "UNGROUNDED")
        ref = "Administrators may export audit logs in CSV format."
        self.expect(ref, ref.replace("may", "will automatically"), "UNGROUNDED")
        self.expect(ref, ref.replace("may", "will"), "UNGROUNDED")
        ref = "The manufacturer pays return shipping for verified warranty repairs."
        self.expect(ref, ref.replace("manufacturer", "customer"), "UNGROUNDED")

    def test_airline(self) -> None:
        ref = ("Economy passengers may bring 1 checked bag weighing 15 to 23 kg. "
               "Business passengers may bring 2 checked bags up to 32 kg each.")
        self.expect(ref, "Economy passengers may bring 2 checked bags up to 32 kg each.")
        self.expect(ref, "Economy passengers may bring 1 checked bag weighing 20 kg.", "GROUNDED")

    def test_exclusive(self) -> None:
        self.expect("Tickets are available only through agents.", "Tickets are available through kiosks.")
        self.expect("Tickets are available only through agents.", "Tickets are available through agents.", "GROUNDED")

    def test_direction(self) -> None:
        self.expect("Cancellations are allowed before check-in.", "Cancellations are allowed after check-in.")
        self.expect("The warranty period is 1 year.", "The warranty period is over 1 year.")

    def test_local_coverage(self) -> None:
        fact = "Drivers must present a valid license."
        for answer in ("Drivers can park. Drivers do not need to present a valid license.",
                       "Drivers must present a valid passport. A license is available. Drivers can park."):
            self.assertTrue(check_answer(fact, answer, required_facts=[fact]).missing_required_facts)
        result = check_answer("Returns are accepted. A receipt is required for returns.",
                              "Returns are accepted. A receipt is not required.")
        self.assertEqual(len(result.missing_required_facts), 1)

    def test_universal(self) -> None:
        self.expect("Final sale items are non-refundable and cannot be returned.", "All items are refundable.")

    def test_secondary_conflict(self) -> None:
        self.expect("Approved refunds use the original payment method. Return shipping costs $7.99.",
                    "Approved refunds for original payment method have free return shipping.")

    def test_padding(self) -> None:
        ref = "Standard returns require a receipt and original tags."
        for n in (0, 20):
            self.expect(ref + " Solar panels generate power." * n, ref[:-1] + " plus gift wrap.", "UNGROUNDED")

    def test_alignment(self) -> None:
        ref = "Carry-on bags have a 10 kg limit and checked bags have a 23 kg limit."
        self.expect(ref, "Carry-on bags have a 23 kg limit.")
        self.expect(ref, "Checked bags have a 23 kg limit.", "GROUNDED")

    def test_equivalence(self) -> None:
        self.expect("Appeals take seventy-two hours.", "Appeals take 72 hours.", "GROUNDED")
        self.expect("Exams last 60 minutes.", "Exams last 1 hour.", "GROUNDED")
        ref = "Flexible bookings can be canceled for free up to 24 hours before arrival."
        self.expect(ref, ref.replace("for free", "without charge"), "GROUNDED")

    def test_parity(self) -> None:
        self.expect("Students are ineligible for grants.", "Students are not ineligible for grants.")

    def test_cited_condition(self) -> None:
        answer = "Free upgrades are available within 14 days."
        ref = answer[:-1] + " if your account is in good standing."
        self.expect(ref, answer, "PARTIALLY_GROUNDED")
        self.expect(ref, ref, "GROUNDED")

    def test_siblings(self) -> None:
        for answer, sibling, count in [
            ("Equipment is available for daily rental.", "Equipment must be inspected before departure.", 1),
            ("Enterprise plans include priority onboarding.",
             "Enterprise plans must maintain a 12-month contract for billing discounts.", 0),
            ("Annual plans require 30 days of cancellation notice.",
             "Annual plans must include emailed cancellation requests.", 1),
        ]:
            result = check_answer(answer + " " + sibling, answer)
            self.assertEqual(len(result.missing_required_facts), count, result)
            self.assertEqual(result.overall_verdict, "PARTIALLY_GROUNDED" if count else "GROUNDED")

    def test_exception_inversion(self) -> None:
        self.expect("Dome access is free unless maintenance is underway.",
                    "Dome access is free unless maintenance is not underway.")

    def test_incomplete_waiver(self) -> None:
        self.expect("Docking costs £25 unless vessels are registered.", "Docking is free for vessels.")
        self.expect("Shipping costs $5.", "There is no shipping fee.")

    def test_waiver_omits_base_fee(self) -> None:
        self.expect("Docking costs £25 unless vessels are registered.",
                    "Docking is free if vessels are registered.", "PARTIALLY_GROUNDED")

    def test_polarity_veto(self) -> None:
        fact = "A permit is required."
        result = check_answer(fact, fact + " A permit is not required.", required_facts=[fact])
        self.assertEqual(len(result.missing_required_facts), 1)

    def test_homonym(self) -> None:
        self.expect("Orders ship within 5 business days.",
                    "My favorite order of planets starts with Mercury and Venus.", "OFF_TOPIC")


    def test_domain_self_support(self) -> None:
        policies = {
            "hotel": ["Hotel check-in begins at 3 p.m.", "Hotel breakfast begins at 7 a.m.",
                      "Hotel guests may check in at 3 p.m.", "Hotel guests may check out at 7 a.m.",
                      "Hotel parking costs $20.", "Hotel laundry costs $9."],
            "event": ["Event tickets cost $45.", "Event tickets include free seating.",
                      "Event parking opens at 7 a.m.", "Event registration opens at 3 p.m."],
            "gym": ["Basic memberships cost $39 per month.", "All-access memberships cost $69 per month.",
                    "Basic memberships include free lockers."],
        }
        for domain, sentences in policies.items():
            for sentence in sentences:
                with self.subTest(domain=domain, sentence=sentence):
                    result = check_answer("\n".join(sentences), sentence)
                    self.assertEqual(result.claims[0].verdict, "SUPPORTED", result)

    def test_secondary_action(self) -> None:
        claim = "Enterprise plans include priority onboarding."
        self.expect(claim + " Enterprise plans cost $500 per month only for annual contracts.",
                    claim, "GROUNDED")
        for claim in ("Late returns incur a $15 fee.", "Late returns incur no fee."):
            self.expect("Late returns incur a $15 fee. Late returns incur no fee.", claim)

    def test_hyphenated_scope(self) -> None:
        self.assertFalse(has_universal_scope("All-access memberships"))
        self.assertTrue(has_universal_scope("All memberships"))
        self.expect("Basic memberships cost $39 per month. All-access memberships cost $69 per month.",
                    "Basic memberships cost $69 per month.")

    def test_coordinated_polarity(self) -> None:
        for delimiter in (", and ", ", but ", "; "):
            ref = "Parking is free for ticket holders" + delimiter + "shuttle service is not available after midnight."
            result = check_answer(ref, ref.replace("not available", "available"))
            self.assertEqual([c.verdict for c in result.claims], ["SUPPORTED", "CONTRADICTED"])
            self.assertEqual([c.evidence for c in result.claims], [[ref], [ref]])

    def test_required_range(self) -> None:
        fact = "Repairs require 1 to 3 months."
        for facts in (None, [fact]):
            result = check_answer(fact, "Repairs require 2 months.", required_facts=facts)
            self.assertEqual(result.overall_verdict, "GROUNDED", result)
        exact = "Repairs require 2 months."
        self.assertTrue(check_answer(exact, fact, required_facts=[exact]).missing_required_facts)

    def test_unrelated_negation(self) -> None:
        fact = "Unused items with original tags may be returned within 30 days."
        answer = fact + " A receipt is not required for all returns."
        for facts in (None, [fact]):
            self.assertFalse(check_answer(fact, answer, required_facts=facts).missing_required_facts)
