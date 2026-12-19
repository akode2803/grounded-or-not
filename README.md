# Grounded or Not

## Overview

Grounded or Not checks each factual claim in a support answer against a supplied policy and reports evidence, conflicts, and missing requirements. It runs offline using only the Python 3.10+ standard library.

## Quick Start (One Command)

Run all seven examples from the repository root.

```sh
python3 -m grounded --demo
```

Run the test suite, check inline text, or read UTF-8 files.

```sh
python3 -m unittest discover -s tests -v
python3 -m grounded --reference-text "Parking costs €5." --answer-text "Parking costs £5." --json
python3 -m grounded --reference examples/policy.txt --answer-text 'Standard shipping costs $19.99.'
python3 -m grounded --reference examples/policy.txt --answer answer.txt --required "Returns require a receipt." --json
```

Use your own `answer.txt` for the last command. Repeat `--required` to replace automatic omission checks with a checklist. `--no-omissions` disables only automatic checks. A valid single check exits 0 for every verdict. The demo exits 0 if all expectations match and 1 otherwise. Add `--json` to the demo for an array of results with case IDs and pass flags.

The Python API exposes the same results.

```python
from pathlib import Path
from grounded import check_answer
policy = Path("examples/policy.txt").read_text(encoding="utf-8")
result = check_answer(policy, "Standard shipping costs $19.99.")
print(result.to_dict())
```

## How It Works

**Similarity retrieves candidate evidence; deterministic verification decides the verdict. When uncertain, fail closed to `UNSUPPORTED` rather than falsely validating a claim.**

```text
policy -> numbered sentences -> token frequencies + extracted facts
                                           |
answer -> factual clauses -> rank up to three sentences per claim
                                           |
                       topic -> conflicts -> figures and coverage
                                           |
                        claim verdicts -> omissions -> overall verdict
```

1. Split on sentence boundaries and safe clause breaks. Keep decimals, common abbreviations and links intact. Strip greetings, expand contractions and normalize common word forms.
2. Compare leading noun phrases across the document to learn which modifiers distinguish subjects. Rank up to three sentences using those modifiers, inverse document frequency and shared bigrams. An unqualified or universal claim can still retrieve exclusions. The checker only combines evidence with matching subject modifiers.
3. Check for `OFF_TOPIC` first. A lone shared word in a long claim usually counts as incidental unless it leads the subject or a figure matches. Check relevant candidates for conflicting quantities, fees, polarity, exceptions, scope and direction. A clear conflict yields `CONTRADICTED`.
4. Align same-kind figures by nearby words, breaking ties by closest value. A point or narrower range can fit a policy range. Convert durations to days using 30 days per month and 365 per year. Currency codes must agree. A claim cannot add a bound to an exact figure.
5. Verify support with **unweighted** content-token coverage. Require at least 70%, all figures backed, matching subjects and zero unexplained content terms. This last check usually requires full coverage. A recognized conditional waiver can supply “free”. Remaining topical claims are `UNSUPPORTED`. Support confidence is capped at 0.98 and is a rule score, not a calibrated probability.
6. Check omissions one answer clause at a time. For supported evidence and closely related mandatory rules, check 70% coverage, quantities, polarity and condition text. Explicit checklist entries require all normalized terms in one clause. An opposing assertion can veto coverage. Pass `required_facts=[]` to supply an empty checklist. The CLI rejects `--demo` with `--required`.

An empty answer is `UNGROUNDED`. Otherwise a contradiction wins, followed by an entirely `OFF_TOPIC` answer. Complete support with no omissions is `GROUNDED`. Some support with gaps is `PARTIALLY_GROUNDED`. Other answers are `UNGROUNDED`.

## Example Output

Excerpt from `python3 -m grounded --demo`.

```text
PASS  subject_confusion — Price assigned to the wrong shipping tier
Overall: CONTRADICTED
  CONTRADICTED (0.96)  Standard shipping costs $19.99.
    Currency mismatch: answer states '$19.99' vs '$5.99' in 'Standard shipping costs $5.99 and takes 5 to 7 business days.'
    [10] Standard shipping costs $5.99 and takes 5 to 7 business days.
```

## Where This Checker Gets It Wrong

[Four executable examples](tests/test_limitations.py) pin these current errors.

| Policy | Answer | Observed error |
| --- | --- | --- |
| Orders ship at dawn. | Orders are dispatched at sunrise. | `UNSUPPORTED` because the synonym map misses both paraphrases. |
| Customers pay vendors. | Vendors pay customers. | `SUPPORTED` because token coverage loses who pays whom. |
| We sell helmets. Parking is available. These items are washable. | Helmets are washable. | `UNSUPPORTED` because the checker cannot resolve “these items” across sentences. |
| Tickets cost $50 with a 20% discount. | Tickets cost $40. | `CONTRADICTED` because the checker compares stated prices without calculating the discount. |

A conditional fee exception is interpreted as a waiver when the claim names the matching condition. Nested exceptions, multiple prices in a single sentence and unusual subject word order can defeat these rules. Use explicit required facts when omissions matter.

## One Thing I'd Change Next

I would add a local NLI cross-encoder such as DeBERTa-v3 MNLI to judge entailment on the retrieved sentences, especially for paraphrases and reversed roles. I would keep numeric and unit conflicts as hard checks because a semantic model can overlook a changed digit. I would label at least 50 examples, reserve a held-out split, calibrate the support threshold on the rest and compare per-verdict precision and recall against this baseline.

## How I Used Codex

- Turned the brief and addendum into a plan for the API, CLI, examples and verification.
- Built the deterministic rules and a second policy for a cloud service.
- Challenged easy matches with swapped shipping prices, waived conditions and omitted exceptions.
- Ran the demos and tests, inspected evidence and added regressions for errors found during review.

## License

[MIT](LICENSE)
