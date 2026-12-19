from __future__ import annotations

import argparse
import json
from pathlib import Path

from .checker import check_answer
from .models import CheckResult

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def display(result: CheckResult) -> None:
    print(f"Overall: {result.overall_verdict.value}")
    for c in result.claims:
        print(f"  {c.verdict.value} ({c.confidence:.2f})  {c.claim}\n    {c.reason}")
        for i, sentence in zip(c.evidence_indices, c.evidence):
            print(f"    [{i}] {sentence}")
    for fact in result.missing_required_facts:
        print(f"  Missing ({fact.source}): {fact.fact}  {fact.reason}")


def demo(as_json: bool, omissions: bool) -> int:
    rows = []
    for case in json.loads((EXAMPLES / "cases.json").read_text(encoding="utf-8")):
        ref = case["reference"]
        if ref.startswith("@"):
            ref = (EXAMPLES / ref[1:]).read_text(encoding="utf-8")
        result = check_answer(ref, case["answer"], required_facts=case.get("required_facts"),
                              check_omissions=omissions)
        passed = (result.overall_verdict == case["expected_overall"]
                  and [c.verdict for c in result.claims] == case["expected_claim_verdicts"]
                  and bool(result.missing_required_facts) == case["expect_missing_facts"])
        rows.append(dict(result.to_dict(), id=case["id"], passed=passed))
        if not as_json:
            print(f"\n{'PASS' if passed else 'FAIL'}  {case['id']} — {case['title']}")
            display(result)
    if as_json:
        print(json.dumps(rows, indent=2))
    return int(not all(row["passed"] for row in rows))


def main() -> int:
    parser = argparse.ArgumentParser(description="Check support answers against a policy.")
    parser.add_argument("--demo", action="store_true", help="Check the seven bundled answers")
    for name in ("reference", "answer"):
        group = parser.add_mutually_exclusive_group()
        group.add_argument("--" + name, type=Path, metavar="FILE")
        group.add_argument("--" + name + "-text", metavar="TEXT")
    parser.add_argument("--required", action="append", metavar="TEXT", help="Require this fact (repeatable)")
    parser.add_argument("--no-omissions", action="store_true", help="Disable heuristic omissions")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable results")
    args = parser.parse_args()

    if args.demo and args.required:
        parser.error("--required cannot be used with --demo")

    def read(name: str) -> str:
        path = getattr(args, name)
        if path is not None:
            return path.read_text(encoding="utf-8")
        value = getattr(args, name + "_text")
        if value is None:
            parser.error(f"provide --{name} or --{name}-text")
        return value

    try:
        if args.demo:
            return demo(args.json, not args.no_omissions)
        result = check_answer(read("reference"), read("answer"), required_facts=args.required,
                              check_omissions=not args.no_omissions)
    except (OSError, UnicodeError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        display(result)
    return 0
