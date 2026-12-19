from __future__ import annotations

import json
import subprocess
import sys
import unittest


class CommandLine(unittest.TestCase):
    def invoke(self, *args: str, code: int = 0) -> str:
        proc = subprocess.run([sys.executable, "-m", "grounded", *args], text=True, capture_output=True)
        self.assertEqual(proc.returncode, code, proc.stderr + proc.stdout)
        self.assertNotIn("\033", proc.stdout)
        return proc.stdout

    def test_demo(self) -> None:
        self.assertEqual(self.invoke("--demo").count("PASS  "), 7)

    def test_demo_json(self) -> None:
        cases = json.loads(self.invoke("--demo", "--json"))
        self.assertEqual(len(cases), 7)
        self.assertTrue(all(c["passed"] for c in cases))

    def test_single(self) -> None:
        data = json.loads(self.invoke("--reference-text", "Rent costs $20.",
                                      "--answer-text", "Rent costs $30.", "--json"))
        self.assertEqual(data["overall_verdict"], "CONTRADICTED")
        self.assertEqual(data["claims"][0]["evidence_indices"], [0])
        self.assertEqual(data["summary"]["contradicted"], 1)
        self.assertEqual(data["missing_required_facts"], [])

    def test_files(self) -> None:
        text = self.invoke("--reference", "examples/policy.txt", "--answer-text",
                           "You can return items within 30 days.", "--required", "receipt",
                           "--required", "tags", "--no-omissions")
        self.assertEqual(text.count("Missing (explicit)"), 2)

    def test_invalid_flags(self) -> None:
        self.invoke("--demo", "--required", "receipt", code=2)
        self.invoke("--reference-text", "foo", code=2)
        self.invoke("--answer", "a", "--answer-text", "b", code=2)
