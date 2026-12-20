import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from monitor import ExposureClassifier, read_notes, triage


ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "sample"


class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.classifier = ExposureClassifier(read_notes(SAMPLE / "training.jsonl", labeled=True))

    def test_demo_flags_only_relevant_exposure_notes(self):
        results = triage(read_notes(SAMPLE / "notes.jsonl"), self.classifier, ["Northstar Labs"], 0.80)
        self.assertEqual([row["id"] for row in results if row["review_required"]], ["N01", "N04"])
        self.assertTrue(all("text" not in row for row in results))

    def test_organization_match_uses_whole_tokens(self):
        notes = [{"id": "reuse", "text": "NORTHSTAR LABS internal data leak"},
                 {"id": "near", "text": "Northstar Labs2 internal data leak"}]
        results = {row["id"]: row for row in triage(notes, self.classifier, ["Northstar Labs"], 0.80)}
        self.assertEqual(results["reuse"]["matched_organizations"], ["Northstar Labs"])
        self.assertEqual(results["near"]["matched_organizations"], [])

    def test_rejects_training_without_both_classes(self):
        with self.assertRaisesRegex(ValueError, "both labels"):
            ExposureClassifier([{"text": "Routine newsletter", "label": "routine"}])

    def test_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "duplicate.jsonl"
            line = json.dumps({"id": "N01", "text": "A sample note"}) + "\n"
            source.write_text(line * 2, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "line 2: duplicate note id"):
                read_notes(source)

    def test_cli_writes_report_and_preserves_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            args = [sys.executable, str(ROOT / "monitor.py"),
                    str(SAMPLE / "training.jsonl"), str(SAMPLE / "notes.jsonl"),
                    str(output), "--organization", "Northstar Labs"]
            subprocess.run(args, check=True, capture_output=True, text=True)
            original = output.read_bytes()
            report = json.loads(original)
            self.assertEqual(report["notes_reviewed"], 4)
            self.assertEqual(report["review_required"], 2)
            result = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertEqual(output.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
