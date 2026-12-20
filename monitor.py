"""Triage authorized, locally supplied threat-intelligence notes."""

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path


LABELS = ("routine", "potential_exposure")
TOKEN = re.compile(r"[a-z0-9]+")
RECORD_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


def tokens(text):
    return TOKEN.findall(text.lower())


def read_notes(path, labeled=False):
    notes = []
    seen = set()
    with path.open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                note = json.loads(line)
                if not isinstance(note, dict):
                    raise ValueError("each note must be an object")
                note_id = note.get("id")
                body = note.get("text")
                if not isinstance(note_id, str) or not RECORD_ID.fullmatch(note_id):
                    raise ValueError("id must contain 1–64 letters, digits, underscores, or hyphens")
                if note_id in seen:
                    raise ValueError("duplicate note id")
                if not isinstance(body, str) or not body.strip():
                    raise ValueError("text must be a nonempty string")
                if labeled and note.get("label") not in LABELS:
                    raise ValueError("training note has an invalid or missing label")
            except ValueError as error:
                raise ValueError(f"{path.name}, line {line_number}: {error}") from error
            seen.add(note_id)
            notes.append(note)
    return notes


class ExposureClassifier:
    """Train a multinomial naive Bayes classifier with add-one smoothing."""

    def __init__(self, notes):
        self.documents = Counter()
        self.words = {label: Counter() for label in LABELS}
        for note in notes:
            label = note["label"]
            terms = tokens(note["text"])
            if not terms:
                raise ValueError("each training note must contain usable tokens")
            self.documents[label] += 1
            self.words[label].update(terms)
        if any(self.documents[label] == 0 for label in LABELS):
            raise ValueError("training data must contain examples of both labels")
        self.vocabulary = self.words[LABELS[0]].keys() | self.words[LABELS[1]].keys()
        self.totals = {label: self.words[label].total() for label in LABELS}

    def exposure_score(self, text):
        terms = Counter(term for term in tokens(text) if term in self.vocabulary)
        log_scores = {}
        for label in LABELS:
            size = self.totals[label] + len(self.vocabulary)
            prior = self.documents[label] / self.documents.total()
            log_scores[label] = math.log(prior) + sum(
                count * math.log((self.words[label][term] + 1) / size)
                for term, count in terms.items()
            )
        offset = max(log_scores.values())
        weights = {label: math.exp(value - offset) for label, value in log_scores.items()}
        return weights["potential_exposure"] / sum(weights.values())


def triage(notes, classifier, organization_names, threshold):
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1")
    phrases = {tuple(tokens(name)): name for name in organization_names}
    if not phrases or () in phrases:
        raise ValueError("specify at least one organization name with usable tokens")

    results = []
    for note in notes:
        terms = tokens(note["text"])
        matches = sorted(
            name for phrase, name in phrases.items()
            if any(tuple(terms[index:index + len(phrase)]) == phrase
                   for index in range(len(terms)))
        )
        score = classifier.exposure_score(note["text"])
        results.append({
            "id": note["id"],
            "matched_organizations": matches,
            "exposure_model_score": round(score, 4),
            "review_required": bool(matches) and score >= threshold,
        })
    return sorted(results, key=lambda row: (not row["review_required"], row["id"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path, help="Labeled JSON Lines training notes")
    parser.add_argument("notes", type=Path, help="Unlabeled JSON Lines notes")
    parser.add_argument("output", type=Path, help="New JSON report path")
    parser.add_argument("--organization", action="append", required=True, help="Name or alias to watch")
    parser.add_argument("--threshold", type=float, default=0.80)
    args = parser.parse_args()
    try:
        classifier = ExposureClassifier(read_notes(args.training, labeled=True))
        results = triage(read_notes(args.notes), classifier, args.organization, args.threshold)
        report = {
            "notes_reviewed": len(results),
            "review_required": sum(row["review_required"] for row in results),
            "threshold": args.threshold,
            "results": results,
        }
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
            handle.write("\n")
    except (OSError, ValueError) as error:
        print(f"Monitoring failed: {error}", file=sys.stderr)
        return 1
    print(f"Wrote {len(results)} results to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
