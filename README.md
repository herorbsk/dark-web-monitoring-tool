# Dark Web Monitoring Tool

An offline reconstruction of the portfolio project. It helps a security analyst prioritize notes about possible exposure of organizational information or insider-related disclosures. It reads local JSON Lines training and intake files, matches configured organization names, and uses a supervised text classifier to decide which records to queue for review.

## Run the demo

Python 3.11+ is required. The tool uses the standard library and works offline.

```bash
python monitor.py sample/training.jsonl sample/notes.jsonl report.json --organization "Northstar Labs"
python -m unittest -v
```

The bundled fictional data queues notes `N01` and `N04`. It includes a routine organization mention and an exposure claim concerning a different organization to demonstrate filtering.

## Supply your own inputs

Use sanitized notes from sources you are authorized to review. Each line must be a JSON object with a unique `id` and a `text` field. Training notes also require the label `routine` or `potential_exposure`. Use repeatable organization aliases by passing `--organization` more than once. A match uses whole consecutive tokens and is case-insensitive.

The output JSON records each note ID, matched organization names, the model score, and the review decision. It omits the note text. The default review threshold is 0.80, and a note must also match a configured name before it enters the queue. Use a new output path for each run.

The classifier’s score expresses how the model ranks a note given its training examples. The demo is synthetic and has no real-world validation. An analyst should corroborate any alert and assess the relevance of the evidence before escalating.
