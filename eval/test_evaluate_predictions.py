"""Checks that eval/evaluate_predictions.py rejects malformed input.
Run: python -m pytest eval/test_evaluate_predictions.py   (or: python eval/test_evaluate_predictions.py)
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "eval" / "evaluate_predictions.py"
EXAMPLE = ROOT / "eval" / "example" / "predictions_example.jsonl"


def _rows():
    return [json.loads(line) for line in EXAMPLE.read_text(encoding="utf-8").splitlines() if line.strip()]


def _run(rows, *extra):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "preds.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        out = Path(d) / "metrics.json"
        proc = subprocess.run([sys.executable, str(SCRIPT), "--predictions", str(path), "--split", "test",
                               "--output", str(out), *extra], capture_output=True, text=True)
        return proc, (json.loads(out.read_text()) if out.exists() else None)


def test_valid_partial_file_needs_allow_missing():
    proc, _ = _run(_rows())
    assert proc.returncode != 0 and "no prediction" in proc.stderr + proc.stdout
    proc, m = _run(_rows(), "--allow-missing")
    assert proc.returncode == 0, proc.stderr
    assert 0.0 <= m["map"] <= 1.0 and 0.0 <= m["ndcg@10"] <= 1.0


def test_repeated_event_id_is_rejected():
    rows = _rows()
    rows[0]["ranked_event_ids"] = rows[0]["ranked_event_ids"][:1] * 3 + rows[0]["ranked_event_ids"]
    proc, _ = _run(rows, "--allow-missing")
    assert proc.returncode != 0 and "repeated" in proc.stderr


def test_foreign_and_missing_candidates_are_rejected():
    rows = _rows()
    rows[0]["ranked_event_ids"] = rows[0]["ranked_event_ids"][:-1] + ["e999"]
    proc, _ = _run(rows, "--allow-missing")
    assert proc.returncode != 0 and "not in the match's candidates" in proc.stderr and "missing from the ranking" in proc.stderr


def test_duplicate_and_unknown_query_ids_are_rejected():
    rows = _rows()
    proc, _ = _run(rows + [rows[0]], "--allow-missing")
    assert proc.returncode != 0 and "duplicate query_id" in proc.stderr
    proc, _ = _run(rows + [{"query_id": "q_nope", "ranked_event_ids": []}], "--allow-missing")
    assert proc.returncode != 0 and "not a query of this split" in proc.stderr


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
