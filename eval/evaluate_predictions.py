"""Standalone, generic scoring: given a predictions file and a dataset split,
compute every retrieval metric used in this project (R@1/R@5/R@10, MRR, mAP,
nDCG@10, AUC) - with no dependency on this repo's models, rankers, or GPU
code. This is the "if you have predictions for the test queries and the GT
list, get the metrics out of it" path - for scoring a method that was never
run through src/baselines.py at all (a different codebase, another paper's
model, a held-out submission, etc.).

Predictions file format: JSON Lines, one object per query:
    {"query_id": "q000001", "ranked_event_ids": ["e003", "e001", "e000", ...]}
`ranked_event_ids` must be a permutation of that query's match's candidate
event_ids (dataset/<split>/events.jsonl, filtered to the same match_id),
sorted by predicted relevance, most relevant first - the same contract every
rank_fn in src/baselines.py already follows.

The input is validated strictly and the script exits with an error if:
  - a query_id appears more than once, or is not in the chosen split;
  - a ranking repeats an event_id, contains an event_id that is not a
    candidate of the query's match, or omits any of the match's candidates;
  - a query of the (filtered) split has no prediction. Pass --allow-missing
    to score such queries with the worst possible ranking (every relevant
    event ranked last) instead; they stay in the average and are never dropped.

Usage:
    python eval/evaluate_predictions.py --predictions my_predictions.jsonl --split test

To produce a predictions file from this repo's own rankers (e.g. to sanity-check
this script against scripts/run_video_baselines.py's own numbers, which should
match exactly), use run_video_baselines.py --save-predictions-dir <dir>.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import load_split
from src.metrics import evaluate_queries


def load_predictions(path: str) -> tuple[dict[str, list[str]], list[str]]:
    """Parse the JSONL file. Returns (predictions, format errors)."""
    preds, errors = {}, []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                qid, ranked = row["query_id"], row["ranked_event_ids"]
            except (json.JSONDecodeError, KeyError, TypeError) as e:
                errors.append(f"line {lineno}: not a {{'query_id', 'ranked_event_ids'}} object ({e})")
                continue
            if not isinstance(ranked, list) or not all(isinstance(e, str) for e in ranked):
                errors.append(f"line {lineno}: ranked_event_ids must be a list of strings")
            elif qid in preds:
                errors.append(f"line {lineno}: duplicate query_id {qid}")
            else:
                preds[qid] = ranked
    return preds, errors


def validate_predictions(preds: dict[str, list[str]], all_queries: list[dict],
                          candidates_by_match: dict[str, set[str]]) -> list[str]:
    """Every predicted query must exist in the split and rank each of its match's
    candidates exactly once. Returns a list of error messages (empty = valid)."""
    query_by_id = {q["query_id"]: q for q in all_queries}
    errors = []
    for qid, ranked in preds.items():
        q = query_by_id.get(qid)
        if q is None:
            errors.append(f"{qid}: not a query of this split (wrong --split?)")
            continue
        cands = candidates_by_match[q["match_id"]]
        ranked_set = set(ranked)
        if len(ranked_set) != len(ranked):
            errors.append(f"{qid}: {len(ranked) - len(ranked_set)} repeated event_id(s)")
        if ranked_set - cands:
            errors.append(f"{qid}: event_id(s) not in the match's candidates: {sorted(ranked_set - cands)[:5]}")
        if cands - ranked_set:
            errors.append(f"{qid}: {len(cands - ranked_set)}/{len(cands)} match candidates missing from the ranking")
    return errors


def worst_case_ranking(q: dict, candidates_by_match: dict[str, set[str]]) -> list[str]:
    """Every non-relevant candidate first, every relevant one last: the lowest score on every metric."""
    rel = set(q["relevant"])
    cands = sorted(candidates_by_match[q["match_id"]])
    return [e for e in cands if e not in rel] + [e for e in cands if e in rel]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True,
                         help="JSONL file: one {'query_id', 'ranked_event_ids'} object per line.")
    parser.add_argument("--split", default="test", choices=["train", "valid", "test"],
                         help="Which split's queries.jsonl supplies the ground truth (relevant event_ids).")
    parser.add_argument("--train-only-templates", action="store_true",
                         help="Score only queries whose template_id was seen in training.")
    parser.add_argument("--unseen-only-templates", action="store_true",
                         help="Score only queries whose template_id was held out of training.")
    parser.add_argument("--allow-missing", action="store_true",
                         help="Score queries without a prediction with the worst possible ranking instead "
                              "of failing. They still count in the average, so a partial file scores lower.")
    parser.add_argument("--output", default=None, help="Optional path to also write the metrics as JSON.")
    args = parser.parse_args()

    events, all_queries = load_split(args.split)
    candidates_by_match: dict[str, set[str]] = {}
    for e in events:
        candidates_by_match.setdefault(e["match_id"], set()).add(e["event_id"])

    preds, errors = load_predictions(args.predictions)
    errors += validate_predictions(preds, all_queries, candidates_by_match)
    if errors:
        print(f"ERROR: {len(errors)} problem(s) in {args.predictions}:", file=sys.stderr)
        for msg in errors[:20]:
            print(f"  {msg}", file=sys.stderr)
        if len(errors) > 20:
            print(f"  ... and {len(errors) - 20} more", file=sys.stderr)
        raise SystemExit(1)

    queries = all_queries
    if args.train_only_templates:
        queries = [q for q in queries if q.get("template_seen_in_train")]
    if args.unseen_only_templates:
        queries = [q for q in queries if not q.get("template_seen_in_train")]

    missing = [q for q in queries if q["query_id"] not in preds]
    if missing and not args.allow_missing:
        raise SystemExit(f"ERROR: {len(missing)}/{len(queries)} queries in split={args.split} have no "
                         f"prediction in {args.predictions}. Predict every query, or pass --allow-missing "
                         f"to score the missing ones with the worst possible ranking.")
    if missing:
        print(f"WARNING: {len(missing)}/{len(queries)} queries have no prediction - scored with the "
              f"worst possible ranking (every relevant event last), not dropped.")

    def rank_fn(q):
        return preds.get(q["query_id"]) or worst_case_ranking(q, candidates_by_match)

    metrics = evaluate_queries(queries, rank_fn)
    print(f"\nscored {len(queries)} queries from split={args.split} "
          f"({len(queries) - len(missing)} predicted, {len(missing)} missing)")
    print(f"R@1={metrics['recall@1']:.3f}  R@5={metrics['recall@5']:.3f}  R@10={metrics['recall@10']:.3f}  "
          f"MRR={metrics['mrr']:.3f}  mAP={metrics['map']:.3f}  nDCG@10={metrics['ndcg@10']:.3f}  "
          f"AUC={metrics['auc']:.3f}")

    if args.output:
        Path(args.output).write_text(json.dumps(metrics, indent=2))
        print(f"metrics written to {args.output}")


if __name__ == "__main__":
    main()
