"""Write the final split files dataset/<split>/{events,queries}.jsonl.

Reads data/processed/events_all.jsonl and data/processed/queries.jsonl. If
data/processed/queries_rephrased.jsonl exists, its text_llm, rephrase_style
and caption fields are merged by query_id; queries without a rephrasing keep
only the template `text`. The output is rewritten in full on each run, so it
can be rerun while rephrase_queries.py is still making progress.

Each query gets `text_for_training`: `text_llm` if present and not flagged by
rephrase_queries.flag_narrowing(), otherwise the template `text`. `text_llm`
is kept on every row, flagged or not.

train/queries.jsonl keeps only templates with template_seen_in_train == true.
valid/test keep all templates, including the held-out ones (see
HELDOUT_TEMPLATES in generate_queries.py).

Usage: python pipeline/build_dataset.py
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED = PROJECT_ROOT / "data" / "processed"
EVENTS_ALL = PROCESSED / "events_all.jsonl"
QUERIES = PROCESSED / "queries.jsonl"
QUERIES_REPHRASED = PROCESSED / "queries_rephrased.jsonl"
OUT_DIR = PROJECT_ROOT / "dataset"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rephrase_queries import flag_narrowing  # noqa: E402

SPLITS = ("train", "valid", "test")


def main() -> None:
    events = [json.loads(l) for l in EVENTS_ALL.open(encoding="utf-8")]
    queries = [json.loads(l) for l in QUERIES.open(encoding="utf-8")]

    n_merged = n_fallback = 0
    if QUERIES_REPHRASED.exists():
        rephrased_by_id = {}
        for line in QUERIES_REPHRASED.open(encoding="utf-8"):
            r = json.loads(line)
            rephrased_by_id[r["query_id"]] = r
        for q in queries:
            r = rephrased_by_id.get(q["query_id"])
            if r and r.get("text_llm"):
                q["text_llm"] = r["text_llm"]
                q["rephrase_style"] = r["rephrase_style"]
                q["text_llm_used_caption"] = r["text_llm_used_caption"]
                q["text_llm_had_trusted_caption"] = r["text_llm_had_trusted_caption"]
                n_merged += 1
                flags = flag_narrowing(q, q["text_llm"])
                if flags:
                    q["text_llm_flags"] = flags
                    q["text_for_training"] = q["text"]
                    n_fallback += 1
                else:
                    q["text_for_training"] = q["text_llm"]
            else:
                q["text_for_training"] = q["text"]
    else:
        for q in queries:
            q["text_for_training"] = q["text"]

    for split in SPLITS:
        split_dir = OUT_DIR / split
        split_dir.mkdir(parents=True, exist_ok=True)

        split_events = [e for e in events if e["split"] == split]
        with (split_dir / "events.jsonl").open("w", encoding="utf-8") as f:
            for e in split_events:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")

        split_queries = [q for q in queries if q["split"] == split]
        if split == "train":
            split_queries = [q for q in split_queries if q["template_seen_in_train"]]
        with (split_dir / "queries.jsonl").open("w", encoding="utf-8") as f:
            for q in split_queries:
                f.write(json.dumps(q, ensure_ascii=False) + "\n")

        n_using_llm = sum(1 for q in split_queries if q["text_for_training"] == q.get("text_llm"))
        n_flagged = sum(1 for q in split_queries if q.get("text_llm_flags"))
        print(f"[{split}] {len(split_events):6d} events, {len(split_queries):6d} queries "
              f"({n_using_llm} using text_for_training=text_llm, "
              f"{n_flagged} flagged -> fell back to plain text)")

    print(f"Merged rephrasings for {n_merged}/{len(queries)} queries "
          f"({'from ' + QUERIES_REPHRASED.name if QUERIES_REPHRASED.exists() else 'none found'})")
    print(f"Of those, {n_fallback} were flagged by flag_narrowing() and fell back to "
          f"the plain template in text_for_training ({100 * n_fallback / max(1, n_merged):.2f}%)")
    print(f"Output: {OUT_DIR}")


if __name__ == "__main__":
    main()
