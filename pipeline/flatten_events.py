"""Flatten the per-game event files into one JSONL.

Reads data/processed/events/**/*.json (from build_event_collection.py) and
writes data/processed/events_all.jsonl, one event per line, with match_id,
teams and the official SoccerNet split copied onto each event. If you
resplit, keep all events of a match in the same split.

Usage: python pipeline/flatten_events.py
"""

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVENTS_DIR = PROJECT_ROOT / "data" / "processed" / "events"
OUT_PATH = PROJECT_ROOT / "data" / "processed" / "events_all.jsonl"


def main() -> None:
    count = 0
    with OUT_PATH.open("w", encoding="utf-8") as out:
        for game_file in sorted(EVENTS_DIR.rglob("*.json")):
            game = json.loads(game_file.read_text(encoding="utf-8"))
            for event in game["events"]:
                row = {
                    "match_id": game["match_id"],
                    "home_team": game["home_team"],
                    "away_team": game["away_team"],
                    "split": game["split"],
                    **event,
                }
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
    print(f"{OUT_PATH.name}: {count} events")


if __name__ == "__main__":
    main()
