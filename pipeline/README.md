# Benchmark construction pipeline

The finished benchmark is already in `dataset/{train,valid,test}/{events,queries}.jsonl`.
These scripts are only needed to rebuild or extend it (new templates, other
event classes).

### 1. Download raw SoccerNet

Requires SoccerNet access (free, request it on the [SoccerNet
website](https://www.soccer-net.org/)). Put `Labels-v2.json` and the
`caption-2023/` commentary files under `data/soccernet/`, in the layout used
by the `SoccerNet` pip package.

### 2. Extract events

```bash
python pipeline/build_event_collection.py --window 10 --caption-tolerance 30
```
Reads every `Labels-v2.json`, attaches matching commentary where available,
and writes one JSON per match to `data/processed/events/`.

### 3. Flatten to one file

```bash
python pipeline/flatten_events.py
```
Reads `data/processed/events/**/*.json` and writes
`data/processed/events_all.jsonl`, one event per line.

### 4. Generate queries

```bash
python pipeline/generate_queries.py
```
Reads `data/processed/events/`, applies the 18 query templates, and writes
`data/processed/queries.jsonl` with the `relevant` event IDs of each query.

### 5. Paraphrase (optional)

```bash
ollama pull llama3.1:8b   # once
ollama serve               # local server, no API key
python pipeline/rephrase_queries.py   # all splits in one run
```
Paraphrases queries with a local Llama 3.1 8B model through Ollama and writes
`data/processed/queries_rephrased.jsonl`. The run can be stopped and resumed.
Without this step, queries keep their template text.

### 6. Build the final split

```bash
python pipeline/build_dataset.py
```
Reads `data/processed/events_all.jsonl`, `data/processed/queries.jsonl` and,
if present, `data/processed/queries_rephrased.jsonl`, and writes
`dataset/<split>/{events,queries}.jsonl` using the official SoccerNet splits.
These are the files shipped in this repository.
