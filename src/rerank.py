"""Training-free re-ranking for ordinal ("first X" / "last X") queries.

Each event is embedded on its own, so the models cannot tell which of several
same-type events came first or last. Event timestamps are known at eval time
(they define the GT windows), so we re-rank the top candidates with them.

Leakage guard: ordinal intent is detected from the query text only, never from
query["constraints"] or template_id, which encode the GT rule. 97% of ordinal
test queries keep the word "first"/"last" after paraphrasing.

Scores combine model confidence with timestamp fit rather than sorting by time,
so a weak wrong-type event cannot win on timestamp alone.
"""
import math
import re
from pathlib import Path
from typing import Callable

# "first/second/last half" is a time scope, not an ordinal. Strip it so that
# "every corner in the first half" is not detected as ordinal.
_SCOPE_PHRASE_RE = re.compile(r"\b(first|second|last)\s+half\b", re.IGNORECASE)
_ORDINAL_RE = re.compile(r"\b(first|last)\b", re.IGNORECASE)


def detect_ordinal_intent(text: str) -> str | None:
    """Return 'first', 'last' or None, from the query text only."""
    stripped = _SCOPE_PHRASE_RE.sub("", text)
    m = _ORDINAL_RE.search(stripped)
    return m.group(1).lower() if m else None


def detect_half_scope(text: str) -> int | None:
    """Return 1 for 'first half', 2 for 'second/last half', else None.

    Used to restrict the timestamp comparison to the named half.
    """
    m = _SCOPE_PHRASE_RE.search(text)
    if not m:
        return None
    return 1 if m.group(1).lower() == "first" else 2


def build_softmax_confidence_fn(family: str, adapter_dir: str, base_model_name: str | None = None,
                                 device: str | None = None):
    """Confidence as softmax(cosine x logit_scale) over the candidates.

    This is the quantity the training loss optimizes and, unlike 1/rank, it
    reflects how close the scores are. Candidate embeddings are read from the
    embedding cache; only the query is encoded. Returns
    confidence_fn(query, candidate_ids) -> dict[event_id, float], or None on a
    cache miss so the caller falls back to 1/rank.
    """
    import numpy as np
    import torch
    from peft import PeftModel

    from src.baselines import LORA_FAMILIES, _pick_device
    from src.embed_cache import event_cache_path

    if family not in LORA_FAMILIES:
        raise ValueError(f"Unknown LoRA family {family!r} - choose one of {list(LORA_FAMILIES)}")
    default_base, _kind = LORA_FAMILIES[family]
    base_model_name = base_model_name or default_base
    device = _pick_device(device)
    adapter_key = Path(adapter_dir).resolve().name
    model_key = f"{base_model_name.replace('/', '__')}__lora_{adapter_key}"

    text_padding = {"clip4clip": "max_length", "clip4clip-large": "max_length",
                     "metaclip": "max_length", "siglip": "max_length", "xclip": True}[family]
    if family == "siglip":
        from transformers import SiglipModel as ModelCls
        from transformers import SiglipProcessor as ProcessorCls
    elif family == "xclip":
        from transformers import XCLIPModel as ModelCls
        from transformers import XCLIPProcessor as ProcessorCls
    else:
        from transformers import CLIPModel as ModelCls
        from transformers import CLIPProcessor as ProcessorCls

    base = ModelCls.from_pretrained(base_model_name)
    model = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload().to(device).eval()
    processor = ProcessorCls.from_pretrained(base_model_name)
    logit_scale = model.logit_scale.exp().clamp(max=100.0).item()

    @torch.no_grad()
    def embed_query(text: str):
        inputs = processor(text=[text], return_tensors="pt", padding=text_padding, truncation=True).to(device)
        feat = model.get_text_features(**inputs).pooler_output[0]
        return (feat / feat.norm()).cpu().numpy()

    def confidence_fn(query: dict, candidate_ids: list[str]) -> dict[str, float] | None:
        from src.data import query_text
        vecs = {}
        for eid in candidate_ids:
            path = event_cache_path(model_key, query["match_id"], eid)
            if not path.exists():
                return None  # cache miss: caller falls back to 1/rank
            vecs[eid] = np.load(path)
        qvec = embed_query(query_text(query))
        scaled = {eid: float(qvec @ v) * logit_scale for eid, v in vecs.items()}
        m = max(scaled.values())
        exps = {eid: math.exp(s - m) for eid, s in scaled.items()}
        z = sum(exps.values())
        return {eid: e / z for eid, e in exps.items()}

    return confidence_fn


def ordinal_aware_rerank(rank_fn: Callable[[dict], list[str]], events_by_match: dict[str, list[dict]],
                          top_k: int = 10, query_text_fn=None,
                          confidence_fn: Callable[[dict, list[str]], dict[str, float] | None] | None = None
                          ) -> Callable[[dict], list[str]]:
    """Wrap rank_fn so ordinal queries are re-ranked within their top_k.

    Other queries pass through unchanged. For each top_k candidate:
      confidence = 1 / original rank (or confidence_fn, if given)
      time_fit   = 1 / rank by timestamp among the top_k
      combined   = confidence * time_fit
    The head is sorted by combined score; the rest keeps its order.

    Example: an off-type event at rank 8 (0.125) with the earliest timestamp
    scores 0.125, while the correct event at rank 1 with the 3rd-earliest
    timestamp scores 1.0 x 0.33 = 0.33 and stays on top.

    For half-scoped queries, time_fit is computed only among candidates in the
    named half (others get 0), falling back to the whole match if none are.
    """
    from src.data import query_text as default_query_text
    query_text_fn = query_text_fn or default_query_text

    def wrapped(query: dict) -> list[str]:
        ranked = rank_fn(query)
        text = query_text_fn(query)
        which = detect_ordinal_intent(text)
        if which is None:
            return ranked

        events_by_id = {e["event_id"]: e for e in events_by_match[query["match_id"]]}
        head, tail = ranked[:top_k], ranked[top_k:]

        confidence = confidence_fn(query, head) if confidence_fn is not None else None
        if confidence is None:  # no confidence_fn given, or it hit a cache miss
            confidence = {eid: 1.0 / (i + 1) for i, eid in enumerate(head)}

        half_scope = detect_half_scope(text)
        scoped_head = [eid for eid in head if events_by_id[eid]["half"] == half_scope] if half_scope else []
        pool = scoped_head or head

        time_order = sorted(pool, key=lambda eid: (events_by_id[eid]["half"], events_by_id[eid]["t"]),
                             reverse=(which == "last"))
        ranked_time_fit = {eid: 1.0 / (i + 1) for i, eid in enumerate(time_order)}
        time_fit = {eid: ranked_time_fit.get(eid, 0.0) for eid in head}

        reranked_head = sorted(head, key=lambda eid: -(confidence[eid] * time_fit[eid]))
        return reranked_head + tail

    return wrapped
