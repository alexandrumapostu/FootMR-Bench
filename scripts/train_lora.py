"""LoRA fine-tuning on dataset/train with a contrastive (InfoNCE) loss, for
clip4clip (ViT-B/32 or ViT-L/14), MetaCLIP, SigLIP or X-CLIP.

LoRA adapters go on a frozen checkpoint (by default the attention projections
and final embedding heads of both towers). Positives are a query's relevant
event(s); negatives are the other events of the same match, as in eval, which
always ranks within one match.

The window defaults to +-5s with 8 frames rather than the dataset's native
+-10s, following the window/frame ablation in the paper (clip4clip ViT-B/32
only).

The forward pass depends on --model:
- clip4clip, MetaCLIP, SigLIP ("frame pool"): frames go through the image
  tower independently and are mean-pooled per event.
- X-CLIP ("video native"): an event's frames go through the video tower
  together, with temporal attention across frames.

Saves a LoRA adapter (a few MB, not a full checkpoint) to --output-dir. Load it
with src.baselines.lora_ranker or directly:

    from peft import PeftModel
    from transformers import CLIPModel  # or SiglipModel / XCLIPModel
    base = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    model = PeftModel.from_pretrained(base, "cache/lora/clip4clip-b32").merge_and_unload()

Usage:
    # smoke test (a few steps)
    python scripts/train_lora.py --model siglip --output-dir cache/lora/smoke --max-steps 10 --eval-every 5 --eval-matches 2

    # real run
    python scripts/train_lora.py --model xclip --epochs 3 --output-dir cache/lora/xclip-b32
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import group_events_by_match, load_split, query_text
from src.metrics import evaluate_queries
from src.video import sample_frames

# Per model: base checkpoint, forward-pass kind, text padding (same as the
# eval rankers in src/baselines.py).
MODEL_NAMES = {
    "clip4clip": "openai/clip-vit-base-patch32",
    "clip4clip-large": "openai/clip-vit-large-patch14",
    "metaclip": "facebook/metaclip-b32-400m",
    "siglip": "google/siglip-base-patch16-224",
    "xclip": "microsoft/xclip-base-patch32",
}
MODEL_KIND = {
    "clip4clip": "frame_pool", "clip4clip-large": "frame_pool", "metaclip": "frame_pool",
    "siglip": "frame_pool", "xclip": "video_native",
}
TEXT_PADDING = {
    "clip4clip": "max_length", "clip4clip-large": "max_length", "metaclip": "max_length",
    "siglip": "max_length", "xclip": True,
}

# LoRA targets: attention projections + final embedding heads, as regexes so
# a preset can select one tower. X-CLIP's prompts_generator is excluded:
# get_video_features()/get_text_features() never call it, so LoRA there would
# get no gradient.
LORA_TARGET_PRESETS = {
    "clip4clip": {
        "both": r".*(q_proj|k_proj|v_proj|out_proj)$|^(text_projection|visual_projection)$",
        "text": r".*text_model.*(q_proj|k_proj|v_proj|out_proj)$|^text_projection$",
        "vision": r".*vision_model.*(q_proj|k_proj|v_proj|out_proj)$|^visual_projection$",
    },
    "siglip": {
        # No text_projection/visual_projection in SigLIP: the text head is
        # text_model.head; the vision pooling head's out_proj matches *_proj.
        "both": r".*(q_proj|k_proj|v_proj|out_proj)$|^text_model\.head$",
        "text": r".*text_model.*(q_proj|k_proj|v_proj|out_proj)$|^text_model\.head$",
        "vision": r".*vision_model.*(q_proj|k_proj|v_proj|out_proj)$",
    },
    "xclip": {
        # Scoped to text_model./vision_model. so the unused prompts_generator
        # q/k/v_proj layers are not matched. message_fc is the cross-frame
        # communication layer in the vision tower.
        "both": r".*(text_model|vision_model)\..*(q_proj|k_proj|v_proj|out_proj|message_fc)$"
                r"|^(text_projection|visual_projection)$",
        "text": r".*text_model.*(q_proj|k_proj|v_proj|out_proj)$|^text_projection$",
        "vision": r".*vision_model.*(q_proj|k_proj|v_proj|out_proj|message_fc)$|^visual_projection$",
    },
}
LORA_TARGET_PRESETS["clip4clip-large"] = LORA_TARGET_PRESETS["clip4clip"]
LORA_TARGET_PRESETS["metaclip"] = LORA_TARGET_PRESETS["clip4clip"]  # same CLIPModel class


def events_with_radius(events: list[dict], radius: float) -> list[dict]:
    out = []
    for e in events:
        e2 = dict(e)
        e2["window"] = [max(0, e["t"] - radius), e["t"] + radius]
        out.append(e2)
    return out


def build_match_queries(queries: list[dict], events_by_match: dict) -> dict[str, list[dict]]:
    """Group queries by match, dropping queries whose relevant events are
    missing from that match."""
    by_match: dict[str, list[dict]] = {}
    for q in queries:
        m = q["match_id"]
        if m not in events_by_match:
            continue
        event_ids = {e["event_id"] for e in events_by_match[m]}
        if not set(q["relevant"]) <= event_ids:
            continue
        by_match.setdefault(m, []).append(q)
    return by_match


def sample_pool(match_events: list[dict], batch_queries: list[dict], neg_pool_size: int, rng: random.Random):
    """Event pool for one step: the batch's relevant events plus random
    negatives from the same match, at most neg_pool_size in total."""
    events_by_id = {e["event_id"]: e for e in match_events}
    pos_ids, seen = [], set()
    for q in batch_queries:
        for eid in q["relevant"]:
            if eid not in seen:
                seen.add(eid)
                pos_ids.append(eid)
    remaining = [eid for eid in events_by_id if eid not in seen]
    n_neg = max(0, neg_pool_size - len(pos_ids))
    neg_ids = rng.sample(remaining, min(n_neg, len(remaining)))
    pool_ids = pos_ids + neg_ids
    return pool_ids, [events_by_id[eid] for eid in pool_ids]


def embed_events_frame_pool(model, processor, device, match_id: str, pool_events: list[dict],
                             num_frames: int, cache_key: str | None) -> torch.Tensor:
    """Frame-pool models: embed frames with the image tower, mean-pool per
    event (as in clip4clip_ranker/siglip_ranker)."""
    flat_frames = []
    for e in pool_events:
        start, end = e["window"]
        flat_frames.extend(sample_frames(match_id, e["half"], start, end,
                                          num_frames=num_frames, cache_key=cache_key))
    inputs = processor(images=flat_frames, return_tensors="pt").to(device)
    feats = model.get_image_features(**inputs).pooler_output  # (n_events*num_frames, dim)
    feats = feats / feats.norm(dim=-1, keepdim=True)
    feats = feats.view(len(pool_events), num_frames, -1).mean(dim=1)
    return feats / feats.norm(dim=-1, keepdim=True)


def embed_events_video_native(model, processor, device, match_id: str, pool_events: list[dict],
                               num_frames: int, cache_key: str | None) -> torch.Tensor:
    """X-CLIP: embed each event's frames together with the video tower (as in
    xclip_ranker, batched across events)."""
    videos = []
    for e in pool_events:
        start, end = e["window"]
        videos.append(sample_frames(match_id, e["half"], start, end,
                                     num_frames=num_frames, cache_key=cache_key))
    inputs = processor(videos=videos, return_tensors="pt").to(device)
    feats = model.get_video_features(**inputs).pooler_output  # (n_events, dim)
    return feats / feats.norm(dim=-1, keepdim=True)


EMBED_EVENTS = {"frame_pool": embed_events_frame_pool, "video_native": embed_events_video_native}


def embed_queries(model, processor, device, texts: list[str], text_padding) -> torch.Tensor:
    inputs = processor(text=texts, return_tensors="pt", padding=text_padding, truncation=True).to(device)
    feats = model.get_text_features(**inputs).pooler_output
    return feats / feats.norm(dim=-1, keepdim=True)


def multi_positive_info_nce(sims: torch.Tensor, pos_mask: torch.Tensor, logit_scale: torch.Tensor) -> torch.Tensor:
    """Multi-positive InfoNCE, averaged over the batch:
    -log(sum_pos exp(sim*scale) / sum_all exp(sim*scale)).
    sims: (B, M) query x event cosine similarities. pos_mask: (B, M) bool, at
    least one True per row (a query has up to 6 relevant events).
    """
    logits = sims * logit_scale
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    pos_log_prob = torch.where(pos_mask, log_prob, torch.full_like(log_prob, float("-inf")))
    return -torch.logsumexp(pos_log_prob, dim=1).mean()


@torch.no_grad()
def quick_eval(model, processor, device, embed_events_fn, text_padding, events_by_match: dict,
                queries: list[dict], num_frames: int, cache_key: str | None,
                eval_chunk_size: int = 16) -> dict:
    """Score queries on the given valid matches. Events are embedded in chunks
    of eval_chunk_size, since a match can have 100+ events and one pass over
    all of them can exceed VRAM.
    """
    model.eval()
    event_vecs = {}
    for match_id, evs in events_by_match.items():
        ids = [e["event_id"] for e in evs]
        chunks = []
        for i in range(0, len(evs), eval_chunk_size):
            chunk_feats = embed_events_fn(model, processor, device, match_id,
                                           evs[i:i + eval_chunk_size], num_frames, cache_key)
            chunks.append(chunk_feats.cpu().numpy())
        event_vecs[match_id] = (ids, np.concatenate(chunks, axis=0))
    query_vecs: dict[str, np.ndarray] = {}

    def rank_fn(q):
        ids, vecs = event_vecs[q["match_id"]]
        if q["query_id"] not in query_vecs:
            query_vecs[q["query_id"]] = embed_queries(
                model, processor, device, [query_text(q)], text_padding)[0].cpu().numpy()
        qvec = query_vecs[q["query_id"]]
        order = np.argsort(-(vecs @ qvec))
        return [ids[i] for i in order]

    metrics = evaluate_queries(queries, rank_fn)
    model.train()
    return metrics


def fmt_metrics(m: dict) -> str:
    return (f"R@1={m['recall@1']:.3f}  R@5={m['recall@5']:.3f}  R@10={m['recall@10']:.3f}  "
            f"MRR={m['mrr']:.3f}  mAP={m['map']:.3f}  nDCG@10={m['ndcg@10']:.3f}  AUC={m['auc']:.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="clip4clip", choices=list(MODEL_NAMES),
                         help="Model to fine-tune. xclip uses its video tower; the others mean-pool "
                              "per-frame image embeddings.")
    parser.add_argument("--window-radius", type=float, default=5,
                         help="Event window half-width in seconds. Default 5 (the dataset's native window "
                              "is +-10s); see the window ablation in the paper.")
    parser.add_argument("--num-frames", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8, help="Queries per training step.")
    parser.add_argument("--neg-pool-size", type=int, default=24,
                         help="Max events (positives + negatives) embedded per step. Lower it for "
                              "clip4clip-large on 8GB VRAM.")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-target", default="both", choices=["both", "text", "vision"],
                         help="Tower(s) LoRA adapts: 'both' (attention + projection heads of both "
                              "encoders), 'text' or 'vision' only.")
    parser.add_argument("--lora-r", type=int, default=16)  # paper setting
    parser.add_argument("--lora-alpha", type=int, default=32)  # paper setting
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--gradient-checkpointing", action="store_true",
                         help="Recompute activations in backward to save VRAM (slower, same result). "
                              "Useful for SigLIP on 8GB cards (patch16 gives ~4x the tokens of patch32).")
    parser.add_argument("--max-steps", type=int, default=0, help="0 = run full --epochs over all matches.")
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=200, help="Steps between quick valid-subset checks (0 = off).")
    parser.add_argument("--eval-matches", type=int, default=3, help="How many valid matches the quick check scores.")
    parser.add_argument("--eval-chunk-size", type=int, default=16,
                         help="Max events per forward pass during eval (a match can have 100+ events).")
    parser.add_argument("--final-eval-matches", type=int, default=20,
                         help="How many valid matches the end-of-training evaluation scores.")
    parser.add_argument("--valid-seen-only", action="store_true",
                         help="Validate only on queries whose template was seen in training. Off by "
                              "default: the paper's runs used all valid queries (see configs/README.md).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume-from", default=None, help="Adapter dir to continue training from.")
    parser.add_argument("--start-epoch", type=int, default=0,
                         help="0-based epoch to resume at, with --resume-from. E.g. if epoch 2 was "
                              "interrupted: --resume-from <out_dir>/epoch1 --start-epoch 1.")
    args = parser.parse_args()

    from peft import LoraConfig, PeftModel, get_peft_model

    if args.model == "siglip":
        from transformers import SiglipModel as ModelCls
        from transformers import SiglipProcessor as ProcessorCls
    elif args.model == "xclip":
        from transformers import XCLIPModel as ModelCls
        from transformers import XCLIPProcessor as ProcessorCls
    else:
        from transformers import CLIPModel as ModelCls
        from transformers import CLIPProcessor as ProcessorCls

    embed_events_fn = EMBED_EVENTS[MODEL_KIND[args.model]]
    text_padding = TEXT_PADDING[args.model]
    lora_presets = LORA_TARGET_PRESETS[args.model]

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model_name = MODEL_NAMES[args.model]
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    events, queries = load_split("train")
    queries = [q for q in queries if q.get("template_seen_in_train")]
    events_by_match = group_events_by_match(events)
    if args.window_radius != 10:
        events_by_match = {m: events_with_radius(evs, args.window_radius) for m, evs in events_by_match.items()}
    match_queries = build_match_queries(queries, events_by_match)
    match_ids = list(match_queries)
    n_usable = sum(len(v) for v in match_queries.values())
    print(f"train: {len(match_ids)} matches, {n_usable} usable queries "
          f"(template_seen_in_train=true, relevant events present), window=+-{args.window_radius}s")

    processor = ProcessorCls.from_pretrained(model_name)
    if args.resume_from:
        base = ModelCls.from_pretrained(model_name)
        model = PeftModel.from_pretrained(base, args.resume_from, is_trainable=True).to(device)
        print(f"resumed adapter from {args.resume_from}")
    else:
        base = ModelCls.from_pretrained(model_name)
        lora_cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                               target_modules=lora_presets[args.lora_target], bias="none")
        model = get_peft_model(base, lora_cfg).to(device)
        model.print_trainable_parameters()
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()  # frozen base + checkpointing: otherwise LoRA gets no gradient
        print("gradient checkpointing enabled")
    base_model = model.get_base_model()
    base_model.logit_scale.requires_grad_(True)  # learn the temperature too
    model.train()

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)

    frame_cache_key = f"r{args.window_radius}_nf{args.num_frames}"

    valid_events, valid_queries = load_split("valid")
    if args.valid_seen_only:
        valid_queries = [q for q in valid_queries if q.get("template_seen_in_train")]
    valid_events_by_match = group_events_by_match(valid_events)
    if args.window_radius != 10:
        valid_events_by_match = {m: events_with_radius(evs, args.window_radius) for m, evs in valid_events_by_match.items()}
    eval_match_ids = list(valid_events_by_match)[: args.eval_matches]
    eval_events_by_match = {m: valid_events_by_match[m] for m in eval_match_ids}
    eval_queries = [q for q in valid_queries if q["match_id"] in eval_match_ids]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_config.json").write_text(json.dumps({**vars(args), "base_model_name": model_name}, indent=2))

    steps_per_epoch = sum(max(1, -(-len(qs) // args.batch_size)) for qs in match_queries.values())
    total_steps = args.max_steps or steps_per_epoch * args.epochs
    print(f"~{steps_per_epoch} steps/epoch, {total_steps} planned total steps")

    step = 0
    running_loss, running_n = 0.0, 0
    t0 = time.time()
    stop = False
    for epoch in range(args.start_epoch, args.epochs):
        if stop:
            break
        order = match_ids[:]
        rng.shuffle(order)
        for match_id in order:
            match_events = events_by_match[match_id]
            qs = match_queries[match_id][:]
            rng.shuffle(qs)
            for i in range(0, len(qs), args.batch_size):
                batch_queries = qs[i:i + args.batch_size]
                pool_ids, pool_events = sample_pool(match_events, batch_queries, args.neg_pool_size, rng)
                if len(pool_events) < 2:
                    continue  # need at least one negative

                event_feats = embed_events_fn(model, processor, device, match_id, pool_events,
                                               args.num_frames, frame_cache_key)
                text_feats = embed_queries(model, processor, device,
                                            [query_text(q) for q in batch_queries], text_padding)

                sims = text_feats @ event_feats.T
                pos_mask = torch.zeros_like(sims, dtype=torch.bool)
                for bi, q in enumerate(batch_queries):
                    rel = set(q["relevant"])
                    for mi, eid in enumerate(pool_ids):
                        if eid in rel:
                            pos_mask[bi, mi] = True

                logit_scale = base_model.logit_scale.exp().clamp(max=100.0)
                loss = multi_positive_info_nce(sims, pos_mask, logit_scale)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
                optimizer.step()
                with torch.no_grad():
                    base_model.logit_scale.clamp_(max=math.log(100.0))

                running_loss += loss.item()
                running_n += 1
                step += 1

                if step % args.log_every == 0:
                    dt = time.time() - t0
                    print(f"step {step}/{total_steps}  loss={running_loss / running_n:.4f}  "
                          f"({dt / step:.2f}s/step, {dt:.0f}s elapsed)", flush=True)
                    running_loss, running_n = 0.0, 0

                if args.eval_every and step % args.eval_every == 0:
                    m = quick_eval(model, processor, device, embed_events_fn, text_padding,
                                    eval_events_by_match, eval_queries, args.num_frames, frame_cache_key,
                                    args.eval_chunk_size)
                    print(f"  [quick eval @ step {step}, {args.eval_matches} valid matches] {fmt_metrics(m)}",
                          flush=True)

                if args.max_steps and step >= args.max_steps:
                    stop = True
                    break
            if stop:
                break

        epoch_dir = out_dir / f"epoch{epoch + 1}"
        model.save_pretrained(str(epoch_dir))
        print(f"epoch {epoch + 1} done, adapter saved to {epoch_dir}", flush=True)

    model.save_pretrained(str(out_dir))
    print(f"final adapter saved to {out_dir}")

    final_match_ids = list(valid_events_by_match)[: args.final_eval_matches]
    final_events_by_match = {m: valid_events_by_match[m] for m in final_match_ids}
    final_queries = [q for q in valid_queries if q["match_id"] in final_match_ids]
    print(f"\nfinal eval ({len(final_match_ids)} valid matches, {len(final_queries)} queries, "
          f"window=+-{args.window_radius}s, {args.num_frames} frames):")
    t0 = time.time()
    final_metrics = quick_eval(model, processor, device, embed_events_fn, text_padding,
                                final_events_by_match, final_queries, args.num_frames, frame_cache_key,
                                args.eval_chunk_size)
    print(f"  {fmt_metrics(final_metrics)}   ({time.time() - t0:.0f}s)")
    print(f"eval it with: python scripts/run_video_baselines.py --split valid --model {args.model} "
          f"--lora-adapter {out_dir} --lora-family {args.model} --lora-base {model_name} "
          f"--window-radius {args.window_radius} --num-frames {args.num_frames} --limit-matches 20")


if __name__ == "__main__":
    main()
