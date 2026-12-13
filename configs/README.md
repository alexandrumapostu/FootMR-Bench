# Paper configurations

Everything needed to retrain and re-evaluate the four fine-tuned models reported in the paper.

| File | Content |
|---|---|
| `<run>.train_config.json` | All `scripts/train_lora.py` arguments of the run, as saved automatically at run start |
| `<run>.<epoch>.adapter_config.json` | PEFT config of the selected checkpoint (rank, alpha, dropout, target modules, base model) |
| `requirements-paper.txt` | Exact library versions used for the paper |

## Published runs

All runs: LoRA r=16, alpha=32, dropout 0.05, both towers (`--lora-target both`), lr 1e-4 (AdamW),
grad-clip 1.0, batch 8 queries, negative pool 24 events from the same match, ±5 s window, 8 frames, seed 0.
`--gradient-checkpointing` (SigLIP, X-CLIP) saves memory and does not change the maths.

| Model | Run | Base checkpoint | Selected epoch | Test mAP (FT / + rerank) |
|---|---|---|---|---|
| CLIP4Clip | `clip4clip-b32-r16` | `openai/clip-vit-base-patch32` | 3 | 0.438 / 0.463 |
| X-CLIP | `xclip-r16` | `microsoft/xclip-base-patch32` | 3 | 0.440 / 0.469 |
| SigLIP | `siglip-r16` | `google/siglip-base-patch16-224` | 5 | 0.486 / 0.503 |
| MetaCLIP | `metaclip-r16` | `facebook/metaclip-b32-400m` | 4 | 0.418 / 0.443 |

Runs were stopped by hand once the validation mAP stopped improving, so not every run reached its
`--epochs` value: CLIP4Clip stopped during epoch 4 (epochs 1-3 saved), MetaCLIP during epoch 5
(epochs 1-4 saved), X-CLIP (launched with `--epochs 10`) after epoch 5, and SigLIP finished its 5 epochs.
Stopping does not change a saved epoch's weights.

### Retrain

```bash
pip install -r configs/requirements-paper.txt
python scripts/train_lora.py --model siglip --epochs 5 --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 \
    --lr 1e-4 --batch-size 8 --neg-pool-size 24 --window-radius 5 --num-frames 8 --seed 0 \
    --gradient-checkpointing --output-dir cache/lora/siglip-r16
```
Replace `--model` / `--output-dir` for the other backbones (see the table). Results can still differ slightly
between runs because of non-deterministic CUDA kernels.

### Evaluate (zero-shot, fine-tuned, fine-tuned + temporal rerank)

```bash
python scripts/run_video_baselines.py --split test --model siglip --limit-matches 0 \
    --window-radius 5 --num-frames 8 \
    --lora-adapter cache/lora/siglip-r16/epoch5 --lora-family siglip \
    --ordinal-rerank-softmax --save-predictions-dir predictions/
# add --unseen-only-templates for mAP(U)
```
`--limit-matches 0` (all 100 test matches) and `--window-radius 5` are required: the script's defaults
(5 matches, ±10 s) are meant for quick iteration and do not reproduce the paper.

## Held-out categories and model selection

The five held-out categories (`template_seen_in_train=false`: `after_minute`, `every_event_before_minute`,
`player_first`, `player_last`, `before_red_card`) are **excluded from training only**. They appear in both
validation (1,862 queries) and test (1,966 queries); they are not reserved exclusively for test.

How validation was used for the published runs: after each epoch the adapter was saved, and the epoch was
chosen by mAP on the full query set (seen and unseen categories) of the first 20 validation matches
(2,036 queries), as computed by the end-of-training check in `scripts/train_lora.py`
(`--final-eval-matches 20`) or `scripts/run_video_baselines.py --split valid --limit-matches 20`.
No hyperparameter was tuned on validation for these runs; the window/frame setting was chosen by
the CLIP4Clip ablation over the full validation split (paper, window/frame ablation table).

So the unseen categories had a small indirect influence through epoch selection (one choice among at most
5 epochs), but never contributed a gradient. To keep them fully out of model selection, train with
`--valid-seen-only` and evaluate validation with `--train-only-templates`.
