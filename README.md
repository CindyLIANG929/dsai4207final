# Scene: Spatial Reasoning in LLMs — Three Axes, One Rule

**DSAI4207 Introduction to Large Language Models · The Hong Kong Polytechnic University**
LIANG Xiyue (24106767D) · LIU Yicen (24111109D) · ZHAO Xintian (24111466D)

One model, three questions: can it **compare** two boxes, can it **name** the relation between them, and can it **track** the scene state after edits. Each axis is evaluated against a deterministic reference — exact geometric rules for position (100%), a constant-answer baseline for predicates (5.8%), and the initial state for temporal questions.

The main study trains nothing: all results are zero-shot inference with `qwen3.5:9b` (Ollama, temperature 0, seed 4207). A separate low-budget LoRA arm (3B) is included for comparison.

**Full report:** [`results/FINAL_REPORT_V2.md`](results/FINAL_REPORT_V2.md) (HTML version alongside) ·
**Design and decisions:** [`docs/`](docs/README.md) · **Script index:** [`scripts/README.md`](scripts/README.md)

## Key Findings

| Axis | Finding | Key numbers |
|---|---|---|
| **Position** (5 booleans) | The model can compute, but does not compare on its own | on its own **14.9%** → given the differences **69.2%** → given the answers **83.7%** |
| **Predicate** (20 classes) | Images help; coordinates alone are not enough | constant 5.8% · coordinates 31.9% · **+image 43.8%** (+11.9, p = 0.0001) |
| **Temporal** (4 categories) | Edit logs do not move the internal state | initial 46.6% → +log 44.6% → given state 56.4%; changed-macro **25.1 → 26.5 → 53.3** (chance 25%) |

In one sentence: for position questions, do not ask the model "who is on the left" — hand it `dx`; for predicate questions, the image is mandatory; for temporal questions, the bottleneck is the state-to-label step, and that is where programmatic grounding pays off.

## Experimental Setup

- **Scenes:** first 400 PSG validation entries (parquet order, not random sampling)
- **Position axis:** 300 pairs, 208 fully defined on both axes
- **Predicate axis:** 260 pairs covering 20 predicates (4–15 items each), forced single choice over a 52-word vocabulary
- **Temporal axis:** 204 items (102 changed + 102 unchanged), paired 1:1 within four layout categories across 152 scenes
- **Statistics:** Wilson 95% intervals · paired bootstrap · exact McNemar · Holm correction across conditions
- **Tests:** `pytest -q` → **41 checks**, no model required

## Reproduction

```bash
pip install -r requirements.txt        # numpy / pillow / pyyaml / requests / pyarrow / matplotlib / pytest
export PYTHONPATH=src                  # or: pip install -e .
python -m pytest -q                    # 41 checks, no model needed
python scripts/audit_numbers.py        # recompute every reported number from raw jsonl + invariant checks

# Position axis (300 pairs)
SCENE_REL_OUT=results/relations_v2 python -c "from scene import relation_axes as R; \
  R.run(['bbox','crop','bbox_diff','given'], tasks=('simple',))"

# Predicate axis (260 pairs; 52-word vocabulary + image needs a 4096-token window)
SCENE_REL_OUT=results/relations_v2p SCENE_SPECIFIC=predicate SCENE_NUM_CTX=4096 \
  python -c "from scene import relation_axes as R; R.run(['bbox','img_bbox'], tasks=('specific',))"

# Temporal axis (204 items, state regimes)
SCENE_STG_OUT=results/stages_v2 SCENE_NUM_CTX=4096 \
  python -c "from scene import pipeline; pipeline.run_stage2()"

# Statistics, figures, and the final report
python scripts/compare_conditions.py
python scripts/make_figures_v2.py
python scripts/make_report_v2.py
```

The model is served by a local Ollama instance (`ollama pull qwen3.5:9b`). All data ships with the repository — no download is required; to rebuild the scenes from the original parquet mirror, see [`docs/DATASET.md`](docs/DATASET.md).

## Repository Layout

```
src/scene/    geometry ground truth (geom), edits (edit), representations (represent),
              position/predicate axes (relation_axes), temporal pipeline (stage2), statistics (stats)
scripts/      main pipeline, probes, and archived scripts — see scripts/README.md
results/      item sets, predictions, summaries, figures, and the final report
docs/         data card, design decisions, protocols, archived reports — see docs/README.md
tests/        41 checks covering gold labels, deduplication, mask scaling, and item-set invariants
configs/      experiment configuration
```

## Package Notes

- Package generated 2026-12-02. Contents: `src/ scripts/ results/ data/ docs/ configs/ tests/`.
- Every reported number can be recomputed from `results/*.jsonl` via `scripts/audit_numbers.py`.
- The LoRA adapter weights (~149 MB, `lora_out/`, `lora_out_cov/`) are **not** included. `results/lora/` already contains per-item predictions, the training log, and `adapter_config.json`, which are sufficient to audit all fine-tuning results; to retrain from scratch, regenerate the training data with `scripts/build_lora_data*.py`.
