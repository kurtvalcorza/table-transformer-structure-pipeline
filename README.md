# Table Transformer v1.1-all table structure recognition pipeline

DIMER inference wrapper for **Table Transformer — structure recognition v1.1-all** (`microsoft/table-transformer-structure-recognition-v1.1-all`), the DETR model with a ResNet-18 backbone that Microsoft trained on PubTables-1M and FinTabNet.c to decompose a table image into rows, columns, headers and spanning cells, pinned to an immutable Hugging Face revision and loaded only from a digest-verified local snapshot. The pipeline returns pixel-space boxes over six structure labels with the model's softmax score and a summary of the cell grid they imply; it does not detect tables on a page and does not read text.

## Upstream alignment

- Model: `microsoft/table-transformer-structure-recognition-v1.1-all`
- Revision: `7587a7ef111d9dcbf8ac695f1376ab7014340a0c`
- Upstream weight license: MIT
- Upstream task: object detection over six table-structure classes on a table-crop image
- Repository adaptation: bounded supervised adaptation on `{id, image, objects}` records (`adapt`) — the checkpoint's own rows for `table` / `table column` / `table row` / `table spanning cell` copied into restricted heads and scored untrained (copied-head zero-shot policy — a restricted softmax, not the untouched checkpoint), trained on the frozen DETR decoder features (frozen policy), and an optional unfreeze of the last decoder layers (unfrozen policy), selected among the three by validation set loss — measured by held-out per-label AP@0.5 / AP@0.75 / AP and grid agreement (`evaluate`, `evaluate_zero_shot`, `prior_baseline`); `recognize` and the checkpoint's own heads are unchanged; the base weights are never redistributed and the adapter is a tutorial output

## Quick start

```python
from PIL import Image
from table_transformer_structure_pipeline import TableTransformerStructurePipeline, structure_summary

pipe = TableTransformerStructurePipeline.from_pretrained()   # stages + verifies weights/table-transformer-structure-v1.1-all first
result = pipe.recognize(Image.open("table_crop.png"))          # one table, cropped with ~10 px of page around it
for obj in result["detections"]:                               # sorted by score, boxes are [x0, y0, x1, y1] pixels
    print(obj["label"], obj["box"], round(obj["score"], 3))
print(structure_summary(result))                               # per-label counts, n_rows x n_columns

# the threshold is the upstream inference script's per-class value; override per call
result = pipe.recognize(Image.open("table_crop.png"), threshold=0.9)

# adaptation: the embedded SciTSR-PD tables, a grid prior, the zero-shot row, the three-policy ladder
from table_transformer_structure_pipeline import ADAPT_LABELS, RECOGNITION_THRESHOLD, load_sample_dataset, prior_baseline

splits = load_sample_dataset()                                            # 50 / 23 / 21 {id, image, objects} tables, split by paper
print(prior_baseline(splits["train"], splits["test"], labels=ADAPT_LABELS, threshold=RECOGNITION_THRESHOLD)["map50"])
print(pipe.evaluate_zero_shot(splits["test"])["map50"])                    # the checkpoint's own heads, four labels scored
pipe.adapt(splits["train"], splits["validation"], trainable_layers=0)        # zero-shot rows vs restricted heads on frozen features
print(pipe.adapter["policy"], pipe.evaluate(splits["test"])["map50"])
pipe.adapt(splits["train"], splits["validation"])                          # + the last two decoder layers, selected on validation
print(pipe.adapter["policy"], pipe.evaluate(splits["test"])["map50"])
print(pipe.recognize_adapted(splits["test"][0]["image"])["detections"][:2])
pipe.save_artifact("outputs/tts_adapter")                                  # adapter.safetensors + manifest.json
reloaded = TableTransformerStructurePipeline.from_artifact("outputs/tts_adapter")
```

Install into a Python 3.12 environment that already holds the pinned dependencies with `pip install -e . --no-deps`; run `pytest -q -o addopts= tests` for the offline test suite (no weights needed; 2 model-backed tests run when the snapshot is staged). On a fresh clone the manifest is committed but the weights are not: `TableTransformerStructurePipeline.from_pretrained(allow_download=True)` fetches exactly the missing manifest-listed files at the pinned revision, then verifies them.

## Weights layout

```
weights/table-transformer-structure-v1.1-all/
  dimer-base-manifest.json   # modelId, revision, per-file bytes + SHA-256 (4 files)
  config.json                # 76 KB: carries the in-library ResNet backbone_config
  preprocessor_config.json
  model.safetensors          # git-ignored, 115,437,156 bytes
  README.md
```

## Input ceilings and threshold

`MIN_IMAGE_SIDE = 16`, `MAX_IMAGE_SIDE = 4096`, `MAX_DETECTIONS = 125` (the checkpoint's `num_queries`), `LABELS = ("table", "table column", "table row", "table column header", "table projected row header", "table spanning cell")`; `RECOGNITION_THRESHOLD = 0.5`; `UPSTREAM_CROP_PADDING = 10` (documentation of the upstream crop convention, not enforced). One table image per call; the processor resizes it so its longest edge is 800 px. See `MODEL_CARD.md` for who owns tuning the threshold, the processor-size note, and the measured CPU timings.

## Tutorials

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kurtvalcorza/table-transformer-structure-pipeline/blob/main/tutorials/table_transformer_structure_colab.ipynb)

`tutorials/table_transformer_structure_colab.ipynb` is declared `E2E` (mode `GUIDED`) under DIMER Notebook Specification 2.5 and is **standalone** (§4): generated by `tools/build_notebook.py`, it carries the four pipeline modules (`pipeline.py`, `metrics.py`, `sample_data.py` — the 94 embedded public-domain SciTSR-PD tables with their derived structure boxes — and `samples.py`), the model identity, manifest digests and runtime pins, so the exported notebook runs without this repository (parity enforced by `tests/test_notebook_parity.py`; see `tutorials/README.md`). Its default path stages the missing `model.safetensors` with `stage_missing_files(..., allow_download=True)` and digest-verifies the snapshot, decodes and digest-verifies the embedded tables and draws 50 / 23 / 21 by a seeded split of whole papers with `validate_dataset`, `check_split_disjoint` and `split_summary`, runs one test table through the inference contract with a per-label `sample-sanity` `evaluation_report` against its reference boxes, scores a grid prior and the untouched checkpoint on the test split (mAP@0.5 38.7 % and 88.7 % in the recorded run), runs the three-policy ladder — the checkpoint's own rows copied and left untrained, restricted heads on the frozen decoder features (85.2 %), the last two decoder layers unfrozen with them — selected by validation set loss (selected `unfrozen last 2 decoder layers + restricted heads`, 86.8 % / mAP 72.2 %), renders structure before and after, and exports the trained tensors as a safetensors adapter that reloads to identical (query, class) scores. Six `outputs/` artifacts are written. BYOD (a `.zip` with `structure.csv` beside the image files) is optional and gated off by default.

## Release status

**Candidate** — the current blob `e1f3ea29` (branch `deps/transformers-5.20.2` at `7a64238`, transformers 5.20.2) passed its default path on a hosted Colab T4 on 2026-12-11 (Colab CLI sequential execution, not a browser `Run all`; 14/14 code cells, one pass, no restart, 0 errors, VM released), and every printed result number equals the 2026-11-03 run on transformers 4.57.6. The scripted DAT20 refusal was not re-run for this blob (last recorded on 2026-11-03 for `e2092347`). The remaining gates are REL12 (a hosted BYOD run), REL2 (a browser `Run all`), the threshold activity and the optional `RUN_EXPERIMENT` unfreeze experiment. The workshop notebook `DIMER_Table_Intelligence_Workshop.ipynb` is at blob `c92ff6f8`, which passed its default path on a hosted Colab T4 on 2026-12-11 (30/30 code cells, 0 errors), so its hosted-run gate is closed for that blob on the default path; its REL12 and REL2 gates stay open. In a controlled comparison on that date the branch and `main` (blob `dc79d501`, transformers 4.57.6) printed the same workshop results to the last digit.

History: blob `e2092347` (the current blob on 2026-11-03, history since the transformers 5.20.2 upgrade; `main` at `f9ba382`: the lock upgrades of PRs #16 and #18 (pillow 13) and PR #17, which narrowed the Section 4 BYOD catches to input errors only) passed on a hosted Colab T4 on 2026-11-03: its default path (14/14 code cells, one pass, no restart, 0 errors) and its scripted DAT20 refusal (`USE_BYOD=True;BYOD_PATH='/etc'`: exactly one `Refused:` line at cell `table_transformer_structure-18`, no traceback, earlier cells clean, VM released) (REL14 for that blob). Blob `0b1f8462` (code commit `3373d62`), which was the current blob on 2026-10-30 and is history now (REL14), shows a refused BYOD input as one `Refused: <file>: <reason>` line with no traceback, removes the earlier run's results from the session and this notebook's exports from `outputs/`, and stops Run all at that cell, while genuine failures keep their traceback (NOTEBOOK_SPEC DAT19/DAT20); on 2026-10-30 its default path (14/14 code cells, one pass, no restart, 0 errors) and its scripted DAT20 refusal (`USE_BYOD=True;BYOD_PATH='/etc'`: exactly one `Refused:` line at cell `table_transformer_structure-18`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI sequential execution, not a browser `Run all`; see "Recorded executions" in `docs/release-verification.md`), and the hosted runs of earlier blobs, including the run of `374d3b9e`, are history for it (REL14). Before that change, the then-current blob `374d3b9e` (PR #14 head `f3df400`, historical wording, markdown only) completed one pass with no restart and 0 errors on a fresh Colab Tesla T4 on 2026-10-25 (Colab CLI, 14/14 code cells, 418.2 s; the same test mAP@0.5 0.8873 / 0.863 / 0.8728); the previous blob `fcd83d4d491d` (PR #14 head `e11e293`, tier C prose-mismatch fix, markdown only) completed one pass with no restart and 0 errors on a fresh Colab Tesla T4 on 2026-10-25 (Colab CLI, 14/14 code cells, 413.7 s; test mAP@0.5 0.8873 / 0.863 / 0.8728, the same as before); remaining gates REL12 (hosted BYOD) and REL2 (browser Run all); history (REL14): the previous tier C blob `629e15bc7232` (commit `d9a12fa`) completed one pass with no restart and 0 errors on a fresh Colab Tesla T4 on 2026-10-25 (Colab CLI, 14/14 code cells, 412.8 s; test mAP@0.5 0.8873 / 0.863 / 0.8728, the same as before). History: the 2026-09-19 Kaggle T4 run of `4c56fa0` / blob `4686cf7d` needed a manual restart after the install cell, so it is not a one-pass `Run all` and not promotion evidence. The 2026-10-05 review-fix blob `dea5747fafbe` (commit `c88210b`) completed one pass with no restart and 0 errors on a fresh Colab Tesla T4 on 2026-10-09 (Colab CLI sequential execution, 14/14 code cells, 448.0 s; isolated `uv` environment, 47 locked packages; test mAP@0.5 checkpoint 0.8873 / frozen 0.8630 / selected 0.8728, mAP 0.6352 / 0.7197 / 0.7255; reload parity exact); the REL12 BYOD journeys are not exercised yet. The record is in `docs/release-verification.md` and `STATUS.md`.

## Documentation

- `MODEL_CARD.md` — MODEL_CARD_SPEC 1.1 card, provenance digests, input/output and adaptation contract, measured runtime.
- `docs/WEIGHTS.md` — weight provenance, hosting notes and the embedded adaptation corpus.
- `docs/release-verification.md` — the release gate and recorded notebook executions.
- `STATUS.md` — release status.

## Licensing

This repository's code is Apache-2.0 (see `LICENSE`). The upstream weights are MIT; see `docs/WEIGHTS.md` and `MODEL_CARD.md`.

## AI Assistance Disclosure

This repository’s code and accompanying documentation were developed with generative AI assistance for code development and technical writing under maintainer direction. The maintainer remains responsible for reviewing the implementation, validating results, and making release decisions. AI assistance does not constitute independent verification, provider endorsement, or release approval.
