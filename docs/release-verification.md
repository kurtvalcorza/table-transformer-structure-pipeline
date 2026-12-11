# Release verification

`tutorials/table_transformer_structure_colab.ipynb` (`E2E`, **standalone** carrier) is a
**release candidate** until the exact notebook revision has executed top-to-bottom in a clean
supported runtime. Unit tests, JSON validation, code-cell compilation, the generator parity checks
and `tools/validate_release_assets.py` are necessary checks but are **not** runtime evidence under
DIMER Notebook Specification 2.0. This file is the durable release-gate record for the notebook.

## Automatic coverage (static, every pull request)

CI runs `tools/validate_release_assets.py`, which checks:

- notebook JSON parses; every code cell compiles as plain Python (no `%`/`!` magics); no
  persisted outputs or execution counts; no unresolved placeholder markers; every code cell
  is preceded by an explanatory markdown cell;
- exactly one tutorial notebook, named in `tutorials/README.md` with its `E2E`
  profile, the notebook-spec version and the standalone carrier; `metadata.dimer` declares that
  profile, spec `2.0`, a pedagogical mode, `standalone: true` and `generated_from` (repository, revision, module
  SHA-256, generator);
- the standalone carrier (ST1–ST8, PAR1–PAR4): no clone, repository install or repository import on
  the primary path; four cells tagged `embedded_module` equal to
  `src/table_transformer_structure_pipeline/{pipeline,metrics,sample_data,samples}.py` after the generator's
  documented rewrites (in dependency order, relative imports removed); the
  inline `MANIFEST` equal to the committed snapshot manifest and the inline `PINS` equal to the
  `pyproject.toml` runtime pins; the notebook byte-identical (on LF) to `tools/build_notebook.py`
  output for its recorded revision; the pinned-install cell with its restart-on-stale-import guard;
  `NOTEBOOK_SOURCE` recorded in exports;
- `MODEL_ID`/`MODEL_REVISION` are bound only in the carried module cell (and repeated in the inline
  manifest, which the notebook asserts against the module before fetching), the revision is a 40-hex
  immutable commit, and the same identity string appears in `README.md`, `MODEL_CARD.md`, and
  `docs/WEIGHTS.md` with no stray revisions;
- the profile-specific public-API calls (`stage_missing_files`, `verify_snapshot`,
  `TableTransformerStructurePipeline.from_pretrained(weights_dir=...)`, `load_corpus`, `build_sample_dataset`,
  `validate_dataset`, `check_split_disjoint`, `split_summary`, `write_dataset_csv`, `validate_inputs`, `recognize`,
  `structure_summary`, `evaluation_report`, `prior_baseline`, `evaluate_zero_shot`, `adapt` with
  `trainable_layers=0` and with `TRAINABLE_LAYERS` / `LEARNING_RATE`, `evaluate`, `recognize_adapted`,
  `save_artifact`, `from_artifact` with the parity assertion), the ceiling print (`MIN_IMAGE_SIDE`,
  `MAX_IMAGE_SIDE`, `MAX_DETECTIONS`, `NUM_QUERIES`, `D_MODEL`, `DECODER_LAYERS`, `PARAMETER_COUNT`), the six
  exports, the learner-facing statements (copied-head zero-shot, frozen and unfrozen policy, lowest validation loss, grid
  prior, untouched checkpoint, per-label AP, grid agreement, `sample-sanity`, no dispersion estimate, the
  checkpoint's heads never trained, capability exclusions, the corpus licence) and the gated-off BYOD default
  listed in the validator; forbidden patterns
  (credential-in-URL, any `git clone` / `github.com` / repository import on the primary path, a
  mutable `revision='main'`, direct `from transformers import` / `TableTransformerForObjectDetection`
  / `AutoImageProcessor` / `from huggingface_hub import` / `from safetensors` / `torch.optim` /
  `.backward(` / `last_hidden_state` / `pred_boxes` / `scipy` / `base64` / `pyarrow` / `pipe._model` use
  **outside the carried module cells**,
  `trust_remote_code=True`, `pickle.load`, `torch.load(`, `extractall(`);
- `STATUS.md`, `README.md` and `tutorials/README.md` agree on one release-status token and no
  document makes an unsupported release-grade, production-readiness or benchmark claim;
- `MODEL_CARD.md` front matter (`model_card_spec: "1.1"`), single H1, required heading order, and
  immutable provenance.

CI also installs the pinned CPU-only torch wheel plus `transformers`, `safetensors`, `numpy` and
`pillow`, runs `ruff check src tests tools`, `tools/build_notebook.py --check`, and the offline unit
suite (`tests/test_pipeline.py`, `tests/test_role_helpers.py`, `tests/test_adaptation.py`,
`tests/test_notebook_parity.py`; injected runner, synthetic tables, the embedded sample, no weights;
`tests/test_model_backed.py` skips without the staged snapshot). These are source/provenance and unit checks. They are **not** execution
evidence.

## Executor paths

| Path | Runtime | Role |
|---|---|---|
| Google Colab (supported user path) | Colab CPU runtime (CUDA used automatically when present; float32 either way) | The runtime the tutorial is written for; a clean top-to-bottom run here is promotion evidence |
| Kaggle CLI kernel or equivalent fresh container | Fresh CPU or GPU container, Python 3.12 image; the committed notebook executed verbatim in a fresh interpreter with a `google.colab` shim and **no repository checkout** (the notebook is standalone) | Reproducible clean-room executor of the same class; needed whenever the hosted kernel pre-imports a NumPy, Pillow or torch that differs from the `pyproject.toml` pins, because the tutorial's fail-closed stale-import guard correctly halts the in-kernel path after the pinned install |
| Local harness (pre-flight only) | Workstation, sequential cell executor with a `google.colab` shim, pre-staged pins, `CUDA_VISIBLE_DEVICES=-1` | Builder pre-flight to catch defects before spending cloud runs; **not** a supported runtime and **not** promotion evidence |

## Supported release verification procedure

Before changing the registry status from `Candidate` to `Release-grade`:

1. resolve the exact PR/commit head under review and confirm static CI is green;
2. open that exact notebook revision in a new CPU or CUDA runtime (Colab, or a fresh-container executor above) with
   **no repository checkout**, an empty Hugging Face cache, and no pre-staged files under the working-directory
   snapshot `weights/table-transformer-structure-v1.1-all/` (the standalone path writes the manifest itself and stages
   the missing file from the Hub; the 94 tables travel inside the notebook, so nothing else is fetched);
3. run the notebook top-to-bottom without editing implementation cells (form parameters at their defaults:
   `USE_BYOD = False`, `SPLIT_SEED = 42`, `HEAD_STEPS = 300`, `HEAD_LR = 1e-3`, `EPOCHS = 3`,
   `LEARNING_RATE = 1e-4`, `TRAINABLE_LAYERS = 2`);
4. verify that Section 1 reports `NOTEBOOK_SOURCE.repository_revision` equal to the revision recorded in
   `metadata.dimer.generated_from` and that the installed core package versions equal the inline `PINS`
   (= `pyproject.toml`): `torch==2.14.0`, `torchvision==0.29.0`, `transformers==5.20.2`, `huggingface-hub==1.32.0`,
   `safetensors==0.8.0`, `numpy==2.5.3`, `pillow==13.0.0` (an interpreter restart after the install is expected
   where the runtime's preinstalled torch, numpy or Pillow differ from the pins);
5. verify every default-path stage completes:
   - pinned runtime installed from the inline `PINS` with no GitHub access;
   - the four carried module cells execute (defining `TableTransformerStructurePipeline`, `verify_snapshot`,
     `stage_missing_files`, `validate_inputs`, `evaluation_report`, `structure_summary`, `box_iou`, `structure_metrics`,
     `prior_baseline`, `SAMPLE_RECORDS`, `SAMPLE_IMAGES_B64`, `load_corpus`, `build_sample_dataset`, `validate_dataset`,
     `check_split_disjoint`, `split_summary`, `split_dataset`, `load_byod_dataset`, `write_dataset_csv` and the
     ceilings) with no import of the repository package;
   - the inline manifest asserted against the module's constants, then `stage_missing_files(WEIGHTS_DIR,
     allow_download=True)` reporting `['model.safetensors']` (and any other absent entry) fetched from
     `microsoft/table-transformer-structure-recognition-v1.1-all` at the immutable revision, and `verify_snapshot`
     returning its dict (4 files); `from_pretrained(weights_dir=WEIGHTS_DIR)` loading from the verified directory;
   - Section 4: `load_corpus` decoding the 94 embedded tables after their 94 digest checks, and the seeded draw of
     10 / 7 / 29 whole papers into 21 / 23 / 50 test, validation and training tables (300 / 351 / 636 objects) with
     `check_split_disjoint` reporting no shared table and no shared paper, `split_summary` printed and the three
     dataset digests `d189a035…` / `20cf1d03…` / `4deb0f90…`; `outputs/…_train.csv` written; the four
     dataset refusal probes each raising `ValueError`;
   - Section 5: the ceilings (`MIN_IMAGE_SIDE` 16, `MAX_IMAGE_SIDE` 4096, `MAX_DETECTIONS` 125) and the contract
     (`NUM_QUERIES` 125, `D_MODEL` 256, `DECODER_LAYERS` 6, `PARAMETER_COUNT` 28,828,619) surfaced;
     `validate_inputs` writing `outputs/…_input_manifest.json` (verdict `accepted`, one recorded rejection finding
     from the out-of-range-threshold probe); `recognize` on one test table at `RECOGNITION_THRESHOLD` with the
     four sanity checks and `structure_summary`; `evaluation_report` against the table's reference boxes with
     verdict **`sample-sanity`** and one `box_iou` entry per reference label; the rendered preview displayed;
   - Section 6: the grid prior (≈ 38.7 % mAP@0.5) on the 21 test tables, `pipe.evaluate_zero_shot` on the
     untouched checkpoint (≈ 88.7 % mAP@0.5, ≈ 63.5 % mAP, grid agreement ≈ 85.7 %), then
     `pipe.adapt(..., trainable_layers=0)` scoring the checkpoint's own rows untouched (validation loss ≈ 0.771)
     and training the restricted heads for 300 steps (≈ 0.295; policy `frozen backbone, encoder and decoder +
     restricted heads`) and `pipe.evaluate` (≈ 85.2 % mAP@0.5, ≈ 71.5 % mAP) with per-image rows and the cell's
     assertion that the heads beat the prior;
   - Section 7: `pipe.adapt` printing epoch 0 (the copied rows, untrained) and epoch 1 (the heads) on validation, then 3
     epochs of the last two decoder layers (3,157,504 + 133,897 trainable of 28,828,619 parameters) with validation
     loss / mAP@0.5 / mAP / grid agreement each epoch (0.771 → 0.295 → 0.310 → 0.282 → 0.286 in the recorded run)
     and the selected policy `unfrozen last 2 decoder layers + restricted heads` (`best_epoch` 3);
   - Section 8: `pipe.evaluate` on the validation and test splits with the four-way comparison (prior, zero-shot,
     frozen policy, selected policy) per label and as class means, grid agreement, per-image rows and
     `outputs/…_evaluation_report.json` written (the cell asserts the selected model beats the prior — on the
     sample ≈ 86.8 % versus 38.7 % mAP@0.5; the deltas over the heads and the checkpoint are reported, not
     asserted);
   - Section 9: three test tables rendered with `recognize`, the heads-only structure (a fresh pipeline adapted
     with `trainable_layers=0`) and the selected model's `recognize_adapted` at 0.5, `outputs/…_preview.png`
     written; `pipe.save_artifact` writing `outputs/…_adapter/{adapter.safetensors, manifest.json}` (60 tensors,
     about 13.2 MB with two trained decoder layers — 8 tensors, about 0.5 MB when the heads or the untouched rows
     are selected; `policy` recorded) and `TableTransformerStructurePipeline.from_artifact` reloading it with
     identical (query, class) scores on three tables and an identical test mAP@0.5 (the cell asserts both);
     `outputs/…_result.json` written with `NOTEBOOK_SOURCE`, the model identity and licence, the snapshot block
     (`weight_format`, `weight_sha256`), the `corpus` block, the inference-contract items with the single-table
     report and implied grid, the comparison, the before/after rows, the artifact digest and policy, the reload
     parity, the runtime versions and device;
6. verify the exports exist and the interpretation section matches the observed path;
7. record the notebook Git blob id, commit, runtime (platform, Python, PyTorch, Transformers, device), the model identifier
   and immutable revision, whether the model cache and the weights directory were clean, outcome, produced outputs,
   the observed metrics and the selected policy (as observations, not a benchmark) and any warning or applicable
   `SHOULD` deviation in the tables below;
8. record no access tokens or other secrets.

A known-failing default path in the supported runtime blocks release (REL11).

## Manual clean-runtime evidence

| Notebook | Commit / notebook blob | Date (UTC) | Executor | Outcome |
|---|---|---|---|---|
| `table_transformer_structure_colab.ipynb` (`E2E`, `GUIDED`, spec 2.5) | `d9a12fa` / `629e15bc` | 2026-10-25 | Colab CLI sequential execution, fresh Colab Tesla T4 VM (`colab exec -f` on a fresh session; fresh VM, empty Hugging Face cache, no repository checkout) — not a browser `Run all`; no execution counts, order from `exec.log` | **PASSED in one pass, no restart, 0 errors** — 14/14 code cells, 412.8 s wall; default settings only; test mAP@0.5 checkpoint 0.8873 / frozen 0.863 / selected 0.8728; see Recorded executions; evidence in `docs/execution-evidence/2026-10-25-d9a12fa/` |
| `table_transformer_structure_colab.ipynb` (`E2E`) | `c88210b` / `dea5747f` | 2026-10-09 | Colab CLI 0.7.4 sequential execution, fresh Colab Tesla T4 (isolated `uv` CPython 3.12.12 environment, `cuda:0`) | **PASSED** — 14/14 code cells, 0 errors, no restart, 448.0 s; evidence `docs/execution-evidence/2026-10-09-c88210b/`; REL12 BYOD not exercised |
| `table_transformer_structure_colab.ipynb` (`E2E`) | `4c56fa0` / `4686cf7d` | 2026-09-19 | Kaggle Tesla T4 (`kurtvalcorza/dimer-nb2-table-transformer-structure` v2; image `torch 2.10.0+cu128` / `transformers 5.0.0` before the pinned install, `torch 2.14.0+cu130` / `transformers 4.57.6` after, Python 3.12.13, `cuda:0`) | **PASSED only after a manual restart** — 12/12 code cells ok (1 restart after install cell), so not a one-pass `Run all` and not promotion evidence (REL2/RUN10; review finding TTS-M1); 10 files, 116 MB staged from the Hub into a clean cache; comparison {map50: {grid_prior: 0.3868, zero_shot: 0.8873, frozen_policy: 0.863, selected_policy: 0.8728}, map75: {grid_prior: 0.2514, zero_shot: 0.7339, frozen_policy: 0.7616, selected_policy: 0.7675}, map: {grid_prior: 0.2621, zero_shot: 0.6352, frozen_policy: 0.7197, selected_policy: 0.7255}, mean_best_iou: {grid_prior: 0.5173, zero_shot: 0.8127, frozen_policy: 0.9112, selected_policy: 0.9081}, grid_exact_at_threshold: {grid_prior: 0.0476, zero_shot: 0.8571, frozen_policy: 0.8095, selected_policy: 0.7619}, ap50[table]: {grid_prior: 0.9184, zero_shot: 0.9365, frozen_policy: 1, selected_policy: 1}, recall_at_0.5[table]: {grid_prior: 0.9524, zero_shot: 0.9524, frozen_policy: 1, selected_policy: 1}, ap50[table column]: {grid_prior: 0.3525, zero_shot: 0.9998, frozen_policy: 1, selected_policy: 1}, recall_at_0.5[table column]: {grid_prior: 0.5048, zero_shot: 1, frozen_policy: 1, selected_policy: 1}, ap50[table row]: {grid_prior: 0.2761, zero_shot: 0.8647, frozen_policy: 0.8505, selected_policy: 0.872}, recall_at_0.5[table row]: {grid_prior: 0.4596, zero_shot: 0.8758, frozen_policy: 0.9006, selected_policy: 0.913}, ap50[table spanning cell]: {grid_prior: 0, zero_shot: 0.748, frozen_policy: 0.6016, selected_policy: 0.6191}, recall_at_0.5[table spanning cell]: {grid_prior: 0, zero_shot: 0.6154, frozen_policy: 0.5385, selected_policy: 0.5385}, loss: {frozen_policy: 0.5084, selected_policy: 0.5121}, delta_vs_frozen: {map50: 0.0097, map75: 0.0059, map: 0.0058}, delta_vs_zero_shot: {map50: -0.0145, map75: 0.0336, map: 0.0903}, selected_policy: unfrozen last 2 decoder layers + restricted heads}; reload parity {queries_identical: True, map50_in_memory: 0.8728, map50_reloaded: 0.8728, classes_identical: True}; run summary and executed notebook archived under `.agent/backups/kaggle-e2e-2026-09-19/out/dimer-nb2-table-transformer-structure/v2/evidence/` in the workspace |
| `table_transformer_structure_colab.ipynb` (`E2E`) | `5d70d67` / `39b2b5fc` | 2026-09-19 | Local pre-flight harness (Windows, CPython 3.12.10, CPU, `google.colab` shim, pins pre-installed) | PASS — pre-flight only, **not** promotion evidence |
| `table_transformer_structure_colab.ipynb` (`TASK-INFERENCE`, superseded) | `2f07026` / `fe2059b8bffa` | 2026-09-14 | Kaggle CPU (`kurtvalcorza/dimer-nb2-table-transformer-structure` v1) | PASSED — 8/8 code cells, 211.8 s, 10 files, 116 MB staged; evidence for the earlier inference-only notebook — not for the `E2E` blob |

## Recorded executions

Notebook identity is the Git blob id of `tutorials/table_transformer_structure_colab.ipynb` (verify with
`git rev-parse <commit>:tutorials/table_transformer_structure_colab.ipynb`). Wall times, when recorded,
are the sum of per-cell times reported by the executor and include installs and the model download;
they are measurements for the stated runtime, not general estimates.

| Date (UTC) | Commit / notebook blob | Executor | Path exercised | Wall | Outcome |
|---|---|---|---|---|---|
| 2026-12-11 05:40 | `7a64238` (branch `deps/transformers-5.20.2`) / `e1f3ea29` (transformers 5.20.2) | Colab CLI sequential execution, fresh Colab Tesla T4 (not a browser `Run all`) | default settings, no overrides | 477.4 s | **One pass, no restart, 0 errors**; 14/14 code cells; every printed result number equal to the 2026-11-03 run on transformers 4.57.6; [retained evidence](execution-evidence/2026-12-11-7a64238/) |
| 2026-11-03 11:58 | `f9ba382` / `e2092347` | Colab CLI sequential execution, fresh Colab Tesla T4 | default settings, no overrides | 451.0 s | **One pass, no restart, 0 errors**; 14/14 code cells; [retained evidence](execution-evidence/2026-11-03-f9ba382/) |
| 2026-11-03 12:09 | `f9ba382` / `e2092347` | Colab CLI sequential execution, fresh Colab Tesla T4 | scripted DAT20 refusal: `USE_BYOD` `False` → `True` and `BYOD_PATH` `''` → `'/etc'` | 91.3 s | **Refused as designed**: 8/8 code cells of the cut copy, one `Refused:` line, no traceback, earlier cells clean; [retained evidence](execution-evidence/2026-11-03-f9ba382/) |
| 2026-10-30 | `b71bab37d8753b66441cadc153258ade4cfb8d61` (PR #15 head) / `table_transformer_structure_colab.ipynb` blob `0b1f846218546a677b8f9c5510de42892edde6bc` (the current blob on 2026-10-30; history, REL14) | Google Colab CLI sequential execution (`colab exec -f`), fresh Colab Tesla T4 (session `suite-table-b71bab3-a28d`): every code cell run in order in one kernel; not a browser `Run all`, and the CLI records no execution counts, so order is evidenced by `exec.log` (cells 1–14 in order); kernel Python 3.13.16, isolated CPython 3.12.12 (47 locked packages, 54 s); the committed blob fetched at the 40-character SHA and Git-blob verified, input unchanged | Default path only, form fields at their defaults, no overrides | 423.9 s | **One pass, no restart, 0 errors**; 14/14 code cells; VM released (`stop_verified`); the executed notebook's SHA-256 equals `run_summary.json` `executed_sha256`. 4 of 4 snapshot files verified at `7587a7ef`, `cuda:0`; SciTSR-PD splits 50 / 23 / 21; four refusal probes rejected. Test (21 tables) mAP@0.5: grid prior 0.3868, checkpoint (zero-shot) 0.8873, frozen policy 0.863, selected policy 0.8728; mAP 0.2621 / 0.6352 / 0.7197 / 0.7255; grid exact at 0.5 0.0476 / 0.8571 / 0.8095 / 0.7619; selected policy `unfrozen last 2 decoder layers + restricted heads`, `best_epoch` 2. Reload parity: queries identical, mAP@0.5 0.872763 in memory and reloaded. The test figures equal the 2026-10-25 runs of `374d3b9e`. Evidence `docs/execution-evidence/2026-10-30-b71bab3/`: SHA-256 captured → committed: `table_transformer_structure_colab_b71bab3_colab-cli-t4_default.ipynb` `9b243a4d87b51f5ba33ef49aaecfcd8884e633e77df3adf606723925f47fa826` → unchanged (no local path); `table_transformer_structure_colab_b71bab3_colab-cli-t4_default_exec.log` `a95744886370395a7709f808a841097df0056e5b6618223ceede2f9aaebfe41b` → `aca2ad202a7ee61fbf6d6a64b5979853fb3d26a7412edb1f1215f5736b609f34` (2 local-path replacements); `table_transformer_structure_colab_b71bab3_colab-cli-t4_default_run_summary.json` `6244f0b60d57223701d5dc515c0db4f92bc2cfa234f304b82fe4cdb93dfbcb2a` → unchanged (no local path). Not exercised: an accepted BYOD input, optional switches off their defaults, and the form widgets |
| 2026-10-30 | same | same, fresh VM (session `suite-table-b71bab3-a28d`) | Scripted DAT20 refusal: `USE_BYOD = True`; `BYOD_PATH = '/etc'` (set by `--set` on a copy; the run copy differs from the blob in exactly those 2 source lines), and the run copy cut right after the refusing cell `table_transformer_structure-18`, dropping 20 cells (6 code cells), which reproduces `Run all` stopping at the first error | 89.8 s | **Refused as designed** — 8/8 code cells of the cut copy. The 7 earlier code cells completed without an error; the refusing cell printed exactly one `Refused:` line, with no traceback: `Refused: etc: BYOD folder must contain structure.csv; fix the input and run this cell again (the earlier results of this session were removed).`. The suite recorded the halting error as `IsolatedCellRefusal`. `verdict` `PASS`, input unchanged, VM released. Cut copy `run_copy.ipynb` SHA-256 `1e808e2de00be5a588b51cf455abc40b08439939cf04f5491fc8948a3cac8dfb` (Git blob `65dff1b8`), equal to the summary's `run_copy_sha256`. This run says nothing about the 20 cut cells, which did not run in it. Evidence `docs/execution-evidence/2026-10-30-b71bab3/`: SHA-256 captured → committed: `table_transformer_structure_colab_b71bab3_colab-cli-t4_refusal.ipynb` `04e794aa5fa4ef8b7333172cfb028fc21317dc057b0bf77a7e14953633a17f86` → unchanged (no local path); `table_transformer_structure_colab_b71bab3_colab-cli-t4_refusal_exec.log` `1375e7b6c124bf7eabf73c60b075cd9e0eb4a9892a26be6f99cfac81bd3cba67` → `fe1449022b5a0c93a9a9717b98eacf6b3462f78acc1d107b38ca20e816f6304f` (2 local-path replacements); `table_transformer_structure_colab_b71bab3_colab-cli-t4_refusal_run_summary.json` `be3b3e85442bcac77c3584104e4af53caff57ee2bdd11b7b1dd256841b78cb93` → unchanged (no local path); `table_transformer_structure_colab_b71bab3_colab-cli-t4_refusal_run_copy.ipynb` `1e808e2de00be5a588b51cf455abc40b08439939cf04f5491fc8948a3cac8dfb` → unchanged (no local path) |
| 2026-10-25 | `e11e293` / `fcd83d4d` (PR #14 head; prose kept true across runs, generated at `ab7e58e`; downloaded from GitHub at the PR head and blob-verified before the session) | Colab CLI sequential execution, fresh Colab Tesla T4, via the workspace `colab-cli-serial-test-suite`. Not a browser Run all; the CLI records no execution counts, so order is evidenced by its `Executing cell k/N` log (1/14–14/14) | Default sample path, no overrides, input unchanged | 413.7 s session wall | **PASSED — one pass, no restart, 0 errors, 14/14 code cells.** Isolated uv CPython 3.12.12 environment, 47 locked packages, 56 s. Validation loss 0.7705 (epoch 0, copied rows) → 0.2791 (heads) → 0.2762 → 0.3028 → 0.2842, `best_epoch` 2 (first unfreeze epoch), validation mAP@0.5 0.9213–0.9264 after epoch 0; heads 101.0 s, unfreeze ladder 111.2 s. Test mAP@0.5 grid prior 0.3868 / checkpoint 0.8873 / frozen 0.863 / selected 0.8728; AP@0.75 0.2514 / 0.7339 / 0.7616 / 0.7675; mAP 0.2621 / 0.6352 / 0.7197 / 0.7255; spanning-cell AP@0.5 0.748 → 0.6191, grid agreement 0.8571 → 0.7619, mean best IoU 0.8127 → 0.9081; reload parity exact (mAP@0.5 0.872763 in memory and reloaded); adapter 13,172,204 bytes. Prose check (confirming run, notebook not edited): every test, validation and parity figure the prose labels as agreed across the Colab T4 runs equals this run's output, the validation mAP@0.5 lies in the stated 0.921–0.926, and heads 101.0 s / ladder 111.2 s lie in the stated about 100–110 s / 110–120 s; the session wall 413.7 s (6.9 min) sits just under the stated "about 7 to 7.5 minutes" (as does the cited 412.8 s). Not exercised: BYOD on a hosted runtime. Evidence `docs/execution-evidence/2026-10-25-e11e293/table_transformer_structure_colab_e11e293_colab-cli-t4_default.ipynb` (sha256 `f950dd3a05cb52c1779958365b7b554394380b0b23e0f440c9125c149411b0fc`; table under [Current status](#current-status)). Status stays **Candidate** |
| 2026-10-25 | `d9a12fa` / `629e15bc` (PR #14 head) | Colab CLI sequential execution, fresh Colab Tesla T4 VM (`colab exec -f` on a fresh session; fresh VM, empty Hugging Face cache, no repository checkout) — not a browser `Run all`; no execution counts, order from `exec.log` | Default path, every form field at its default, no overrides; notebook bytes fetched at the full commit SHA `d9a12fac1685a24bc79c8d6021d3996bb0f02d90`, git blob SHA-1 `629e15bc7232d46a97d39ac0cf35967a8b757d77` checked, input unchanged; captured executed-notebook SHA-256 `d05fdd0f0b9a9a783a2a52ec34c99af5a11ce95b2ca4b17a565d72325d2e10bf` equals `run_summary.json` `executed_sha256` | 412.8 s | **PASSED in one pass, no restart, 0 errors** — 14/14 code cells (`exec.log`); snapshot `microsoft/table-transformer-structure-recognition-v1.1-all` @ `7587a7ef…`, 4 files verified, `cuda:0`; SciTSR-PD 94 tables / 46 papers, splits 50 / 23 / 21 by paper; four dataset refusals; probe table `test-000` `sample-sanity`, table IoU 0.93, rows 0.709–0.782, columns 0.773–0.97, implied grid 10 × 7; test mAP@0.5 / AP@0.75 / mAP: grid prior 0.3868 / 0.2514 / 0.2621 (grid agreement 0.0476), zero-shot checkpoint 0.8873 / 0.7339 / 0.6352 (spanning cells 0.748, grid agreement 0.8571), frozen policy 0.863 / 0.7616 / 0.7197 (spanning cells 0.6016, grid agreement 0.8095); validation loss 0.7705 (epoch 0, copied rows) → 0.2791 (heads) → 0.2762 / 0.3028 / 0.2842 (unfreeze), selected policy `unfrozen last 2 decoder layers + restricted heads`, `best_epoch` 2 (3,157,504 decoder + 133,897 head parameters of 28,828,619); selected 0.8728 / 0.7675 / 0.7255, mean best IoU 0.8127 → 0.9081, spanning cells 0.748 → 0.6191, grid agreement 0.8571 → 0.7619; `delta_vs_zero_shot` mAP@0.5 −0.0145, AP@0.75 +0.0336, mAP +0.0903. Not exercised: BYOD (REL12), the threshold activity and a browser `Run all` (REL2). Evidence in `docs/execution-evidence/2026-10-25-d9a12fa/` |
| 2026-10-09 | `c88210b` / `dea5747f` | Colab CLI 0.7.4 sequential execution (`colab exec -f`), fresh Colab Tesla T4; kernel Python 3.13.15, isolated `uv` CPython 3.12.12 environment from the 47-package hash lock (setup 62 s), `cuda:0` | Default sample path, one pass from a fresh runtime, no repository checkout (blob verified before execution); BYOD and Section 10 off | 448.0 s | **PASSED** — 14/14 code cells, 0 errors, no restart; split 50 / 23 / 21 tables (spanning cells 19 / 39 / 13); probe `sample-sanity`, implied grid 10 × 7; mAP@0.5 grid prior 0.3868 / checkpoint 0.8873 / frozen 0.8630 / selected 0.8728; AP@0.75 0.2514 / 0.7339 / 0.7616 / 0.7675; mAP 0.2621 / 0.6352 / 0.7197 / 0.7255; spanning-cell AP@0.5 0 / 0.748 / 0.6016 / 0.6191; grid agreement 0.0476 / 0.8571 / 0.8095 / 0.7619; selected `unfrozen last 2 decoder layers + restricted heads` at `best_epoch` 2 (adapt 120.6 s), `started_from` `pinned base`; reload parity exact (0.872763 both ways); evidence `docs/execution-evidence/2026-10-09-c88210b/` (executed notebook SHA-256 `7b83af6e5022…`). Optional journeys not exercised |
| 2026-09-19 | `4c56fa0` / `4686cf7d` | Kaggle Tesla T4 (`kurtvalcorza/dimer-nb2-table-transformer-structure` v2; image `torch 2.10.0+cu128` / `transformers 5.0.0` before the pinned install, `torch 2.14.0+cu130` / `transformers 4.57.6` after, Python 3.12.13, `cuda:0`) | Default sample path, `Run all` from a fresh interpreter with an empty Hugging Face cache and no repository checkout (blob SHA-1 verified against GitHub before execution) | 553.1 s | **PASSED only after a manual restart** — 12/12 code cells ok (1 restart after install cell), so not a one-pass `Run all` and not promotion evidence (REL2/RUN10; review finding TTS-M1); 10 files, 116 MB staged from the Hub into a clean cache; comparison {map50: {grid_prior: 0.3868, zero_shot: 0.8873, frozen_policy: 0.863, selected_policy: 0.8728}, map75: {grid_prior: 0.2514, zero_shot: 0.7339, frozen_policy: 0.7616, selected_policy: 0.7675}, map: {grid_prior: 0.2621, zero_shot: 0.6352, frozen_policy: 0.7197, selected_policy: 0.7255}, mean_best_iou: {grid_prior: 0.5173, zero_shot: 0.8127, frozen_policy: 0.9112, selected_policy: 0.9081}, grid_exact_at_threshold: {grid_prior: 0.0476, zero_shot: 0.8571, frozen_policy: 0.8095, selected_policy: 0.7619}, ap50[table]: {grid_prior: 0.9184, zero_shot: 0.9365, frozen_policy: 1, selected_policy: 1}, recall_at_0.5[table]: {grid_prior: 0.9524, zero_shot: 0.9524, frozen_policy: 1, selected_policy: 1}, ap50[table column]: {grid_prior: 0.3525, zero_shot: 0.9998, frozen_policy: 1, selected_policy: 1}, recall_at_0.5[table column]: {grid_prior: 0.5048, zero_shot: 1, frozen_policy: 1, selected_policy: 1}, ap50[table row]: {grid_prior: 0.2761, zero_shot: 0.8647, frozen_policy: 0.8505, selected_policy: 0.872}, recall_at_0.5[table row]: {grid_prior: 0.4596, zero_shot: 0.8758, frozen_policy: 0.9006, selected_policy: 0.913}, ap50[table spanning cell]: {grid_prior: 0, zero_shot: 0.748, frozen_policy: 0.6016, selected_policy: 0.6191}, recall_at_0.5[table spanning cell]: {grid_prior: 0, zero_shot: 0.6154, frozen_policy: 0.5385, selected_policy: 0.5385}, loss: {frozen_policy: 0.5084, selected_policy: 0.5121}, delta_vs_frozen: {map50: 0.0097, map75: 0.0059, map: 0.0058}, delta_vs_zero_shot: {map50: -0.0145, map75: 0.0336, map: 0.0903}, selected_policy: unfrozen last 2 decoder layers + restricted heads}; reload parity {queries_identical: True, map50_in_memory: 0.8728, map50_reloaded: 0.8728, classes_identical: True}; run summary and executed notebook archived under `.agent/backups/kaggle-e2e-2026-09-19/out/dimer-nb2-table-transformer-structure/v2/evidence/` in the workspace |
| 2026-09-19 | `5d70d67` / `39b2b5fc` | Local pre-flight harness (Windows, CPython 3.12.10, CPU float32, `torch 2.14.0+cu130` with `CUDA_VISIBLE_DEVICES=-1`, `transformers 4.57.6`) | Default sample path (install skipped, pins pre-installed → four carried modules → inline manifest assert → `stage_missing_files` fetched 0 of 4 entries because the snapshot was pre-staged → `verify_snapshot` 4 files → `from_pretrained` on CPU → `load_corpus` decoded the 94 embedded tables after their digest checks → 21 / 23 / 50 drawn by whole papers with `check_split_disjoint` clean, 300 / 351 / 636 objects, digests `4deb0f90…` / `20cf1d03…` / `d189a035…` → four dataset refusals → input manifest with the threshold refusal → `recognize` on `test-000` (SciTSR `1702.02925v1.7`, a 10 × 7 grid, 0.13 s) with all four sanity checks `True`, 19 objects at 0.5 including one `table column header`, implied grid 10 × 7 → `evaluation_report` **`sample-sanity`**, 18 `box_iou` entries (table 0.93, rows 0.71–0.78, columns 0.77–0.97) → grid prior → zero-shot → the zero-shot-vs-heads call (54.3 s) → the full ladder (84.3 s) → validation + test evaluation → before/after render + preview → adapter export → reload parity) | 212.9 s | **PASSED** — 12/12 code cells; grid prior mAP@0.5 0.3868 / mAP 0.2621 (grid agreement 0.0476); zero-shot 0.8873 / AP@0.75 0.7339 / mAP 0.6352 (columns 1.000, rows 0.865, spanning cells 0.748; grid agreement 0.857; mean best IoU 0.813); frozen policy 0.8525 / 0.7613 / 0.7148 (validation loss 0.2945 against 0.7705 for the copied rows; set loss 0.518); `adapt`: 133,897 head + 3,157,504 decoder-layer parameters of 28,828,619, validation loss 0.7705 (copied rows, untrained) → 0.2945 (heads) → 0.3104 → 0.2818 → 0.2860 with mAP@0.5 0.970 → 0.922 → 0.924 → 0.923 → 0.923, selected `unfrozen last 2 decoder layers + restricted heads` at `best_epoch` 3; **selected policy on the test split 0.8684 / 0.7748 / 0.7222 (Δ +0.016 mAP@0.5, +0.014 AP@0.75, +0.007 mAP vs the heads; −0.019 / +0.041 / +0.087 vs the checkpoint), grid agreement 0.762, mean best IoU 0.901**; three test tables' row and column counts matched the reference under every policy; adapter 13,172,204 B / 60 tensors, SHA-256 `baca5641…`; reload parity exact ((query, class) scores identical, mAP@0.5 0.868382 both ways); six exports written. Pre-flight; hosted clean-runtime run still required |
| 2026-09-14 | `2f07026` / `fe2059b8bffa` (`TASK-INFERENCE`, superseded) | Kaggle CPU (`kurtvalcorza/dimer-nb2-table-transformer-structure` v1) | Default sample path of the inference-only notebook: synthetic 730×350 crop, `stage_missing_files` fetching the four manifest entries from the Hub, `verify_snapshot`, `recognize` → 15 objects, `evaluation_report` `sample-sanity` with per-label `box_iou`, 5 exports | 211.8 s | **PASSED** — 8/8 code cells, 10 files, 116 MB staged; history only |
| 2026-09-13 | working tree of the initial build (blob `36e39919473b`, commit `0c5c4f4`; `TASK-INFERENCE`, superseded) | Local Windows-venv harness, Python 3.12, torch 2.14.0+cu130, transformers 4.57.6 | Default synthetic path, all 8 code cells | 20.3 s | PASS — pre-flight only; history |
| 2026-10-25 (18:55:33 UTC start) | `f3df400` / `374d3b9e` (PR #14 head; historical wording revision; final confirming run; fetched at the full SHA and blob-verified before the session) | Colab CLI sequential execution, fresh Colab Tesla T4, via the workspace `colab-cli-serial-test-suite`. Not a browser Run all; the CLI records no execution counts, so order is evidenced by its `Executing cell k/N` log | Default sample path, no overrides, input unchanged; captured executed-notebook SHA-256 `d4ad8ea7385bf6aed488ac2b07510c8010af67f5ec2f780fd0ec05c1ab02db0a` equals `run_summary.json` `executed_sha256` | 418.2 s session wall | **PASSED — one pass, no restart, 0 errors, 14/14 code cells.** Isolated uv CPython 3.12.12 environment, 47 locked packages. Validation loss 0.7705 (epoch 0, copied rows) → 0.2791 (heads) → 0.2762 → 0.3028 → 0.2842, `best_epoch` 2 (first unfreeze epoch), validation mAP@0.5 0.9695 at epoch 0 and 0.9213–0.9264 after; heads 102.4 s, unfreeze ladder 113.6 s. Test mAP@0.5 grid prior 0.3868 / checkpoint 0.8873 / frozen 0.863 / selected 0.8728; AP@0.75 0.2514 / 0.7339 / 0.7616 / 0.7675; mAP 0.2621 / 0.6352 / 0.7197 / 0.7255; grid agreement 0.0476 / 0.8571 / 0.8095 / 0.7619; spanning-cell AP@0.5 checkpoint 0.748, frozen 0.6016, selected 0.6191; reload parity exact (mAP@0.5 0.872763 in memory and reloaded); adapter 60 tensors, 13,172,204 bytes; experiment skipped (`RUN_EXPERIMENT = False`). Not exercised: BYOD on a hosted runtime (REL12), the optional `RUN_EXPERIMENT` unfreeze experiment, a browser Run all (REL2). Final confirming run under the 2026-10-26 historical-wording ruling (drift recorded under that revision). Evidence `docs/execution-evidence/2026-10-25-f3df400/` — SHA-256 captured → committed: `table_transformer_structure_colab_f3df400_colab-cli-t4_default.ipynb` `d4ad8ea7385bf6aed488ac2b07510c8010af67f5ec2f780fd0ec05c1ab02db0a` → unchanged (no local path); `exec.log` `c85a5d667765e3fa50fdba30cf5ed7b6828841a4ee3615605f63c5eb4fc1e5f5` → `38271348a453f4e9b17c5c5b5641a2d9300fe3cc4871cf0004e142f5096257ff` (2 local-path replacements); `run_summary.json` `f13827dc6ff7f81eb6c43469d2eab48161d0b4748c3a39269db38df2a71bc891` → unchanged (no local path) |

### REL14 hosted runs of blob `e2092347` (2026-11-03)

These 2 runs executed main `f9ba382eb011fa4d78dae60491570a490f0f2b9d` (`tutorials/table_transformer_structure_colab.ipynb` blob `e2092347abf3b1c922bc5b7c5a71778a8bd89eb4`) as Colab CLI sequential executions (`colab exec -f`) on fresh Colab Tesla T4 VMs (session `suite-table-f9ba382-a28d`), not a browser `Run all`. The Colab CLI version is not recorded in `exec.log` or `run_summary.json`. The saved notebooks have no execution counts; cell order is taken from `exec.log`. Each `run_summary.json` records the commit and notebook blob above, `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true and `stop_verified` true (the VM was released); the SHA-256 of each executed notebook equals the summary's `executed_sha256`. Local paths in the exec logs are redacted byte-wise to `<local-run-dir>`; the notebooks and summaries carried none.

Lines printed by the default run (quoted from the executed notebook):

```text
{'verified_files': 4, 'revision': '7587a7ef111d9dcbf8ac695f1376ab7014340a0c'}
{'delta_vs_frozen': {'map50': 0.0097, 'map75': 0.0059, 'map': 0.0058}}
{'delta_vs_zero_shot': {'map50': -0.0145, 'map75': 0.0336, 'map': 0.0903}}
{'reload_parity': {'queries_identical': True, 'map50_in_memory': 0.872763, 'map50_reloaded': 0.872763, 'classes_identical': True}, 'reloaded_policy': 'unfrozen last 2 decoder layers + restricted heads', 'reloaded_best_epoch': 2}
```

Apart from timings, run ids, process ids and the carried source revision, the printed output equals the 2026-10-30 default run of blob `0b1f8462` line for line.

**DAT20 refusal record (2026-11-03).** Overrides, set by `--set` on a copy of the blob: `USE_BYOD` `False` → `True` and `BYOD_PATH` `''` → `'/etc'` (the run copy differs from the blob in exactly those 2 source lines). The suite cut the run copy right after the refusing cell `table_transformer_structure-18`, dropping 20 cells (6 of them code cells), which reproduces `Run all` stopping at the first error; the cut copy is `run_copy.ipynb`, SHA-256 `9345e1a1247f77294ab85aa3f1f4e9875aa24375c40091c8a24ae466dd7905a9` (Git blob `6f3bbca3`), equal to the summary's `run_copy_sha256`. The 7 earlier code cells completed without an error. The refusing cell halted with `ename` `IsolatedCellRefusal` and printed exactly one `Refused:` line, with no traceback:

```text
Refused: etc: BYOD folder must contain structure.csv; fix the input and run this cell again (the earlier results of this session were removed).
```

This run says nothing about the 20 cut cells, which did not run in it.

| File (under `docs/execution-evidence/2026-11-03-f9ba382/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `table_transformer_structure_colab_f9ba382_colab-cli-t4_default.ipynb` | `6ff7d8c735a043322a42770b3998f97cc21e224b31194ef68aaaf93c24c6c25a` | `6ff7d8c735a043322a42770b3998f97cc21e224b31194ef68aaaf93c24c6c25a` (unchanged, no local path) |
| `table_transformer_structure_colab_f9ba382_colab-cli-t4_default_exec.log` | `341332abaf4c75d83c16e0627f5d94fdfdc54214966c06308b8d40b5be0e0e7a` | `dc7cfa383020f30b7d7b8d92c41df58df33eebb287dcd26d1dcaae816224d28b` (2 local-path replacements) |
| `table_transformer_structure_colab_f9ba382_colab-cli-t4_default_run_summary.json` | `ffab7c29da5083e0af277a973876980fd0b75888a2d3ef3a81b548812d2d30de` | `ffab7c29da5083e0af277a973876980fd0b75888a2d3ef3a81b548812d2d30de` (unchanged, no local path) |

| File (under `docs/execution-evidence/2026-11-03-f9ba382/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `table_transformer_structure_colab_f9ba382_colab-cli-t4_refusal.ipynb` | `2fca4e22c5db11153420a037a69b7d160acf1a5e9a1f39fde070f4aa42d999d0` | `2fca4e22c5db11153420a037a69b7d160acf1a5e9a1f39fde070f4aa42d999d0` (unchanged, no local path) |
| `table_transformer_structure_colab_f9ba382_colab-cli-t4_refusal_exec.log` | `4610f68a6c52aeffec0087c3ff81df418dd5df500b940bb6edc279f75a6af29a` | `79f84045e28a153f67948970ad6af99c8acfa3711a160fabbf423ed16232ae9d` (2 local-path replacements) |
| `table_transformer_structure_colab_f9ba382_colab-cli-t4_refusal_run_summary.json` | `0f766ea797bbfe2f93a71fad291f516159bb637674ef7fcffe22ef0ee8563435` | `0f766ea797bbfe2f93a71fad291f516159bb637674ef7fcffe22ef0ee8563435` (unchanged, no local path) |
| `table_transformer_structure_colab_f9ba382_colab-cli-t4_refusal_run_copy.ipynb` | `9345e1a1247f77294ab85aa3f1f4e9875aa24375c40091c8a24ae466dd7905a9` | `9345e1a1247f77294ab85aa3f1f4e9875aa24375c40091c8a24ae466dd7905a9` (unchanged, no local path) |

Not exercised by these runs: an accepted BYOD input (REL12), a browser `Run all` of the interactive journeys (REL2), and the workshop notebook `DIMER_Table_Intelligence_Workshop.ipynb` (blob `dc79d501`, which had no hosted run on that date; it ran on 2026-12-11, see the workshop section below).

### Hosted run of blob `e1f3ea29` (2026-12-11, transformers 5.20.2)

This run executed branch `deps/transformers-5.20.2` at `7a64238d187e3e04e41a147d267e6929e084aacc` (`tutorials/table_transformer_structure_colab.ipynb` blob `e1f3ea2910dd6b0bab5376d2f10255e9b5251c84`) with the Colab CLI (`colab exec -f`) on a fresh Colab Tesla T4 VM: CLI sequential execution, not a browser `Run all`. The Colab CLI version is not recorded in `exec.log` or `run_summary.json`, and the saved notebooks have no execution counts; cell order is taken from `exec.log`. Session `suite-table-7a64238-a28d`, started 2026-12-11 05:40:28 UTC, 477.4 s wall, 14/14 code cells, 0 errors, no restart, default settings. `run_summary.json` records `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true and `stop_verified` true (the VM was released); the SHA-256 of the executed notebook equals the summary's `executed_sha256`, and its code-cell sources equal the committed blob's. Local paths in the exec log are redacted byte-wise to `<local-run-dir>`.

Runtime: kernel Python 3.13.18; isolated CPython 3.12.12 environment with 60 locked packages, built in 54 s; `torch 2.14.0+cu130`, `transformers 5.20.2`, `cuda:0`; the four snapshot files fetched from the Hub and verified.

Lines printed by the run (quoted from the executed notebook):

```text
{'map50': {'grid_prior': 0.3868, 'zero_shot': 0.8873, 'frozen_policy': 0.863, 'selected_policy': 0.8728}}
{'map': {'grid_prior': 0.2621, 'zero_shot': 0.6352, 'frozen_policy': 0.7197, 'selected_policy': 0.7255}}
{'delta_vs_frozen': {'map50': 0.0097, 'map75': 0.0059, 'map': 0.0058}}
{'delta_vs_zero_shot': {'map50': -0.0145, 'map75': 0.0336, 'map': 0.0903}}
```

**Compared with the 2026-11-03 default run of blob `e2092347`** (`f9ba382`, transformers 4.57.6), line by line over the printed outputs: every printed result number is equal, and the two figures are byte-identical. The differences are timings, object addresses, run and process ids, the carried source revision, and the environment and version lines (the lock grew from 47 to 60 packages).

| File (under `docs/execution-evidence/2026-12-11-7a64238/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `table_transformer_structure_colab_7a64238_colab-cli-t4_default.ipynb` | `2b3450d0bd9b65cb7114388e957b8403c6953e4337526c3284c6e606962c6531` | `2b3450d0bd9b65cb7114388e957b8403c6953e4337526c3284c6e606962c6531` (unchanged, no local path) |
| `table_transformer_structure_colab_7a64238_colab-cli-t4_default_exec.log` | `cbc637ca6e885da9d9fbd3b08a905c42c53e66e638deeeffc606acc7c65e8748` | `09f62cea5ec738ff9e39a9cce401fcd389b07d86cb90b4115aa3c23a07341e57` (2 local-path replacements) |
| `table_transformer_structure_colab_7a64238_colab-cli-t4_default_run_summary.json` | `0a8a657e00be0da18fb105ed1b98dc7de624073b9d8069676a304f0f22df652e` | `0a8a657e00be0da18fb105ed1b98dc7de624073b9d8069676a304f0f22df652e` (unchanged, no local path) |

Only the default path ran on transformers 5.20.2. Not exercised for this blob: the scripted DAT20 refusal (last recorded on 2026-11-03 for blob `e2092347`), a hosted BYOD run (REL12), a browser `Run all` (REL2), the threshold activity and the optional `RUN_EXPERIMENT` unfreeze experiment; this run closes none of those gates.

## Current status

**Candidate (2026-12-11, transformers 5.20.2).** The current blob `e1f3ea29` (branch `deps/transformers-5.20.2` at `7a64238`, transformers 5.20.2) passed its default path on a hosted Colab T4 on 2026-12-11 (Colab CLI sequential execution, not a browser `Run all`; 14/14 code cells, one pass, no restart, 0 errors, VM released), and every printed result number equals the 2026-11-03 run on transformers 4.57.6. The scripted DAT20 refusal was not re-run for this blob (last recorded on 2026-11-03 for `e2092347`). The remaining gates are REL12 (a hosted BYOD run), REL2 (a browser `Run all`), the threshold activity and the optional `RUN_EXPERIMENT` unfreeze experiment. The workshop notebook `DIMER_Table_Intelligence_Workshop.ipynb` is at blob `c92ff6f8`, which passed its default path on a hosted Colab T4 on 2026-12-11 (30/30 code cells, 0 errors), so its hosted-run gate is closed for that blob on the default path; its REL12 and REL2 gates stay open. In a controlled comparison on that date the branch and `main` (blob `dc79d501`, transformers 4.57.6) printed the same workshop results to the last digit.

**Previous status (2026-11-03; history, REL14).** Blob `e2092347` (the current blob on 2026-11-03, history since the transformers 5.20.2 upgrade; `main` at `f9ba382`: the lock upgrades of PRs #16 and #18 (pillow 13) and PR #17, which narrowed the Section 4 BYOD catches to input errors only) passed on a hosted Colab T4 on 2026-11-03: its default path (14/14 code cells, one pass, no restart, 0 errors) and its scripted DAT20 refusal (`USE_BYOD=True;BYOD_PATH='/etc'`: exactly one `Refused:` line at cell `table_transformer_structure-18`, no traceback, earlier cells clean, VM released) (REL14 for that blob).

**DAT20 refusal display (2026-10-26; history, REL14).** Blob `0b1f8462` (code commit `3373d62`), which was the current blob on 2026-10-30 and is history now (REL14), shows a refused BYOD input as one `Refused: <file>: <reason>` line with no traceback, removes the earlier run's results from the session and this notebook's exports from `outputs/`, and stops Run all at that cell, while genuine failures keep their traceback (NOTEBOOK_SPEC DAT19/DAT20); on 2026-10-30 its default path (14/14 code cells, one pass, no restart, 0 errors) and its scripted DAT20 refusal (`USE_BYOD=True;BYOD_PATH='/etc'`: exactly one `Refused:` line at cell `table_transformer_structure-18`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI sequential execution, not a browser `Run all`; see "Recorded executions" in `docs/release-verification.md`), and the hosted runs of earlier blobs, including the run of `374d3b9e`, are history for it (REL14). The status below is history.

**Candidate (2026-10-26, historical wording; history, REL14).** The notebook `tutorials/table_transformer_structure_colab.ipynb` was then blob `374d3b9e90de6e93d1c08048f1e0b2a50ffda0c4` (code commit `79c6bc8`, regenerated in `02ad41c`; test line-wrap `29a3f5c`; markdown only, code cells unchanged). Following the 2026-10-26 ruling that run-derived numbers in the notebook are records, never expectations: the prerequisites give the recorded walls, heads and ladder times of all three Colab T4 runs (`dea5747f` 448.0 s / 109.4 s / 120.6 s; `629e15bc` 412.8 s / 100.4 s / 110.6 s; `fcd83d4d` 413.7 s / 101.0 s / 111.2 s) in place of "about 7 to 7.5 minutes" and the 100–110 s / 110–120 s spans (the `fcd83d4d` run's 413.7 s fell below the first); every "both recorded Colab T4 runs" label names all three runs (the `fcd83d4d` run printed every test, validation-curve, `best_epoch` and parity figure the other two printed); the header's unsourced "On CPU the whole path takes about 3 minutes of model time" now points to the CPU pre-flight's per-stage timings; the Section 10 sentence "No experiment run is recorded on a hosted runtime" (a run-status sentence) is removed; "every recorded run selected the same policy" adds that this can vary. Its hosted run: that exact blob (commit `f3df400`) ran in one pass with no restart and 0 errors on a fresh Colab Tesla T4 on 2026-10-25 (Colab CLI sequential execution, 14/14 code cells, 418.2 s; test mAP@0.5 checkpoint 0.8873 / frozen 0.863 / selected 0.8728; see its row under "Recorded executions"). The paths this blob's runs cover: the default path only. Remaining gates: REL12 (a hosted BYOD run) and REL2 (a browser `Run all`). The run of `fcd83d4d` and every earlier record below are kept as history (REL14).

Evidence files for the 2026-10-25 default run of blob `374d3b9e` (final confirming run), copied from the run directory and redacted byte-wise (local run paths replaced by `<local-run-dir>`, the Colab CLI install path by `<colab-cli-tool-dir>`; no JSON re-serialised; the executed notebook's captured hash equals `run_summary.json` `executed_sha256`):

| File (under `docs/execution-evidence/2026-10-25-f3df400/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `table_transformer_structure_colab_f3df400_colab-cli-t4_default.ipynb` | `d4ad8ea7385bf6aed488ac2b07510c8010af67f5ec2f780fd0ec05c1ab02db0a` | `d4ad8ea7385bf6aed488ac2b07510c8010af67f5ec2f780fd0ec05c1ab02db0a` (unchanged, no local path) |
| `exec.log` | `c85a5d667765e3fa50fdba30cf5ed7b6828841a4ee3615605f63c5eb4fc1e5f5` | `38271348a453f4e9b17c5c5b5641a2d9300fe3cc4871cf0004e142f5096257ff` (2 local-path replacements) |
| `run_summary.json` | `f13827dc6ff7f81eb6c43469d2eab48161d0b4748c3a39269db38df2a71bc891` | `f13827dc6ff7f81eb6c43469d2eab48161d0b4748c3a39269db38df2a71bc891` (unchanged, no local path) |

**Final confirming run: drift record (2026-10-26).** Under the 2026-10-26 ruling ("historical wording, then stop") the notebook prose is not changed again; a value this run printed that differs from the values the prose attributes to the named earlier runs is recorded here as drift, not fixed. Checked against this run's output: every test figure the prose gives for the three named runs (grid prior 38.68 %, checkpoint 88.73 % / 73.39 % / 63.52 %, frozen 86.30 % / 76.16 % / 71.97 %, selected 87.28 % / 76.75 % / 72.55 %, spanning cells and grid agreement), the validation-loss path 0.7705 → 0.2791 → 0.2762 → 0.3028 → 0.2842 with `best_epoch` 2, the validation mAP@0.5 0.970 then 0.921–0.926, and reload parity 0.8728 equal this run's output; the wall (418.2 s) lies between the named runs' 412.8 s and 448.0 s, and the heads (102.4 s) and ladder (113.6 s) lie between the named runs' values (100.4–109.4 s, 110.6–120.6 s) without equalling any of them; the CPU pre-flight and build-time comparisons are labelled as such and were not compared.

Drift: none — every run-derived value the prose quotes for the named runs was also printed by this run, or the prose labels it as another runtime's record.

Rule check: no expectation range, timing promise, run-status sentence or unlabelled run-derived number was found in the notebook prose.

**Previous (2026-10-25; history).** The previous notebook `tutorials/table_transformer_structure_colab.ipynb` is blob `fcd83d4d491dd720a8bc7b440623196f3407873d` (PR #14 head `e11e293`), regenerated from generator commit `ab7e58e` for the tier C prose-mismatch fix (markdown only, code cells unchanged). That exact blob completed one pass with no restart and 0 errors on a fresh Colab Tesla T4 on 2026-10-25 (Colab CLI sequential execution, 14/14 code cells, 413.7 s wall; test mAP@0.5 checkpoint 0.8873 / frozen 0.863 / selected 0.8728, mAP 0.6352 / 0.7197 / 0.7255 — the same test figures as both earlier Colab T4 runs; validation curve 0.7705 → 0.2791 → 0.2762 → 0.3028 → 0.2842, `best_epoch` 2; reload parity exact; first row under "Recorded executions"). Every number the revised prose quotes holds for this run; the only edge is the timing, where this run's 413.7 s sits just under the stated "about 7 to 7.5 minutes". This PR's runs cover the default path of this tutorial only (the workshop notebook below is tracked separately). Remaining gates: REL12 (a hosted BYOD run with one accepted and one refused input) and REL2 (a browser run of the interactive journeys). The 2026-10-25 run of the previous blob `629e15bc` (commit `d9a12fa`, 412.8 s; evidence in `docs/execution-evidence/2026-10-25-d9a12fa/`) is history (REL14), as are the runs of earlier blobs below.

Evidence files, redacted byte-wise (the local run directory became `<local-run-dir>`, the Colab CLI install path `<colab-cli-tool-dir>`; no JSON re-serialised):

| File (under `docs/execution-evidence/2026-10-25-e11e293/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `table_transformer_structure_colab_e11e293_colab-cli-t4_default.ipynb` | `f950dd3a05cb52c1779958365b7b554394380b0b23e0f440c9125c149411b0fc` | `f950dd3a05cb52c1779958365b7b554394380b0b23e0f440c9125c149411b0fc` (unchanged, no local path) |
| `exec.log` | `8a07656106ee39d2ff6efa2ff59d418346570054d30f6dfbee32dc834ec035a5` | `52f2425a71d238cfda23969946d9f29aef1985df305e6853a4e07c4505b7535f` (2 local-path replacements) |
| `run_summary.json` | `7d9efc700c1e1c504141abb89d0aa062ec18b82b6c88fd70dbf99951066609b2` | `7d9efc700c1e1c504141abb89d0aa062ec18b82b6c88fd70dbf99951066609b2` (unchanged, no local path) |

Evidence files for the 2026-10-25 default run of blob `629e15bc`, copied from the run directory and redacted byte-wise (local run paths replaced by `<local-run-dir>`, the Colab CLI install path by `<colab-cli-tool-dir>`; no JSON re-serialised; the executed notebook's captured hash equals `run_summary.json` `executed_sha256`):

| File (under `docs/execution-evidence/2026-10-25-d9a12fa/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `table_transformer_structure_colab_d9a12fa_colab-cli-t4_default.ipynb` | `d05fdd0f0b9a9a783a2a52ec34c99af5a11ce95b2ca4b17a565d72325d2e10bf` | `d05fdd0f0b9a9a783a2a52ec34c99af5a11ce95b2ca4b17a565d72325d2e10bf` (unchanged, no local path) |
| `exec.log` | `124761abbc72a3979f51393ceb343ef28ba48662b9d70f886079548a3342c536` | `8ea154730ca6380a9fb9cf8cd413b4259f12fa05250434dbfb324907db4ba6cf` (2 local-path replacements) |
| `run_summary.json` | `580a9c79d092d2df4562c8d86c977efc038c5b35d40617864aa1a9c55ac800ec` | `580a9c79d092d2df4562c8d86c977efc038c5b35d40617864aa1a9c55ac800ec` (unchanged, no local path) |

**Prose check (2026-10-25, not fixed in this evidence commit).** The notebook prose was compared number by number with what this run printed. These quoted figures differ from this run's output (the notebook is unchanged here; a later generator change can re-quote them):

- Interpretation and limits: 'the validation loss … preferred the trained heads to the copied checkpoint rows by a wide margin (0.295 vs 0.771)', in a paragraph attributed to the Colab T4 run of `dea5747f`; 0.295 is the local CPU pre-flight's value (0.2945), and this run printed 0.2791 (epoch 1, heads) against 0.7705 (epoch 0, copied rows).
- Section 8 worked answers: the local CPU pre-flight's unfreeze losses 0.310 → 0.282 → 0.286 with the second unfreeze epoch (`best_epoch` 3) kept (labelled as the pre-flight); this run printed 0.2762 → 0.3028 → 0.2842 and kept the first unfreeze epoch (`best_epoch` 2). Its test figures (mAP@0.5 0.8728, AP@0.75 0.7675, mAP 0.7255) equal the quoted `dea5747f` run.


**Candidate.** The 2026-09-19 Kaggle T4 run of `4c56fa0` / blob `4686cf7d` needed a manual restart after the install cell, so it is not a one-pass `Run all` and not promotion evidence (review finding TTS-M1), so the Release-grade label that rested on it is withdrawn. For the 2026-10-05 review-fix revision, the previous blob `dea5747fafbe` (commit `c88210b`) completed one pass with no restart and 0 errors on a fresh Colab Tesla T4 on 2026-10-09 (Colab CLI sequential execution, 14/14 code cells, 448.0 s; isolated `uv` environment, 47 locked packages; test mAP@0.5 checkpoint 0.8873 / frozen 0.8630 / selected 0.8728, mAP 0.6352 / 0.7197 / 0.7255; reload parity exact). The REL12 BYOD journeys have not been run on a hosted runtime; until they are, the status stays Candidate. Any later change to the carried modules or to the notebook produces a new blob that needs its own recorded run.

## Supplemental table intelligence notebook — `tutorials/DIMER_Table_Intelligence_Workshop.ipynb`

This entry applies only to the supplemental workshop notebook, not the primary tutorial executions above.

### Maintainer-supplied successful Colab run — 2026-09-26

The maintainer supplied the [executed notebook](execution-evidence/2026-09-26/DIMER_Table_Intelligence_Workshop.ipynb) and authorized merging PR #8 (merge commit `f1886fe`). The file is archived byte-for-byte, SHA-256 `c8fed54721db86a76bb3f591fcf37de4f05bd6fc7866756d63cc7502cda16dd5`. All 29 code cells have execution counts, 49 saved outputs and zero saved errors. Code-cell sources match commit `50446bee9a233d0c93b88567bbaa9af002c5ebc0`, tutorial blob `3b570ea3f4bd116a51baccbbb4d28cf000638bd6`, apart from Colab-inserted `# @title` lines. Later commits on `main` that touch the notebook (`a7cf06b` (AI Use Disclosure)) change only markdown cells; its code cells are identical to the executed revision. This evidence commit does not change tutorial code.

Scope: Default path: 10 canonical tables and 50 questions through Table Transformer detection, Table Transformer structure recognition, grid reconstruction and TAPAS question answering. BYOD was not exercised.

Saved runtime: Python 3.13.15, torch 2.14.0+cu130, Transformers 4.57.6, timm 1.0.30, datasets 4.1.1, NumPy 2.1.3 (preloaded by the host kernel, retained), CUDA Tesla T4. Execution reaches the final completion summary. The separate exported files were not supplied, so their bytes/digests were not independently inspected. Saved counts run sequentially from 1 to 29; runtime freshness and absence of manual restarts/reruns are not independently established by the artifact.

Results (sample-sanity measures on the built-in data, not general model rankings): Detection AP50 0.900, hit@0.50 0.900, mean IoU 0.778; exact structure grids 10/10 on gold crops and 9/10 on detected crops; valid reconstructed tables 10/10 (gold) and 8/10 (detected); TAPAS denotation accuracy 0.800 on gold tables, 0.800 structure-only and 0.600 end to end.

Status remains **Candidate**. Merge approval and this successful default-path run do not close the optional-path (FULL/BYOD) or REL12 qualification gates, and `metadata.dimer.clean_runtime_evidence` in the notebook stays `pending` as authored (editing it would change the verified blob).

### Correction after the 2026-10-02 notebook review (TBL-M1)

The 2026-09-26 run's "exact structure grids … 9/10 on detected crops" counted the page with no detection (`1108.4723v1.4`, `det_crop_pred_shape [0, 0]`) as an exact grid, because an empty prediction matched an empty set of reference boxes. Its saved per-table output shows 8 exact grids among the 9 detected crops (`1611.09238v1.1` gained a column). Under the corrected scoring in revision `0.2.0-candidate` that run would read **8/10** exact detected-crop grids; no other recorded number changes. The fix changes notebook code, so the 2026-09-26 run is not evidence for `0.2.0-candidate`: a new hosted run on the fix head is required, covering the default path, the threshold activity rerun after `Run all`, and BYOD with one valid folder and one rejected input (REL12). See [`reviews/2026-10-02-notebook-review/`](reviews/2026-10-02-notebook-review/DIMER_Table_Intelligence_Workshop_Review.md).

### 2026-10-03 uv isolated environment (revision 0.3.0-candidate)

Applies only to `DIMER_Table_Intelligence_Workshop.ipynb`: notebook blob `52b465d4a3b842b85a75136a0dde014be69e5234` (revision 0.2.0-candidate, branch head `a043211`) → `179d8620f0ed0607585a3ecf43dcd99787282575` (revision 0.3.0-candidate).

- **Change.** The in-kernel `pip install` and its "Restart session, then Run all" guard are removed. The notebook carries `tools/table_intelligence_workshop.py` (every stage; the former cell code moved unchanged apart from call-time defaults and state carried between stage processes) and `tools/table-intelligence-workshop-requirements.lock` (`uv pip compile --generate-hashes` for CPython 3.12 on `x86_64-manylinux_2_28`) in carrier cell `uvcarrier`, written by `tools/build_table_intelligence_workshop.py` in pieces of at most 1,000 characters (longest notebook line 1,183 characters). The runtime cell verifies a pinned uv 0.12.15 wheel by size and SHA-256, builds a CPython 3.12.12 venv (`--managed-python`) and installs with `--require-hashes --only-binary :all:`; every stage runs as a separate process with that venv's interpreter, `MPLBACKEND=Agg`, and `PYTHONPATH`/`PYTHONHOME`/`PYTHONSTARTUP`/HF tokens dropped. The kernel only displays the stage functions and what each stage prints. A warm runtime reuses the venv when its recorded lock hash matches.
- **Pins.** Unchanged: torch 2.14.0, torchvision 0.29.0, torchaudio 2.11.0, transformers 4.57.6, timm 1.0.30, safetensors 0.8.0, numpy 2.5.3, pillow 11.3.0, huggingface-hub 0.36.2, datasets 4.1.1, pyarrow 25.0.1, pandas 2.2.3. Every package resolves to a cp312 manylinux or pure-Python wheel; no sdist.
- **User-visible.** Linux x86_64 only (Google Colab, Kaggle, Linux Jupyter); Windows and macOS kernels are refused. No restart. No metric, split, seed, model or output file changes.
- **Local verification (not clean-runtime evidence).** A CPU harness on Windows executed all 30 code cells in order with the real pinned model snapshots and SciTSR-PD shards. Stand-ins: the platform check was patched, and a local venv with the lock's direct pins (CPU builds of torch 2.14.0 / torchvision 0.29.0) replaced the uv venv. The environment stage checked a lock listing that venv's versions. The default path reproduced the 2026-09-26 Colab values with the TBL-M1 correction: the same 10 canonical tables; detection AP50 0.900, hit@0.50 0.900, mean IoU 0.778; exact grids 10/10 gold-crop and **8/10** detected-crop (`1108.4723v1.4` detection miss, `1611.09238v1.1` one extra column); valid reconstructions 10/10 and 8/10; TAPAS denotation 0.800 / 0.800 / 0.600 (40 / 40 / 30 of 50). `pytest` 88 passed / 1 skipped before, 107 passed / 1 skipped after.
- **Hosted default-path run: passed; optional paths pending.** The hosted Colab T4 run of this blob passed on the default path, including the uv bootstrap and the hash-locked install (see [Colab CLI execution of revision 0.3.0-candidate — 2026-10-03](#colab-cli-execution-of-revision-030-candidate--2026-10-03)). Still pending: the threshold activity rerun after `Run all`, and BYOD with one valid folder and one rejected input (REL12). Status remains **Candidate**.

### Colab CLI execution of revision 0.3.0-candidate — 2026-10-03

- **Evidence.** [`execution-evidence/2026-10-03/DIMER_Table_Intelligence_Workshop_4e19c6e_colab-cli-t4.ipynb`](execution-evidence/2026-10-03/DIMER_Table_Intelligence_Workshop_4e19c6e_colab-cli-t4.ipynb), archived byte-for-byte, SHA-256 `fd4eb32fb123086ad8adb5c4a019ec5e640c7418ce153244d82e326fbe15ebe6`.
- **Revision.** Branch head `4e19c6ec1d83a48ae07d53a1fd45516fbf3317c5`, notebook blob `179d8620f0ed0607585a3ecf43dcd99787282575` (0.3.0-candidate), downloaded from GitHub at the PR head and blob-verified before the session.
- **Executor.** Google Colab CLI 0.7.4 on a fresh Colab Tesla T4 session via the workspace `colab-cli-serial-test-suite` (`colab new --gpu T4`, `colab exec -f`, `colab stop`). Code cells ran in order in one kernel; this is not a browser Run all, and the CLI records no execution counts, so order is evidenced by its `Executing cell k/N` log (1/30 … 30/30, sequential and complete). Session stopped after the run.
- **Path exercised.** Default path only: 10 canonical tables, 50 questions. The threshold activity ran once inside the run (validation exact grids 23/23 at 0.50, 20/23 at 0.95, 3 tables changed), but the rerun after `Run all` was not run; BYOD was not run (`BYOD disabled on canonical Run all path.`).
- **Environment.** The uv bootstrap succeeded on the hosted runtime: carried stage file and hash lock verified; an isolated CPython 3.12.12 venv at `/content/work/env` was built and the hashed lock installed (`lock_pins_checked` 66) with `torch 2.14.0+cu130`, `torchvision 0.29.0+cu130`, `transformers 4.57.6`, `timm 1.0.30`, `datasets 4.1.1`, `numpy 2.5.3` (from the hash lock), `pandas 2.2.3`, `pillow 11.3.0`, `cuda:0` Tesla T4. No restart. The saved outputs carry no per-cell timings; the venv build and install fall inside the 226.0 s wall time of the whole run.
- **Outcome.** **PASSED** — 30/30 code cells, no errors; 226.0 s wall.
- **Results.** Same 10 canonical tables as the 2026-09-26 run, in the same order; split 21 / 23 / 50 tables (10 / 7 / 29 papers); carrier geometry SHA-256 `d6d524c3…`. Detection AP50 0.900, hit@0.50 0.900, mean IoU 0.778; exact grids 10/10 gold-crop and **8/10** detected-crop (`1108.4723v1.4` detection miss, `1611.09238v1.1` predicted 4 × 6 against 4 × 5); valid reconstructions 10/10 and 8/10; TAPAS denotation 0.800 / 0.800 / 0.600 (40 / 40 / 30 of 50).
- **Comparison with the 2026-09-26 run.** Every recorded value is equal, including the per-table rows, the threshold activity and the gold/detected mean row and column IoU, except the detected-crop exact-grid count: 9/10 there, **8/10** here. The difference is the TBL-M1 grading fix (a detection miss no longer counts as an exact grid), not a model change; the 2026-09-26 run reads 8/10 under the corrected scoring, as stated above. Mean detection latency differs (0.057 s here against 0.091 s per page), as expected between sessions.
- **Boundary.** Saved outputs were inspected; the journeys not exercised (threshold activity rerun after `Run all`, BYOD/REL12) remain open. Status remains **Candidate**; `metadata.dimer.clean_runtime_evidence` is unchanged.

### 2026-10-15 review fixes (revision 0.4.0-candidate)

Applies only to the table intelligence notebook: blob `179d8620f0ed0607585a3ecf43dcd99787282575` (`tutorials/DIMER_Table_Intelligence_Workshop.ipynb`, 0.3.0-candidate, `main` at `049aeeb`) → the same path (0.4.0-candidate). It fixes the 2026-10-14 notebook review of that blob (prefix TBL2; the review report is kept with the maintainer's review records, outside this repository).

- **Title (TBL2-S1).** The title and the terminal summary header use *notebook* for the artifact and keep *workshop* for the event (GDL15). The file name is kept: KND2 makes the `_Workshop` kind word in a file name an identifier, and `metadata.dimer.notebook_kind` is `WORKSHOP`.
- **Loss attribution (TBL2-M1).** The waterfall's reading rule no longer says that the largest step in the table counts locates the loss. The waterfall stage compares each path with the one before it, question by question, adds a `loss_attribution` block to `waterfall.json` and the printed waterfall, and prints a per-question trace (display only). The §24 sample answer and the conclusion template use it.
- **BYOD refusal (TBL2-m1, DAT20).** Earlier BYOD outputs are removed before validation; every refused row is collected and reported in one message with the way to recover, without a traceback (stage exit code 3, which `run_stage` does not raise). Crashes and integrity errors still raise.
- **Other fixes.** The TAPAS tokenizer's pandas `FutureWarning` is filtered (m2); `mean_best_iou_detected` and `detected_pages` are reported next to the existing `mean_best_iou`, whose scope (a miss counts as IoU 0) is stated (m3); the checkpoints' training data and the unchecked pretraining overlap are stated (m4, DAT9); the reference-geometry lineage is in §7 (m5, DOC22); the activity sample answer and the troubleshooting table assert only recorded outcomes (m6); the crop trace prints the clipped box (m7); spec 2.5 is declared (m8); a use notice and a References section are added (m9); the detection stage prints the best sub-threshold score of a missed page (S2).
- **Default path.** No metric, split, seed, threshold, model or existing output value changes; additions are new keys (`loss_attribution`, `detected_pages`, `mean_best_iou_detected`, `detected_crop_frame_clipped`, the sub-threshold score) and new printed lines.
- **Verification (not clean-runtime evidence).** Static and CPU checks only: generator parity, the release-asset validator, ruff and pytest on Windows with CI's dependencies; the review's acceptance checks pass on the new blob; the BYOD refusal was reproduced before and after with the notebook's own `run_stage` and the carried stage file, model loaders stubbed. No hosted run of this revision exists yet.
- **Still needed before promotion.** A hosted `Run all` of this revision (REL14), the threshold activity rerun after `Run all`, and a hosted BYOD run with one accepted folder and one refused input (REL12). Status remains **Candidate**; `metadata.dimer.clean_runtime_evidence` is unchanged (`pending`).

### 2026-10-15 peer-review follow-up (still revision 0.4.0-candidate)

A second commit on the same branch answers a peer review of the fixes. Scoring change: **the headline denotation is now the pipeline's one final answer, built from the selected cells and the operator TAPAS predicted** (cell strings for `NONE`, otherwise the computed number). Before, a lookup was scored on the selected cell strings even when TAPAS attached an operator. A lookup answered with an operator now counts as correct only when that number equals the gold cell's value. Selected-cell agreement (`lookups_with_matching_cells`) and `coordinate_accuracy` are separate diagnostics.

- **Effect on the numbers (local CPU run, not hosted evidence).** A local CPU run on Windows with the real pinned models and data (the lock's direct pins, CPU torch) ran the stages from `models` to `checkpoint`. The 0.3.0 stage file gave 40 / 40 / 30 correct, equal to the hosted 2026-10-03 run. The new stage file gives 40 / 40 / 30 with per-question correctness identical on every path. On the gold table 19 of the 20 lookups were answered as `SUM` over the selected cells; 18 of them select one cell whose value is the gold value, and the remaining lookup is wrong under both rules (two cells selected). Under a stricter rule that required `NONE` for a lookup, those 18 would have been wrong. The final-answer value rule was chosen and is stated in §22.
- **Question-level attribution, now backed by records.** The same CPU run printed the trace: 10 questions wrong on the gold table stay wrong on both other paths; gold → structure-only lost 0 and gained 0; structure-only → end-to-end lost 10 (5 `detection_miss` on `1108.4723v1.4`, 5 `header_or_limit_invalid` on `1611.09238v1.1`) and gained 0. All 10 gold-crop reconstructions equal their gold tables; 8 of 10 detected-crop reconstructions do.
- **Other changes.** The gold-table path is described as a reference diagnostic, not a ceiling. `loss_attribution` reports gross losses and gains and `net_correct_change`, with `net_correct_change_vs_gold` replacing `lost_vs_gold_table`, and the trace shows each question's three states and transitions. Detection adds `selected_iou` / `selected_hit50` and labels AP as threshold-filtered. The sub-threshold diagnostic prints score and IoU; on the CPU run `1108.4723v1.4` had a best rejected box at score 0.745 with IoU 0.716. Structure rows export `reference_rows_retained` / `reference_columns_retained`. Reconstruction exports `headers_valid` (renamed from `header_exact`), `headers_equal_gold`, `table_equals_gold` and `text_cells_outside_crop`. Text visibility is `center-in-crop`; the CPU run found 0 cells outside any crop, so the policy changes no number. The QA cell prints accuracy by operator and per table, and the number of papers (6). `provenance.json` declares spec 2.5, the revision and the crop padding. The 0.90 detection threshold is described as a fixed demonstration operating point.
- **Still needed.** A hosted run of the new blob; the CPU run is not hosted evidence.

### 2026-10-15 co-primary scoring rules (owner decision, still revision 0.4.0-candidate)

Kurt's decision: the value-equality rule and the strict-operator rule are **co-primary**, reported side by side, and neither is the headline. The value-equality rule (`value_correct`) is the final-answer value rule above. The strict-operator rule (`strict_correct`) counts a lookup only when TAPAS predicted `NONE`, and counts an aggregation question only when the predicted operator equals the gold operator and the value matches. Both appear in the QA cell, the per-operator and per-table breakdown, `waterfall.json` (`qa.<path>_<rule>_correct` / `_accuracy`, and `loss_attribution.value` / `.strict`), the per-question trace, the terminal summary, `qa_predictions.csv` (`value_correct`, `strict_correct`, with `predicted_aggregation` kept) and the conclusion template. The QA keys `*_correct` and `*_denotation_accuracy` and the CSV column `denotation_correct` are replaced by these names.

Local CPU run on 2026-10-15 (real pinned models and data; not hosted evidence), QA and waterfall stages re-run with this stage file:

| Path | Value-equality | Strict-operator |
|---|---|---|
| Gold table | 40 / 50 | 22 / 50 |
| Structure-only | 40 / 50 | 22 / 50 |
| End-to-end | 30 / 50 | 16 / 50 |

The gap comes from lookups: TAPAS answered 19 of the 20 gold-table lookups with `SUM` over the selected cells. Lookup accuracy is 19/20 under the value rule and 1/20 under the strict rule; every aggregation question right by value also used the gold operator. Under the strict rule, structure-only → end-to-end lost 6 and gained 0, and gold → structure-only lost 0 and gained 0.


### Hosted runs of blob `c92ff6f8` (transformers 5.20.2) and of `main`'s blob `dc79d501` — 2026-12-11

- **Current blob.** Branch `deps/transformers-5.20.2` at `7a64238d187e3e04e41a147d267e6929e084aacc`, notebook blob `c92ff6f86991eafd3e59a1ccc068947bd0f21b25`, executed with the Colab CLI (`colab exec -f`) on a fresh Colab Tesla T4 VM: CLI sequential execution, not a browser `Run all`. The Colab CLI version is not recorded in `exec.log` or `run_summary.json`, and the saved notebooks have no execution counts; cell order is taken from `exec.log`. Session `suite-table-7a64238-c181`, started 2026-12-11 05:48:27 UTC, 234.4 s wall.
- **Outcome.** **PASSED** — 30/30 code cells, 0 errors, no restart. `run_summary.json` records `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true and `stop_verified` true (the VM was released); the SHA-256 of the executed notebook equals the summary's `executed_sha256`, and its code-cell sources equal the committed blob's. Local paths in the exec log are redacted byte-wise to `<local-run-dir>`.
- **Path exercised.** Default path only: 10 canonical tables, 50 questions. The threshold activity ran once inside the run; its rerun after `Run all` and BYOD were not run.
- **Environment.** Isolated CPython 3.12.12 venv, `lock_pins_checked` 82, `torch 2.14.0+cu130`, `transformers 5.20.2`, `timm 1.0.30`, `datasets 4.1.1`, `numpy 2.5.3`, `pandas 2.2.3`, `pillow 13.0.0`, `cuda:0` Tesla T4.
- **Results.** Detection AP50 0.900, hit@0.50 0.900 (9/10 pages detected; `1108.4723v1.4` missed, best rejected box score 0.7448, IoU 0.7162), mean IoU 0.778 (0.865 over the 9 detected pages); exact grids 10/10 gold-crop and 8/10 detected-crop. Threshold activity on validation: exact grids 23/23 at 0.50, 20/23 at 0.95, 3 tables changed. TAPAS value-equality 40 / 40 / 30 and strict-operator 22 / 22 / 16 of 50 (gold table / structure-only / end-to-end), the same counts as on 2026-10-24.

| File (under `docs/execution-evidence/2026-12-11-7a64238/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `DIMER_Table_Intelligence_Workshop_7a64238_colab-cli-t4_default.ipynb` | `176eb5d9860d817def9f8875e88dbfd4195b2234231f5f4da60973b5b532d0ca` | `176eb5d9860d817def9f8875e88dbfd4195b2234231f5f4da60973b5b532d0ca` (unchanged, no local path) |
| `DIMER_Table_Intelligence_Workshop_7a64238_colab-cli-t4_default_exec.log` | `0a993e4b7274e614efae4977169e4fb8a3f089f528d9ce326ed6d67f9fa14efe` | `b940deb0b16f4af7ae5d396a02ed680f52261d0dd8407e345276f9a77ece91ff` (2 local-path replacements) |
| `DIMER_Table_Intelligence_Workshop_7a64238_colab-cli-t4_default_run_summary.json` | `e7477b188acf6e243726913d6777158b2d9351b9bee6f3fe242b033b3e26a55b` | `e7477b188acf6e243726913d6777158b2d9351b9bee6f3fe242b033b3e26a55b` (unchanged, no local path) |

**Controlled comparison with `main` (transformers 4.57.6).** To separate the upgrade from everything else that changed since 2026-10-24, `main` at `1022601b593a7c01c484db9a8c5e2b8b9b8f7fc8` (blob `dc79d501a85c502268fffc638be9ccfc051e80e5`, transformers 4.57.6) and the branch at `7a64238` (blob `c92ff6f8`, transformers 5.20.2), both on pillow 13.0.0, ran twice each on 2026-12-11, each on a fresh Colab Tesla T4 VM and the default path. All four passed (30/30 code cells, 0 errors).

| Run | Blob | Start (UTC) | Wall | Executed notebook SHA-256 |
|---|---|---|---|---|
| `main`, first | `dc79d501` | 07:12:07 | 255.1 s | `8e6903257151991c9b1f7e9ff7049068fd23f4a0b2a747e16482b0b7cfa46a16` (committed, below) |
| branch, first | `c92ff6f8` | 07:16:25 | 248.6 s | `e9c0eaf82fa64732557bd09bdcbf77ccfba7db1e8e6bdec34550bd52673e75a3` (not committed) |
| `main`, second | `dc79d501` | 07:20:51 | 267.3 s | `8f7b899de83494e5a4fe1d6fa6bde7300153b025db828b0f7f608b70647083e9` (not committed) |
| branch, second | `c92ff6f8` | 07:25:23 | 258.1 s | `d4190dce46ea80753b3496ad56ce39d320e1e42647629dc304e432e293606ebf` (not committed) |

- **Branch and `main` agree to the last digit.** Every printed result is equal, including every detection IoU and every rendered results table. What differs: timings and detection latency, the version line, the two data-file lines (the same SHA-256 digests with a different path form), a load report and one deprecation notice, and the two displayed source listings of the model loaders, whose code this branch changed. The two runs of each blob differ from each other only in timings and latency, and so does the 05:48 run from the two later branch runs.
- **The results do differ slightly from 2026-10-24, and that shift was already on `main`.** Against the run of `fb63c43e` (transformers 4.57.6, pillow 11.3.0), `main` today prints the best rejected box on `1108.4723v1.4` as score 0.7448 instead of 0.745 and IoU 0.7162 instead of 0.7161, and the IoUs of the nine detected tables move by about 1e-5 or less (at most 1.3e-5). No count changes: detected pages, grids, reconstructions and QA are equal. The transformers upgrade did not cause this shift.
- **The cause of that older shift is not established.** The pillow 11.3.0 to 13.0.0 upgrade is the only relevant lock change between the two blobs, but local CPU probes with both pillow versions gave bit-equal pixel values and logits, and the Colab host image also changed in between.

**4.57.6 baseline evidence.** The first `main` run (session `suite-table-1022601-c181`) is kept beside the current blob's evidence. Blob `dc79d501` is `main`'s blob on that date and becomes history (REL14) once this branch merges. `run_summary.json` records `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true and `stop_verified` true (the VM was released); the SHA-256 of the executed notebook equals the summary's `executed_sha256`, and its code-cell sources equal the committed blob's. Local paths in the exec log are redacted byte-wise to `<local-run-dir>`.

| File (under `docs/execution-evidence/2026-12-11-7a64238/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `DIMER_Table_Intelligence_Workshop_1022601_colab-cli-t4_main-transformers-4.57.6-baseline.ipynb` | `8e6903257151991c9b1f7e9ff7049068fd23f4a0b2a747e16482b0b7cfa46a16` | `8e6903257151991c9b1f7e9ff7049068fd23f4a0b2a747e16482b0b7cfa46a16` (unchanged, no local path) |
| `DIMER_Table_Intelligence_Workshop_1022601_colab-cli-t4_main-transformers-4.57.6-baseline_exec.log` | `a2bd188403600f2cc4bb262059df1b8b30575b978ef2ef61fa9bc53a7fdf40cb` | `9e4db2322347dfee88f153cf77faae2b478bc1ba55fadecd9d166d31d687a3e8` (2 local-path replacements) |
| `DIMER_Table_Intelligence_Workshop_1022601_colab-cli-t4_main-transformers-4.57.6-baseline_run_summary.json` | `68168119d59d8a16c7b9b286041a16812223e2faf971e0a42513052e0c31850c` | `68168119d59d8a16c7b9b286041a16812223e2faf971e0a42513052e0c31850c` (unchanged, no local path) |

- **Boundary.** Still open for `c92ff6f8`: a browser `Run all` with the threshold-activity rerun after it (REL2), and BYOD with one accepted folder and one refused input (REL12). Status remains **Candidate**; `metadata.dimer.clean_runtime_evidence` is unchanged (`pending`).

### Stage state without pickle: blob `fb63c43e` — 2026-10-24 (the current workshop blob on that date; history, REL14)

The workshop blob became `dc79d501` on 2026-11-02 (commit `fe9c141`, the pillow 13 lock upgrade) and is `c92ff6f8` since the transformers 5.20.2 upgrade; both ran on a hosted Colab T4 on 2026-12-11 (recorded above). Everything below describes `fb63c43e` and is history for it.

The workshop notebook was regenerated from code commit `f946faa` (blob `a9b4f0f7` → `fb63c43e`). The
carried stage file now saves the state passed between stage processes as `state.json` (plain JSON), PNG files and
`arrays.npz` (`allow_pickle=False`), each checked against the SHA-256 recorded in `state.json` before it is read,
instead of a pickled `state.pkl` (ARTIFACT_SPEC 2.0 SER7). Every stage restores that state, so the default path
exercises the change. A hosted run of `fb63c43e` (commit `a87f509`) on 2026-10-24 covers the default path; it is recorded
in the next section. The runs of earlier blobs recorded after it are history for those blobs only (REL14). Status stays
**Candidate**; the remaining gates are REL12 (BYOD with one accepted folder and one refused input) and REL2 (a browser
`Run all`, including the threshold-activity rerun after it).

### Colab CLI execution of blob `fb63c43e` — 2026-10-24

- **Evidence.** `execution-evidence/2026-10-24-a87f509/`: the executed notebook (renamed without `_output`, run label
  `workshop` added), `exec.log` and `run_summary.json`, copied from the run directory and redacted byte-wise (local run
  paths replaced by `<local-run-dir>`; no JSON re-serialised). Captured → committed SHA-256:

| File (under `docs/execution-evidence/2026-10-24-a87f509/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `DIMER_Table_Intelligence_Workshop_a87f509_colab-cli-t4_workshop.ipynb` | `9cd993a1a3b15e696cb3d6de0cb3745690290d0c6b3f6885791941c2aa9ef364` | `9cd993a1a3b15e696cb3d6de0cb3745690290d0c6b3f6885791941c2aa9ef364` (unchanged, no local path) |
| `exec.log` | `38c0fbf776fd7661845a6dbf8367c8d99a6ebf0733ec187d929d718062dd3c45` | `99479a3e740e20393310e636411c1b6512e2fa350a60e7d0b9601d9e817a4d62` (2 local-path replacements) |
| `run_summary.json` | `7ca45a6354171fb9f137696a085faab1e95514ad3bd1a6346ca53045cbfb7bf3` | `7ca45a6354171fb9f137696a085faab1e95514ad3bd1a6346ca53045cbfb7bf3` (unchanged, no local path) |

  The executed notebook's captured hash equals `run_summary.json` `executed_sha256`.
- **Revision.** PR #13 head `a87f509612bbd9eb9c9fab4a09af2b7e939ef02d`, notebook blob `fb63c43e25734e5a57d130921bee7c3a2d92503b`
  (regenerated from `f946faa`: the stage state travels as `state.json`, PNG and `arrays.npz`, not a pickle), fetched at the
  commit and blob-verified before the session; the input was unchanged by the run.
- **Executor.** Colab CLI `colab exec -f` on a fresh Colab Tesla T4 session, started 2026-10-24 10:55:31 UTC. Code cells
  ran in order in one kernel; the `Executing cell k/N` log reads 1/30 … 30/30. This is CLI sequential execution, not a
  browser Run all.
- **Path exercised.** Default path only: 10 canonical tables, 50 questions. Forms and uploads were not exercised; the
  threshold activity ran once inside the run, its rerun after `Run all` was not run, and BYOD was not run
  (`BYOD disabled on canonical Run all path.`).
- **Environment.** Carried stage file and hash lock verified (`['requirements.lock.txt', 'table_intelligence_workshop.py']`);
  isolated CPython 3.12.12 venv at `/content/work/env`, `lock_pins_checked` 66, `torch 2.14.0+cu130`, `transformers 4.57.6`,
  `timm 1.0.30`, `datasets 4.1.1`, `numpy 2.5.3`, `pandas 2.2.3`, `cuda:0` Tesla T4. No restart.
- **Outcome.** **PASSED** — 30/30 code cells, 0 errors; 210.9 s wall. Every stage after the first restored the carried
  state, so the default path exercised the JSON / PNG / npz state hand-off.
- **Results.** Same 10 canonical tables in the same order; split 21 / 23 / 50 tables. Detection AP50 0.900, hit@0.50
  0.900 (9/10 pages detected; `1108.4723v1.4` missed, best rejected box score 0.745, IoU 0.7161), mean IoU 0.778 (0.865
  over the 9 detected pages); exact grids 10/10 gold-crop and 8/10 detected-crop; valid reconstructions 10/10 and 8/10.
  Threshold activity on validation: exact grids 23/23 at 0.50, 20/23 at 0.95, 3 tables changed. TAPAS, both co-primary
  rules:

| Path | Value-equality | Strict-operator |
|---|---|---|
| Gold table | 40 / 50 | 22 / 50 |
| Structure-only | 40 / 50 | 22 / 50 |
| End-to-end | 30 / 50 | 16 / 50 |

  Value rule: 10 wrong on the gold table; gold → structure-only lost 0, gained 0; structure-only → end-to-end lost 10
  (5 `detection_miss`, 5 `header_or_limit_invalid`), gained 0. Strict rule: 28 wrong on the gold table; structure-only →
  end-to-end lost 6, gained 0. The per-question trace printed 34 of 50 questions not right on all three paths under both
  rules. By operator on the gold table: lookups value 19/20, strict 1/20; SUM 5/10, AVERAGE 6/10, COUNT 10/10 under both
  rules.
- **Comparison.** Detection, grid and reconstruction counts, the threshold activity and both QA rules' counts are equal to
  the 2026-10-15 run of blob `a9b4f0f7`. The change carries state between stages; it is not expected to change any
  number, and none changed.
- **Boundary.** Still open: a browser `Run all` with the threshold-activity rerun after it (REL2), and BYOD with one
  accepted folder and one refused input (REL12). Status remains **Candidate**.

### Colab CLI execution of revision 0.4.0-candidate — 2026-10-15

- **Evidence.** [`execution-evidence/2026-10-15/DIMER_Table_Intelligence_Workshop_ec511d4_colab-cli-t4.ipynb`](execution-evidence/2026-10-15/DIMER_Table_Intelligence_Workshop_ec511d4_colab-cli-t4.ipynb), archived byte-for-byte, SHA-256 `9ab06cf07f62a50defdd424c115b238c265c56bfa1d7771db3151d17a90ce058`.
- **Revision.** Branch head `ec511d4700ac22527ae7dc80afc7196bd1feb1c1` (PR #12), notebook blob `a9b4f0f764089745733a640ffcb370b604e85223` (0.4.0-candidate, with the co-primary scoring rules), downloaded from GitHub at the PR head and blob-verified before the session. Code-cell sources of the executed notebook match the blob (70 cells, same ids and order).
- **Executor.** Colab CLI 0.7.4, fresh Colab Tesla T4 session via the workspace `colab-cli-serial-test-suite` (`colab new --gpu T4`, `colab exec -f`, `colab stop`), 2026-10-15 01:44–01:47 UTC. Code cells ran in order in one kernel; the `Executing cell k/N` log reads 1/30 … 30/30, sequential and complete. This is CLI sequential execution, not a browser Run all. Session stopped after the run.
- **Path exercised.** Default path only: 10 canonical tables, 50 questions. Forms and uploads were not exercised; the threshold activity ran once inside the run (validation exact grids 23/23 at 0.50, 20/23 at 0.95, 3 tables changed), its rerun after `Run all` was not run, and BYOD was not run (`BYOD disabled on canonical Run all path.`).
- **Environment.** Carried stage file and hash lock verified; isolated CPython 3.12.12 venv at `/content/work/env`, `lock_pins_checked` 66, `torch 2.14.0+cu130`, `transformers 4.57.6`, `timm 1.0.30`, `datasets 4.1.1`, `numpy 2.5.3`, `pandas 2.2.3`, `cuda:0` Tesla T4. No restart.
- **Outcome.** **PASSED** — 30/30 code cells, 0 errors; 207.1 s wall.
- **Results.** Same 10 canonical tables in the same order; split 21 / 23 / 50 tables. Detection AP50 0.900, hit@0.50 0.900 (9/10 pages detected; `1108.4723v1.4` missed, best rejected box score 0.745, IoU 0.716), mean IoU 0.778 (0.865 over the 9 detected pages); exact grids 10/10 gold-crop and 8/10 detected-crop (`1108.4723v1.4` miss, `1611.09238v1.1` 4 × 6 against 4 × 5); valid reconstructions 10/10 and 8/10. TAPAS, both co-primary rules:

| Path | Value-equality | Strict-operator |
|---|---|---|
| Gold table | 40 / 50 | 22 / 50 |
| Structure-only | 40 / 50 | 22 / 50 |
| End-to-end | 30 / 50 | 16 / 50 |

  The per-question trace and the transition lines printed (34 of 50 questions not right on all three paths under both rules). Value rule: 10 wrong on the gold table; gold → structure-only lost 0, gained 0; structure-only → end-to-end lost 10 (5 detection miss on `1108.4723v1.4`, 5 `header_or_limit_invalid` on `1611.09238v1.1`), gained 0. Strict rule: 28 wrong on the gold table; gold → structure-only lost 0, gained 0; structure-only → end-to-end lost 6, gained 0. By operator on the gold table: lookups value 19/20, strict 1/20; SUM 5/10, AVERAGE 6/10, COUNT 10/10 under both rules.
- **Comparison.** The value-equality counts equal the 2026-10-03 hosted run's 40 / 40 / 30 (scored then under the old lookup rule) and the strict-operator counts equal the 2026-10-15 local CPU run's 22 / 22 / 16. Detection, per-table grid shapes, IoUs, reconstruction counts and the threshold activity are equal to the 2026-10-03 run. Every other difference in the printed output comes from this revision: new keys and lines (strict counts, accuracy by operator and per table, the trace, `loss_attribution`, `detected_pages` / `mean_best_iou_detected` / `selected_hit50`, the clipped crop trace, the sub-threshold score, `table_equals_gold_*`), and the TAPAS pandas `FutureWarning` blocks that the 2026-10-03 run printed are gone (TBL2-m2). Wall time 207.1 s against 226.0 s and detection latency are session variation.
- **Boundary.** Saved outputs were inspected. Still open: a browser `Run all`, the threshold activity rerun after `Run all`, and BYOD with one accepted folder and one refused input (REL12). Status remains **Candidate**; `metadata.dimer.clean_runtime_evidence` is unchanged (`pending`).

#### Recorded executions of this notebook

| Date (UTC) | Commit / notebook blob | Executor | Path exercised | Wall | Outcome |
|---|---|---|---|---|---|
| 2026-12-11 | `7a64238` / `c92ff6f8` (transformers 5.20.2; the current blob) | Colab CLI `colab exec -f`, fresh Colab Tesla T4 | Default path, CLI sequential execution (not a browser Run all); forms/uploads not exercised | 234.4 s | **PASSED** — 30/30 code cells, 0 errors; QA value 40 / 40 / 30, strict 22 / 22 / 16; Candidate |
| 2026-12-11 | `1022601` / `dc79d501` (`main`, transformers 4.57.6; comparison baseline, history once the transformers 5.20.2 branch merges) | Colab CLI `colab exec -f`, fresh Colab Tesla T4 | Default path, CLI sequential execution (not a browser Run all); forms/uploads not exercised | 255.1 s | **PASSED** — 30/30 code cells, 0 errors; every printed result equal to `c92ff6f8`; QA value 40 / 40 / 30, strict 22 / 22 / 16; Candidate |
| 2026-10-24 | `a87f509` / `fb63c43e` | Colab CLI `colab exec -f`, fresh Colab Tesla T4 | Default path, CLI sequential execution (not a browser Run all); forms/uploads not exercised | 210.9 s | **PASSED** — 30/30 code cells, 0 errors; QA value 40 / 40 / 30, strict 22 / 22 / 16; Candidate |
| 2026-10-15 | `ec511d4` / `a9b4f0f7` | Colab CLI 0.7.4, fresh Colab Tesla T4 | Default path, CLI sequential execution (not a browser Run all); forms/uploads not exercised | 207.1 s | **PASSED** — 30/30 code cells, 0 errors; QA value 40 / 40 / 30, strict 22 / 22 / 16; Candidate |
| 2026-10-03 | `4e19c6e` / `179d8620` | Colab CLI 0.7.4, fresh Colab Tesla T4 | Default path, CLI sequential execution (not a browser Run all) | 226.0 s | **PASSED** — 30/30 code cells, 0 errors; QA 40 / 40 / 30 (old lookup rule); Candidate |
