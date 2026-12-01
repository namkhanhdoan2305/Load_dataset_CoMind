# Load dataset CoMind — YOLOE

Independent data-preparation repository for HRC_NCKH. This repository **does not
contain EGU, BDI, cross-view identity matching, or T1–T3 training**. It creates
new, time-aligned observations from the original CoMind recordings. Old SGG
outputs are not reused.

## Start here: Kaggle

1. Open [the Kaggle notebook](notebooks/CoMind_YOLOE_Kaggle.ipynb) in Kaggle.
2. Enable a GPU and Internet. The notebook defaults to `MODE = "extract"` and
   the fixed recall-oriented YOLOE-11-L configuration for both views.
3. Run all cells. Resume with the same settings and output directory until all
   required recordings are complete.

Alternatively, use a terminal with CUDA-enabled PyTorch and torchvision:

```bash
git clone https://github.com/namkhanhdoan2305/Load_dataset_CoMind.git
cd Load_dataset_CoMind
python -m pip install -r requirements-hybrid.txt
export HF_TOKEN=hf_xxx
python -u run.py extract --split all --hf-repo <owner>/<repo> --target /kaggle/working/CoMind_YOLOE_L --work-dir /tmp/comind-yoloe-work --max-hours 11.5
```

* `--hf-repo <owner>/<repo>` enables multi-session resumable checkpointing on Hugging Face Hub (`private` by default, use `--hf-public` for public). Each completed recording (and partial progress if `--max-hours` is reached) is committed atomically and removed locally (unless `--keep-local` is passed), keeping Kaggle disk usage minimal.
* `--split train` (default), `test`, or `all` selects official recording IDs.
  Omitting `--sessions` extracts the entire selected split. A seeded prefix
  (e.g. 1 or 3 sessions) can be used before a full run with the same split/seed.
* `--geometry-only` skips REACT++ (use base requirements only).
  Hybrid mode adds semantic relation hypotheses from REACT++ matched to YOLOE
  nodes with unambiguous overlap. It never adds REACT++ detections as nodes.
* Default: YOLOE-11-L, 1280 px, confidence 0.10, at most 50 proposals,
  class-agnostic NMS IoU 0.55, batch 2, 5 Hz observations, chunk 60s, GPU FP16.
  Use `--batch-size 1` if GPU memory is limited; use a fresh output directory / HF repo
  when changing extraction settings. No per-object CLIP image encoder or segmentation masks.
* `--dry-run` inspects the source manifests without downloading videos or
  instantiating models. `--keep-videos` retains downloaded videos under the
  work directory; otherwise a video is removed only after its graph is committed.
* Restart with the same `--hf-repo` (or output path), split, seed, model and settings to resume.
  Keep the output on persistent storage (e.g. Colab Drive, or save Kaggle
  notebook output and copy it into a writable directory before resuming).
  A runtime/library version change can invalidate the extraction identity.
* `--retry-review` re-exports completed sessions with modality review flags.
  Otherwise verified complete sessions, including review-flagged ones, are skipped.
* `sgg-status.json` identifies failures, pending sessions and completed sessions
  that still require modality review. A run with issues is not an all-clear
  result.
* For Colab, mount Drive and use
  `--target /content/drive/MyDrive/CoMind_YOLOE_L --work-dir /tmp/comind-yoloe-work`.
  Videos are downloaded to temporary disk; only graph outputs and metadata need
  persistent storage. Check disk quota before extracting the whole dataset.

## Optional diagnostic

Set `MODE = "pilot"` in the notebook, or run `run.py pilot --sessions 3`
with the same detector defaults. This checks candidate coverage and
annotation alignment on training recordings only. It is not an EGU benchmark
or a mandatory detector comparison; the extraction configuration stays fixed.

## Output contract

```text
CoMind_YOLOE_L/
  annotations/                  # Original benchmark annotations
  train.txt / test.txt
  vocabulary.json               # Fixed train-derived class vocabulary + context
  pilot-vocabulary.json         # Exact pilot-only vocabulary
  pilot/                        # summary.json, examples.csv, overlays
  sgg-settings.json
  yoloe-model-info.json
  sgg-status.json
  metadata/<recording_id>/       # Verified source manifest
  recordings/<recording_id>/
    graphs/{leader,helper}/
      graphs.jsonl.gz
      progress.json
      features/
        chunk-000000.npy
        class-scores-000000.npy
    belief_inputs/
      steps.jsonl.gz
      manifest.json
      benchmark_labels.jsonl.gz
      speech_events.json
      speech_words.json
      sensor_alignment.json
      speech_alignment.json
    ...                         # Raw gaze, hand and transcripts, optional calibration
```

Each graph contains native-image xyxy boxes, confidence, class, view-local
track ID, relation edges, source frame/time and references to feature rows.
The frozen YOLOE head's multiscale neck maps yield RoIAlign + mean pooled,
L2-normalized visual embeddings in the same forward pass. Embeddings and
class-score vectors are stored in compact FP16 NumPy shards. Class scores are
independent detector sigmoid scores, not calibrated probabilities. Geometry
edges represent measured 2D relations, not inferred physical containment.

Read embeddings with `comind_loader.graphs.read_features(recording, graph)`
and class scores with `read_class_scores(recording, graph)`; rows follow the
node order. No cross-view ID equality is assumed.

Raw gaze/hand samples and transcript events are aligned to verified graph
timestamps where the source clocks permit. Unresolved clocks are marked and
masked, not guessed. Speech availability is causal and new events are emitted
once. **Spatial projection/calibration of gaze or hand to object boxes is not
verified here**; downstream EGU must implement and validate that node-level
mapping. Annotations are separate supervision, not runtime graph input.

## Code

| File | Responsibility |
| --- | --- |
| `run.py`, `comind_loader/pipeline.py` | CLI, configuration, integrity and resume |
| `source.py`, `download.py` | Original CoMind source, official splits, verified downloads |
| `clock.py`, `sensors.py`, `annotation_timing.py` | Clock and annotation contracts |
| `perception.py`, `semantic.py` | Frozen YOLOE, same-forward object features, optional REACT++ |
| `graphs.py` | Causal tracking, graph edges, resumable feature shards |
| `sequence.py` | Paired, time-aligned observations and separate labels |
| `pilot.py` | Candidate recall, coordinate/time audit and overlays |

```bash
python -m unittest discover -s tests
```

Only the repo source and tests are versioned. Model checkpoints, video data,
features, annotations and experimental outputs belong outside Git.
