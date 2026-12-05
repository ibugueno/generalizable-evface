# Generalizable Event-Based Facial Perception

This directory contains the first research task: RGB-teacher to event-student
pretraining with RGB reconstruction and feature-level knowledge distillation.
It is separate from eBIRD's reconstruction implementation, but follows its
practical server conventions: CUDA 12.1, PyTorch 2.1.2, one visible GPU,
read-only source/data mounts, and writable persistent outputs.

The current learning path is:

```text
FacEvent event representation (ACC / SAE / TBR / LADS / Tencode / adaptive TS)
          |
          v
Trainable ViT-Small/16 event encoder
          |
          v
Multiscale DPT-style RGB decoder  ---- RGB L1 loss
          |
          v
Reconstructed RGB

FacEvent RGB frame ---- Frozen Faceptor backbone
                              |
                              +---- feature KD ---- ViT-Small event features
```

Faceptor stays frozen. The event encoder, feature projection and DPT-style
decoder are optimized jointly. The original RGB-to-event baseline remains
available through `scripts/reconstruction/train_reconstruction.py`.

## What is implemented

- `facial_analysis.faceptor_factory`: builds the official Faceptor backbone
  from its native YAML and checkpoint when the Faceptor source is mounted.
- `FacEventReconstructionDataset`: consumes synchronized RGB videos and event
  streams from a lightweight CSV manifest.
- `scripts/data/build_facevent_manifest.py`: creates clip-window rows from the
  FacEvent layout without loading the 472 GB event corpus into memory.
- `scripts/data/create_facevent_splits.py`: creates deterministic subject-exclusive
  clip manifests before representation generation.
- `scripts/data/generate_representations.py`: generates the supported `float32`
  event representations, including Tencode and adaptive TimeSurface.
- `scripts/reconstruction/train_reconstruction.py`: single-GPU reconstruction training with
  checkpoints and train-loss logging.
- `scripts/reconstruction/predict_reconstruction.py`: writes reconstructed `.npy` files and
  grayscale previews.
- `facial_analysis.event_encoder`: ViT-Small/16 event encoder, patch-token
  extraction, and standalone event-teacher save/load.
- `facial_analysis.dpt_decoder`: multiscale DPT-style RGB reconstruction
  decoder without adversarial training.
- `facial_analysis.teacher_student`: joint RGB L1, optional Faceptor
  perceptual, and feature-level KD losses.
- `scripts/teacher_student/train_teacher_student.py`: joint event-student pretraining.
- `scripts/data/cache_rgb_frames.py`: sequentially caches resized RGB clips as
  memory-mapped NPY arrays so training does not seek the source MP4 per row.
- `scripts/data/sample_manifest.py`: creates fixed, seeded per-clip train and
  evaluation subsets without changing the cached representations. Use
  `--strategy prefix` for a contiguous first fraction of every clip.
- `scripts/data/build_temporal_tencode_manifest.py`: adds causal stacks of
  already-generated Tencode NPY paths without rereading the raw HDF5 files.
- `facial_analysis.temporal_dataset` and
  `facial_analysis.temporal_frame_conditioned`: temporal Tencode plus one
  initial grayscale-frame reconstructor. The initial frame is the only RGB
  input; later context comes exclusively from events.
- `scripts/teacher_student/export_event_teacher.py`: exports the event encoder without RGB
  teacher or reconstruction decoder.
- `facial_analysis.downstream`: task-head boundaries for future FLL and FER
  students that consume event-teacher features only.

This first version intentionally does not automatically download or validate
the complete FacEvent database. The server controls which data is downloaded
and where it is stored; splitting and preprocessing are explicit commands.

## Train the ViT-Small event student

The teacher-student trainer reuses the same FacEvent CSV manifests and event
representations as the original baseline. Each dataset sample exposes
`event`, `rgb_target`, and the original `rgb` temporal context. The event
representation is the input; the synchronized RGB frame is the reconstruction
target.

Use the supplied configuration after mounting the official Faceptor source and
checkpoint:

```bash
python scripts/teacher_student/train_teacher_student.py \
  --config configs/teacher_student.yaml \
  --manifest /app/persistent/preprocessed/facevent_train/reconstruction_manifest_acc.csv \
  --output-dir /app/persistent/pretraining/event-vit-small-acc
```

For a code-only smoke test, use the tiny RGB teacher and a short run:

```bash
python scripts/teacher_student/train_teacher_student.py \
  --manifest /app/persistent/preprocessed/facevent-smoke/reconstruction_manifest_acc.csv \
  --output-dir /app/persistent/pretraining/smoke \
  --representation acc --teacher-type tiny \
  --image-size 224 --sequence-length 8 \
  --event-height 640 --event-width 640 \
  --batch-size 1 --epochs 1 --max-steps-per-epoch 1 \
  --num-workers 0 --amp --device cuda:0
```

Losses are controlled independently with `--reconstruction-weight`,
`--kd-weight`, `--perceptual-weight`, `--disable-reconstruction`, and
`--disable-kd`. The optional perceptual term uses frozen Faceptor features;
there is no PatchGAN or adversarial objective.

For large manifests, use `--eval-limit` to compute the per-epoch fit
diagnostics on a bounded subset instead of making a second full pass over the
training data.

Each run writes `last.pt`, `best.pt`, `event_teacher.pt`, and
`best_event_teacher.pt`. The event-teacher files contain only the ViT-Small
encoder and can be loaded without RGB or Faceptor:

```python
from facial_analysis.event_encoder import load_event_teacher

teacher = load_event_teacher("/app/persistent/pretraining/event-vit-small-acc/best_event_teacher.pt")
features = teacher(event_representation)
```

The downstream FLL/FER interfaces are deliberately limited to feature and
head boundaries. Their task-specific data, labels, losses, and evaluation are
not invented in this stage.

## Download a bounded FacEvent subset

The image includes `huggingface_hub`, but the downloader is selective by
design. It lists the repository files, selects complete clip groups, resumes
through the Hugging Face cache, and preserves the original layout. It does not
download the whole dataset unless you explicitly select all clips.

First inspect a small selection:

```bash
python scripts/data/download_facevent.py \
  --output-dir /app/persistent/datasets/FacEvent \
  --split train --batch 0 --max-clips 2 --dry-run
```

Then download the RGB video and event HDF5 files:

```bash
python scripts/data/download_facevent.py \
  --output-dir /app/persistent/datasets/FacEvent \
  --split train --batch 0 --max-clips 2 \
  --max-workers 2
```

Add `--include-landmarks` when the landmark files are needed. Use repeated
`--clip-id` arguments instead of `--max-clips` for an explicit clip list. A
Hugging Face token can be supplied with `--token` or `HF_TOKEN`; no token is
hard-coded.

## Container setup

Build from this directory:

```bash
./build_docker.sh
```

On the DGX layout, start the container with GPU 0 only:

```bash
./run_docker.sh
```

`run_docker.sh` expects the official Faceptor checkout at
`/app/faceptor/faceptor_dir` and defaults `FACEPTOR_CONFIG` to the official
stage-1 YAML inside that checkout. The default host paths are:

- repository: `/home/ignacio.bugueno/cachefs/event-facial-analysis`
- raw FacEvent data: `/home/ignacio.bugueno/cachefs/datasets/raw_data/facial-analysis`
- processed Tencode input: `/home/ignacio.bugueno/cachefs/datasets/processed_data/facial-analysis`
- outputs: `/home/ignacio.bugueno/cachefs/event-facial-analysis/output`

The container paths are `/app/facial-analysis`,
`/app/datasets/raw_data/facial-analysis`,
`/app/datasets/processed_data/facial-analysis`, and `/app/output`,
respectively. Raw data, processed data, and outputs are writable so the
container can resume downloads and materialize preprocessing results. The
output volume is also available as `/app/persistent` for
compatibility with the existing training commands.

`run_docker.sh` uses `--gpus '"device=0"'`, sets
`CUDA_VISIBLE_DEVICES=0`, removes the previous container with
`docker rm -fv`, and starts `ignacio_event_facial_analysis` with a 224 GB
shared-memory segment. Override the host paths with
`FACIAL_ANALYSIS_REPO_DIR`, `FACIAL_ANALYSIS_RAW_DATA_DIR`,
`FACIAL_ANALYSIS_PROCESSED_DATA_DIR`, `FACIAL_ANALYSIS_OUTPUT_DIR`, or
`FACIAL_ANALYSIS_FACEPTOR_DIR` when needed.

The Faceptor mount is writable so the official repository and checkpoint can
be downloaded from inside the container. The downloaded Faceptor checkpoint is
not committed and remains in the server's persistent storage. The complete
server sequence is documented in
[`SERVER_RUNBOOK.md`](SERVER_RUNBOOK.md).

## FacEvent manifest

FacEvent stores each clip as a 640x640 MP4 beside an HDF5 event file with
datasets `events/{t,x,y,p}` and timestamps in microseconds. Build a lightweight
window manifest inside the container:

```bash
python scripts/data/build_facevent_manifest.py \
  --dataset-root /app/data/naturalistic/train \
  --output /app/persistent/manifests/facevent_train.csv \
  --sequence-length 8 \
  --stride 8
```

For an initial smoke run, use `--max-clips 1 --max-windows 16`. The script only
indexes video metadata and filenames; it does not read all event arrays.

The generated CSV has the following important fields:

```text
sample_id,rgb_path,event_path,frame_start,frame_count,
event_start,event_end,event_height,event_width,timestamp_unit
```

The dataset converts FacEvent microseconds to seconds internally before
building the target representation. Event windows correspond to the selected
RGB frame interval.

## FPS-aligned preprocessing and pairing

For every video frame, `scripts/data/preprocess_facevent.py` uses the matching
window `[i/fps, (i+1)/fps)` from the event HDF5 file. It writes:

- `pairs_<representation>.csv`: one RGB/grayscale/event row per frame;
- `reconstruction_manifest_<representation>.csv`: the same targets with a
  temporal RGB context window controlled by `--sequence-length`;
- `preprocessing.json`: the exact FPS/window and export settings.

The default mode writes manifests only: RGB remains in the source MP4, and
event targets are generated on demand during training. This avoids duplicating
the 640×640 RGB corpus or materializing millions of event arrays.

```bash
python scripts/data/preprocess_facevent.py \
  --dataset-root /app/persistent/datasets/FacEvent/naturalistic/train \
  --output-root /app/persistent/preprocessed/facevent_train \
  --representations acc sae tbr lads tencode adaptive_time_surface \
  --sequence-length 8
```

For a small visual inspection export, add:

```bash
  --max-clips 1 --max-frames-per-clip 128 \
  --write-event-representations --write-event-png \
  --export-rgb-frames --export-gray-frames
```

When event arrays are materialized, train from the representation-specific
manifest, for example:

```bash
python scripts/reconstruction/train_reconstruction.py \
  --manifest /app/persistent/preprocessed/facevent_train/reconstruction_manifest_acc.csv \
  --output-dir /app/persistent/reconstruction/acc \
  --config configs/reconstruction.yaml
```

## Subject splits before Tencode generation

Create the subject-exclusive split before reading event HDF5 files or writing
Tencode. This scans only the raw MP4/HDF5 filenames, so no generated arrays or
representations need to be moved between splits:

```bash
python scripts/data/create_facevent_splits.py \
  --dataset-root /app/datasets/raw_data/facial-analysis/datasets/FacEvent/naturalistic/train \
  --output-root /app/datasets/processed_data/facial-analysis \
  --seed 44 \
  --train-ratio 0.8 \
  --val-ratio 0.1 \
  --test-ratio 0.1
```

Then preprocess each split directly into its final directory. For the current
Tencode-only experiment, save accepted Tencode arrays as `.npy` and perform the
10 KiB PNG-size test in memory. Do not pass `--write-event-png` unless PNG
visualizations are explicitly needed.

For the complete server workflow, use the parallel-worker command in
[`SERVER_RUNBOOK.md`](SERVER_RUNBOOK.md). A single worker can be run with
`--worker-index 0 --num-workers 1`; multiple workers process disjoint clips and
are merged afterward with `scripts/data/merge_facevent_manifests.py`.

The preprocessing command discards Tencode samples whose PNG is below 10 KiB
and does not create an `.npy` file for discarded samples. The resulting split
manifests contain `subject_id` and `split`; RGB remains in the source MP4 and
grayscale is derived from the synchronized RGB target during training.

## Generate representations

Representations can be generated ahead of training, or generated on demand by
the reconstruction dataset. For bounded NPZ/NPY/text files, the command below
works directly. For FacEvent HDF5 files, always provide a time window; the
script refuses an unbounded HDF5 request so it cannot accidentally materialize
an entire multi-terabyte event stream. For local smoke exports,
`--max-frames-per-clip` limits every clip independently, while `--max-frames`
is a global limit.

```bash
python scripts/data/generate_representations.py \
  --input-root /app/data/events \
  --output-root /app/persistent/representations \
  --height 640 --width 640 \
  --timestamp-unit us \
  --time-start 0 --time-end 33333 \
  --representations acc sae tbr lads tencode adaptive_time_surface \
  --tbr-bins 8 --save-png --recursive
```

The supported input formats are `.npz`, `.npy`, `.csv`, `.txt`, `.h5`, and
`.hdf5`. Matrix files default to `[t, x, y, polarity]`; use `--event-layout`
for a different four-column order. Legacy representations output `H x W x 1`
float32 `.npy` files in `[-1, 1]`. Tencode outputs normalized `H x W x 3`
float32 arrays in `[0, 1]`; adaptive TimeSurface outputs `H x W x 1` arrays
in `[0, 1]`. PNGs are visualization artifacts: Tencode is written as native
RGB, while adaptive TimeSurface is colorized with `viridis`.

Representation conventions in this baseline are:

- ACC: signed polarity accumulation with robust normalization.
- SAE: signed recency of the most recent event at each pixel.
- TBR: temporal activity bits compacted into one scalar channel.
- LADS: event-rate adaptive decay surface. This is the event-rate baseline and
  is isolated in `locally_adaptive_decay_surface` so other LADS strategies can
  be added later.
- Tencode: latest event polarity in red/blue and normalized event age in
  green, following Huang et al. (WACV 2023).
- Adaptive TimeSurface: polarity-agnostic exponential recency with a local
  event-rate-dependent decay constant; `viridis` is used only for PNG previews.

## Train with Faceptor

The native Faceptor config/checkpoint loading is exposed through the default
factory:

```bash
python scripts/reconstruction/train_reconstruction.py \
  --manifest /app/persistent/manifests/facevent_train.csv \
  --output-dir /app/persistent/reconstruction/acc \
  --representation acc \
  --teacher-type faceptor \
  --teacher-factory facial_analysis.faceptor_factory:make_faceptor_backbone \
  --teacher-checkpoint /app/persistent/models/faceptor/checkpoint_rank0_iter_50000.pth.tar \
  --image-size 224 \
  --sequence-length 8 \
  --batch-size 1 \
  --num-workers 4 \
  --epochs 10 \
  --device cuda:0
```

`FACEPTOR_CONFIG` must be set in the container environment to the native
Faceptor YAML. The factory constructs only `common.backbone`, loads the
checkpoint keys belonging to `backbone_module`, and leaves the Faceptor task
heads out of reconstruction.

The trainer has no database-validation stage and no local train/validation
split requirement. It consumes the manifest supplied by the server and writes
`last.pt`, `best.pt`, `config.json`, and `train_metrics.csv` to the persistent
output directory. `best.pt` is selected by training loss in this first version;
it is not a held-out validation result.

For a code-only smoke test without Faceptor weights:

```bash
python scripts/reconstruction/train_reconstruction.py \
  --manifest /path/to/small_manifest.csv \
  --output-dir /app/persistent/reconstruction/smoke \
  --teacher-type tiny --device cpu --epochs 1 --num-workers 0
```

## Reconstruct outputs

## Grayscale reconstruction with Faceptor

The grayscale variant is implemented separately in
`scripts/teacher_student/train_grayscale_teacher_student.py`. It converts each paired RGB
target to one luminance channel, repeats that channel to three channels only
for the frozen Faceptor teacher, and trains a one-channel DPT-style decoder.
The event student still receives only the event representation. For example:

```bash
python scripts/teacher_student/train_grayscale_teacher_student.py \
  --manifest /app/persistent/preprocessed/facevent-full-tencode-ats/pairs_tencode_mono_png10kb.csv \
  --output-dir /app/persistent/reconstruction/tencode-faceptor-mono-grayscale \
  --representation tencode \
  --teacher-type faceptor \
  --faceptor-factory facial_analysis.faceptor_factory:make_faceptor_backbone \
  --teacher-checkpoint /app/faceptor/faceptor_dir/output/faceptor/stage_1/train_recog_age_biattr_affect_parsing_align/20231223_234836/checkpoints/checkpoint_rank0_iter_50000.pth.tar \
  --event-checkpoint /app/persistent/reconstruction/tencode-faceptor-mono-full/best_event_teacher.pt \
  --image-size 224 --sequence-length 1 \
  --event-height 640 --event-width 640 \
  --batch-size 8 --epochs 5 --num-workers 4 \
  --decoder-channels 256 --learning-rate 1e-4 --weight-decay 0.01 \
  --reconstruction-weight 1.0 --ssim-weight 0.5 --gradient-weight 0.1 \
  --kd-weight 0.1 --target-ssim 0.95 --target-psnr 35 --target-l1 0.02 \
  --amp --device cuda:0
```

Comparison videos can be generated with
`scripts/teacher_student/make_grayscale_reconstruction_videos.py`; their layout is
`events/Tencode | grayscale reconstruction | grayscale target`.

## Frame-conditioned reconstruction variants

The frame-conditioned scripts use the first RGB frame of each clip as a fixed
visual anchor for every event window. The initial frame is encoded by a small
CNN and fused with the Tencode ViT features before reconstruction. The two
separate entry points are:

```bash
python scripts/teacher_student/train_grayscale_conditioned_teacher_student.py \
  --manifest /app/persistent/preprocessed/facevent-full-tencode-ats/pairs_tencode_mono_png10kb.csv \
  --output-dir /app/persistent/reconstruction/tencode-initial-gray-to-gray \
  --representation tencode --teacher-type faceptor \
  --faceptor-factory facial_analysis.faceptor_factory:make_faceptor_backbone \
  --teacher-checkpoint /app/faceptor/faceptor_dir/output/faceptor/stage_1/train_recog_age_biattr_affect_parsing_align/20231223_234836/checkpoints/checkpoint_rank0_iter_50000.pth.tar \
  --event-checkpoint /app/persistent/reconstruction/tencode-faceptor-mono-full/best_event_teacher.pt \
  --image-size 224 --sequence-length 1 --event-height 640 --event-width 640 \
  --batch-size 8 --epochs 5 --num-workers 4 --decoder-channels 256 \
  --learning-rate 1e-4 --weight-decay 0.01 --reconstruction-weight 1.0 \
  --ssim-weight 0.5 --gradient-weight 0.1 --kd-weight 0.1 \
  --amp --device cuda:0

python scripts/teacher_student/train_rgb_conditioned_teacher_student.py \
  --manifest /app/persistent/preprocessed/facevent-full-tencode-ats/pairs_tencode_mono_png10kb.csv \
  --output-dir /app/persistent/reconstruction/tencode-initial-rgb-to-rgb \
  --representation tencode --teacher-type faceptor \
  --faceptor-factory facial_analysis.faceptor_factory:make_faceptor_backbone \
  --teacher-checkpoint /app/faceptor/faceptor_dir/output/faceptor/stage_1/train_recog_age_biattr_affect_parsing_align/20231223_234836/checkpoints/checkpoint_rank0_iter_50000.pth.tar \
  --event-checkpoint /app/persistent/reconstruction/tencode-faceptor-mono-full/best_event_teacher.pt \
  --image-size 224 --sequence-length 1 --event-height 640 --event-width 640 \
  --batch-size 8 --epochs 5 --num-workers 4 --decoder-channels 256 \
  --learning-rate 1e-4 --weight-decay 0.01 --reconstruction-weight 1.0 \
  --ssim-weight 0.5 --gradient-weight 0.1 --kd-weight 0.1 \
  --amp --device cuda:0
```

Their comparison-video entry points are
`scripts/teacher_student/make_grayscale_conditioned_reconstruction_videos.py` and
`scripts/teacher_student/make_rgb_conditioned_reconstruction_videos.py`. The conditioned video layout
is `events/Tencode | initial frame | reconstruction | target`.

## Enhanced residual grayscale reconstruction

The experimental enhanced method is isolated under
`scripts/teacher_student/enhanced/`. It uses a multiscale initial grayscale
encoder, gated event/frame fusion, and a residual decoder initialized to copy
the initial frame. The Faceptor KD term still uses raw event features, so the
initial frame cannot satisfy the event-teacher objective by itself.

Run it separately from the original conditioned baseline:

```bash
python scripts/teacher_student/enhanced/train_grayscale_residual_teacher_student.py \
  --manifest "$TRAIN_10" \
  --eval-manifest "$VAL_10" \
  --output-dir /app/output/pretraining/tencode-events-initial-gray-to-gray-enhanced-10pct \
  --representation tencode \
  --teacher-type faceptor \
  --teacher-checkpoint "$FACEPTOR_CHECKPOINT" \
  --faceptor-factory facial_analysis.faceptor_factory:make_faceptor_backbone \
  --image-size 224 --sequence-length 1 \
  --event-height 640 --event-width 640 --timestamp-unit us \
  --batch-size 64 --epochs 5 --num-workers 16 \
  --learning-rate 1e-4 --weight-decay 0.05 \
  --reconstruction-weight 1.0 --kd-weight 1.0 \
  --ssim-weight 0.5 --gradient-weight 0.1 \
  --residual-scale 0.5 \
  --target-ssim 0.90 --target-psnr 25 --target-l1 0.05 \
  --amp --device cuda:0
```

Its comparison videos use
`scripts/teacher_student/enhanced/make_grayscale_residual_reconstruction_videos.py`
and have the layout `events | initial grayscale | enhanced reconstruction |
grayscale target`.

```bash
python scripts/reconstruction/predict_reconstruction.py \
  --checkpoint /app/persistent/reconstruction/acc/best.pt \
  --manifest /app/persistent/manifests/facevent_train.csv \
  --output-dir /app/persistent/reconstruction/acc/predictions \
  --device cuda:0
```

This produces predicted `H x W x 1` arrays and grayscale preview images. No
RGB or Faceptor input is required after a standalone downstream student is
implemented; that later task is intentionally not included here.
