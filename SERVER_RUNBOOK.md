# DGX server runbook

This runbook uses the requested nested layout:

```text
/home/ignacio.bugueno/cachefs/event-facial-analysis/
├── output/
└── event-facial-analysis/          # this repository
```

The raw FacEvent data remains outside the repository. Only GPU 0 is exposed to
the container.

## 1. Clone the repository

Run these commands on the server host. If the inner repository already exists,
use the update commands instead of cloning again.

```bash
HOST_ROOT=/home/ignacio.bugueno/cachefs/event-facial-analysis
REPO_DIR="$HOST_ROOT/event-facial-analysis"
OUTPUT_DIR="$HOST_ROOT/output"
FACEPTOR_DIR="$OUTPUT_DIR/faceptor"
RAW_DIR=/home/ignacio.bugueno/cachefs/datasets/raw_data/facial-analysis
PROCESSED_DIR=/home/ignacio.bugueno/cachefs/datasets/processed_data/facial-analysis

mkdir -p "$HOST_ROOT" "$OUTPUT_DIR" "$PROCESSED_DIR"

cd "$HOST_ROOT"
git clone \
  --branch ibugueno/initial-reconstruction \
  --single-branch \
  https://github.com/ibugueno/generalizable-evface.git \
  event-facial-analysis
```

For an existing inner checkout:

```bash
cd "$REPO_DIR"
git fetch origin ibugueno/initial-reconstruction
git switch ibugueno/initial-reconstruction
git pull --ff-only origin ibugueno/initial-reconstruction
```

## 2. Build and start the container on the server host

```bash
cd "$REPO_DIR"
./build_docker.sh

FACIAL_ANALYSIS_REPO_DIR="$REPO_DIR" \
FACIAL_ANALYSIS_RAW_DATA_DIR="$RAW_DIR" \
FACIAL_ANALYSIS_PROCESSED_DATA_DIR="$PROCESSED_DIR" \
FACIAL_ANALYSIS_OUTPUT_DIR="$OUTPUT_DIR" \
FACIAL_ANALYSIS_FACEPTOR_DIR="$FACEPTOR_DIR" \
./run_docker.sh
```

The command opens a shell inside the container. The Faceptor mount is writable;
the code and weights will be downloaded there from inside Docker.

## 3. Download Faceptor and FaRL inside Docker

Run these commands inside the container. The official Faceptor source is
cloned into persistent storage, and `gdown` and `curl` are installed in the
image. Faceptor requires two separate model files: the Faceptor Stage-1
checkpoint and the FaRL backbone checkpoint.

```bash
FACEPTOR_DIR=/app/faceptor

if [[ ! -d "$FACEPTOR_DIR/faceptor_dir/.git" ]]; then
  git clone https://github.com/lxq1000/Faceptor.git \
    "$FACEPTOR_DIR/faceptor_dir"
fi

mkdir -p "$FACEPTOR_DIR/faceptor_dir/output"
if ! find "$FACEPTOR_DIR/faceptor_dir/output" \
  -type f -name 'checkpoint_rank0_iter_50000.pth.tar' -print -quit | grep -q .; then
  gdown --folder \
    'https://drive.google.com/drive/folders/1dMuoto2JFGjek74qa-6twQygQcfqLalL' \
    -O "$FACEPTOR_DIR/faceptor_dir/output"
fi

find "$FACEPTOR_DIR/faceptor_dir/output" \
  -type f -name 'checkpoint_rank0_iter_50000.pth.tar' -print
```

The expected Base Stage-1 checkpoint is under:

```text
/app/faceptor/faceptor_dir/output/faceptor/stage_1/train_recog_age_biattr_affect_parsing_align/*/checkpoints/checkpoint_rank0_iter_50000.pth.tar
```

Download the FaRL backbone and replace the placeholder path in the released
Faceptor YAML. This file is also stored on the persistent Faceptor mount.

```bash
FARL_PATH=/app/faceptor/faceptor_dir/pretrain/FaRL-Base-Patch16-LAIONFace20M-ep64.pth

mkdir -p "$(dirname "$FARL_PATH")"
if [[ ! -s "$FARL_PATH" ]]; then
  curl -L --fail --retry 5 -C - \
    'https://github.com/FacePerceiver/FaRL/releases/download/pretrained_weights/FaRL-Base-Patch16-LAIONFace20M-ep64.pth' \
    -o "$FARL_PATH"
fi

cp -n "$FACEPTOR_CONFIG" "${FACEPTOR_CONFIG}.backup"
sed -i \
  "s#<your_path>/pretrain/FaRL-Base-Patch16-LAIONFace20M-ep64.pth#$FARL_PATH#g" \
  "$FACEPTOR_CONFIG"

test -s "$FARL_PATH"
grep -n 'model_path' "$FACEPTOR_CONFIG"
grep -n '<your_path>' "$FACEPTOR_CONFIG" && exit 1 || true
```

The current container can be repaired without rebuilding by installing `curl`
and running the FaRL block above. For a clean future container, rebuild the
image after pulling the repository changes.

## 4. Clean generated processed data before a fresh run

Run this inside Docker after stopping any preprocessing workers. It deletes only
the contents of the processed-data mount. It does not touch raw FacEvent data,
Faceptor, the repository, or `/app/output`.

```bash
export PROCESSED_ROOT=/app/datasets/processed_data/facial-analysis
test "$PROCESSED_ROOT" = "/app/datasets/processed_data/facial-analysis"

find "$PROCESSED_ROOT" -mindepth 1 -maxdepth 1 -print
find "$PROCESSED_ROOT" -mindepth 1 -maxdepth 1 -exec rm -rf -- {} +
```

## 5. Create subject splits before generating Tencode

Run the following commands inside the container:

```bash
cd /app/facial-analysis

DATASET_ROOT=/app/datasets/raw_data/facial-analysis/datasets/FacEvent/naturalistic/train
PROCESSED_ROOT=/app/datasets/processed_data/facial-analysis

python scripts/create_facevent_splits.py \
  --dataset-root "$DATASET_ROOT" \
  --output-root "$PROCESSED_ROOT" \
  --seed 44 \
  --train-ratio 0.8 \
  --val-ratio 0.1 \
  --test-ratio 0.1
```

This stage only scans filenames. It assigns each subject to exactly one split
and writes:

```text
$PROCESSED_ROOT/splits/subject_split.csv
$PROCESSED_ROOT/splits/clip_split.csv
$PROCESSED_ROOT/splits/split_summary.json
```

## 6. Generate Tencode `.npy` targets and manifests

Tencode is generated independently for each split, directly in its final
directory. The 10 KiB rule is applied while preprocessing. Do not pass
`--write-event-png`: PNG bytes are encoded in memory only for the 10 KiB test;
accepted Tencode arrays are saved as `.npy` targets for training. The workers
process disjoint clips in parallel; start with 16 workers and increase only if
the server storage keeps up.

```bash
PREPROCESS_WORKERS=16

for split in train val test; do
  mkdir -p "$PROCESSED_ROOT/$split/logs"
  pids=()
  for worker in $(seq 0 $((PREPROCESS_WORKERS - 1))); do
    (
      python scripts/preprocess_facevent.py \
        --dataset-root "$DATASET_ROOT" \
        --output-root "$PROCESSED_ROOT/$split" \
        --split-manifest "$PROCESSED_ROOT/splits/clip_split.csv" \
        --split "$split" \
        --worker-index "$worker" \
        --num-workers "$PREPROCESS_WORKERS" \
        --manifest-suffix "_worker${worker}" \
        --representations tencode \
        --sequence-length 1 \
        --stride 1 \
        --output-size 224 \
        --write-event-representations \
        --filter-tencode-png-bytes \
        --tencode-min-png-bytes 10240
    ) > "$PROCESSED_ROOT/$split/logs/worker${worker}.log" 2>&1 &
    pids+=("$!")
  done

  status=0
  for pid in "${pids[@]}"; do
    wait "$pid" || status=1
  done
  if [[ "$status" -ne 0 ]]; then
    exit "$status"
  fi

  python scripts/merge_facevent_manifests.py \
    --input-root "$PROCESSED_ROOT/$split" \
    --representation tencode
done
```

Worker logs are saved under `train/logs`, `val/logs`, and `test/logs`. For
example:

```bash
tail -f "$PROCESSED_ROOT/train/logs/worker0.log"
```

The resulting training manifest is:

```text
/app/datasets/processed_data/facial-analysis/train/reconstruction_manifest_tencode.csv
```

RGB remains in the original MP4 files. Grayscale targets are derived from the
synchronized RGB frame during training. Samples with Tencode PNGs smaller than
10 KiB, together with their RGB/grayscale pair rows, are discarded. PNG files
are not saved; the accepted `.npy` files are the training inputs.

## 7. Cache RGB frames before full training

The event inputs are already cached as Tencode NPY files, but the original
manifest still points to MP4 files for the RGB targets. Reading one random MP4
frame per training row is very slow. Cache each resized RGB video once and
train from the memory-mapped RGB manifest instead. This does not recompute or
rewrite the Tencode files.

Run this inside Docker for the training split:

```bash
python scripts/cache_rgb_frames.py \
  --manifest /app/datasets/processed_data/facial-analysis/train/reconstruction_manifest_tencode.csv \
  --cache-root /app/datasets/processed_data/facial-analysis/train/rgb_cache_224 \
  --output-manifest /app/datasets/processed_data/facial-analysis/train/reconstruction_manifest_tencode_rgbcache.csv \
  --image-size 224 \
  --num-workers 16
```

The cache is stored as one uncompressed NPY array per source clip, and the
manifest is rewritten to point to those arrays. Check its size and row count:

```bash
du -sh /app/datasets/processed_data/facial-analysis/train/rgb_cache_224
wc -l /app/datasets/processed_data/facial-analysis/train/reconstruction_manifest_tencode_rgbcache.csv
```

The cache can also be generated for `test` before exporting videos:

```bash
python scripts/cache_rgb_frames.py \
  --manifest /app/datasets/processed_data/facial-analysis/test/reconstruction_manifest_tencode.csv \
  --cache-root /app/datasets/processed_data/facial-analysis/test/rgb_cache_224 \
  --output-manifest /app/datasets/processed_data/facial-analysis/test/reconstruction_manifest_tencode_rgbcache.csv \
  --image-size 224 \
  --num-workers 16
```

The training command below starts with batch size 32 for a 32 GB GPU and
evaluates 10,000 samples per epoch. This avoids a second full pass over all
1.78 million training rows. If CUDA reports out-of-memory, keep the RGB cache
and rerun with `--batch-size 16`.

## 8. Train the Tencode-to-RGB event student

The RGB Faceptor teacher is frozen. The event ViT-Small/16 student and RGB
decoder are trainable. This is the mono-frame version: one Tencode window is
paired with one RGB target and no neighboring RGB context is used.

```bash
cd /app/facial-analysis

export CUDA_VISIBLE_DEVICES=0
export PROCESSED_ROOT=/app/datasets/processed_data/facial-analysis
export PYTHONPATH="/app/facial-analysis:/app/faceptor/faceptor_dir/faceptor_project${PYTHONPATH:+:$PYTHONPATH}"

FACEPTOR_CHECKPOINT="$(find /app/faceptor/faceptor_dir/output \
  -type f \
  -name 'checkpoint_rank0_iter_50000.pth.tar' \
  -print -quit)"

test -f "$FACEPTOR_CHECKPOINT"
test -f "$FACEPTOR_CONFIG"
test -s /app/faceptor/faceptor_dir/pretrain/FaRL-Base-Patch16-LAIONFace20M-ep64.pth

python scripts/train_teacher_student.py \
  --manifest "$PROCESSED_ROOT/train/reconstruction_manifest_tencode_rgbcache.csv" \
  --output-dir /app/output/pretraining/tencode-faceptor-20ep \
  --representation tencode \
  --teacher-type faceptor \
  --teacher-checkpoint "$FACEPTOR_CHECKPOINT" \
  --faceptor-factory facial_analysis.faceptor_factory:make_faceptor_backbone \
  --image-size 224 \
  --sequence-length 1 \
  --event-height 640 \
  --event-width 640 \
  --timestamp-unit us \
  --batch-size 32 \
  --epochs 20 \
  --num-workers 16 \
  --learning-rate 1e-4 \
  --weight-decay 0.05 \
  --reconstruction-weight 1.0 \
  --kd-weight 1.0 \
  --ssim-weight 0.5 \
  --gradient-weight 0.1 \
  --target-ssim 0.90 \
  --target-psnr 25 \
  --target-l1 0.05 \
  --eval-limit 10000 \
  --amp \
  --device cuda:0

```

Training artifacts are written to:

```text
/home/ignacio.bugueno/cachefs/event-facial-analysis/output/pretraining/tencode-faceptor-20ep
```

The trainer writes `best.pt`, `last.pt`, `best_event_teacher.pt`, and
`train_metrics.csv`. The reported SSIM/PSNR values are fit diagnostics because
this proof-of-concept run trains on the selected training subjects; the
validation and test manifests remain available for later evaluation.

## 9. Check metrics and export test videos

After training finishes, inspect the recorded metrics:

```bash
tail -n 5 /app/output/pretraining/tencode-faceptor-20ep/train_metrics.csv
```

The trainer evaluates on the training manifest because this is the
two-subject overfitting experiment. To generate the final held-out test videos
with the layout `events | reconstruction | RGB target`:

```bash
python scripts/make_reconstruction_videos.py \
  --checkpoint /app/output/pretraining/tencode-faceptor-20ep/best.pt \
  --manifest /app/datasets/processed_data/facial-analysis/test/reconstruction_manifest_tencode_rgbcache.csv \
  --output-dir /app/output/pretraining/tencode-faceptor-20ep/test-videos \
  --device cuda:0 \
  --batch-size 1 \
  --num-workers 4
```

The generated MP4 files and `videos.json` are under:

```text
/home/ignacio.bugueno/cachefs/event-facial-analysis/output/pretraining/tencode-faceptor-20ep/test-videos
```
