# Foundation Model Training and Inference Guide

This guide summarizes the setup and execution workflow for PANGAEA and THOR in the current workspace. It combines the repository's top-level setup notes with the practical configuration used in PANGAEA.

## 1. Workspace layout

```text
foundation-model-pipeline/
├── .venv/                         # Project virtual environment
├── pangea/pangaea-bench/          # PANGAEA package and Hydra configurations
├── thor/THOR/                     # THOR source and package
├── pretrained_models/             # Downloaded model checkpoints
├── datasets/                      # Dataset manifests and downloaded/converted metadata
└── DOCS.md                        # Troubleshooting history
```

The commands below assume PANGAEA is run from:

```bash
cd /dss/dsstbyfs02/pn49ci/pn49ci-dss-0000/FM/foundation-model-pipeline
```

Adjust paths when an experiment is launched from another directory. PANGAEA dataset paths are generally relative to the current working directory.

## 2. Environment setup (history)

The project environment is managed with `uv`.

```bash
cd /dss/dsstbyfs02/pn49ci/pn49ci-dss-0000/FM/foundation-model-pipeline

uv init                 # Only needed for a new environment
uv venv
uv add -r pangea/pangaea-bench/requirements.txt
uv sync
source .venv/bin/activate
```

Set a network timeout for large downloads if required:

```bash
export UV_HTTP_TIMEOUT=60
```

For compilation and PyTorch operations, load a supported C++ toolchain:

```bash
module purge
module load gcc/14.2.0
export CC=gcc
export CXX=g++
```

Verify the environment:

```bash
gcc --version
g++ --version
python -c "import torch; print(torch.__version__)"
```

If native extensions or TorchInductor fail after an environment change:

```bash
rm -rf ~/.cache/torch
rm -rf ~/.cache/torch_compile_debug
uv sync --reinstall
```

## 3. Install PANGAEA and THOR

From the PANGAEA directory, install PANGAEA as an editable package:

```bash
cd /dss/dsshome1/00/di54xat/WERKVERTRAG/pangea/pangaea-bench
uv pip install --no-build-isolation --no-deps -e .
```

For native THOR support, install or expose THOR in the same environment:

```bash
cd /dss/dsshome1/00/di54xat/WERKVERTRAG/thor/THOR
uv pip install .
```

Alternative repository setup:

```bash
git submodule update --init
 git submodule foreach "uv pip install --no-build-isolation --no-deps -e ."
```

Update submodules with:

```bash
git submodule update --recursive
git submodule foreach --recursive git fetch
git submodule foreach --recursive git pull origin main
```

## 4. PANGAEA execution model

PANGAEA uses Hydra configuration groups. A training command combines:

- `dataset`: dataset location and sensor/band layout
- `encoder`: foundation-model backbone
- `decoder`: task-specific output head
- `preprocessing`: normalization and augmentation
- `criterion`: loss function
- `task`: segmentation or regression trainer/evaluator

Key files are under:

```text
pangaea/pangaea-bench/configs/
├── dataset/
├── encoder/
├── decoder/
├── preprocessing/
├── criterion/
├── task/
├── optimizer/
└── lr_scheduler/
```

All PyTorch distributed launch commands use `torchrun`. Unless otherwise noted, `--nnodes=1` and `--nproc_per_node=1` run a single process on one GPU.

## 5. Dataset preparation

### CropTypeMapping

This is the fastest test workflow and may provide a basic framework smoke test.

```bash
cd /dss/dsshome1/00/di54xat/WERKVERTRAG/pangea/pangaea-bench

torchrun --nnodes=1 --nproc_per_node=1 pangaea/run.py \
  --config-name=train \
  dataset=croptypemapping \
  encoder=ssl4eo_dino \
  decoder=seg_upernet_mt_ltae \
  preprocessing=seg_resize \
  criterion=cross_entropy \
  task=segmentation
```

### PASTIS-R

The PASTIS configuration does not download the dataset automatically. Place PASTIS-HD at:

```text
pangea/pangaea-bench/data/pastis/
```

The directory must contain `metadata.geojson`, `ANNOTATIONS/`, `DATA_S2/`, `DATA_S1ASC/`, and `DATA_SPOT/`.

Optional Hugging Face download:

```bash
cd /dss/dsshome1/00/di54xat/WERKVERTRAG/pangea/pangaea-bench
hf download IGNF/PASTIS-HD --repo-type dataset --local-dir ./pastis
```

When the data is stored in `./data/pastis`, run:

```bash
torchrun --nnodes=1 --nproc_per_node=1 pangaea/run.py \
  --config-name=train \
  dataset=pastis \
  dataset.root_path=./data/pastis \
  dataset.auto_download=false \
  encoder=remoteclip \
  decoder=seg_upernet_mt_ltae \
  preprocessing=seg_resize \
  criterion=cross_entropy \
  task.evaluator.inference_mode=whole \
  task=segmentation
```

### BioMassters

BioMassters is a large, mostly manual dataset setup (approximately 200 GB). It supports S1 and S2 inputs and a multi-temporal regression task.

The expected PANGAEA location is:

```text
pangea/pangaea-bench/data/biomassters/
```

A full Hugging Face download can be started with:

```bash
cd /dss/dsshome1/00/di54xat/WERKVERTRAG/pangea/pangaea-bench
hf download nascetti-a/BioMassters --repo-type dataset --local-dir ./biomassters
```

Split archives must be recombined before extraction:

```bash
cat train_features.z{01..13} train_features.zip > train_features_combined.zip
unzip train_features_combined.zip

cat test_features_splits.z{01..04} test_features_splits.zip > test_features_splits_combined.zip
unzip test_features_splits_combined.zip

unzip train_adbm
# or: tar xvf test_adbm.tar
```

Create train, validation, and test CSV manifests from the downloaded metadata, preserving only filenames that were successfully extracted. Do not add manually downloaded files to PANGAEA until the split and filenames match the configured `root_path`.

### DOFA and BioMassters band compatibility

DOFA resolves every configured optical band to a wavelength. The current BioMassters optical configuration contains ten physical Sentinel-2 bands; auxiliary bands such as `CLP` are not mapped by DOFA and will cause Hydra to fail with `Missing key CLP`.

For normal Sentinel-2 use, remove `CLP` from:

```text
configs/dataset/biomassters.yaml
```

and remove the corresponding entries from `data_mean`, `data_std`, `data_min`, and `data_max`. Do not assume that downloading the DOFA checkpoint is the cause of this error.

## 6. Running PANGAEA experiments

### BioMassters with DOFA

```bash
cd /dss/dsshome1/00/di54xat/WERKVERTRAG/pangea/pangaea-bench

torchrun --standalone --nnodes=1 --nproc_per_node=1 \
  pangaea/run.py --config-name=train \
  dataset=biomassters \
  dataset.root_path=./data/biomassters \
  dataset.auto_download=false \
  encoder=dofa \
  decoder=reg_upernet_mt_ltae \
  preprocessing=reg_default \
  criterion=mse \
  task=regression
```

For a fast one-epoch subset test:

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=1 \
  pangaea/run.py --config-name=train \
  dataset=biomassters \
  dataset.root_path=./data/biomassters \
  dataset.auto_download=false \
  encoder=dofa \
  decoder=reg_upernet_mt_ltae \
  preprocessing=reg_default \
  criterion=mse \
  task=regression \
  limited_label_train=0.01 \
  limited_label_val=0.01 \
  limited_label_strategy=random \
  batch_size=2 \
  test_batch_size=1 \
  num_workers=0 \
  test_num_workers=0 \
  task.trainer.n_epochs=1 \
  task.trainer.eval_interval=1 \
  task.trainer.log_interval=1
```

Use `num_workers=2` or an allocation-dependent value for normal runs rather than blindly copying `0` from the subset example.

### HLS Burn Scars with THOR

The PANGAEA integration uses `dataset/thor_hlsburnscars.yaml`. The first integration is optical-only and uses the RGB-like bands `B4`, `B3`, and `B2`.

```bash
cd /dss/dsshome1/00/di54xat/WERKVERTRAG/pangea/pangaea-bench

torchrun --standalone --nnodes=1 --nproc-per-node=1 \
  pangaea/run.py --config-name=train \
  dataset=thor_hlsburnscars \
  encoder=thor \
  decoder=seg_upernet \
  preprocessing=seg_resize \
  criterion=cross_entropy \
  task=segmentation \
  num_workers=4 \
  test_num_workers=4
```

The same launch can be constrained for debugging:

```bash
  limited_label_train=0.01 \
  limited_label_val=0.01 \
  limited_label_strategy=random \
  batch_size=2 \
  test_batch_size=1 \
  num_workers=0 \
  test_num_workers=0 \
  task.trainer.n_epochs=1 \
  task.trainer.eval_interval=1 \
  task.trainer.log_interval=1
```

## 7. Standalone THOR training

From the THOR repository:

```bash
cd /dss/dsshome1/00/di54xat/WERKVERTRAG/thor/THOR
uv sync
uv run main.py train thor/config/pretrain/final/thor-base.yaml
```

This pretrains THOR from a THOR-specific configuration. It is separate from PANGAEA downstream fine-tuning.

Memory-efficient FlexAttention can be enabled for inference or evaluation:

```bash
USE_FLEX_ATTENTION=1 python your_script.py
```

PyTorch 2.6 or newer is required. Compilation can be disabled with:

```bash
USE_FLEX_ATTENTION=1 COMPILE_FLEX_ATTENTION=0 python your_script.py
```

## 8. Common Hydra overrides

Examples:

```bash
# Dataset location and download behavior
dataset.root_path=/absolute/path/to/data
dataset.auto_download=false

# Shorter run
limited_label_train=0.01
limited_label_val=0.01
limited_label_strategy=random
task.trainer.n_epochs=1

# Batch and worker settings
batch_size=2
test_batch_size=1
num_workers=0
test_num_workers=0

# Disable W&B
use_wandb=false

# Stratified training subset
limited_label_train=0.5
limited_label_strategy=stratified
```

The task, encoder, decoder, preprocessing, and criterion names must correspond to a file in the matching `configs/` subdirectory.

## 9. Testing

Run the project test suite from the workspace root:

```bash
cd /dss/dsshome1/00/di54xat/WERKVERTRAG
module purge
module load gcc/14.2.0
source .venv/bin/activate
pytest -v
```

Some tests require downloadable datasets and may fail or be skipped when no network or dataset access is available. The PASTIS and BioMassters configurations should therefore be validated after the data is provisioned.

## 10. Known integration caveats

- PASTIS is not downloaded by the Hydra constructor; `auto_download=false` requires a manually prepared directory.
- BioMassters is not currently small enough for an ordinary automatic smoke test. Verify the split CSVs and extracted files before launching training.
- DOFA requires wavelength mappings for every configured optical band. `CLP` is a known mismatch for the current BioMassters configuration.
- The PANGAEA THOR adapter currently requires a native THOR installation. If imports from `thor.core.model_registry` or `thor.models.thor_vit` fail, THOR is not active in the environment and PANGAEA training will not fall back to a native model.
- The THOR adapter raises an initialization error if the requested THOR registry model cannot be constructed. Use the compatible THOR package version and verify imports before starting distributed training.
- Relative dataset paths depend on the launch working directory. Prefer running PANGAEA from `pangea/pangaea-bench` as shown above.
