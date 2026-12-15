# Dataset Preparation Guide

This guide describes how to prepare datasets used by PANGAEA and the workspace-specific BioMassters split workflow.

## General layout

Run PANGAEA from `pangea/pangaea-bench` unless an experiment explicitly changes the working directory:

```bash
cd /dss/dsstbyfs02/pn49ci/pn49ci-dss-0000/FM/foundation-model-pipeline/pangea/pangaea-bench
```

Dataset paths are relative to this directory unless an absolute `dataset.root_path` is supplied.

```text
pangea/pangaea-bench/data/
├── pastis/
├── biomassters/
├── croptypemapping/
└── hlsburnscars/
```

## PASTIS-R

PASTIS-R is not downloaded automatically by the PANGAEA BioMassters/Pastis Hydra constructor. The PASTIS configuration has:

```yaml
root_path: ./data/pastis/
auto_download: False
download_url: null
```

Prepare the required layout manually:

```text
pangea/pangaea-bench/data/pastis/
├── metadata.geojson
├── ANNOTATIONS/
├── DATA_S2/
├── DATA_S1ASC/
└── DATA_SPOT/
```

The dataset can be downloaded from Hugging Face and copied into this layout:

```bash
cd /dss/dsstbyfs02/pn49ci/pn49ci-dss-0000/FM/foundation-model-pipeline/pangea/pangaea-bench
hf download IGNF/PASTIS-HD --repo-type dataset --local-dir ./data/pastis
```

Alternatively, place the prepared dataset elsewhere and override:

```bash
dataset.root_path=/absolute/path/to/pastis
```

PASTIS patches are 128 × 128. Most PANGAEA encoders require resizing or otherwise adapting the input, for which `preprocessing=seg_resize` is used. PASTIS is multi-temporal; use `seg_upernet_mt_ltae` for the temporal L-TAE decoder.

Example:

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

## HLS Burn Scars

The HLS Burn Scars dataset has an automatic download URL and can be used directly through `dataset=hlsburnscars` or the THOR-specific `dataset=thor_hlsburnscars` configuration.

The THOR integration uses only RGB-like channels in its first version:

```text
B4  # red
B3  # green
B2  # blue
```

Add more bands to this integration when the THOR channel metadata and PANGAEA preprocessing contract are updated consistently.

## BioMassters

BioMassters is a multi-modal, multi-temporal regression dataset containing Sentinel-1 and Sentinel-2 imagery plus biomass labels. It is large (approximately 200 GB) and PANGAEA does not support its automatic download in the current implementation.

### 1. Download the source files

```bash
cd /dss/dsshome1/00/di54xat/WERKVERTRAG/pangea/pangaea-bench
hf download nascetti-a/BioMassters --repo-type dataset --local-dir ./data/biomassters
```

The download may include split archives, feature archives, biomass labels, and metadata CSV files.

### 2. Recombine and extract split archives

Run the recombination commands in the directory containing the archive fragments.

For training features:

```bash
cat train_features.z{01..13} train_features.zip > train_features_combined.zip
unzip train_features_combined.zip
```

Some archive entries may report damaged headers. Recheck the extracted directory rather than assuming every archive member was recovered.

For test features:

```bash
cat test_features_splits.z{01..04} test_features_splits.zip > test_features_splits_combined.zip
unzip test_features_splits_combined.zip
```

Extract biomass labels:

```bash
unzip train_agbm.zip
# or, if supplied as a tar archive:
tar xvf train_agbm.tar

unzip test_agbm.zip
# or:
tar xvf test_agbm.tar
```

The exact archive name may differ depending on the Hugging Face repository contents.

### 3. Verify the extracted layout

PANGAEA expects these directories below `dataset.root_path`:

```text
biomassters/
├── train_features/
├── train_agbm/
├── test_features/
├── test_agbm/
├── train_Data_list.csv
├── val_Data_list.csv
└── test_Data_list.csv
```

A common extracted layout names the directories `train_features`, `train_agbm`, `test_features`, and `test_agbm`. Move or copy them into the PANGAEA data directory as needed.

### 4. Record successfully extracted files

Create lists containing actual directory entries, not archive members:

```bash
ls train_features | sort > train_features_files.txt
ls train_agbm | sort > train_agbm_files.txt
ls test_features | sort > test_features_files.txt
ls test_agbm | sort > test_agbm_files.txt
```

Inspect the counts and a few entries:

```bash
wc -l *_files.txt
head -n 5 train_features_files.txt
```

A feature file should normally follow the naming pattern:

```text
<chip_id>_S1_<month>.tif
<chip_id>_S2_<month>.tif
```

A label should follow:

```text
<chip_id>_agbm.tif
```

PANGAEA derives both a Sentinel-1 and Sentinel-2 filename from the chip ID and loads up to 12 monthly frames. Missing data for a month is filled as described by the dataset loader.

## BioMassters split creation

PANGAEA reads one chip ID per dataset item. Therefore, the split CSV files must contain **one row per chip ID**, not one row for every Sentinel-1/Sentinel-2 monthly feature file.

The metadata file is commonly named:

```text
The_BioMassters_-_features_metadata.csv.csv
```

For a validation split, use only the original `train` partition. Sample whole chip IDs and remove them from training; never split individual monthly feature rows independently.

The following script is the corrected, reproducible split workflow:

```python
from pathlib import Path
import pandas as pd

work = Path("/dss/dsshome1/00/<user>/WERKVERTRAG/datasets/biomassters")
out = Path("/dss/dsstbyfs02/pn49ci/pn49ci-dss-0000/FM/foundation-model-pipeline/pangea/pangaea-bench/data/biomassters")

metadata = pd.read_csv(work / "The_BioMassters_-_features_metadata.csv.csv")

train_features = set((work / "train_features_files.txt").read_text().split())
train_agbm = set((work / "train_agbm_files.txt").read_text().split())
test_features = set((work / "test_features_files.txt").read_text().split())

# Keep only metadata rows backed by extracted feature files.
train_source = metadata[metadata["split"] == "train"].copy()
train_source = train_source[train_source["filename"].isin(train_features)]

# Require an extracted biomass label for each retained chip.
train_source["label_filename"] = train_source["chip_id"] + "_agbm.tif"
train_source = train_source[train_source["label_filename"].isin(train_agbm)]

# Dedupe by chip ID and split at chip level.
train_chips = train_source.drop_duplicates("chip_id")
val_chips = train_chips.sample(frac=0.20, random_state=42)
train_chips = train_chips.drop(val_chips.index)

# Test metadata is based on chip IDs represented by extracted test features.
test_source = metadata[metadata["split"] == "test"].copy()
test_source = test_source[test_source["filename"].isin(test_features)]
test_chips = test_source.drop_duplicates("chip_id")

out.mkdir(parents=True, exist_ok=True)
train_chips.to_csv(out / "train_Data_list.csv", index=False)
val_chips.to_csv(out / "val_Data_list.csv", index=False)
test_chips.to_csv(out / "test_Data_list.csv", index=False)
```

Use `20%` validation by default if matching the existing workspace workflow. To change the validation ratio, replace `frac=0.20` and keep `random_state=42` for reproducibility.

### Split integrity checks

Before training, verify that train and validation do not share chip IDs:

```python
import pandas as pd

train = pd.read_csv("train_Data_list.csv")
val = pd.read_csv("val_Data_list.csv")
test = pd.read_csv("test_Data_list.csv")

assert train["chip_id"].nunique() == len(train)
assert val["chip_id"].nunique() == len(val)
assert test["chip_id"].nunique() == len(test)
assert set(train["chip_id"]).isdisjoint(val["chip_id"])
print(len(train), len(val), len(test))
```

The PANGAEA BioMassters loader uses:

```text
{split}_Data_list.csv
train_features or test_features
train_agbm or test_agbm
```

For validation, PANGAEA loads the CSV named `val_Data_list.csv`, but uses `train_features` and `train_agbm` internally:

```python
split_path = "train" if split == "val" else split
```

This means all validation chips must exist in the extracted training feature and label directories.

## Archive and CSV names

The workspace has already encountered capitalization and pluralization variants such as:

```text
train_Data_list.csv
train_data_list.csv
test_Data_list.csv
test_data_list.csv
```

PANGAEA expects the exact lowercase `Data` form:

```text
train_Data_list.csv
val_Data_list.csv
test_Data_list.csv
```

Do not rely on a local file such as `train_data_list.csv` unless the PANGAEA loader or dataset path is changed accordingly.

## DOFA band compatibility

Before running DOFA on BioMassters, confirm that every entry in:

```yaml
bands:
  optical:
```

has a wavelength mapping in the DOFA encoder. The auxiliary `CLP` band, if present, is not a standard DOFA wavelength and can cause:

```text
ConfigKeyError: Missing key CLP
```

For normal ten-band Sentinel-2 configuration, remove `CLP` and its corresponding value from:

- `data_mean.optical`
- `data_std.optical`
- `data_min.optical`
- `data_max.optical`

## Typical BioMassters run

After extraction and split CSV creation:

```bash
cd /dss/dsstbyfs02/pn49ci/pn49ci-dss-0000/FM/foundation-model-pipeline/pangea/pangaea-bench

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

For a small test run:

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
