# README
Author: Simon Sacher
Date: 12/11/2026
Version: 1
Project: Foundation Model Pipeline

# Process
## set up python venv with uv
> uv init
> uv venv
> uv add -r pangea/pangea-bench/requirements.txt


### Notes
- export UV_HTTP_TIMEOUT=60
- MIGHT HAVE TO SWITCH TO CONDA for nvidia??

### later just sync with given pyproject.toml and uv.lock file
> uv sync

### activate venv
> source .venv/bin/activate

## Pangea
> git clone https://github.com/VMarsocci/pangaea-bench.git



### build as package
> cd pangea-bench
> uv pip install --no-build-isolation --no-deps -e .

### download datasets
Go to `/pangea/pangaea-bench/`
- pastis-r: supplied automatically via pangaea
OR 
    > hf download IGNF/PASTIS-HD --repo-type dataset --local-dir ./pastis
- biomassters: supplied via Huggingface. TODO [ ] (ca. 200GB -> leave for proper )
    > hf download nascetti-a/BioMassters --repo-type dataset --local-dir ./biomassters


### test training
> torchrun --nnodes=1 --nproc_per_node=1 pangaea/run.py --config-name=train dataset=croptypemappi
ng encoder=ssl4eo_dino decoder=seg_upernet_mt_ltae preprocessing=seg_resize criterion=cross_entropy task=segmentation

> torchrun --nnodes=1 --nproc_per_node=1 pangea/pangaea-bench/pangaea/run.py --config-name=train dataset=croptypemappi
ng encoder=ssl4eo_dino decoder=seg_upernet_mt_ltae preprocessing=seg_resize criterion=cross_entropy task=segmentation


#### test pastis - runs [x]
> torchrun --nnodes=1 --nproc_per_node=1 pangaea/run.py --config-name=train dataset=pastis dataset.root_path=./data/pastis dataset.auto_download=false encoder=remoteclip decoder=seg_upernet_mt_ltae preprocessing=seg_resize criterion=cross_entropy task.evaluator.inference_mode=whole task=segmentation

#### test biomassters - [ ]
> torchrun --nnodes=1 --nproc_per_node=1 pangaea/run.py --config-name=train dataset=biomassters dataset.root_path=./data/biomassters dataset.auto_download=true encoder=dofa decoder=reg_upernet_mt_ltae preprocessing=reg_default criterion=mse task=regression

##### run on subset
> cd pangea/pangaea-bench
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

### test unet training [x]
Notes: finetune has to be set for unet constructor training. At true, it trains from scratch
> torchrun --standalone --nnodes=1   --nproc-per-node=1 \
  pangaea/run.py \
  --config-name=train \
  dataset=hlsburnscars \
  encoder=unet_encoder \
  decoder=seg_unet \
  preprocessing=seg_resize \
  criterion=cross_entropy \
  task=segmentation \
  num_workers=4 \
  test_num_workers=4 \
  finetune=true

### test thor training [ ]
Define num_workers to 2>1 or depending on allocated hardware.

#### segmentation
> torchrun --standalone --nnodes=1   --nproc-per-node=1 \
  pangaea/run.py \
  --config-name=train \
  dataset=thor_hlsburnscars \
  encoder=thor_vit_tiny \
  decoder=seg_upernet \
  preprocessing=seg_resize \
  criterion=cross_entropy \
  task=segmentation \
  num_workers=2 \
  test_num_workers=2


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

#### regression
> torchrun --standalone --nnodes=1   --nproc-per-node=1 \
  pangaea/run.py \
  --config-name=train \
  dataset=biomassters \
  encoder=thor_vit_tiny \
  decoder=reg_upernet \
  preprocessing=reg_default \
  criterion=mse \
  task=regression \
  num_workers=2 \
  test_num_workers=2

## test inference

## THOR
> git clone

### add thor.py file to pangea/encoders to interface THOR framework
- gpt did well ?!?

### TODO install thor into 
THOR repo not available in the current Python environment; using a compatibility adapter. Install the THOR package or add the repo to PYTHONPATH. Original error: No module named 'thor'

#### installing THOR to the venv
> cd THOR
> uv pip install . 

### Dataset support
#### Thor dataset V2
"S2-10m",
"S2-20m",
"S2-60m",
"S1-10m",


## Pytest
run pytest in root project directory once to test everything working
> cd $FOUNDATION-MODEL-DIRECTORY
> module load gcc/14.2.0
> pytest

### NOTE
- will fail on datasets that cant be automatically downloaded?!
- > module load gcc/14.2.0


# Setup repository

## Git version
> git clone https...fmp.git
> git submodule update --init # updates thor and pangaea

### install as packages into env (also to update venv)
> git submodule foreach "uv pip install --no-build-isolation --no-deps -e ."

### integrate updates from remote
> git submodule update --recursive

> git submodule foreach --recursive git fetch
> git submodule foreach --recursive git pull origin main

## UV version (not tested)
> git clone https...fmp.git
> uv add git+https://github.com/GebTorte/THOR.git
> uv add "pangaea @ git+https://github.com/GebTorte/pangaea-bench.git"

Let uv handle everything. - does not seem to work well.


## Setup for inference
activate python venv
> source .venv/bin/activate
load c++ compiler for torch (needs to be v14.2.0 (tested) or higher)
> module load gcc/14.2.0

### C++ compile error
```bash
module purge
module load gcc/14.2.0
export CC=gcc
export CXX=g++
#export TORCHINDUCTOR_CACHE_DIR=/dss/dsstbyfs02/scratch/00/$USER/torchinductor-$USER

#rm -rf "$TORCHINDUCTOR_CACHE_DIR"
rm -rf ~/.cache/torch
rm -rf ~/.cache/torch_compile_debug

uv sync --reinstall
```
Verify toolchain versions before pytest
```bash
gcc --version
g++ --version
python -c "import torch; print(torch.__version__)"

```
> pytest -v
