# PRISNS

Official implementation of **PRISNS: Progressive Refinement With Inferred Statistics for Non-Stationary Forecasting of
General Time Series and Electronic Warfare Signals** (manuscript submitted to the IEEE Open Journal of the
Communications Society).

PRISNS is a lightweight end-to-end forecaster for non-stationary multivariate series. It has three parts:

- **Multi-stage progressive refinement (MSPR):** the forecast is decoded from coarse to fine. Low-pass versions of the
  target, derived from the discrete cosine transform (DCT), supervise successive decoder stages, and each stage restores
  a finer frequency band.
- **Learnable statistics analysis (LSA):** handles distribution shift in three steps. LSA normalization uses
  reliability-weighted group statistics of the input data. LSA prediction infers the statistics of the forecast output
  at every stage. LSA denormalization applies those predicted statistics.
- **Spatio-temporal (ST) tokenizer:** condenses the variables and their statistics into compact tokens, so that one
  configuration serves any number of variables.

The repository contains:

- the model;
- the training and evaluation code;
- the configurations of the paper;
- a script that downloads the six long-term forecasting benchmarks;
- the simulators that generate the electronic warfare (EW) datasets PRI, PRI-transition, IQ-PRI and PRI-LFM-PM.

## Repository structure

```
PRISNS/
├── main.py                      training / testing of one run (one dataset, input length, horizon)
├── configs/
│   ├── model/
│   │   ├── prisns_benchmark.yaml    reference configuration, forecasting benchmarks (Table III of the paper)
│   │   ├── prisns_ew.yaml           reference configuration, EW IQ forecasting (PRI, PRI-transition, PRI-LFM-PM)
│   │   └── prisns_iq2pri.yaml       reference configuration, IQ-PRI (PRI curve from the IQ samples)
│   └── data/                    one yaml per dataset (paths relative to the repository root)
├── models/
│   ├── prisns.py                PRISNS (MSPR decoder, LSA, ST tokenizer, encoder, forecaster)
│   ├── prisns_ew.py             PRISNS on EW records (independent records, IQ -> PRI map head)
│   └── components/              DCT simplifier / MSPR bands, LSA, network blocks
├── data/
│   ├── ts_loader.py             benchmark loader (Time-Series-Library split protocol)
│   ├── pri_loader.py            EW loader (stratified random split by class and SNR)
│   └── ew/                      EW simulators and their configurations
├── tools/                       training loop, losses, metrics, profiling (parameters, FLOPs, latency)
├── utils/                       configuration object, seeding, plots
├── scripts/                     dataset download / generation, training and testing scripts
└── tests/smoke_test.py          installation check on synthetic data (CPU, about one minute)
```

## 1. Installation

```bash
conda create -n prisns python=3.10 -y
conda activate prisns
# PyTorch for your CUDA version (see https://pytorch.org/get-started/locally/), e.g.
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
python tests/smoke_test.py       # trains one epoch on a synthetic series, tests the checkpoint, checks the EW model
```

| Package | Required | Tested |
|---|---|---|
| Python | >= 3.9 | 3.10.11 |
| PyTorch | >= 2.0 | 2.7.0 |
| NumPy | >= 1.23, < 2.0 | 1.24.1 |
| pandas | >= 1.5 | 2.1.3 |
| scikit-learn | >= 1.2 | 1.5.1 |
| PyYAML | >= 6.0 | 6.0 |
| matplotlib | >= 3.6 | 3.7.0 |
| fvcore (optional, FLOPs) | >= 0.1.5 | 0.1.5.post20221221 |

The shell scripts need `bash`. On Windows, use Git Bash or WSL, or run the `python main.py` commands of Section 3
directly.

## 2. Data setup

All datasets are placed under `./datasets` (ignored by git), at the paths that the yaml files in `configs/data/`
expect.

### 2.1 Long-term forecasting benchmarks

```bash
bash scripts/download_benchmarks.sh                       # ETTh1, ETTm1, Exchange, Weather, Electricity, Traffic (~250 MB)
DATASETS="ETTh1 Weather" bash scripts/download_benchmarks.sh   # a subset
```

The CSV files are downloaded from the Hugging Face mirror of the Time-Series-Library datasets
(`thuml/Time-Series-Library`, CC BY 4.0). The same files are also linked from the
[Time-Series-Library](https://github.com/thuml/Time-Series-Library) README on Google Drive and Baidu Drive.

To download them manually, place them as follows:

```
datasets/ETT-small/ETTh1.csv   datasets/ETT-small/ETTm1.csv   datasets/exchange_rate/exchange_rate.csv
datasets/weather/weather.csv   datasets/electricity/electricity.csv   datasets/traffic/traffic.csv
```

### 2.2 EW datasets

The EW datasets are generated locally by the simulators in `data/ew`. The seeds are fixed in their configurations,
so the generated records are reproducible.

```bash
bash scripts/generate_ew_datasets.sh                          # all three pickles (several hours on one CPU)
ONLY="transition" bash scripts/generate_ew_datasets.sh        # pri | transition | lfm_pm
NUM_SAMPLES=10 OUT=datasets/ew_small bash scripts/generate_ew_datasets.sh   # a small copy for a quick test
```

| Dataset | Simulator | Records | Record length | Pickle |
|---|---|---|---|---|
| PRI | `data/ew/pri_lfm.py` | 6 PRI types × 3 SNRs (10/15/20 dB) × 4000 = 72 000 | 2048 IQ samples | `datasets/ew/pri_lfm_v11/pri_lfm_v11.pkl` |
| PRI-transition | `data/ew/ew_scenes_gen.py` | 9 mode transitions × 3 SNRs × 4000 = 108 000 | 2048 IQ samples | `datasets/ew/pri_lfm_transition_v11/pri_lfm_transition_v11.pkl` |
| IQ-PRI | records of PRI-transition | 108 000 | 1024 IQ samples → PRI curve of 256 points | (same pickle as PRI-transition) |
| PRI-LFM-PM | `data/ew/pri_lfm_cpm_build.py` | 24 classes × 3 SNRs × 2000 = 144 000 | 256 IQ samples | `datasets/ew/pri_lfm_cpm_v11/pri_lfm_cpm_v11.pkl` |

The pickles of PRI and PRI-transition take several GB each.

## 3. Training

All runs use the training protocol of the paper:

- Adam with learning rate 10⁻⁴, multiplied by 0.8 every 8 epochs;
- batch size 64 and seed 1995;
- at most 100 epochs on the benchmarks and 50 on the EW datasets;
- early stopping after 20 epochs without a new best validation MAE.

The test split is evaluated at every new best validation epoch. The reported result is that of the checkpoint with the
lowest validation error.

```bash
bash scripts/run_benchmark.sh     # 6 benchmarks x horizons 96 / 192 / 336 / 720, input length 96
bash scripts/run_ew.sh            # PRI, PRI-transition (1024 -> 128..1024), PRI-LFM-PM (96 -> 64 / 128 / 160), IQ-PRI (1024 -> 256)

# selections and device
DATASETS="ETTh1 Weather" PRED_LENS="96 336" DEVICE=cuda:1 bash scripts/run_benchmark.sh
DATASETS="PRI_transition" PRED_LENS="512" bash scripts/run_ew.sh
```

A single run with `main.py`:

```bash
python main.py --cfg_model configs/model/prisns_benchmark.yaml --cfg_data configs/data/ett_h1.yaml \
    --seq_len 96 --pred_len 336 --enc_in 7 --epochs 100 --device cuda:0 --store_dir experiments/prisns_ETTh1_sl96_pl336

python main.py --cfg_model configs/model/prisns_ew.yaml --cfg_data configs/data/pri_transition.yaml \
    --seq_len 1024 --pred_len 512 --enc_in 2 --epochs 50 --store_dir experiments/prisns_PRI_transition_sl1024_pl512

python main.py --cfg_model configs/model/prisns_iq2pri.yaml --cfg_data configs/data/iq_pri.yaml \
    --seq_len 1024 --pred_len 256 --enc_in 2 --set output_channel=1 --epochs 50
```

Lengths and the number of variables are command-line arguments; the model configurations do not depend on them.
Any configuration key can be overridden with `--set key=value`. For example, `--set dropout=0.1` is used on
Electricity and Traffic by `scripts/run_benchmark.sh`.

Each run directory (`experiments/<run>/`) contains:

| File | Content |
|---|---|
| `metrics.json` | test MSE / MAE at the best validation epoch, parameters, FLOPs per sample, latency |
| `results.txt` | per-epoch log |
| `checkpoints/best_new.pt` | checkpoint with the lowest validation error |
| `checkpoints/last.pt` | last checkpoint |
| `checkpoints/init.pt` | closed-form start |
| configs and model code | the configurations and the model code of the run |

To collect all runs into one table:

```bash
python tools/collect_metrics.py experiments          # markdown table + experiments/results.csv
```

## 4. Testing a trained model

```bash
bash scripts/test.sh experiments/prisns_ETTh1_sl96_pl336             # evaluates checkpoints/best_new.pt -> <run>/test/metrics.json
# or directly
python main.py --mode test --cfg_model configs/model/prisns_benchmark.yaml --cfg_data configs/data/ett_h1.yaml \
    --seq_len 96 --pred_len 336 --enc_in 7 --weight_dir experiments/prisns_ETTh1_sl96_pl336/checkpoints/best_new.pt
```

The lengths and the number of variables must be those of the training run. The MSE and MAE are computed over the
whole test split in the standardized units of the benchmark loader, the protocol of the Time-Series-Library. On the
EW datasets they are computed in the units of the loader.

## 5. Reference configuration

| Module | Setting |
|---|---|
| LSA normalization | M = 6 groups (S_in = 96) / 16 groups (S_in = 1024), statistics floor 0.05 of the training std |
| LSA prediction | one read-out per MSPR stage, bounds Γ_m = Γ_s = 3 |
| ST tokenizer | segment length P = 16, stride 8, at most 16 token rows |
| Encoder | one Transformer block, d = 32, 2 heads, FFN width 2d |
| MSPR decoder | K = 5 stages |
| Losses | λ_st = 0.25 (stage loss), λ_q = 0.3 (statistics loss), MAE forecast loss |

The same configuration is used on all datasets. On ETTh1 (C_in = 7, S_in = S_out = 96), the model has 50 206
parameters.

`configs/model/*.yaml` also contain the switches of the variants that were studied during development, including
the ablation studies of the paper. They must keep their values to reproduce the paper.

## 6. Notes

- **Baselines.** The baselines of the paper (PatchTST, iTransformer, TimesNet, S-Mamba, FreEformer, FilterNet,
  Amplifier, PULSE, TimeBase, PhaseFormer) were run with their official implementations. They are not part of this
  repository.
- **Reproducibility.** The results of the paper are single runs with seed 1995. GPU kernels are not bitwise
  deterministic, so repeated runs can differ slightly.

## Citation

```bibtex
@article{le2026prisns,
  title   = {{PRISNS}: Progressive Refinement With Inferred Statistics for Non-Stationary Forecasting of General Time
             Series and Electronic Warfare Signals},
  author  = {Le, Quang and Mousazadeh, Sepideh and Chan, Francois and D'Amours, Claude and Kim, Il-Min and
             Du, Huai-Jing and Dilkes, Fred A.},
  journal = {IEEE Open Journal of the Communications Society},
  note    = {submitted},
  year    = {2026}
}
```

## Acknowledgment

This work was supported by Defence Research and Development Canada (DRDC), Ottawa.

## License

[To be chosen by the authors before the repository is made public, e.g. MIT or Apache-2.0.] The benchmark datasets
are distributed by their providers under their own licenses (the Time-Series-Library mirror: CC BY 4.0).
