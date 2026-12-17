# CMIE: Channel Merging Before Independent Embedding

## Project overview

CMIE is a framework for multivariate time series forecasting. Its ChannelMerge module combines information across channels before each channel is embedded and forecast independently. Full-window Phase-wise Embedding (FPE) extracts temporal features at multiple sampling intervals. A shared GPT-2 backbone is adapted with LoRA.

This repository contains the implementation and scripts for long-term, short-term, few-shot, and zero-shot forecasting experiments reported in the accompanying study.

## Datasets

The experiments use four ETT datasets (ETTh1, ETTh2, ETTm1, and ETTm2), Weather, Electricity, Traffic, and M4 for short-term forecasting.

- ETT datasets: https://github.com/zhouhaoyi/ETDataset
- Weather, Electricity, and Traffic: dataset links in https://github.com/thuml/Time-Series-Library
- M4: follow the download instructions referenced by the short-term forecasting scripts.

Place the files under `datasets/` using the paths expected by the scripts, or update `--root_path` and `--data_path`. For example, the ETTh1 script expects `datasets/ETT-small/ETTh1.csv`.

## Environment and requirements

The experiments reported in the paper used Ubuntu 20.04.4 LTS, PyTorch 2.4.1, and an NVIDIA GeForce RTX 4090 GPU. The code also requires Transformers, PEFT, NumPy, pandas, SciPy, scikit-learn 1.2 or later, matplotlib, einops, tqdm, and patool. Install a PyTorch build compatible with the local CUDA setup, then install the remaining packages:

```bash
pip install transformers peft numpy pandas scipy "scikit-learn>=1.2" matplotlib einops tqdm patool
```

GPT-2 weights and tokenizer files are loaded through Hugging Face. They must be available in the local cache or downloadable when the model is first run.

## Running the code

Run scripts from the repository root. Adjust the `gpu` setting in a script to match the available device. For example:

```bash
bash scripts/long_term_forecasting/ETTh1.sh
```

Scripts for long-term, short-term, few-shot, and zero-shot forecasting are in the corresponding subdirectories under `scripts/`. Checkpoints are saved under `checkpoints/` by default. Dataset-specific training settings are recorded in the paper.

## Method summary

The workflow loads a dataset, applies the configured chronological split and preprocessing, constructs channel groups and channel-aware prompts from training data, trains CMIE, and evaluates forecasts with MSE and MAE. Few-shot and zero-shot scripts implement the corresponding data settings described in the paper.

## Citation

If you use this implementation, please cite the accompanying CMIE article. Please also cite the original dataset sources listed above when using those datasets. The source code is available at https://github.com/wanderUp/CMIE.git.

## License and contributions

The original CMIE code is available under the MIT License. The third-party code in `data_provider/m4.py`, `utils/losses.py`, and `utils/m4_summary.py` remains subject to the [CC BY-NC 4.0 license](https://creativecommons.org/licenses/by-nc/4.0/) and the notices in the respective file headers.

Use [GitHub Issues](https://github.com/wanderUp/CMIE/issues) to report bugs or ask questions.
