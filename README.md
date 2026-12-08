# CMIE

CMIE (Channel Merging Before Independent Embedding) is a framework for multivariate time series forecasting. It merges cross-channel information before independently embedding each channel and uses GPT-2 as the forecasting backbone.

## Environment

The code requires Python, PyTorch, Transformers, PEFT, NumPy, pandas, SciPy, scikit-learn (version 1.2 or later), matplotlib, einops, tqdm and patool. Install a PyTorch version suitable for your CUDA environment, then install the remaining dependencies, for example:

```bash
pip install transformers peft numpy pandas scipy "scikit-learn>=1.2" matplotlib einops tqdm patool
```

GPT-2 model weights and tokenizer files are loaded through Hugging Face. They must be available in the local cache or downloadable when the model is first run.

## Data and execution

Place the datasets under `datasets/` according to the paths in the scripts, or update `--root_path` and `--data_path` in the scripts. For example, the ETTh1 script expects `datasets/ETT-small/ETTh1.csv`.

Run a script from the repository root, adjusting its `gpu` setting to match the available device:

```bash
bash scripts/long_term_forecasting/ETTh1.sh
```

Scripts for long-term, short-term, few-shot and zero-shot forecasting are available in their respective directories under `scripts/`. Model checkpoints are saved under `checkpoints/` by default.
