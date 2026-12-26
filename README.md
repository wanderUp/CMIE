# CMIE: Channel Merging Before Independent Embedding

## Project overview

CMIE is a framework for multivariate time series forecasting. Its ChannelMerge module combines information across channels before each channel is embedded and forecast independently. Full-window Phase-wise Embedding (FPE) extracts temporal features at multiple sampling intervals. A shared GPT-2 backbone is adapted with LoRA.

This repository contains the implementation and scripts for the long-term, few-shot, and zero-shot forecasting experiments reported in the accompanying study.

## Datasets

Download the CSV files for the experiments you plan to run. The four Electricity Transformer Temperature (ETT) files are available in the [original ETT-small directory](https://github.com/zhouhaoyi/ETDataset/tree/main/ETT-small). For Weather, Electricity, and Traffic, the links below point to the preprocessed CSV files distributed by [Time-Series-Library](https://github.com/thuml/Time-Series-Library#prepare-data).

| Dataset | CSV download | Path relative to the repository root | Channels | Sampling interval |
| --- | --- | --- | ---: | --- |
| ETTh1 | [ETTh1.csv](https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv) | `datasets/ETT-small/ETTh1.csv` | 7 | 1 hour |
| ETTh2 | [ETTh2.csv](https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh2.csv) | `datasets/ETT-small/ETTh2.csv` | 7 | 1 hour |
| ETTm1 | [ETTm1.csv](https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTm1.csv) | `datasets/ETT-small/ETTm1.csv` | 7 | 15 minutes |
| ETTm2 | [ETTm2.csv](https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTm2.csv) | `datasets/ETT-small/ETTm2.csv` | 7 | 15 minutes |
| Weather | [weather.csv](https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/weather/weather.csv) | `datasets/weather/weather.csv` | 21 | 10 minutes |
| Electricity | [electricity.csv](https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/electricity/electricity.csv) | `datasets/electricity/electricity.csv` | 321 | 1 hour |
| Traffic | [traffic.csv](https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/traffic/traffic.csv) | `datasets/traffic/traffic.csv` | 862 | 1 hour |

Create the directories shown above and keep the original filenames, headers, channel order, and chronological row order. Each row contains a `date` timestamp followed by the numerical observations. The multivariate setting (`--features M`) forecasts all numerical channels. The scripts use `ECL` as the dataset identifier for Electricity.

For example, to prepare ETTh1 from the repository root on Linux:

```bash
mkdir -p datasets/ETT-small
curl -fL https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv \
  -o datasets/ETT-small/ETTh1.csv
head -n 2 datasets/ETT-small/ETTh1.csv
```

The first line should contain `date,HUFL,HULL,MUFL,MULL,LUFL,LULL,OT`. If the data are stored elsewhere, set `--root_path` to the directory and `--data_path` to the CSV filename.

## Environment and requirements

The experiments reported in the paper used Ubuntu 20.04.4 LTS, PyTorch 2.4.1, and an NVIDIA GeForce RTX 4090 GPU. To set up an isolated Python 3.10 environment on Linux, run the following commands from the repository root. The [requirements file](requirements.txt) lists the Python dependencies, including Transformers 4.44.2 and PEFT 0.12.0.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For a specific CUDA build, install PyTorch 2.4.1 first using the [official PyTorch instructions](https://pytorch.org/get-started/previous-versions/#v241), then run the command above. GPT-2 weights and tokenizer files must be available in the local Hugging Face cache or downloadable on the first run.

## Code structure

| Path | Purpose |
| --- | --- |
| `run.py` | Parses the experiment settings, sets the random seed, and starts training or evaluation. |
| `data_provider/data_loader.py` and `data_provider/data_factory.py` | Read the CSV files, split and standardize the series, and construct batches of input and forecast windows. |
| `models/CMIE.py` | Combines channel merging, temporal embedding, channel-aware prompts, GPT-2, and the forecasting head. |
| `layers/CMIE_layer.py` | Implements ChannelMerge and Full-window Phase-wise Embedding (FPE). |
| `exp/` | Implements training, validation, and testing for each forecasting task. |
| `utils/tools.py`, `utils/CMIELoss.py`, and `utils/metrics.py` | Compute channel statistics and groups, define the training loss, and evaluate forecasts. |
| `scripts/` | Provides dataset-specific Bash scripts for the forecasting experiments. |

## Running the code

Run the commands below from the repository root in a Bash shell with the Python environment activated. To train and evaluate CMIE on ETTh1 with 96 historical steps and a 96-step forecast horizon, download only `ETTh1.csv` and run:

```bash
python run.py \
  --task_name long_term_forecast --is_training 1 --model CMIE \
  --model_id ETTh1_CMIE_96_96 --data ETTh1 \
  --root_path ./datasets/ETT-small/ --data_path ETTh1.csv \
  --features M --seq_len 96 --pred_len 96 \
  --merge_threshold 0.5 --merge_layers 1 --d_layers 1 --top_k 5 \
  --gpt_layers 6 --d_model 768 --n_heads 4 \
  --r 4 --lora_alpha 32 --lora_dropout 0.1 --dropout 0.1 \
  --epsilon 0.3 --weight_decay 0 --output_loss mse --lambda_sim 0.01 \
  --batch_size 32 --learning_rate 0.0005 --train_epochs 100 \
  --patience 5 --itr 1 --gpu 0
```

The command trains the model, selects a checkpoint using validation loss, and evaluates it on the test split. To evaluate the saved checkpoint again, repeat the same command with `--is_training 0`. Keep the model ID, data paths, and model settings identical.

### Forecasting scripts

The scripts contain machine-specific GPU indices. On a single-GPU machine, set `gpu=0` at the top of each script you intend to run. The following examples run the forecast horizons 96, 192, 336, and 720. To run just one horizon, change the loop header to `for pred_len in 96`.

```bash
# Long-term forecasting with the full ETTh1 training split
bash scripts/long_term_forecasting/ETTh1.sh

# Few-shot forecasting with the first 10% of the ETTh1 training split
bash scripts/few_shot_forecasting/ETTh1.sh

# Zero-shot transfer from ETTh1 to ETTm1 and ETTm2 (requires all three CSVs)
bash scripts/zero_shot_forecasting/ETTh1.sh
```

For long-term and few-shot forecasting, the script names are `ETTh1.sh`, `ETTh2.sh`, `ETTm1.sh`, `ETTm2.sh`, `weather.sh`, `Electricity.sh`, and `traffic.sh`. The zero-shot scripts use ETTh1 or ETTh2 as the source and evaluate both minute-level ETT datasets. Some scripts also loop over multiple values of `epsilon`.

For a single zero-shot transfer, use the ETTh1 command above with `--task_name zero_shot_forecast`, add `--zero_shot 1 --target_data ETTm1`, and set `--model_id ETTh1_to_ETTm1_CMIE_96_96`. Keep `--data` and `--data_path` set to the source. When running several targets, include the target name in each `--model_id` to prevent later runs from overwriting earlier prediction arrays.

### Reading the results

The terminal reports mean squared error (MSE) and mean absolute error (MAE) on the test windows. Lower values indicate more accurate forecasts. With the default preprocessing, both metrics are computed on standardized data. The ETTh1 example appends its scores to `result_ETTh1.txt`. Few-shot and zero-shot summaries use `result_few_shot_forecast_<dataset>.txt` and `result_zero_shot_forecast_<source>-><target>.txt`.

Each run writes `metrics.npy`, `pred.npy`, and `true.npy` under `results/<setting>/`. The prediction and target arrays have dimensions (test windows, forecast steps, channels). To inspect a run, replace `<setting>` below with the directory name printed at the start of testing.

```python
from pathlib import Path
import numpy as np

folder = Path("results") / "<setting>"
mae, mse, rmse, mape, mspe = np.load(folder / "metrics.npy")
print(f"MSE = {mse:.6f}, MAE = {mae:.6f}")
print(np.load(folder / "pred.npy", mmap_mode="r").shape)
```

For the long-term averages in the paper, run each horizon with seeds 2024, 2025, and 2026. The default `fix_seed` in `run.py` is 2026. Set it separately for each seed and use a distinct model ID per seed to retain the individual results. Average each metric over the four horizons within each seed, then average the three seed means with equal weights.

## Method summary

1. Split each series chronologically into training, validation, and test sets. The ETT loaders use 12, 4, and 4 months, respectively, with 30 days per month. For Weather, Electricity, and Traffic, the training set contains the first 70% of the observations, the test set contains the last 20%, and the intervening observations form the validation set.
2. Fit the scaler on the training portion, compute channel correlations for grouping, and derive channel-aware prompts from training statistics. Few-shot runs use the earliest 10% of the training split for these steps and model fitting. Zero-shot runs reuse the source scaler, channel groups, and prompts when forecasting the target series.
3. Normalize each input window, merge information across channels, and compute phase responses and their pairwise products within each channel. Add the projected prompt to the temporal embedding and process each channel separately with the shared GPT-2 backbone.
4. Optimize the forecasting loss with a response similarity regularizer. Use validation loss for early stopping and report MSE and MAE on the held-out test windows.

## Citation

If you use this implementation, please cite the accompanying manuscript, *Channel merging before independent embedding for multivariate time series forecasting*, and identify the code version used. Please also credit the datasets used in your experiments.

- **ETT**. Zhou, H. et al. (2021). [Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting](https://arxiv.org/abs/2012.07436). AAAI. [Original dataset and citation instructions](https://github.com/zhouhaoyi/ETDataset).
- **Weather, Electricity, and Traffic**. [Time-Series-Library forecasting data](https://huggingface.co/datasets/thuml/Time-Series-Library). The [library documentation](https://github.com/thuml/Time-Series-Library#citation) lists its recommended citations. See also Wu, H. et al. (2021). [Autoformer: Decomposition Transformers with Auto-Correlation for Long-Term Series Forecasting](https://arxiv.org/abs/2106.13008). NeurIPS.

## License and contributions

The original CMIE code is available under the MIT License. The third-party files listed in [LICENSE](https://github.com/wanderUp/CMIE/blob/main/LICENSE) remain subject to the [CC BY-NC 4.0 license](https://creativecommons.org/licenses/by-nc/4.0/) and their original file notices.

Use [GitHub Issues](https://github.com/wanderUp/CMIE/issues) to report bugs or ask questions.
