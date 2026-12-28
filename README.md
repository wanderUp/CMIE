# CMIE: Channel Merging Before Independent Embedding

## Project description

This repository provides the PyTorch implementation of *Channel merging before independent embedding for multivariate time series forecasting*. CMIE incorporates information from related variables into each channel’s history before embedding and forecasting each channel independently. The scripts cover long-term, few-shot, and zero-shot forecasting.

## Dataset information

Download the CSV files needed for your experiment and save them at the paths below. The four ETT files come from [ETDataset](https://github.com/zhouhaoyi/ETDataset/tree/main/ETT-small). Weather, Electricity, and Traffic use the preprocessed files from [Time-Series-Library](https://github.com/thuml/Time-Series-Library#prepare-data).

| Dataset | CSV download | Path relative to the repository root | Channels | Sampling interval |
| --- | --- | --- | ---: | --- |
| ETTh1 | [ETTh1.csv](https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv) | `datasets/ETT-small/ETTh1.csv` | 7 | 1 hour |
| ETTh2 | [ETTh2.csv](https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh2.csv) | `datasets/ETT-small/ETTh2.csv` | 7 | 1 hour |
| ETTm1 | [ETTm1.csv](https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTm1.csv) | `datasets/ETT-small/ETTm1.csv` | 7 | 15 minutes |
| ETTm2 | [ETTm2.csv](https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTm2.csv) | `datasets/ETT-small/ETTm2.csv` | 7 | 15 minutes |
| Weather | [weather.csv](https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/weather/weather.csv) | `datasets/weather/weather.csv` | 21 | 10 minutes |
| Electricity | [electricity.csv](https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/electricity/electricity.csv) | `datasets/electricity/electricity.csv` | 321 | 1 hour |
| Traffic | [traffic.csv](https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/traffic/traffic.csv) | `datasets/traffic/traffic.csv` | 862 | 1 hour |

Keep the original header and column order. Each row contains a timestamp (`date`) followed by one observation per channel.

## Code structure

- [run.py](run.py) reads the experiment settings and starts training or evaluation.
- [data_provider/](data_provider/) loads the CSV files and builds input and forecast windows.
- [models/CMIE.py](models/CMIE.py) defines the model. [layers/CMIE_layer.py](layers/CMIE_layer.py) implements ChannelMerge and Full-window Phase-wise Embedding (FPE).
- [exp/](exp/) contains the training and evaluation loops. [utils/](utils/) provides channel grouping, loss functions, and metrics.
- [scripts/](scripts/) contains Bash scripts organized by task and dataset.

## Requirements

The experiments used Ubuntu 20.04.4 LTS, PyTorch 2.4.1, and an NVIDIA GeForce RTX 4090. From the repository root, create a Python 3.10 environment and install the [dependencies](requirements.txt).

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The first run requires internet access to download the GPT-2 weights and tokenizer unless they are already cached.

## Running the experiments

Choose one of the following commands and run it from the repository root. On a single GPU, set `gpu=0` in the selected script first.

| Task | Command | Required data |
| --- | --- | --- |
| Long-term | `bash scripts/long_term_forecasting/ETTh1.sh` | ETTh1 |
| Few-shot | `bash scripts/few_shot_forecasting/ETTh1.sh` | ETTh1 |
| Zero-shot | `bash scripts/zero_shot_forecasting/ETTh1.sh` | ETTh1, ETTm1, ETTm2 |

Each script uses 96 input steps and runs forecast horizons of 96, 192, 336, and 720 steps. The terminal reports test MSE and MAE. Each run saves metrics, predictions, and observations in `results/<setting>/`. Use distinct `--model_id` values to keep results from different runs.

## Methodology

The data loaders split each series chronologically. ETT uses 12 months for training, 4 for validation, and 4 for testing. Weather, Electricity, and Traffic use a 70%/10%/20% split. The training data determine the scaling parameters, channel groups, and channel-aware prompts. Few-shot experiments use the first 10% of the training split. Zero-shot experiments apply the source training statistics, groups, and prompts to the target data.

ChannelMerge uses correlations to group channels and attention to exchange information across groups. FPE combines convolution responses at several sampling intervals with products of responses across phases. CMIE adds each projected prompt to its channel embedding and processes each channel separately with a shared GPT-2 backbone adapted through LoRA.

For the long-term results, set `fix_seed` in `run.py` to 2024, 2025, and 2026 in turn. Average each metric over the four horizons for each seed, then average the three seed means.

## Citations

When using CMIE, cite the paper named above and specify the code version. Please also credit the datasets used in your experiments.

- ETT follows the [dataset authors’ citation guidance](https://github.com/zhouhaoyi/ETDataset) for [Informer](https://arxiv.org/abs/2012.07436) (Zhou et al., AAAI 2021).
- For Weather, Electricity, and Traffic, see the [Time-Series-Library data collection](https://huggingface.co/datasets/thuml/Time-Series-Library), its [citation guidance](https://github.com/thuml/Time-Series-Library#citation), and [Autoformer](https://arxiv.org/abs/2106.13008) (Wu et al., NeurIPS 2021).

## License and contributions

The original CMIE code uses the MIT License. The third-party files listed in [LICENSE](https://github.com/wanderUp/CMIE/blob/main/LICENSE) retain their original notices and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) terms.

For bug reports or proposed changes, open a [GitHub issue](https://github.com/wanderUp/CMIE/issues). Include the script and error message when reporting a failed run.
