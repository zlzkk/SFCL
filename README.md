<div align="center">

# SFCL

### Sentiment Field-Guided Complementary Cue Learning for Multimodal Sentiment Analysis

M. Zhu · Y. Pan · N. Xiang · Z. Li · T. Lei · K. Wang · Y. Cao · Z. Xu

![Python](https://img.shields.io/badge/Python-3.8-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-1.12.1-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-11.3-76B900?logo=nvidia&logoColor=white)

[Overview](#overview) · [Results](#results) · [Setup](#setup) · [Data](#data) · [Training](#training) · [Citation](#citation)

</div>

## Overview

**What do a speaker’s voice and facial expressions tell us beyond the words they use?** SFCL models the sentiment expressed in text, then uses that representation to identify complementary acoustic and visual cues.

![SFCL architecture showing feature extraction, textual sentiment field construction and calibration of non-textual evidence](assets/framework.png)

1. **Lexical-Contextual Sentiment Field (LCSF)** combines lexical polarity with contextual token representations to construct a sentiment field with positive, neutral and negative components.
2. **Sentiment-Field-Guided Non-textual Complementary Cue Calibration (SFGC)** groups acoustic and visual evidence by polarity, suppresses components aligned with the text field and estimates the reliability of the remaining cues for prediction.

## Results

Main-table results reported in the paper. Lower MAE is better. Higher values are better for the other metrics.

| Dataset | MAE ↓ | Corr ↑ | Acc-2 (%) ↑ | F1 (%) ↑ |
| :--- | ---: | ---: | ---: | ---: |
| CMU-MOSI | 0.583 | 0.865 | 88.48 / **90.55** | 88.41 / **90.52** |
| CMU-MOSEI | 0.533 | 0.803 | 85.19 / **87.31** | 85.40 / **87.23** |
| CH-SIMS | 0.434 | 0.606 | **82.99** | **82.67** |

For MOSI and MOSEI, paired scores show **negative vs. non-negative** followed by **negative vs. positive** (zero labels excluded).

## Setup

The paper uses Python 3.8.10, PyTorch 1.12.1 and CUDA 11.3 on an NVIDIA RTX 4090 (24 GB).

```bash
git clone https://github.com/zlzkk/SFCL.git
cd SFCL
conda create -n sfcl python=3.8.10 -y
conda activate sfcl
pip install -r requirements.txt
```

## Data

Download [CMU-MOSI and CMU-MOSEI](https://drive.google.com/drive/folders/1_u1Vt0_4g0RLoQbdslBwAdMslEdW1avI?usp=sharing) or [CH-SIMS](https://thuiar.github.io/sims.github.io/chsims) ([download](https://drive.google.com/drive/folders/1oplJ15kdS_OK0wHXycI8p77jnmwAHhbG?usp=sharing)). Place the files under `dataset/`. If you already have the training files in the last column, skip preprocessing.

| Dataset | Input | Script | Training file |
| --- | --- | --- | --- |
| MOSI | `unaligned_50.pkl` | [English](dataset/preprocess_english_gmm.py) | `unaligned_504.pkl` |
| MOSEI | `unaligned_50.pkl` | [English](dataset/preprocess_english_gmm.py) | `MOunaligned_504mo.pkl` |
| CH-SIMS | `unaligned_39.pkl` | [Chinese](dataset/preprocess_chinese_gmm.py) | `unaligned_3921.pkl` |

<details>
<summary><strong>Preprocessing instructions</strong></summary>

Process MOSI and MOSEI separately. Set `INPUT_PKL` and `OUTPUT_PKL` at the top of the English script for each run. The default output is for MOSEI. Set it to `unaligned_504.pkl` for MOSI.

Place the English and Chinese Stanza resources under `dataset/stanza_resources/en/` and `dataset/stanza_resources/zh/`, respectively.

The language preprocessing resources are:

- Stanza pretrained models: https://stanfordnlp.github.io/stanza/download_models.html
- Stanza available model list: https://stanfordnlp.github.io/stanza/available_models.html
- SentiWordNet for English sentiment polarity: https://github.com/aesuli/sentiwordnet
- NLTK SentiWordNet interface: https://www.nltk.org/api/nltk.corpus.reader.sentiwordnet.html
- NTUSD for Chinese sentiment polarity: https://github.com/ntunlplab/NTUSD

For English preprocessing, prepare the required NLTK corpora:

```python
import nltk
nltk.download("wordnet")
nltk.download("omw-1.4")
nltk.download("sentiwordnet")
```

For Chinese preprocessing, place NTUSD-style lexicon files here:

```text
dataset/1/positive.txt
dataset/1/negative.txt
```

Run the script for your dataset from the `dataset/` directory.

```bash
cd dataset
python preprocess_english_gmm.py  # MOSI or MOSEI
python preprocess_chinese_gmm.py  # CH-SIMS
cd ..
```

</details>

## Pretrained Model

English experiments use the RoBERTa-based SentiLARE encoder. Download the SentiLARE files from:

```text
https://drive.google.com/file/d/1onz0ds0CchBRFcSc_AkTLH_AZX_iNTjO/view?usp=share_link
```

Put the English encoder files under:

```text
pretrained_model/sentilare_roberta/
```

Required files:

```text
config.json
pytorch_model.bin
vocab.json
merges.txt
tokenizer_config.json
special_tokens_map.json
```

Chinese experiments use the BERT-based SentiLARE encoder. Prepare a BERT-compatible Chinese checkpoint from:

```text
https://huggingface.co/google-bert/bert-base-chinese
```

Put the Chinese encoder files under:

```text
pretrained_model/sentilare_bert/
```

Required files:

```text
config.json
pytorch_model.bin
vocab.txt
```

## Training

Use the main-table settings for each dataset:

```bash
python train.py --dataset mosi
python train.py --dataset mosei
python train.py --dataset sims
```

| Dataset | Learning rate | Batch size |
| --- | --- | --- |
| CMU-MOSI | 7e-5 | 64 |
| CMU-MOSEI | 2e-5 | 128 |
| CH-SIMS | 4e-5 | 64 |

### Hyperparameter search

Use `--search` with parameter names to search selected dimensions of the grid in Section IV-A. The other parameters keep their configured values. For example, to search learning rate and batch size with the shared settings in Table II:

```bash
python train.py --dataset mosi --search learning_rate train_batch_size --save_model outputs/mosi.pt
```

Use `--search` alone for the full grid of 419,904 combinations per dataset defined in [train.py](train.py). The search selects the configuration and epoch with the lowest validation MAE and evaluates the selected weights on the test set. The optional `--save_model` path stores the selected weights, hyperparameters and metrics.

## Citation

If you find this work or code useful, please cite our paper:

> M. Zhu, Y. Pan, N. Xiang, Z. Li, T. Lei, K. Wang, Y. Cao, and Z. Xu, “Sentiment Field-Guided Complementary Cue Learning for Multimodal Sentiment Analysis.”
