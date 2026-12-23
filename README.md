# Sentiment classification of Russian product reviews

Final project for the NLP course, autumn 2026. Three-class sentiment (negative, neutral, positive) on [RuReviews](https://github.com/sismetanin/rureviews), 90,000 reviews. The system blends two TF-IDF models with fine-tuned pretrained encoders.

The report is [`report/report.pdf`](report/report.pdf), with its source in `report/report.tex`. Scores on our split are in `results/rureviews/final.json`, scores on the split of the published model in `results/rureviews_reference/final.json`.

## Published results on RuReviews

| System | Macro F1 |
|---|---|
| Word2Vec + CNN, [Smetanin & Komarov, 2019](https://ieeexplore.ieee.org/document/8807792) | 75.45 |
| RuBERT, [Smetanin & Komarov, 2021](https://doi.org/10.1016/j.ipm.2020.102484) | 77.44 |
| XLM-RoBERTa-large, [model card](https://huggingface.co/sismetanin/xlm_roberta_large-ru-sentiment-rureviews) | 78.81 |

## Our results

| System | Macro F1 on our test set |
|---|---|
| Word TF-IDF + LR | 74.60 |
| rubert-tiny2 | 76.48 |
| ruRoBERTa-large, seed 0 | 78.87 |
| XLM-RoBERTa-large, trained by us | 79.13 |
| **Blend of all models** | **79.50** (95% interval 78.83-80.18) |

On the same test set the blend is 0.37 points above our XLM-RoBERTa-large (paired 95% interval 0.02-0.71, McNemar p = 0.063).

### Against the published model

The published scores come from other test samples, so 79.50 and 78.81 are not directly comparable. We ran the published XLM-RoBERTa-large checkpoint on our test set and recovered the split it was trained on.

| Our test reviews | Reviews | Published model | Our blend |
|---|---|---|---|
| Used to train the published model | 9,453 | 86.67 | 79.59 |
| Not used to train it | 4,024 | 79.12 | 79.28 |

On reviews that neither system was trained on, the two are statistically tied (difference 0.16, 95% interval -0.63 to 0.98, McNemar p = 0.774). On the full recovered test part the published checkpoint scores 79.39 in our run; its model card reports 78.81.

### Same data as the published model

We also trained our models on the recovered split, so both systems saw the same 63,000 training reviews. Scores are on its 13,500 test reviews.

| System | Macro F1 |
|---|---|
| Word TF-IDF + LR | 75.94 |
| ruBERT-large | 78.53 |
| RuModernBERT-base | 78.92 |
| XLM-RoBERTa-large, trained by us | 79.25 |
| ruRoBERTa-large | 79.41 |
| Published XLM-RoBERTa-large | 79.39 |
| **Our blend (7 models)** | **79.98** |

The blend is 0.59 points above the published model (paired 95% interval 0.15-1.04, McNemar p = 0.013). One of its seven members, the second XLM-RoBERTa-large run, was interrupted in its third epoch and enters with its best saved epoch. Without it the blend scores 79.88 (interval 0.06-0.94, p = 0.055).

### Prompted LLM

Scores on 1,500 random test reviews.

| System | Macro F1 |
|---|---|
| Qwen3.5-4B (4-bit), zero-shot | 62.72 |
| Qwen3.5-4B (4-bit), 12 examples | 65.65 |
| Word TF-IDF + LR | 75.19 |
| Our blend | 79.17 |

## Reproduce

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

python -m rureviews.stats
python -m rureviews.linear word
python -m rureviews.linear char
python -m rureviews.transformer --model cointegrated/rubert-tiny2 --name rubert_tiny2 --batch 64 --lr 1e-4 --max-len 128
python -m rureviews.evaluate
python -m rureviews.report
```

The comparison with the published checkpoint and the LLM (the LLM needs a running `llama-server` started with `--jinja` and `--slot-save-path`):

```bash
python -m rureviews.published
RUREVIEWS_SPLIT=reference python -m rureviews.published
python -m rureviews.leakage
python -m rureviews.llm --name final_stars_0 --shots 0 --parts test --test-size 1500
python -m rureviews.llm --name final_stars_4 --shots 4 --parts test --test-size 1500
```

`RUREVIEWS_SPLIT=reference` switches every module to the recovered split of the published model and to `results/rureviews_reference/`. `notebooks/06_rureviews_reference_split.ipynb` trains the models on that split. `python -m rureviews.evaluate` and `python -m rureviews.reference`, run with this variable, recompute the blend and the comparison with the published model.

The dataset is downloaded on first use. Large encoders need a GPU: run `notebooks/05_rureviews_gpu.ipynb` in Colab or Kaggle and unpack the resulting archive into `results/rureviews/`.

## Layout

| Path | Contents |
|---|---|
| `rureviews/data.py` | download, 70/15/15 split that keeps repeated texts together |
| `rureviews/linear.py` | TF-IDF with logistic regression |
| `rureviews/transformer.py` | encoder fine-tuning |
| `rureviews/evaluate.py` | blend, ablation, confidence intervals, McNemar test |
| `rureviews/published.py` | scores of the published checkpoint |
| `rureviews/leakage.py` | recovery of the published split, comparison on seen and unseen reviews |
| `rureviews/reference.py` | comparison with the published model on its own split |
| `rureviews/llm.py` | zero-shot and few-shot LLM baseline |
| `rureviews/lora.py` | optional LoRA fine-tuning of FRIDA in notebook 06, not part of the reported results |
| `rureviews/report.py` | tables and figures for the report |
| `results/rureviews/proba/` | validation and test probabilities of each model |
| `results/rureviews_reference/` | probabilities, training logs and scores on the recovered split |
| `results/rureviews_colab_run.zip` | raw output of the GPU notebook: probabilities, training logs and scores, no model weights |

The archive contains the blend without rubert-tiny2 (79.44). The final blend adds rubert-tiny2, trained on a CPU, and scores 79.50; see `results/rureviews/final.json`.

Model and blend selection uses validation data only. The test set is used for the final scores.

`old_assignment/` holds an earlier course assignment on store review ratings and is not part of this project.
