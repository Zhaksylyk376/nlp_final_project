# Sentiment classification of Russian product reviews

Final project for the NLP course, autumn 2026. Three-class sentiment (negative, neutral, positive) on [RuReviews](https://github.com/sismetanin/rureviews), 90,000 reviews. The system blends two TF-IDF models with fine-tuned pretrained encoders.

The report is in `report/report.tex`. All scores are in `results/rureviews/final.json`.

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

The authors of the published results used their own test samples of the same corpus, so the comparison with our scores is not on identical test data.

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

The dataset is downloaded on first use. Large encoders need a GPU: run `notebooks/05_rureviews_gpu.ipynb` in Colab or Kaggle and unpack the resulting archive into `results/rureviews/`.

## Layout

| Path | Contents |
|---|---|
| `rureviews/data.py` | download, 70/15/15 split that keeps repeated texts together |
| `rureviews/linear.py` | TF-IDF with logistic regression |
| `rureviews/transformer.py` | encoder fine-tuning |
| `rureviews/evaluate.py` | blend, ablation, confidence intervals, McNemar test |
| `rureviews/report.py` | tables and figures for the report |
| `results/rureviews/proba/` | validation and test probabilities of each model |
| `results/rureviews_colab_run.zip` | raw output of the GPU notebook: probabilities, training logs and scores, no model weights |

The archive contains the blend without rubert-tiny2 (79.44). The final blend adds rubert-tiny2, trained on a CPU, and scores 79.50; see `results/rureviews/final.json`.

Model and blend selection uses validation data only. The test set is used for the final scores.

The remaining files (`src/`, notebooks 01-04, scripts in the root) belong to an earlier course assignment on store review ratings and are not part of this project. The old `results/rureviews_*.json` files were tuned and scored on the same split and are superseded by `results/rureviews/`.
