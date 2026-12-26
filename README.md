# Predicting purchases within 30 minutes

Can the two previous interactions with a product help predict whether a visitor will buy it? This project compares logistic regression and LightGBM on the RetailRocket clickstream.

A shopper views an item, adds it to their cart and views it again. At the third event, the ordered feature records **view → cart**. The unordered feature treats that pair and **cart → view** as the same category. Both models already see the individual events at each position. The experiment tests what an explicit combination adds.

## Results

Average precision on 361,175 held-out examples, including 5,068 positives.

| Model | Baseline | Ordered pair | Unordered pair |
| --- | ---: | ---: | ---: |
| Logistic regression | 0.155960 | 0.165633 | 0.166082 |
| LightGBM | 0.177903 | 0.178068 | 0.178079 |

Pair encoding helped logistic regression. The ordered feature improved average precision by 0.00967, with a 95% paired visitor-bootstrap interval of 0.00754 to 0.01181. The comparison between pair encodings was inconclusive. For LightGBM, both intervals for gains over baseline included zero.

[Logistic regression scores](results/supplementary/ordered_unordered_results.csv) · [Bootstrap intervals](results/supplementary/bootstrap_summary.csv) · [LightGBM scores](results/lightgbm/performance_results.csv) · [LightGBM intervals](results/lightgbm/bootstrap_summary.csv)

## Run the analysis

1. Download [RetailRocket on Kaggle](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset). Create a folder named **data** at the project root and extract **events.csv** into it. The other dataset files are unnecessary.
2. From the repository root, use a fresh Python 3.14 environment. The recorded package versions are in [environment_final.json](results/environment_final.json).

~~~sh
python -m pip install -r requirements.txt
python -m jupyterlab retailrocket_experiments.ipynb
~~~

3. Run [the notebook](retailrocket_experiments.ipynb) from top to bottom. The full experiment processes 2.76 million events and uses 2,000 bootstrap repetitions per comparison. Expect substantial memory use and runtime.
4. Compare **runs/** with the saved summaries under **results/**. The repository excludes raw records, notebook outputs and trained model files.

## Evaluation design

- Group simultaneous views and cart additions by visitor and product. Predict the first observed purchase of that same product in the next 30 minutes. Keep confirmed positives near the end of the log and exclude unresolved negatives.
- Split chronologically and remove the 30 minutes before each boundary. After purging, training contains 1,995,057 examples and validation contains 360,883.
- Start with cumulative counts, history length, the current event and four previous event positions. Compare ordered and unordered encodings of the two preceding groups. The notebook also tests their time gap.
- Resample visitors together with all their predictions. The restricted evaluation uses 30,338 test examples with at least two preceding groups.

Several predictions can refer to one purchase. These results describe example-level ranking on one historical store dataset. They do not measure the effect of an intervention on sales.
