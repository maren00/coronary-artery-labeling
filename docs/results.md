# Full results

All experiments use the 40 training cases of the public ASOCA dataset, relabeled by segment.

## Classical classifiers: accuracy per centerline point

70/30 split by case within each condition (Normal, Diseased), random seed 42. The test set has 4,612 points for the right artery (RCA) and 7,479 for the left (LCA).

| Model | Coordinates RCA | Coordinates LCA | Graph features RCA * | Graph features LCA * |
|---|---|---|---|---|
| Random Forest | 0.67 | 0.35 | 0.92 | 0.55 |
| Gradient Boosting | 0.67 | 0.36 | 0.93 | 0.51 |
| Extra Trees | 0.67 | 0.34 | 0.92 | 0.55 |
| XGBoost | 0.67 | 0.34 | 0.90 | 0.52 |
| Decision Tree | 0.65 | 0.33 | 0.89 | 0.50 |
| AdaBoost | 0.56 | 0.37 | 0.70 | 0.47 |
| LightGBM | 0.68 | 0.32 | 0.91 | 0.51 |
| CatBoost | 0.65 | 0.34 | 0.91 | 0.53 |
| Histogram Gradient Boosting | 0.68 | 0.32 | 0.90 | 0.52 |
| Logistic Regression | 0.70 | **0.44** | **0.93** | **0.57** |
| Perceptron | 0.58 | 0.18 | – | 0.47 |
| Ridge | 0.67 | 0.40 | 0.83 | 0.51 |
| SVM (RBF) | **0.71** | 0.38 | – | 0.50 |
| KNN | 0.63 | 0.32 | – | 0.46 |
| Gaussian Naive Bayes | 0.71 | 0.39 | – | 0.51 |
| LDA | 0.68 | 0.40 | – | 0.56 |
| QDA | 0.70 | 0.44 | – | 0.50 |
| MLP | 0.66 | 0.34 | – | 0.50 |

\* These features include the node index, which follows the order of the reference labels. The scores are inflated; corrected values are in the rerun below.

– Left out because two records of the experiment give different values. The rerun below has all models.

![Mean absolute logistic regression coefficient per feature for the right coronary artery; the node index dominates](../assets/feature_importance_rca.png)

*Right artery, original experiment: the node index dominates the model, which is how the leak was noticed.*

## Later rerun: graph features without the leak

Measured after the original experiments, on the same 40 cases and the same test split (identical point counts for every segment). Feature code and model settings are unchanged; library builds differ slightly.

| Model | RCA with index | RCA without index | LCA with index | LCA without index |
|---|---|---|---|---|
| Random Forest | 0.91 | 0.76 | 0.54 | 0.36 |
| Gradient Boosting | 0.93 | 0.79 | 0.51 | 0.37 |
| Extra Trees | 0.92 | 0.76 | 0.55 | 0.36 |
| XGBoost | 0.90 | 0.76 | 0.53 | 0.35 |
| Decision Tree | 0.89 | 0.71 | 0.53 | 0.32 |
| AdaBoost | 0.70 | 0.62 | 0.37 | 0.39 |
| LightGBM | 0.91 | 0.77 | 0.53 | 0.34 |
| CatBoost | 0.90 | 0.74 | 0.54 | 0.34 |
| Histogram Gradient Boosting | 0.91 | 0.76 | 0.54 | 0.34 |
| Logistic Regression | 0.93 | 0.79 | 0.58 | 0.44 |
| Perceptron | 0.86 | 0.70 | 0.45 | 0.31 |
| Ridge | 0.83 | 0.75 | 0.52 | 0.45 |
| SVM (RBF) | 0.92 | 0.76 | 0.49 | 0.39 |
| KNN | 0.86 | 0.72 | 0.47 | 0.32 |
| Gaussian Naive Bayes | 0.84 | 0.75 | 0.52 | 0.38 |
| LDA | 0.92 | 0.77 | 0.55 | 0.43 |
| QDA | 0.89 | 0.67 | 0.50 | 0.37 |
| MLP | 0.91 | 0.74 | 0.45 | 0.36 |

Dropping the index leaves a small dependence on row order, because sibling branches are visited in that order. Shuffling the points of each case removes it. Logistic regression without the index, over five shuffles:

| Artery | Mean | Values |
|---|---|---|
| RCA | 0.780 | 0.760, 0.784, 0.786, 0.780, 0.791 |
| LCA | 0.441 | 0.435, 0.446, 0.451, 0.431, 0.442 |

These are the numbers to use when judging the method.

## nnU-Net: Dice per segment and fold

3D full-resolution configuration, 2000 epochs, 5-fold cross-validation with 8 validation cases per fold. Segments 15 and 18 do not occur in the dataset.

| Segment | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean |
|---|---|---|---|---|---|---|
| 1 pRCA | 0.766 | 0.898 | 0.794 | 0.855 | 0.801 | 0.823 |
| 2 mRCA | 0.733 | 0.832 | 0.794 | 0.794 | 0.651 | 0.761 |
| 3 dRCA | 0.740 | 0.624 | 0.802 | 0.774 | 0.619 | 0.712 |
| 4 R-PDA | 0.375 | 0.000 | 0.000 | 0.465 | 0.000 | 0.168 |
| 5 LM | 0.802 | 0.848 | 0.831 | 0.741 | 0.830 | 0.811 |
| 6 pLAD | 0.799 | 0.846 | 0.809 | 0.668 | 0.777 | 0.780 |
| 7 mLAD | 0.673 | 0.636 | 0.469 | 0.526 | 0.541 | 0.569 |
| 8 dLAD | 0.689 | 0.000 | 0.586 | 0.652 | 0.000 | 0.385 |
| 9 D1 | 0.358 | 0.000 | 0.000 | 0.222 | 0.000 | 0.116 |
| 10 D2 | 0.085 | 0.000 | 0.000 | 0.192 | 0.000 | 0.055 |
| 11 pLCx | 0.723 | 0.783 | 0.749 | 0.577 | 0.488 | 0.664 |
| 12 OM1 | 0.108 | 0.000 | 0.000 | 0.087 | 0.000 | 0.039 |
| 13 LCx | 0.383 | 0.585 | 0.503 | 0.502 | 0.458 | 0.486 |
| 14 OM2 | 0.076 | 0.000 | 0.000 | 0.063 | 0.000 | 0.028 |
| 16 R-PLB | 0.426 | 0.000 | 0.000 | 0.453 | 0.000 | 0.176 |
| 17 RI | 0.000 | 0.000 | 0.000 | 0.235 | 0.000 | 0.047 |
| 19 tertiary | 0.229 | 0.000 | 0.000 | 0.266 | 0.000 | 0.099 |
| **Mean** | 0.468 | 0.356 | 0.373 | 0.475 | 0.304 | |

Segments 4, 9, 10, 12, 14, 16 and 19 are present in the reference of folds 1, 2 and 4, so their zeros are missed vessels and not missing data. In fold 0, segment 17 does not occur in the reference.
