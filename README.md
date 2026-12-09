# Machine Learning Foundations: From EDA to Transformers

Ten hands-on notebooks covering the core machine learning workflow, from exploratory data analysis and classical models to deep learning for images and text. I completed them as weekly assignments for my **Machine Learning & Data Mining** course.

Each notebook implements the required functions, checks them with self-tests, and records held-out scores in a shared benchmark table (`common/benchmark_results.csv`). That table lets me compare models fairly across weeks.

## Highlights

| # | Topic | Dataset | Best model | Result |
|---|---|---|---|---|
| 01 | [Exploratory data analysis & feature engineering](01_exploratory_data_analysis/titanic_eda.ipynb) | Titanic | – | Data audit, missing-value analysis, cleaning, engineered features |
| 02 | [Time series forecasting](02_time_series_forecasting/air_passengers_arima.ipynb) | Air Passengers | Seasonal naive | RMSE 77.0 (vs 107.8 for ARIMA(2,1,1)) |
| 03 | [Regression & classification baselines](03_regression_classification/diabetes_wine_baselines.ipynb) | Diabetes / Wine | Ridge / Logistic regression | R² 0.49 / Accuracy 1.00 |
| 04 | [SVMs & hyperparameter tuning](04_svm_tuning/digits_svm.ipynb) | Digits | RBF SVM | Accuracy 0.980 |
| 05 | [Decision trees & ensembles](05_trees_ensembles/wine_trees_ensembles.ipynb) | Wine | Random forest / Bagging | Accuracy 1.00 (single tree: 0.956) |
| 06 | [Gradient boosting & SHAP explainability](06_boosting_shap/breast_cancer_boosting_shap.ipynb) | Breast Cancer Wisconsin | HistGradientBoosting | Accuracy 0.965, ROC-AUC 0.994 |
| 07 | [Clustering & PCA](07_clustering_pca/iris_clustering_pca.ipynb) | Iris | K-means (k=3) | ARI 0.62 |
| 08 | [Neural networks (MLP)](08_neural_networks_mlp/digits_mlp.ipynb) | Digits | MLP 64-32 + dropout | Accuracy 0.973 |
| 09 | [CNNs & transfer learning](09_cnn_transfer_learning/cifar10_cnn_transfer.ipynb) | CIFAR-10 subset | MobileNetV2 (frozen backbone) | Accuracy 0.718 (CNN from scratch: 0.512) |
| 10 | [Transformers for text classification](10_transformers_nlp/emotion_distilbert.ipynb) | Emotion | Fine-tuned DistilBERT | Accuracy 0.870 (TF-IDF baseline: 0.654) |

## What each notebook covers

- **01: EDA.** Reusable dataframe audit, missing-value and group-rate plots, deliberate cleaning decisions and interpretable feature engineering on the Titanic dataset.
- **02: Time series.** Naive and seasonal-naive baselines against ARIMA on monthly airline passengers. A strong seasonal baseline beats a poorly specified ARIMA.
- **03: Regression & classification.** Linear, Ridge and Lasso regression, plus logistic regression and k-NN, always compared against a dummy baseline.
- **04: SVMs.** Linear vs RBF kernels and cross-validated hyperparameter search on handwritten digits.
- **05: Trees & ensembles.** Tree-depth study showing overfitting (bias-variance trade-off), then bagging, random forests and extra trees, with feature importances.
- **06: Boosting & SHAP.** Gradient boosting models explained with SHAP values. The explanation guides a revised model that keeps only the top 6 features and still reaches ROC-AUC 0.991.
- **07: Unsupervised learning.** Feature scaling, K-means sweep (elbow and silhouette), DBSCAN grid with noise handling, PCA visualisation. Labels are used only afterwards for evaluation (ARI).
- **08: MLPs in PyTorch.** Configurable multilayer perceptron, custom training loop, learning curves, dropout regularisation.
- **09: Computer vision.** CNN built from scratch vs ImageNet-pretrained MobileNetV2 with a new classification head. Transfer learning gains about 20 accuracy points on a small dataset.
- **10: NLP.** TF-IDF + logistic regression baseline vs a fine-tuned DistilBERT (Hugging Face `transformers`), with predictions on custom sentences and error analysis.

## Tech stack

Python · pandas · NumPy · scikit-learn · statsmodels · SHAP · PyTorch · torchvision · Hugging Face Transformers & Datasets · Matplotlib · Seaborn

## Running the notebooks

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

All datasets download automatically: from scikit-learn, seaborn, torchvision or the Hugging Face Hub. Notebooks 09 and 10 train neural networks and run much faster on a GPU.

## Acknowledgements

The course instructor designed the assignment structure, exercise statements, self-checks and the benchmark helper (`common/dmml_benchmark.py`). The implementations and experiments were developed by me with AI assistance (Claude).
