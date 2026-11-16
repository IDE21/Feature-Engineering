# Feature Selection: Chi², RFE and Random-Forest Importance

Compares three feature-selection methods (**Chi-squared**, **Recursive Feature Elimination**, **Random-Forest importance**) on the [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) dataset. Each feature set is tested with Naive Bayes, KNN and a Decision Tree.

## Results (20% test split, 114 samples)

| Features | Naive Bayes acc. / F1 | KNN acc. / F1 | Decision Tree acc. / F1 |
|---|---|---|---|
| All (original) | 0.965 / 0.952 | 0.947 / 0.930 | 0.947 / 0.930 |
| Chi² | 0.974 / 0.964 | 0.965 / 0.953 | 0.930 / 0.902 |
| RFE | 0.974 / 0.964 | 0.974 / 0.965 | 0.939 / 0.918 |
| RF importance | 0.974 / 0.964 | **0.974 / 0.966** | 0.930 / 0.905 |

Feature selection helps Naive Bayes and KNN. The Decision Tree does slightly worse with fewer features.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook "Feature Engineering.ipynb"
```

The notebook downloads the dataset directly from the UCI repository.

## License

[MIT](LICENSE)
