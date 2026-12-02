"""Records selected in the order of the ESM flatfile, and differences between the classes they produce.

The preprocessing script of Shalabi et al. (2026) downloads the records class by class in the order of the
flatfile rows; a dataset made of the first records downloaded keeps all the bad records and only the first good
ones, which come from the first events of the flatfile. This module builds such selections (and random ones with
the same sizes, as controls) and measures how much the selected classes differ in their metadata:

- per feature, between two groups of records: Cramér's V of the contingency table for a categorical feature,
  Kolmogorov-Smirnov statistic for a numeric one (both from 0, no difference, to 1, fully separated), with the
  p-value of the chi-square or Kolmogorov-Smirnov test;
- all features together: cross-validated AUC of a gradient-boosting classifier that predicts the class from the
  metadata only. An AUC close to 1 means that the classes can be told apart without looking at the waveforms.

With tens of thousands of records almost every difference has a tiny p-value: the effect sizes, and their
comparison with the random selections, tell how large a difference is.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

CATEGORICAL_KIND = "categorical"
NUMERIC_KIND = "numeric"
MISSING_CATEGORY = "missing"
DEFAULT_FOLDS = 5


def ordered_selection(table: pd.DataFrame, label_column: str, counts: Mapping[int, int]) -> pd.DataFrame:
    """First records of each class in the order of the table.

    Args:
        table: Records in the order of the flatfile.
        label_column: Column of the labels.
        counts: Records taken per label.

    Returns:
        The selected rows, in the order of the table.

    Raises:
        ValueError: If a class has fewer records than requested.
    """
    selected = []
    for label, count in counts.items():
        rows = table[table[label_column] == label]
        if len(rows) < count:
            raise ValueError(f"Label {label} has {len(rows):,} records, fewer than {count:,}.")
        selected.append(rows.head(count))
    return table.loc[pd.concat(selected).index.sort_values()]


def random_selection(table: pd.DataFrame, label_column: str, counts: Mapping[int, int], seed: int) -> pd.DataFrame:
    """Records drawn at random in each class, with the sizes of an ordered selection.

    Args:
        table: Records.
        label_column: Column of the labels.
        counts: Records drawn per label.
        seed: Seed of the draw.

    Returns:
        The selected rows, in the order of the table.

    Raises:
        ValueError: If a class has fewer records than requested.
    """
    selected = []
    for label, count in counts.items():
        rows = table[table[label_column] == label]
        if len(rows) < count:
            raise ValueError(f"Label {label} has {len(rows):,} records, fewer than {count:,}.")
        selected.append(rows.sample(n=count, random_state=seed))
    return table.loc[pd.concat(selected).index.sort_values()]


def cramers_v(first: pd.Series, second: pd.Series) -> tuple[float, float]:
    """Cramér's V and chi-square p-value of a categorical feature between two groups.

    Args:
        first: Values in the first group (missing values form their own category).
        second: Values in the second group.

    Returns:
        Tuple (Cramér's V, p-value).
    """
    values = pd.concat([first, second]).astype("string").fillna(MISSING_CATEGORY)
    groups = np.r_[np.zeros(len(first), dtype=int), np.ones(len(second), dtype=int)]
    table = pd.crosstab(values.to_numpy(), groups)
    if table.shape[0] < 2:
        return 0.0, 1.0
    chi2, p_value, _, _ = stats.chi2_contingency(table, correction=False)
    return float(np.sqrt(chi2 / table.to_numpy().sum())), float(p_value)


def feature_differences(first: pd.DataFrame, second: pd.DataFrame, categorical: Sequence[str],
                        numeric: Sequence[str]) -> pd.DataFrame:
    """Difference of each feature between two groups of records.

    Args:
        first: Records of the first group.
        second: Records of the second group.
        categorical: Categorical features.
        numeric: Numeric features (missing values left out).

    Returns:
        Table per feature: kind, effect size (Cramér's V or Kolmogorov-Smirnov statistic), p-value, and for numeric
        features the median in each group.
    """
    rows = {}
    for feature in categorical:
        effect, p_value = cramers_v(first[feature], second[feature])
        rows[feature] = {"kind": CATEGORICAL_KIND, "effect size": effect, "p-value": p_value}
    for feature in numeric:
        a, b = first[feature].dropna(), second[feature].dropna()
        if a.empty or b.empty:
            rows[feature] = {"kind": NUMERIC_KIND, "effect size": np.nan, "p-value": np.nan}
            continue
        result = stats.ks_2samp(a, b)
        rows[feature] = {"kind": NUMERIC_KIND, "effect size": float(result.statistic), "p-value": float(result.pvalue),
                         "median, first": float(a.median()), "median, second": float(b.median())}
    return pd.DataFrame(rows).T


def metadata_auc(table: pd.DataFrame, label_column: str, categorical: Sequence[str], numeric: Sequence[str],
                 n_folds: int = DEFAULT_FOLDS, seed: int = 0) -> pd.Series:
    """Cross-validated AUC of a classifier that predicts the class from the metadata only.

    A histogram gradient-boosting classifier, with the categorical features encoded as categories and the missing
    numeric values handled natively, in stratified folds.

    Args:
        table: Records with the features and the labels.
        label_column: Column of the labels (0 or 1).
        categorical: Categorical features.
        numeric: Numeric features.
        n_folds: Number of folds.
        seed: Seed of the folds and of the classifier.

    Returns:
        AUC of each fold.

    Raises:
        ValueError: If there are no features or a single class.
    """
    if not categorical and not numeric:
        raise ValueError("At least one feature is needed.")
    labels = table[label_column].to_numpy()
    if len(np.unique(labels)) < 2:
        raise ValueError("Both classes are needed.")
    codes = {feature: pd.Categorical(table[feature].astype("string").fillna(MISSING_CATEGORY)).codes
             for feature in categorical}
    features = pd.DataFrame({**codes, **{feature: pd.to_numeric(table[feature], errors="coerce") for feature in numeric}},
                            index=table.index)
    is_categorical = [feature in codes for feature in features.columns]
    folds = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    aucs = []
    for training, test in folds.split(features, labels):
        model = HistGradientBoostingClassifier(categorical_features=is_categorical, random_state=seed)
        model.fit(features.iloc[training], labels[training])
        aucs.append(roc_auc_score(labels[test], model.predict_proba(features.iloc[test])[:, 1]))
    return pd.Series(aucs, name="AUC", index=pd.RangeIndex(1, n_folds + 1, name="fold"))
