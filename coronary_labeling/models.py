"""Classical classifiers for point-wise segment labeling."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression, Perceptron, RidgeClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

SEED = 42


def _xgboost():
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=100, random_state=SEED, eval_metric="mlogloss")


def _lightgbm():
    from lightgbm import LGBMClassifier
    return LGBMClassifier(n_estimators=100, random_state=SEED, verbose=-1)


def _catboost():
    from catboost import CatBoostClassifier
    return CatBoostClassifier(
        n_estimators=100, random_state=SEED, verbose=0, allow_writing_files=False
    )


MODEL_FACTORIES = {
    # Tree-based
    "Random Forest": lambda: RandomForestClassifier(n_estimators=100, random_state=SEED),
    "Gradient Boosting": lambda: GradientBoostingClassifier(n_estimators=100, random_state=SEED),
    "Extra Trees": lambda: ExtraTreesClassifier(n_estimators=100, random_state=SEED),
    "XGBoost": _xgboost,
    "Decision Tree": lambda: DecisionTreeClassifier(random_state=SEED),
    "AdaBoost": lambda: AdaBoostClassifier(n_estimators=100, random_state=SEED),
    "LightGBM": _lightgbm,
    "CatBoost": _catboost,
    "HistGradientBoosting": lambda: HistGradientBoostingClassifier(max_iter=100, random_state=SEED),
    # Not tree-based
    "Logistic Regression": lambda: LogisticRegression(max_iter=1000, random_state=SEED),
    "Perceptron": lambda: Perceptron(random_state=SEED),
    "Ridge": RidgeClassifier,
    "SVM": lambda: SVC(kernel="rbf", random_state=SEED),
    "KNN": lambda: KNeighborsClassifier(n_neighbors=5),
    "Gaussian Naive Bayes": GaussianNB,
    "LDA": LinearDiscriminantAnalysis,
    "QDA": QuadraticDiscriminantAnalysis,
    "MLP": lambda: MLPClassifier(max_iter=1000, random_state=SEED),
}


@dataclass
class LabelingResult:
    """A fitted classifier with its test predictions."""

    model: object
    scaler: StandardScaler
    encoder: LabelEncoder
    predictions: pd.DataFrame  # test rows plus a ``prediction`` column
    accuracy: float


def split_by_case(df, test_size=0.3, seed=SEED):
    """Split whole cases into train and test, separately for each condition."""
    train, test = [], []
    for condition in df["condition"].unique():
        subset = df[df["condition"] == condition]
        train_cases, test_cases = train_test_split(
            subset["case"].unique(), test_size=test_size, random_state=seed
        )
        train.append(subset[subset["case"].isin(train_cases)])
        test.append(subset[subset["case"].isin(test_cases)])
    return pd.concat(train), pd.concat(test)


def train_and_predict(name, train, test, features, target="label"):
    """Standardize the features, fit one classifier and predict the test cases."""
    scaler = StandardScaler()
    encoder = LabelEncoder()
    x_train = scaler.fit_transform(train[features].to_numpy(dtype=float))
    x_test = scaler.transform(test[features].to_numpy(dtype=float))
    y_train = encoder.fit_transform(train[target].to_numpy())

    model = MODEL_FACTORIES[name]()
    model.fit(x_train, y_train)
    encoded = np.asarray(model.predict(x_test)).ravel().astype(int)

    predictions = test.copy()
    predictions["prediction"] = encoder.inverse_transform(encoded)
    accuracy = accuracy_score(predictions[target], predictions["prediction"])
    return LabelingResult(model, scaler, encoder, predictions, accuracy)


def coefficient_importance(model, features):
    """Mean absolute coefficient per feature of a linear classifier."""
    values = np.abs(model.coef_).mean(axis=0)
    return pd.Series(values, index=features).sort_values(ascending=False)
