from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

MODEL_NAMES = [
    "Logistic Regression",
    "Random Forest",
    "Gradient Boosting",
    "Histogram Gradient Boosting",
    "XGBoost",
]


def split_time_series_data(X, y):
    split_idx = int(len(X) * 0.8)

    X_train = X.iloc[:split_idx]
    X_test = X.iloc[split_idx:]
    y_train = y.iloc[:split_idx]
    y_test = y.iloc[split_idx:]

    return X_train, X_test, y_train, y_test


def evaluate_model(model, X_train, X_test, y_train, y_test, X_all):
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    latest_prediction = int(model.predict(X_all.iloc[[-1]])[0])

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=[0, 1]),
        "latest_prediction": latest_prediction,
        "test_actual": y_test.tolist(),
        "test_predictions": y_pred.tolist(),
    }


def build_model_builders():
    # XGBoost is imported lazily because its macOS runtime depends on OpenMP.
    # This keeps the rest of the workspace usable even if the user starts the
    # project outside the prepared quantml wrapper environment.
    def build_xgboost_classifier():
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=120,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_jobs=1,
        )

    return {
        "Logistic Regression": lambda: LogisticRegression(max_iter=1000),
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=100, random_state=42
        ),
        "Gradient Boosting": lambda: GradientBoostingClassifier(random_state=42),
        "Histogram Gradient Boosting": lambda: HistGradientBoostingClassifier(
            max_iter=120,
            max_depth=4,
            learning_rate=0.08,
            min_samples_leaf=10,
            random_state=42,
            l2_regularization=1.0,
        ),
        "XGBoost": build_xgboost_classifier,
    }


def train_model(X, y, selected_models=None):
    X_train, X_test, y_train, y_test = split_time_series_data(X, y)

    if len(X_train) == 0 or len(X_test) == 0:
        return {}

    if y_train.nunique() < 2:
        return {}

    model_builders = build_model_builders()

    results = {}
    requested_models = selected_models or MODEL_NAMES

    for model_name in requested_models:
        if model_name not in model_builders:
            continue

        try:
            model = model_builders[model_name]()
            results[model_name] = evaluate_model(
                model, X_train, X_test, y_train, y_test, X
            )
        except Exception:
            continue

    return results
