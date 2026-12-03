# Part 2: Preprocessing, model construction and evaluation metrics.
# This part is combined with Part 1 later.

def build_preprocessor(X):
    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]

    transformers = []

    if numeric:
        transformers.append((
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
            ]),
            numeric,
        ))

    if categorical:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical,
        ))

    if not transformers:
        raise ValueError("No usable input features.")

    return ColumnTransformer(transformers, remainder="drop")


def build_models():
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=250,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    except ImportError:
        print("XGBoost unavailable. It will be skipped.")

    return models


def binary_metrics(y_true, y_pred, scores, positive_label):
    """
    Binary classification metrics.

    positive_label identifies the encoded failure class.
    Scores must contain probabilities for that same class.
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    scores = np.asarray(scores, dtype=float)

    observed_labels = np.unique(y_true)

    if len(observed_labels) != 2:
        raise ValueError(
            "Binary metrics require exactly two classes in y_true."
        )

    if positive_label not in observed_labels:
        raise ValueError(
            f"Positive label {positive_label!r} is not present in y_true."
        )

    if len(y_true) != len(y_pred) or len(y_true) != len(scores):
        raise ValueError(
            "Actual labels, predictions and probability scores "
            "must have equal lengths."
        )

    negative_label = next(
        label for label in observed_labels
        if label != positive_label
    )

    # Explicitly order the confusion matrix as:
    # negative class first, positive failure class second.
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[negative_label, positive_label],
    ).ravel()

    def safe_divide(numerator, denominator):
        return (
            float(numerator / denominator)
            if denominator != 0
            else None
        )

    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    specificity = safe_divide(tn, tn + fp)

    f1_denominator = (2 * tp) + fp + fn
    f2_denominator = (5 * tp) + fp + (4 * fn)

    f1 = (
        float((2 * tp) / f1_denominator)
        if f1_denominator
        else 0.0
    )

    f2 = (
        float((5 * tp) / f2_denominator)
        if f2_denominator
        else 0.0
    )

    total = tp + tn + fp + fn

    failure_binary = (y_true == positive_label).astype(int)

    metrics = {
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "accuracy": safe_divide(tp + tn, total),
        "balanced_accuracy": (
            (recall + specificity) / 2
            if recall is not None and specificity is not None
            else None
        ),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f2": f2,
        "specificity": specificity,
        "false_positive_rate": safe_divide(fp, fp + tn),
        "false_negative_rate": safe_divide(fn, fn + tp),
        "roc_auc": None,
        "pr_auc": None,
    }

    if len(np.unique(failure_binary)) == 2:
        metrics["roc_auc"] = float(
            roc_auc_score(failure_binary, scores)
        )
        metrics["pr_auc"] = float(
            average_precision_score(failure_binary, scores)
        )

    return metrics