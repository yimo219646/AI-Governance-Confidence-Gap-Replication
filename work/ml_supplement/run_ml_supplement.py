from __future__ import annotations

import importlib.util
import json
import math
import sys
from itertools import product
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
VENDOR = Path(__file__).resolve().parent / "vendor"
sys.path.insert(0, str(VENDOR))

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 20260821


def load_prepared_data() -> pd.DataFrame:
    source = ROOT / "work" / "thesis_revision" / "reproduce_analysis.py"
    spec = importlib.util.spec_from_file_location("thesis_reproduction", source)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    df, _ = module.prepare_data()
    model_vars = [
        "Q27_7_num",
        "Age_num",
        "Female",
        "University_education",
        "AB_SEG",
        "Non_white",
        "Regions",
        "AI_optimism",
        "Digital_confidence",
        "AI_awareness",
        "Chatbot_use",
        "Q1_5_num",
        "Q1_11_num",
        "Q1_8_num",
        "Procedural_governance",
        "Risk_bias",
        "Risk_explainability",
        "Risk_responsibility",
        "weight",
    ]
    return df.dropna(subset=model_vars).copy()


NUMERIC_FEATURES = [
    "Age_num",
    "Female",
    "University_education",
    "AB_SEG",
    "Non_white",
    "AI_optimism",
    "Digital_confidence",
    "AI_awareness",
    "Chatbot_use",
    "Q1_5_num",
    "Q1_11_num",
    "Q1_8_num",
    "Procedural_governance",
    "Risk_bias",
    "Risk_explainability",
    "Risk_responsibility",
]
CATEGORICAL_FEATURES = ["Regions"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

DISPLAY_NAMES = {
    "Age_num": "Age",
    "Female": "Female",
    "University_education": "University-level education",
    "AB_SEG": "AB socio-economic group",
    "Non_white": "Non-white ethnicity",
    "AI_optimism": "AI optimism",
    "Digital_confidence": "Digital confidence",
    "AI_awareness": "AI awareness",
    "Chatbot_use": "Personal chatbot use",
    "Q1_5_num": "Trust in government",
    "Q1_11_num": "Trust in regulators",
    "Q1_8_num": "Trust in large technology companies",
    "Procedural_governance": "Procedural governance",
    "Risk_bias": "Bias / unfair-outcomes risk",
    "Risk_explainability": "Unexplainable-decisions risk",
    "Risk_responsibility": "Organisational-responsibility risk",
    "Regions": "Region",
}


def make_logistic(c_value: float) -> Pipeline:
    preprocess = ColumnTransformer(
        [
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ("region", OneHotEncoder(handle_unknown="ignore", drop="first"), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return Pipeline(
        [
            ("preprocess", preprocess),
            (
                "model",
                LogisticRegression(
                    C=c_value,
                    penalty="l2",
                    solver="lbfgs",
                    max_iter=5000,
                    random_state=SEED,
                ),
            ),
        ]
    )


def make_forest(params: dict) -> Pipeline:
    preprocess = ColumnTransformer(
        [
            ("numeric", "passthrough", NUMERIC_FEATURES),
            ("region", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return Pipeline(
        [
            ("preprocess", preprocess),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=params.get("n_estimators", 600),
                    max_depth=params["max_depth"],
                    min_samples_leaf=params["min_samples_leaf"],
                    max_features=params["max_features"],
                    bootstrap=True,
                    random_state=SEED,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def cv_auc(model_factory, candidates, x, y, weights) -> tuple[dict, list[dict]]:
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for candidate in candidates:
        fold_scores = []
        for train_idx, valid_idx in splitter.split(x, y):
            model = model_factory(candidate)
            model.fit(
                x.iloc[train_idx],
                y.iloc[train_idx],
                model__sample_weight=weights.iloc[train_idx].to_numpy(),
            )
            probability = model.predict_proba(x.iloc[valid_idx])[:, 1]
            score = roc_auc_score(
                y.iloc[valid_idx],
                probability,
                sample_weight=weights.iloc[valid_idx].to_numpy(),
            )
            fold_scores.append(float(score))
        rows.append(
            {
                "candidate": candidate,
                "fold_auc": fold_scores,
                "mean_auc": float(np.mean(fold_scores)),
                "sd_auc": float(np.std(fold_scores, ddof=1)),
            }
        )
    rows.sort(key=lambda row: (-row["mean_auc"], row["sd_auc"]))
    return rows[0]["candidate"], rows


def binary_metrics(y, probability, weights) -> dict:
    prediction = (probability >= 0.5).astype(int)
    matrix = confusion_matrix(y, prediction, sample_weight=weights, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    sensitivity = tp / (tp + fn) if tp + fn else float("nan")
    specificity = tn / (tn + fp) if tn + fp else float("nan")
    return {
        "roc_auc": float(roc_auc_score(y, probability, sample_weight=weights)),
        "average_precision": float(average_precision_score(y, probability, sample_weight=weights)),
        "brier_score": float(brier_score_loss(y, probability, sample_weight=weights)),
        "accuracy_0_5": float(accuracy_score(y, prediction, sample_weight=weights)),
        "balanced_accuracy_0_5": float(balanced_accuracy_score(y, prediction, sample_weight=weights)),
        "sensitivity_0_5": float(sensitivity),
        "specificity_0_5": float(specificity),
    }


def stratified_bootstrap(y, probabilities, weights, n_boot=1000) -> dict:
    y = np.asarray(y)
    weights = np.asarray(weights)
    rng = np.random.default_rng(SEED + 1)
    positive = np.flatnonzero(y == 1)
    negative = np.flatnonzero(y == 0)
    model_names = list(probabilities)
    aucs = {name: [] for name in model_names}
    differences = []
    for _ in range(n_boot):
        sample = np.concatenate(
            [
                rng.choice(negative, len(negative), replace=True),
                rng.choice(positive, len(positive), replace=True),
            ]
        )
        rng.shuffle(sample)
        current = {}
        for name in model_names:
            current[name] = roc_auc_score(
                y[sample], probabilities[name][sample], sample_weight=weights[sample]
            )
            aucs[name].append(current[name])
        if "random_forest" in current and "logistic" in current:
            differences.append(current["random_forest"] - current["logistic"])
    output = {}
    for name, values in aucs.items():
        output[name] = {
            "ci_low": float(np.quantile(values, 0.025)),
            "ci_high": float(np.quantile(values, 0.975)),
        }
    if differences:
        output["auc_difference_forest_minus_logistic"] = {
            "estimate": float(
                roc_auc_score(y, probabilities["random_forest"], sample_weight=weights)
                - roc_auc_score(y, probabilities["logistic"], sample_weight=weights)
            ),
            "ci_low": float(np.quantile(differences, 0.025)),
            "ci_high": float(np.quantile(differences, 0.975)),
        }
    return output


def subgroup_metrics(frame, y, probability, weights) -> list[dict]:
    groups = {
        "Women": frame["Female"].to_numpy() == 1,
        "Men": frame["Female"].to_numpy() == 0,
        "Non-white respondents": frame["Non_white"].to_numpy() == 1,
        "White respondents": frame["Non_white"].to_numpy() == 0,
        "University education": frame["University_education"].to_numpy() == 1,
        "No university education": frame["University_education"].to_numpy() == 0,
    }
    rows = []
    y_array = np.asarray(y)
    w_array = np.asarray(weights)
    for label, mask in groups.items():
        if mask.sum() < 20 or len(np.unique(y_array[mask])) < 2:
            continue
        metrics = binary_metrics(y_array[mask], probability[mask], w_array[mask])
        rows.append(
            {
                "group": label,
                "n": int(mask.sum()),
                "weighted_prevalence_low_confidence": float(
                    np.average(y_array[mask], weights=w_array[mask])
                ),
                "roc_auc": metrics["roc_auc"],
                "sensitivity_0_5": metrics["sensitivity_0_5"],
                "specificity_0_5": metrics["specificity_0_5"],
            }
        )
    return rows


def main() -> None:
    data = load_prepared_data()
    x = data[FEATURES].reset_index(drop=True)
    y = (data["Q27_7_num"] <= 2).astype(int).reset_index(drop=True)
    weights = data["weight"].astype(float).reset_index(drop=True)

    indices = np.arange(len(data))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=0.20,
        stratify=y,
        random_state=SEED,
    )
    x_train = x.iloc[train_idx].reset_index(drop=True)
    y_train = y.iloc[train_idx].reset_index(drop=True)
    w_train = weights.iloc[train_idx].reset_index(drop=True)
    x_test = x.iloc[test_idx].reset_index(drop=True)
    y_test = y.iloc[test_idx].reset_index(drop=True)
    w_test = weights.iloc[test_idx].reset_index(drop=True)

    logistic_candidates = [0.01, 0.1, 1.0, 10.0]
    best_c, logistic_cv = cv_auc(make_logistic, logistic_candidates, x_train, y_train, w_train)

    forest_candidates = [
        {
            "max_depth": depth,
            "min_samples_leaf": leaf,
            "max_features": features,
        }
        for depth, leaf, features in product([4, 7, None], [5, 20, 40], ["sqrt", 0.75])
    ]
    best_forest, forest_cv = cv_auc(make_forest, forest_candidates, x_train, y_train, w_train)

    logistic = make_logistic(best_c)
    logistic.fit(x_train, y_train, model__sample_weight=w_train.to_numpy())
    forest = make_forest({**best_forest, "n_estimators": 800})
    forest.fit(x_train, y_train, model__sample_weight=w_train.to_numpy())

    logistic_probability = logistic.predict_proba(x_test)[:, 1]
    forest_probability = forest.predict_proba(x_test)[:, 1]

    logistic_metrics = binary_metrics(y_test, logistic_probability, w_test)
    forest_metrics = binary_metrics(y_test, forest_probability, w_test)
    bootstrap = stratified_bootstrap(
        y_test.to_numpy(),
        {"logistic": logistic_probability, "random_forest": forest_probability},
        w_test.to_numpy(),
    )

    importance = permutation_importance(
        forest,
        x_test,
        y_test,
        scoring="roc_auc",
        n_repeats=30,
        random_state=SEED + 2,
        n_jobs=-1,
        sample_weight=w_test.to_numpy(),
    )
    importance_rows = []
    for feature, mean_value, sd_value in zip(
        FEATURES, importance.importances_mean, importance.importances_std
    ):
        importance_rows.append(
            {
                "feature": feature,
                "display_name": DISPLAY_NAMES[feature],
                "mean_auc_decrease": float(mean_value),
                "sd": float(sd_value),
            }
        )
    importance_rows.sort(key=lambda row: row["mean_auc_decrease"], reverse=True)

    predictions = pd.DataFrame(
        {
            "row_index": test_idx,
            "observed_low_confidence": y_test.to_numpy(),
            "survey_weight": w_test.to_numpy(),
            "logistic_probability": logistic_probability,
            "random_forest_probability": forest_probability,
        }
    )
    predictions.to_csv(OUT_DIR / "held_out_predictions.csv", index=False)
    pd.DataFrame(importance_rows).to_csv(OUT_DIR / "permutation_importance.csv", index=False)
    pd.DataFrame(logistic_cv).to_json(
        OUT_DIR / "logistic_cv.json", orient="records", indent=2
    )
    pd.DataFrame(forest_cv).to_json(
        OUT_DIR / "random_forest_cv.json", orient="records", indent=2
    )

    result = {
        "software": {
            "python": sys.version.split()[0],
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "seed": SEED,
        "outcome": "Low regulatory confidence: Q27_7 strongly or somewhat disagree = 1; neutral or agree = 0",
        "n_complete_cases": int(len(data)),
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "weighted_low_confidence_prevalence_full": float(np.average(y, weights=weights)),
        "weighted_low_confidence_prevalence_test": float(np.average(y_test, weights=w_test)),
        "features": [DISPLAY_NAMES[name] for name in FEATURES],
        "model_selection": {
            "folds": 5,
            "metric": "survey-weighted ROC AUC",
            "logistic_best_c": best_c,
            "logistic_best_cv_auc": logistic_cv[0]["mean_auc"],
            "random_forest_best_parameters": best_forest,
            "random_forest_best_cv_auc": forest_cv[0]["mean_auc"],
            "random_forest_final_trees": 800,
        },
        "held_out_test": {
            "logistic": {**logistic_metrics, **bootstrap["logistic"]},
            "random_forest": {**forest_metrics, **bootstrap["random_forest"]},
            "auc_difference_forest_minus_logistic": bootstrap[
                "auc_difference_forest_minus_logistic"
            ],
        },
        "permutation_importance": importance_rows,
        "random_forest_subgroup_diagnostics": subgroup_metrics(
            x_test, y_test, forest_probability, w_test
        ),
        "interpretive_rule": (
            "Predictive importance and subgroup performance are descriptive diagnostics. "
            "They are not causal effects and the model is not proposed for profiling or deployment."
        ),
    }
    (OUT_DIR / "ml_results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
