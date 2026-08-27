from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "CDEI_PADAI_Tracker_-_Wave_3_-_CAWI_-_Raw_data.xlsx"


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    keep = values.notna() & weights.notna()
    return float(np.average(values.loc[keep], weights=weights.loc[keep]))


def weighted_sd(values: pd.Series, weights: pd.Series) -> float:
    keep = values.notna() & weights.notna()
    x = values.loc[keep].astype(float)
    w = weights.loc[keep].astype(float)
    mean = np.average(x, weights=w)
    return float(np.sqrt(np.average((x - mean) ** 2, weights=w)))


def weighted_percent(values: pd.Series, weights: pd.Series) -> float:
    return weighted_mean(values, weights) * 100


def cronbach_alpha(frame: pd.DataFrame) -> float:
    complete = frame.dropna()
    k = complete.shape[1]
    return float(
        k
        / (k - 1)
        * (
            1
            - complete.var(axis=0, ddof=1).sum()
            / complete.sum(axis=1).var(ddof=1)
        )
    )


def normal_p_value(z_value: float) -> float:
    return math.erfc(abs(z_value) / math.sqrt(2.0))


def recode_optimism(value: object) -> float:
    if pd.isna(value) or str(value).strip() == "Don't know":
        return np.nan
    text = str(value).strip()
    if text.startswith("0 -"):
        return 0.0
    if text.startswith("10 -"):
        return 10.0
    try:
        return float(text)
    except ValueError:
        return np.nan


@dataclass
class WLSResult:
    names: list[str]
    beta: np.ndarray
    se_hc3: np.ndarray
    p_values: np.ndarray
    n: int
    r_squared: float
    adjusted_r_squared: float
    aic: float

    def term(self, name: str) -> dict[str, float]:
        index = self.names.index(name)
        return {
            "estimate": float(self.beta[index]),
            "se": float(self.se_hc3[index]),
            "p": float(self.p_values[index]),
        }


def build_design(
    frame: pd.DataFrame,
    numeric_columns: list[str],
    include_region: bool = True,
) -> tuple[np.ndarray, list[str]]:
    parts = [np.ones((len(frame), 1))]
    names = ["Intercept"]
    if numeric_columns:
        parts.append(frame[numeric_columns].astype(float).to_numpy())
        names.extend(numeric_columns)
    if include_region:
        regions = pd.get_dummies(
            frame["Regions"], prefix="Region", drop_first=True, dtype=float
        )
        parts.append(regions.to_numpy())
        names.extend(regions.columns.tolist())
    return np.column_stack(parts), names


def fit_wls_hc3(
    y: np.ndarray,
    x: np.ndarray,
    weights: np.ndarray,
    names: list[str],
) -> WLSResult:
    sqrt_w = np.sqrt(weights)
    xw = x * sqrt_w[:, None]
    yw = y * sqrt_w
    xtx_inv = np.linalg.pinv(xw.T @ xw)
    beta = xtx_inv @ xw.T @ yw
    residual_w = yw - xw @ beta
    leverage = np.sum((xw @ xtx_inv) * xw, axis=1)
    adjusted = residual_w / np.clip(1.0 - leverage, 1e-12, None)
    meat = xw.T @ ((adjusted**2)[:, None] * xw)
    covariance_hc3 = xtx_inv @ meat @ xtx_inv
    se_hc3 = np.sqrt(np.clip(np.diag(covariance_hc3), 0, None))
    p_values = np.array(
        [normal_p_value(b / se) if se > 0 else 0.0 for b, se in zip(beta, se_hc3)]
    )

    fitted = x @ beta
    residual = y - fitted
    weighted_mean_y = np.average(y, weights=weights)
    ssr = float(np.sum(weights * residual**2))
    tss = float(np.sum(weights * (y - weighted_mean_y) ** 2))
    r_squared = 1.0 - ssr / tss
    n, k = x.shape
    adjusted_r_squared = 1.0 - (n - 1) / (n - k) * (1.0 - r_squared)

    # Same Gaussian WLS likelihood convention used by statsmodels.
    log_likelihood = (
        -n / 2 * math.log(ssr)
        - n / 2 * (1 + math.log(2 * math.pi / n))
        + 0.5 * float(np.sum(np.log(weights)))
    )
    aic = -2 * log_likelihood + 2 * k
    return WLSResult(
        names=names,
        beta=beta,
        se_hc3=se_hc3,
        p_values=p_values,
        n=n,
        r_squared=r_squared,
        adjusted_r_squared=adjusted_r_squared,
        aic=aic,
    )


def vif_values(x: np.ndarray, names: list[str]) -> dict[str, float]:
    results: dict[str, float] = {}
    for index, name in enumerate(names):
        if name == "Intercept":
            continue
        target = x[:, index]
        others = np.delete(x, index, axis=1)
        beta = np.linalg.lstsq(others, target, rcond=None)[0]
        residual = target - others @ beta
        tss = np.sum((target - target.mean()) ** 2)
        r_squared = 1.0 - np.sum(residual**2) / tss
        results[name] = float(1.0 / max(1.0 - r_squared, 1e-12))
    return results


def prepare_data() -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_excel(DATA_PATH, sheet_name="Data")
    df = df.dropna(subset=["RESPONSEID"]).copy()
    df["weight"] = pd.to_numeric(df["Weights"], errors="coerce")

    agreement_map = {
        "Strongly disagree": 1,
        "Somewhat disagree": 2,
        "Neither agree nor disagree": 3,
        "Somewhat agree": 4,
        "Strongly agree": 5,
    }
    for variable in ["Q27_7", "Q12_1_4", "Q12_1_5", "Q12_1_10", "Q27_2"]:
        df[f"{variable}_num"] = df[variable].map(agreement_map)

    trust_map = {
        "Do not trust at all": 1,
        "Do not trust much": 2,
        "Somewhat trust": 3,
        "Trust a lot": 4,
    }
    for variable in ["Q1_5", "Q1_11", "Q1_8"]:
        df[f"{variable}_num"] = df[variable].map(trust_map)

    df["AI_optimism"] = df["Q23b"].apply(recode_optimism)
    digital_map = {
        "I don’t use them": 0,
        "I don't use them": 0,
        "Not at all confident": 1,
        "Not very confident": 2,
        "Somewhat confident": 3,
        "Very confident": 4,
    }
    df["Digital_confidence"] = df["Q5"].map(digital_map)
    awareness_map = {
        "I have never heard of AI": 0,
        "I have heard of AI but could not explain what it is": 1,
        "I have heard of AI and could give a partial explanation of what it is": 2,
        "I have heard of AI and could explain what it is in detail": 3,
    }
    df["AI_awareness"] = df["Q21"].map(awareness_map)
    chatbot_map = {
        "Not at all": 0,
        "Less than once a month": 1,
        "About once a month": 2,
        "Around 2-3 times a month": 3,
        "About once a week": 4,
        "Several times a week": 5,
    }
    df["Chatbot_use"] = df["Q36_1"].map(chatbot_map)
    yes_no_map = {"No": 0, "Yes": 1}
    df["Risk_bias"] = df["Q39_1"].map(yes_no_map)
    df["Risk_explainability"] = df["Q39_3"].map(yes_no_map)
    df["Risk_responsibility"] = df["Q39_7"].map(yes_no_map)

    procedural_items = [
        "Q12_1_4_num",
        "Q12_1_5_num",
        "Q12_1_10_num",
        "Q27_2_num",
    ]
    df["Procedural_governance"] = df[procedural_items].mean(
        axis=1, skipna=False
    )
    df["Age_num"] = pd.to_numeric(df["Age"], errors="coerce")
    df["Female"] = np.nan
    df.loc[df["Gender"] == "Female", "Female"] = 1
    df.loc[df["Gender"] == "Male", "Female"] = 0
    df["University_education"] = np.nan
    valid_education = df["EDUCATION"].notna() & ~df["EDUCATION"].isin(
        ["Don't know", "Prefer not to say"]
    )
    df.loc[valid_education, "University_education"] = 0
    df.loc[
        df["EDUCATION"].str.contains(
            "University degree|Higher university degree", case=False, na=False
        ),
        "University_education",
    ] = 1
    df["AB_SEG"] = np.nan
    df.loc[df["dSEG2"].notna(), "AB_SEG"] = 0
    df.loc[df["dSEG2"] == "AB", "AB_SEG"] = 1
    df["Non_white"] = np.nan
    valid_ethnicity = df["dEthnicity"].notna() & (
        df["dEthnicity"] != "Prefer not to say"
    )
    df.loc[valid_ethnicity, "Non_white"] = (
        df.loc[valid_ethnicity, "dEthnicity"] != "White"
    ).astype(int)
    return df, procedural_items


def main() -> None:
    df, procedural_items = prepare_data()
    model4_vars = [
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
    ]
    df["Analysis_sample"] = df[model4_vars].notna().all(axis=1)
    reg = df.loc[df["Analysis_sample"]].copy()

    demographics = [
        "Age_num",
        "Female",
        "University_education",
        "AB_SEG",
        "Non_white",
    ]
    ai_digital = [
        "AI_optimism",
        "Digital_confidence",
        "AI_awareness",
        "Chatbot_use",
    ]
    trust = ["Q1_5_num", "Q1_11_num", "Q1_8_num"]
    model_columns = [
        demographics,
        demographics + ai_digital,
        demographics + ai_digital + trust,
        demographics + ai_digital + trust + ["Procedural_governance"],
        demographics
        + ai_digital
        + trust
        + [
            "Procedural_governance",
            "Risk_bias",
            "Risk_explainability",
            "Risk_responsibility",
        ],
    ]
    models: list[WLSResult] = []
    for columns in model_columns:
        design, names = build_design(reg, columns)
        models.append(
            fit_wls_hc3(
                reg["Q27_7_num"].to_numpy(float),
                design,
                reg["weight"].to_numpy(float),
                names,
            )
        )

    reg["Procedural_c"] = reg["Procedural_governance"] - 3
    reg["Digital_c"] = reg["Digital_confidence"] - 3
    reg["Procedural_x_Digital"] = reg["Procedural_c"] * reg["Digital_c"]
    interaction_columns = (
        demographics
        + ["AI_optimism", "AI_awareness", "Chatbot_use"]
        + trust
        + ["Procedural_c", "Digital_c", "Procedural_x_Digital"]
    )
    interaction_design, interaction_names = build_design(
        reg, interaction_columns
    )
    interaction = fit_wls_hc3(
        reg["Q27_7_num"].to_numpy(float),
        interaction_design,
        reg["weight"].to_numpy(float),
        interaction_names,
    )

    proc = interaction.term("Procedural_c")
    inter = interaction.term("Procedural_x_Digital")
    interaction_index = interaction.names.index("Procedural_x_Digital")
    proc_index = interaction.names.index("Procedural_c")
    # Reconstruct the HC3 covariance to calculate simple-slope uncertainty.
    sqrt_w = np.sqrt(reg["weight"].to_numpy(float))
    xw = interaction_design * sqrt_w[:, None]
    yw = reg["Q27_7_num"].to_numpy(float) * sqrt_w
    xtx_inv = np.linalg.pinv(xw.T @ xw)
    residual_w = yw - xw @ interaction.beta
    leverage = np.sum((xw @ xtx_inv) * xw, axis=1)
    adjusted = residual_w / np.clip(1.0 - leverage, 1e-12, None)
    covariance = xtx_inv @ (xw.T @ ((adjusted**2)[:, None] * xw)) @ xtx_inv
    slopes = {}
    for label, digital_value in {
        "Not very confident": 2,
        "Somewhat confident": 3,
        "Very confident": 4,
    }.items():
        centered = digital_value - 3
        estimate = proc["estimate"] + centered * inter["estimate"]
        variance = (
            covariance[proc_index, proc_index]
            + centered**2 * covariance[interaction_index, interaction_index]
            + 2 * centered * covariance[proc_index, interaction_index]
        )
        se = float(math.sqrt(max(variance, 0.0)))
        slopes[label] = {
            "estimate": estimate,
            "se": se,
            "ci_low": estimate - 1.96 * se,
            "ci_high": estimate + 1.96 * se,
            "p": normal_p_value(estimate / se),
        }

    design_model4, design_names_model4 = build_design(reg, model_columns[3])
    vifs = vif_values(design_model4, design_names_model4)

    agreement_order = [
        "Strongly disagree",
        "Somewhat disagree",
        "Neither agree nor disagree",
        "Somewhat agree",
        "Strongly agree",
        "Don't know",
    ]
    full_distribution = {}
    for category in agreement_order:
        indicator = (df["Q27_7"] == category).astype(float)
        full_distribution[category] = weighted_percent(indicator, df["weight"])
    valid = df["Q27_7_num"].notna()
    valid_y = df.loc[valid, "Q27_7_num"]
    valid_w = df.loc[valid, "weight"]
    substantive_distribution = {
        "Disagree": float(np.average(valid_y <= 2, weights=valid_w) * 100),
        "Neutral": float(np.average(valid_y == 3, weights=valid_w) * 100),
        "Agree": float(np.average(valid_y >= 4, weights=valid_w) * 100),
    }

    model_terms = [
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
    model_summaries = []
    for number, model in enumerate(models, start=1):
        model_summaries.append(
            {
                "model": number,
                "n": model.n,
                "r_squared": model.r_squared,
                "adjusted_r_squared": model.adjusted_r_squared,
                "aic": model.aic,
                "terms": {
                    term: model.term(term)
                    for term in model_terms
                    if term in model.names
                },
            }
        )

    summary = {
        "sample_n": int(len(df)),
        "analysis_n": int(len(reg)),
        "weighted_regulatory_distribution_all": full_distribution,
        "weighted_regulatory_distribution_substantive": substantive_distribution,
        "descriptives": {
            "regulatory_confidence_mean": weighted_mean(
                df["Q27_7_num"], df["weight"]
            ),
            "regulatory_confidence_sd": weighted_sd(
                df["Q27_7_num"], df["weight"]
            ),
            "ai_optimism_mean": weighted_mean(df["AI_optimism"], df["weight"]),
            "procedural_alpha": cronbach_alpha(df[procedural_items]),
            "government_regulator_trust_alpha": cronbach_alpha(
                df[["Q1_5_num", "Q1_11_num"]]
            ),
        },
        "models": model_summaries,
        "interaction": {
            "n": interaction.n,
            "r_squared": interaction.r_squared,
            "adjusted_r_squared": interaction.adjusted_r_squared,
            "procedural": proc,
            "digital": interaction.term("Digital_c"),
            "interaction": inter,
            "simple_slopes": slopes,
        },
        "vif": {"maximum": max(vifs.values()), "values": vifs},
        "table4_recorded_results_source": "Table4_robustness_models.csv",
    }
    (ROOT / "reproduced_results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
