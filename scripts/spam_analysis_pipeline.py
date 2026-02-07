from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
try:
    import seaborn as sns
except ModuleNotFoundError:
    sns = None
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

RANDOM_STATE = 42

PROMO_PATTERN = r"free|win|prize|cash|claim|urgent|offer|txt|text|guaranteed|award"
URL_PATTERN = r"http|www\.|\.com|\.co\.uk|\.net|\.org"
ALL_CAPS_PATTERN = r"\b[A-Z]{3,}\b"


@dataclass
class ModelResult:
    name: str
    pipeline: Pipeline
    y_test: np.ndarray
    prob_spam: np.ndarray
    metrics_at_05: Dict[str, float]


def ensure_dirs(*paths: Path) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def set_plot_theme() -> None:
    if sns is not None:
        sns.set_theme(style="whitegrid")
        return
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        plt.style.use("ggplot")


def load_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df.rename(columns={"Category": "label", "Message": "message"})
    df["label"] = df["label"].str.strip().str.lower()
    df["message"] = df["message"].fillna("").astype(str)
    df = df[df["label"].isin(["ham", "spam"])].copy()
    df["target"] = (df["label"] == "spam").astype(int)
    return df


def add_text_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["char_count"] = out["message"].str.len()
    out["word_count"] = out["message"].str.findall(r"[A-Za-z']+").str.len()
    out["has_digit"] = out["message"].str.contains(r"\d", regex=True).astype(int)
    out["has_url_hint"] = out["message"].str.contains(URL_PATTERN, flags=re.IGNORECASE, regex=True).astype(int)
    out["has_promo_term"] = out["message"].str.contains(PROMO_PATTERN, flags=re.IGNORECASE, regex=True).astype(int)
    out["has_allcaps_token"] = out["message"].str.contains(ALL_CAPS_PATTERN, regex=True).astype(int)
    out["exclamation_count"] = out["message"].str.count(r"!")
    return out


def save_dataset_summary(df: pd.DataFrame, out_dir: Path) -> Dict[str, float]:
    class_counts = df["label"].value_counts().rename_axis("label").reset_index(name="count")
    class_counts["pct"] = (100 * class_counts["count"] / len(df)).round(2)
    class_counts.to_csv(out_dir / "class_distribution.csv", index=False)

    dup_total = int(df.duplicated(subset=["message"]).sum())
    dup_spam = int(df[df["label"] == "spam"].duplicated(subset=["message"]).sum())
    dup_ham = int(df[df["label"] == "ham"].duplicated(subset=["message"]).sum())

    summary = {
        "rows_total": int(len(df)),
        "spam_rows": int((df["label"] == "spam").sum()),
        "ham_rows": int((df["label"] == "ham").sum()),
        "spam_rate_pct": round(100 * (df["label"] == "spam").mean(), 2),
        "duplicate_rows_total": dup_total,
        "duplicate_rows_spam": dup_spam,
        "duplicate_rows_ham": dup_ham,
    }
    with open(out_dir / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def make_eda_plots(df: pd.DataFrame, out_dir: Path) -> None:
    set_plot_theme()

    if sns is not None:
        plt.figure(figsize=(6, 4))
        ax = sns.countplot(
            data=df,
            x="label",
            hue="label",
            order=["ham", "spam"],
            palette=["#4E79A7", "#E15759"],
            legend=False,
        )
        ax.set_title("Class Distribution")
        ax.set_xlabel("Category")
        ax.set_ylabel("Count")
        plt.tight_layout()
        plt.savefig(out_dir / "class_distribution.png", dpi=140)
        plt.close()

        plt.figure(figsize=(8, 5))
        sns.histplot(data=df, x="char_count", hue="label", bins=50, stat="density", common_norm=False, alpha=0.45)
        plt.title("Message Length Distribution")
        plt.xlabel("Characters per Message")
        plt.ylabel("Density")
        plt.xlim(left=0)
        plt.tight_layout()
        plt.savefig(out_dir / "message_length_distribution.png", dpi=140)
        plt.close()
    else:
        color_ham = "#4E79A7"
        color_spam = "#E15759"

        counts = df["label"].value_counts().reindex(["ham", "spam"]).fillna(0)
        plt.figure(figsize=(6, 4))
        plt.bar(["ham", "spam"], counts.values, color=[color_ham, color_spam])
        plt.title("Class Distribution")
        plt.xlabel("Category")
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(out_dir / "class_distribution.png", dpi=140)
        plt.close()

        plt.figure(figsize=(8, 5))
        ham_chars = df.loc[df["label"] == "ham", "char_count"]
        spam_chars = df.loc[df["label"] == "spam", "char_count"]
        bins = 50
        plt.hist(ham_chars, bins=bins, density=True, alpha=0.45, color=color_ham, label="ham")
        plt.hist(spam_chars, bins=bins, density=True, alpha=0.45, color=color_spam, label="spam")
        plt.title("Message Length Distribution")
        plt.xlabel("Characters per Message")
        plt.ylabel("Density")
        plt.xlim(left=0)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / "message_length_distribution.png", dpi=140)
        plt.close()

    feature_cols = ["has_digit", "has_url_hint", "has_promo_term", "has_allcaps_token"]
    rate_df = (
        df.groupby("label")[feature_cols]
        .mean()
        .rename(index={"ham": "Ham", "spam": "Spam"})
        .T.reset_index()
        .rename(columns={"index": "feature"})
    )
    rate_long = rate_df.melt(id_vars="feature", var_name="class", value_name="rate")
    if sns is not None:
        plt.figure(figsize=(9, 5))
        ax = sns.barplot(data=rate_long, x="feature", y="rate", hue="class", palette=["#4E79A7", "#E15759"])
        ax.set_title("Feature Presence Rate by Class")
        ax.set_xlabel("")
        ax.set_ylabel("Rate")
        ax.set_ylim(0, 1)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.2f", padding=2, fontsize=8)
        plt.xticks(rotation=15, ha="right")
        plt.tight_layout()
        plt.savefig(out_dir / "feature_rates_by_class.png", dpi=140)
        plt.close()
    else:
        pivot_df = rate_long.pivot(index="feature", columns="class", values="rate")[["Ham", "Spam"]]
        x = np.arange(len(pivot_df.index))
        width = 0.36
        fig, ax = plt.subplots(figsize=(9, 5))
        ham_bars = ax.bar(x - width / 2, pivot_df["Ham"].values, width=width, color="#4E79A7", label="Ham")
        spam_bars = ax.bar(x + width / 2, pivot_df["Spam"].values, width=width, color="#E15759", label="Spam")
        ax.set_title("Feature Presence Rate by Class")
        ax.set_ylabel("Rate")
        ax.set_ylim(0, 1)
        ax.set_xticks(x, pivot_df.index, rotation=15, ha="right")
        ax.legend()
        for bars in (ham_bars, spam_bars):
            ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
        fig.tight_layout()
        plt.savefig(out_dir / "feature_rates_by_class.png", dpi=140)
        plt.close()


def top_ngrams(df: pd.DataFrame, out_dir: Path, label: str, ngram: Tuple[int, int], top_k: int = 30) -> pd.DataFrame:
    subset = df.loc[df["label"] == label, "message"]
    vectorizer = CountVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=ngram,
        min_df=2,
        token_pattern=r"(?u)\b[a-zA-Z']{2,}\b",
    )
    X = vectorizer.fit_transform(subset)
    counts = np.asarray(X.sum(axis=0)).ravel()
    terms = np.array(vectorizer.get_feature_names_out())
    order = np.argsort(counts)[::-1][:top_k]
    out = pd.DataFrame({"term": terms[order], "count": counts[order]})
    ngram_name = f"{ngram[0]}-{ngram[1]}"
    out.to_csv(out_dir / f"top_{label}_ngrams_{ngram_name}.csv", index=False)
    return out


def build_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, strip_accents="unicode")),
            ("clf", LogisticRegression(max_iter=3000, class_weight="balanced", random_state=RANDOM_STATE)),
        ]
    )


def evaluate_at_threshold(y_true: np.ndarray, prob_spam: np.ndarray, threshold: float) -> Dict[str, float]:
    pred = (prob_spam >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, pred, average="binary", pos_label=1, zero_division=0
    )
    return {
        "threshold": float(threshold),
        "precision_spam": float(precision),
        "recall_spam": float(recall),
        "f1_spam": float(f1),
        "roc_auc": float(roc_auc_score(y_true, prob_spam)),
    }


def train_and_evaluate(df: pd.DataFrame, name: str, dedupe: bool) -> ModelResult:
    model_df = df.drop_duplicates(subset=["message"]).copy() if dedupe else df.copy()

    X_train, X_test, y_train, y_test = train_test_split(
        model_df["message"],
        model_df["target"],
        test_size=0.2,
        stratify=model_df["target"],
        random_state=RANDOM_STATE,
    )

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)
    prob_spam = pipe.predict_proba(X_test)[:, 1]
    metrics = evaluate_at_threshold(y_test.to_numpy(), prob_spam, threshold=0.5)
    return ModelResult(name=name, pipeline=pipe, y_test=y_test.to_numpy(), prob_spam=prob_spam, metrics_at_05=metrics)


def tune_threshold(y_true: np.ndarray, prob_spam: np.ndarray) -> Dict[str, Dict[str, float]]:
    precision, recall, thresholds = precision_recall_curve(y_true, prob_spam)
    precision = precision[:-1]
    recall = recall[:-1]
    f1 = (2 * precision * recall) / np.clip((precision + recall), 1e-12, None)

    best_idx = int(np.argmax(f1))
    best_f1 = {
        "threshold": float(thresholds[best_idx]),
        "precision_spam": float(precision[best_idx]),
        "recall_spam": float(recall[best_idx]),
        "f1_spam": float(f1[best_idx]),
    }

    hi_precision_mask = precision >= 0.98
    if hi_precision_mask.any():
        hp_idx = np.where(hi_precision_mask)[0][np.argmax(recall[hi_precision_mask])]
        high_precision = {
            "threshold": float(thresholds[hp_idx]),
            "precision_spam": float(precision[hp_idx]),
            "recall_spam": float(recall[hp_idx]),
            "f1_spam": float(f1[hp_idx]),
        }
    else:
        high_precision = {}

    return {"best_f1": best_f1, "high_precision": high_precision}


def plot_confusion(y_true: np.ndarray, prob_spam: np.ndarray, threshold: float, title: str, path: Path) -> None:
    pred = (prob_spam >= threshold).astype(int)
    cm = confusion_matrix(y_true, pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["ham", "spam"])
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    disp.plot(ax=ax, colorbar=False, cmap="Blues", values_format="d")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_threshold_curves(y_true: np.ndarray, prob_spam: np.ndarray, out_dir: Path) -> None:
    set_plot_theme()
    precision, recall, thresholds = precision_recall_curve(y_true, prob_spam)
    PrecisionRecallDisplay(precision=precision, recall=recall).plot()
    plt.title("Precision-Recall Curve (Deduped Split)")
    plt.tight_layout()
    plt.savefig(out_dir / "precision_recall_curve_dedup.png", dpi=150)
    plt.close()

    p = precision[:-1]
    r = recall[:-1]
    t = thresholds
    f1 = (2 * p * r) / np.clip((p + r), 1e-12, None)

    plt.figure(figsize=(8, 5))
    plt.plot(t, p, label="Precision")
    plt.plot(t, r, label="Recall")
    plt.plot(t, f1, label="F1")
    plt.title("Threshold Tradeoff (Deduped Split)")
    plt.xlabel("Decision Threshold")
    plt.ylabel("Score")
    plt.ylim(0, 1.02)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "threshold_tradeoff_dedup.png", dpi=150)
    plt.close()


def save_top_coefficients(pipeline: Pipeline, out_dir: Path, top_k: int = 25) -> None:
    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    feature_names = np.array(tfidf.get_feature_names_out())
    coefs = clf.coef_[0]

    spam_order = np.argsort(coefs)[::-1][:top_k]
    ham_order = np.argsort(coefs)[:top_k]

    spam_terms = pd.DataFrame({"feature": feature_names[spam_order], "coefficient": coefs[spam_order]})
    ham_terms = pd.DataFrame({"feature": feature_names[ham_order], "coefficient": coefs[ham_order]})

    spam_terms.to_csv(out_dir / "top_model_spam_terms.csv", index=False)
    ham_terms.to_csv(out_dir / "top_model_ham_terms.csv", index=False)


def main() -> None:
    base = Path(__file__).resolve().parents[1]
    csv_path = base / "spam.csv"
    out_dir = base / "outputs"
    artifact_dir = base / "artifacts"
    ensure_dirs(out_dir, artifact_dir)

    df = load_data(csv_path)
    df = add_text_features(df)

    dataset_summary = save_dataset_summary(df, out_dir)
    make_eda_plots(df, out_dir)
    top_ngrams(df, out_dir, label="spam", ngram=(1, 1))
    top_ngrams(df, out_dir, label="ham", ngram=(1, 1))
    top_ngrams(df, out_dir, label="spam", ngram=(2, 2))

    full_result = train_and_evaluate(df, name="raw_random_split", dedupe=False)
    dedup_result = train_and_evaluate(df, name="deduped_random_split", dedupe=True)

    threshold_info = tune_threshold(dedup_result.y_test, dedup_result.prob_spam)
    best_f1_threshold = threshold_info["best_f1"]["threshold"]
    high_precision_threshold = threshold_info["high_precision"].get("threshold", 0.5)

    comparison = pd.DataFrame(
        [
            {"model": full_result.name, **full_result.metrics_at_05},
            {"model": dedup_result.name, **dedup_result.metrics_at_05},
            {
                "model": "deduped_best_f1_threshold",
                **evaluate_at_threshold(dedup_result.y_test, dedup_result.prob_spam, best_f1_threshold),
            },
            {
                "model": "deduped_high_precision_threshold",
                **evaluate_at_threshold(dedup_result.y_test, dedup_result.prob_spam, high_precision_threshold),
            },
        ]
    )
    comparison.to_csv(out_dir / "model_comparison.csv", index=False)

    plot_confusion(
        full_result.y_test,
        full_result.prob_spam,
        threshold=0.5,
        title="Confusion Matrix: Raw Split @ 0.50",
        path=out_dir / "confusion_matrix_raw_split.png",
    )
    plot_confusion(
        dedup_result.y_test,
        dedup_result.prob_spam,
        threshold=0.5,
        title="Confusion Matrix: Deduped Split @ 0.50",
        path=out_dir / "confusion_matrix_dedup_split.png",
    )
    plot_confusion(
        dedup_result.y_test,
        dedup_result.prob_spam,
        threshold=best_f1_threshold,
        title=f"Confusion Matrix: Deduped @ Best F1 ({best_f1_threshold:.2f})",
        path=out_dir / "confusion_matrix_dedup_best_f1.png",
    )

    plot_threshold_curves(dedup_result.y_test, dedup_result.prob_spam, out_dir)
    save_top_coefficients(dedup_result.pipeline, out_dir)

    joblib.dump(dedup_result.pipeline, artifact_dir / "spam_detector_tfidf_logreg.joblib")

    inference_config = {
        "model_file": "artifacts/spam_detector_tfidf_logreg.joblib",
        "default_threshold": 0.5,
        "recommended_threshold_best_f1": round(best_f1_threshold, 4),
        "recommended_threshold_high_precision": round(high_precision_threshold, 4),
        "dataset_summary": dataset_summary,
    }
    with open(artifact_dir / "inference_config.json", "w", encoding="utf-8") as f:
        json.dump(inference_config, f, indent=2)

    with open(out_dir / "threshold_recommendations.json", "w", encoding="utf-8") as f:
        json.dump(threshold_info, f, indent=2)

    print("Analysis complete.")
    print(f"Saved outputs to: {out_dir}")
    print(f"Saved model artifacts to: {artifact_dir}")


if __name__ == "__main__":
    main()
