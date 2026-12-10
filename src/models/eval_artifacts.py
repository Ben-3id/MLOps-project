"""
Reusable MLflow evaluation artifact generator for the training pipeline.

Generates and logs per-run analysis and evaluation artifacts under `eval/`
inside the active MLflow run:
  - confusion_matrix_heatmap.png
  - roc_curve.png
  - pr_curve.png
  - threshold_analysis.png
  - class_metrics_bar.png
  - feature_importance.png (native or permutation-based importance)
  - classification_report.txt
  - classification_report.csv
  - model_comparison.csv
  - model_summary.md
"""

import tempfile
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.inspection import permutation_importance

sns.set_theme(style="whitegrid", palette="muted")


def _plot_confusion_matrix(y_true, y_pred, labels, out_path: Path, title: str) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    total = cm.sum()
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j + 0.5,
                i + 0.72,
                f"({cm[i, j] / total:.1%})",
                ha="center",
                va="center",
                fontsize=8,
                color="dimgrey",
            )
    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _plot_roc(y_true, y_score, out_path: Path, title: str) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc:.4f}", color="#1f77b4")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax.fill_between(fpr, tpr, alpha=0.07, color="#1f77b4")
    ax.set(
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        xlim=[0, 1],
        ylim=[0, 1.02],
    )
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return float(roc_auc)


def _plot_pr_curve(y_true, y_score, out_path: Path, title: str) -> float:
    prec, rec, _ = precision_recall_curve(y_true, y_score)
    ap = average_precision_score(y_true, y_score)
    baseline = float(np.mean(y_true))
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(rec, prec, lw=2, label=f"AP = {ap:.4f}", color="#2ca02c")
    ax.axhline(
        baseline,
        linestyle="--",
        color="grey",
        lw=1,
        label=f"Baseline = {baseline:.2%}",
    )
    ax.fill_between(rec, prec, alpha=0.07, color="#2ca02c")
    ax.set(xlabel="Recall", ylabel="Precision", xlim=[0, 1], ylim=[0, 1.05])
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", fontsize=10)
    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return float(ap)


def _plot_threshold_analysis(
    y_true, y_score, out_path: Path, title: str, score_method: str
) -> tuple[float, float]:
    if score_method == "predict_proba":
        default_threshold = 0.5
        thresholds = np.linspace(0.01, 0.99, 200)
    else:
        default_threshold = 0.0
        score_min, score_max = float(np.min(y_score)), float(np.max(y_score))
        margin = max((score_max - score_min) * 0.05, 1e-6)
        thresholds = np.linspace(score_min - margin, score_max + margin, 200)
    thresholds = np.unique(np.append(thresholds, default_threshold))

    f1s, precs, recs = [], [], []
    for t in thresholds:
        preds = (y_score >= t).astype(int)
        f1s.append(f1_score(y_true, preds, zero_division=0))
        precs.append(precision_score(y_true, preds, zero_division=0))
        recs.append(recall_score(y_true, preds, zero_division=0))
    best_idx = int(np.argmax(f1s))
    best_t = float(thresholds[best_idx])
    best_f1 = float(f1s[best_idx])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(thresholds, f1s, lw=2, label="F1", color="#d62728")
    ax.plot(thresholds, precs, lw=2, label="Precision", color="#1f77b4")
    ax.plot(thresholds, recs, lw=2, label="Recall", color="#2ca02c")
    ax.axvline(
        best_t,
        linestyle="--",
        color="black",
        lw=1.3,
        label=f"Best F1 threshold = {best_t:.2f}",
    )
    ax.axvline(
        default_threshold,
        linestyle=":",
        color="grey",
        lw=1,
        alpha=0.6,
        label=f"Default ({default_threshold:g})",
    )
    ax.set(
        xlabel="Decision Threshold",
        ylabel="Score",
        xlim=[float(np.min(thresholds)), float(np.max(thresholds))],
        ylim=[0, 1.05],
    )
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return best_t, best_f1


def _plot_class_metrics_bar(report_dict: dict, out_path: Path, title: str) -> None:
    classes = [k for k in report_dict if k not in ("accuracy", "macro avg", "weighted avg")]
    metrics = ["precision", "recall", "f1-score"]
    x = np.arange(len(classes))
    width = 0.25
    colors = ["#1f77b4", "#2ca02c", "#d62728"]

    fig, ax = plt.subplots(figsize=(7, 4))
    for i, m in enumerate(metrics):
        vals = [report_dict[c][m] for c in classes]
        bars = ax.bar(x + i * width, vals, width, label=m.capitalize(), color=colors[i], alpha=0.85)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax.set_xticks(x + width)
    ax.set_xticklabels(classes, fontsize=11)
    ax.set(ylim=[0, 1.15], ylabel="Score")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _plot_feature_importance(
    model,
    feature_names: list[str],
    out_path: Path,
    title: str,
    X_eval: pd.DataFrame,
    y_eval,
    top_n: int = 25,
) -> bool:
    est = model
    for _ in range(5):
        if hasattr(est, "feature_importances_"):
            break
        if hasattr(est, "steps"):
            est = est.steps[-1][1]
        elif hasattr(est, "estimator"):
            est = est.estimator
        else:
            break

    if hasattr(est, "feature_importances_"):
        imps = np.asarray(est.feature_importances_)
    else:
        sample_count = min(500, len(X_eval))
        sample_indices = np.random.RandomState(42).choice(
            len(X_eval), size=sample_count, replace=False
        )
        result = permutation_importance(
            model,
            X_eval.iloc[sample_indices],
            np.asarray(y_eval).ravel()[sample_indices],
            scoring="f1",
            n_repeats=3,
            random_state=42,
            n_jobs=1,
        )
        imps = result.importances_mean

    if len(imps) != len(feature_names):
        feature_names = [f"f{i}" for i in range(len(imps))]

    df = (
        pd.DataFrame({"feature": feature_names, "importance": imps})
        .sort_values("importance", ascending=False)
        .head(top_n)
    )

    fig, ax = plt.subplots(figsize=(8, max(5, len(df) * 0.32)))
    bars = ax.barh(
        df["feature"][::-1],
        df["importance"][::-1],
        color=sns.color_palette("Blues_r", len(df)),
    )
    ax.set_xlabel("Importance", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    for bar, val in zip(bars, df["importance"][::-1]):
        ax.text(
            bar.get_width() + 0.001,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center",
            fontsize=7,
        )
    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return True


def _get_scores(model, X):
    if hasattr(model, "predict_proba"):
        classes = list(model.classes_)
        if 1 not in classes:
            raise ValueError("The classifier does not contain the positive class.")
        return model.predict_proba(X)[:, classes.index(1)], "predict_proba"
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X)).ravel(), "decision_function"
    return None, None


def _build_model_summary_md(
    run_id: str,
    model_name: str,
    metrics: dict,
    best_t: float,
    best_f1_t: float,
    has_feature_importance: bool,
) -> str:
    gap = round(metrics["train_f1"] - metrics["test_f1"], 4)
    flag = "Low" if abs(gap) < 0.05 else ("Moderate" if abs(gap) < 0.20 else "High")
    roc_str = f"{metrics['test_roc_auc']:.4f}" if metrics["test_roc_auc"] is not None else "—"
    loss_str = f"{metrics['test_log_loss']:.4f}" if metrics["test_log_loss"] is not None else "—"
    fi_row = "| `feature_importance.png` | Native or permutation feature importance |\n" if has_feature_importance else ""

    return textwrap.dedent(f"""
    # Model Run Card — {model_name}

    | Property | Value |
    |---|---|
    | **Run ID** | `{run_id}` |
    | **Model** | `{model_name}` |

    ## Test-Set Metrics (positive class: subscription)
    | Metric | Value |
    |---|---|
    | Accuracy | {metrics['test_accuracy']:.4f} |
    | F1 | {metrics['test_f1']:.4f} |
    | Precision | {metrics['test_precision']:.4f} |
    | Recall | {metrics['test_recall']:.4f} |
    | ROC-AUC | {roc_str} |
    | Log-Loss | {loss_str} |

    ## Generalization
    | Metric | Train | Test | Gap |
    |---|---|---|---|
    | F1 (positive class) | {metrics['train_f1']:.4f} | {metrics['test_f1']:.4f} | {gap} ({flag}) |

    ## Test-Set Threshold Analysis
    This threshold analysis is descriptive only; the deployed threshold is selected from out-of-fold training predictions.
    | Setting | Value |
    |---|---|
    | Best Test-Set Threshold | {best_t:.3f} |
    | Positive-Class F1 at Best Test-Set Threshold | {best_f1_t:.4f} |

    ## Artifacts in `eval/`
    | File | Description |
    |---|---|
    | `confusion_matrix_heatmap.png` | Annotated confusion matrix with percentages |
    | `roc_curve.png` | ROC curve with AUC |
    | `pr_curve.png` | Precision-Recall curve with Average Precision |
    | `threshold_analysis.png` | F1/Prec/Recall vs decision threshold |
    | `class_metrics_bar.png` | Per-class Precision/Recall/F1 bar chart |
    {fi_row}| `classification_report.txt` | Full sklearn classification report |
    | `classification_report.csv` | Classification report as CSV |
    | `model_comparison.csv` | Ranked comparison of all candidate models |
    | `model_summary.md` | This run card |
    """).strip()


def log_evaluation_artifacts(
    model,
    model_name: str,
    X_train: pd.DataFrame,
    y_train,
    X_test: pd.DataFrame,
    y_test,
    artifact_path: str = "eval",
) -> None:
    """
    Generate analysis and evaluation artifacts for a trained classifier and log
    them directly into the currently active MLflow run.
    """
    active_run = mlflow.active_run()
    if active_run is None:
        raise RuntimeError("log_evaluation_artifacts must be called inside an active mlflow.start_run() block.")

    y_train_arr = np.asarray(y_train).ravel().astype(int)
    y_test_arr = np.asarray(y_test).ravel().astype(int)
    feature_names = X_test.columns.tolist()

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    y_score, score_method = _get_scores(model, X_test)

    report_text = classification_report(
        y_test_arr, y_test_pred, target_names=["no", "yes"], zero_division=0
    )
    report_dict = classification_report(
        y_test_arr, y_test_pred, target_names=["no", "yes"], zero_division=0, output_dict=True
    )
    report_df = pd.DataFrame(report_dict).T.round(4)

    test_roc_auc = None
    test_log_loss = None
    if y_score is not None:
        test_roc_auc = float(roc_auc_score(y_test_arr, y_score))
        if score_method == "predict_proba":
            test_log_loss = float(log_loss(y_test_arr, model.predict_proba(X_test)))

    metrics = {
        "test_accuracy": float(accuracy_score(y_test_arr, y_test_pred)),
        "test_f1": float(f1_score(y_test_arr, y_test_pred, pos_label=1, zero_division=0)),
        "test_precision": float(precision_score(y_test_arr, y_test_pred, pos_label=1, zero_division=0)),
        "test_recall": float(recall_score(y_test_arr, y_test_pred, pos_label=1, zero_division=0)),
        "test_roc_auc": test_roc_auc,
        "test_log_loss": test_log_loss,
        "train_f1": float(f1_score(y_train_arr, y_train_pred, pos_label=1, zero_division=0)),
    }

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)

        _plot_confusion_matrix(
            y_test_arr,
            y_test_pred,
            ["no", "yes"],
            tmp / "confusion_matrix_heatmap.png",
            f"Confusion Matrix — {model_name}",
        )

        best_t, best_f1_t = 0.5, 0.0
        if y_score is not None and score_method is not None:
            _plot_roc(y_test_arr, y_score, tmp / "roc_curve.png", f"ROC Curve — {model_name}")
            _plot_pr_curve(y_test_arr, y_score, tmp / "pr_curve.png", f"Precision-Recall — {model_name}")
            best_t, best_f1_t = _plot_threshold_analysis(
                y_test_arr,
                y_score,
                tmp / "threshold_analysis.png",
                f"Threshold Analysis — {model_name}",
                score_method,
            )

        _plot_class_metrics_bar(
            report_dict, tmp / "class_metrics_bar.png", f"Per-Class Metrics — {model_name}"
        )

        fi_ok = _plot_feature_importance(
            model,
            feature_names,
            tmp / "feature_importance.png",
            f"Feature Importance — {model_name}",
            X_test,
            y_test,
        )

        (tmp / "classification_report.txt").write_text(report_text, encoding="utf-8")
        report_df.to_csv(tmp / "classification_report.csv")

        summary_md = _build_model_summary_md(
            active_run.info.run_id, model_name, metrics, best_t, best_f1_t, fi_ok
        )
        (tmp / "model_summary.md").write_text(summary_md, encoding="utf-8")

        mlflow.log_artifacts(str(tmp), artifact_path=artifact_path)
        if y_score is not None:
            mlflow.log_metric("test_best_f1_threshold", best_t)
            mlflow.log_metric("test_best_f1_at_threshold", best_f1_t)
