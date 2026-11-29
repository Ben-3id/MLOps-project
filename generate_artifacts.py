"""
generate_artifacts.py
─────────────────────
Loads every finished MLflow run, reloads the trained model from local disk,
and logs a rich set of evaluation artifacts:

  Artifact folder layout per run  (sub-folder: eval/)
  ────────────────────────────────────────────────────
  eval/
    confusion_matrix_heatmap.png   ← annotated seaborn heat-map + %
    roc_curve.png                  ← ROC curve with AUC shading
    pr_curve.png                   ← Precision-Recall curve + AP
    threshold_analysis.png         ← F1/Prec/Recall vs decision threshold
    class_metrics_bar.png          ← per-class bar chart
    feature_importance.png         ← tree models only (top-25)
    classification_report.txt      ← full sklearn text report
    classification_report.csv      ← machine-readable CSV
    model_summary.md               ← human-readable run card
"""

import os, sys, json, warnings, tempfile, textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import yaml, cloudpickle

import mlflow
from mlflow.tracking import MlflowClient

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve, auc,
    precision_recall_curve,
    average_precision_score,
    f1_score, precision_score, recall_score,
)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="muted")

# ── Config ────────────────────────────────────────────────────────────────────
PROJECT_ROOT   = Path("d:/Challenges/mlops-project")
TRACKING_URI   = f"sqlite:///{PROJECT_ROOT}/mlflow.db"
DATA_DIR       = PROJECT_ROOT / "src/data/processed"
MODELS_DIR     = PROJECT_ROOT / "mlartifacts/1/models"
ARTIFACT_FOLDER = "eval"

# ── Helpers ───────────────────────────────────────────────────────────────────

def load_data():
    X_test  = pd.read_csv(DATA_DIR / "X_test_proced.csv")
    y_test  = pd.read_csv(DATA_DIR / "y_test_proced.csv").squeeze().astype(int)
    X_train = pd.read_csv(DATA_DIR / "X_train_proced.csv")
    y_train = pd.read_csv(DATA_DIR / "y_train_proced.csv").squeeze().astype(int)
    return X_train, y_train, X_test, y_test


def build_run_to_model_map():
    """Walk mlartifacts/1/models/, read each MLmodel, return {run_id: model_pkl_path}."""
    mapping = {}
    if not MODELS_DIR.exists():
        return mapping
    for m_dir in MODELS_DIR.iterdir():
        mlmodel_path = m_dir / "artifacts" / "MLmodel"
        if not mlmodel_path.exists():
            continue
        with open(mlmodel_path) as f:
            data = yaml.safe_load(f)
        run_id = data.get("run_id", "")
        pkl    = m_dir / "artifacts" / "model.pkl"
        if run_id and pkl.exists():
            # keep only the latest entry per run_id (last write wins)
            mapping[run_id] = pkl
    return mapping


def load_model_from_pkl(pkl_path: Path):
    with open(pkl_path, "rb") as f:
        return cloudpickle.load(f)


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred, labels, out_path, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, linewidths=0.5, ax=ax)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    total = cm.sum()
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j + 0.5, i + 0.72, f"({cm[i,j]/total:.1%})",
                    ha="center", va="center", fontsize=8, color="dimgrey")
    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_roc(y_true, y_score, out_path, title="ROC Curve"):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc:.4f}", color="#1f77b4")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax.fill_between(fpr, tpr, alpha=0.07, color="#1f77b4")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title=title,
           xlim=[0, 1], ylim=[0, 1.02])
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_pr_curve(y_true, y_score, out_path, title="Precision-Recall Curve"):
    prec, rec, _ = precision_recall_curve(y_true, y_score)
    ap = average_precision_score(y_true, y_score)
    baseline = y_true.mean()
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(rec, prec, lw=2, label=f"AP = {ap:.4f}", color="#2ca02c")
    ax.axhline(baseline, linestyle="--", color="grey", lw=1,
               label=f"Baseline = {baseline:.2%}")
    ax.fill_between(rec, prec, alpha=0.07, color="#2ca02c")
    ax.set(xlabel="Recall", ylabel="Precision", xlim=[0, 1], ylim=[0, 1.05])
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", fontsize=10)
    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_threshold_analysis(y_true, y_score, out_path, title="Threshold Analysis"):
    thresholds = np.linspace(0.01, 0.99, 200)
    f1s, precs, recs = [], [], []
    for t in thresholds:
        preds = (y_score >= t).astype(int)
        f1s.append(f1_score(y_true, preds, zero_division=0))
        precs.append(precision_score(y_true, preds, zero_division=0))
        recs.append(recall_score(y_true, preds, zero_division=0))
    best_t = thresholds[np.argmax(f1s)]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(thresholds, f1s,   lw=2, label="F1",       color="#d62728")
    ax.plot(thresholds, precs, lw=2, label="Precision", color="#1f77b4")
    ax.plot(thresholds, recs,  lw=2, label="Recall",    color="#2ca02c")
    ax.axvline(best_t, linestyle="--", color="black", lw=1.3,
               label=f"Best F1 threshold = {best_t:.2f}")
    ax.axvline(0.5, linestyle=":", color="grey", lw=1, alpha=0.6, label="Default (0.5)")
    ax.set(xlabel="Decision Threshold", ylabel="Score", xlim=[0, 1], ylim=[0, 1.05])
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return float(best_t), float(max(f1s))


def plot_class_metrics_bar(report_dict, out_path, title="Per-Class Metrics"):
    classes = [k for k in report_dict if k not in ("accuracy", "macro avg", "weighted avg")]
    metrics = ["precision", "recall", "f1-score"]
    x = np.arange(len(classes))
    width = 0.25
    colors = ["#1f77b4", "#2ca02c", "#d62728"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, m in enumerate(metrics):
        vals = [report_dict[c][m] for c in classes]
        bars = ax.bar(x + i * width, vals, width, label=m.capitalize(),
                      color=colors[i], alpha=0.85)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x + width)
    ax.set_xticklabels(classes, fontsize=11)
    ax.set(ylim=[0, 1.15], ylabel="Score")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_feature_importance(model, feature_names, out_path, title="Feature Importance", top_n=25):
    """Unwrap pipelines and try to find feature_importances_."""
    est = model
    # unwrap imblearn / sklearn pipelines
    for _ in range(5):
        if hasattr(est, "steps"):
            est = est.steps[-1][1]
        elif hasattr(est, "estimator"):
            est = est.estimator
        else:
            break

    if not hasattr(est, "feature_importances_"):
        return False

    imps = np.asarray(est.feature_importances_)
    if len(imps) != len(feature_names):
        feature_names = [f"f{i}" for i in range(len(imps))]

    df = (pd.DataFrame({"feature": feature_names, "importance": imps})
          .sort_values("importance", ascending=False)
          .head(top_n))

    fig, ax = plt.subplots(figsize=(8, max(5, len(df) * 0.32)))
    bars = ax.barh(df["feature"][::-1], df["importance"][::-1],
                   color=sns.color_palette("Blues_r", len(df)))
    ax.set_xlabel("Importance", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    for bar, val in zip(bars, df["importance"][::-1]):
        ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=7)
    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return True


def build_model_summary_md(run, metrics, model_type, best_t, best_f1_t) -> str:
    m = metrics
    gap = round(m.get("train_f1", 0) - m.get("test_f1", 0), 4)
    flag = "🟢 Low" if abs(gap) < 0.05 else ("🟡 Moderate" if abs(gap) < 0.20 else "🔴 High")
    return textwrap.dedent(f"""
    # Model Run Card — {run.data.tags.get('mlflow.runName', run.info.run_id[:8])}

    | Property | Value |
    |---|---|
    | **Run ID** | `{run.info.run_id}` |
    | **Model Type** | `{model_type}` |
    | **Status** | {run.info.status} |

    ## Test-Set Metrics
    | Metric | Value |
    |---|---|
    | Accuracy | {m.get('test_accuracy', 0):.4f} |
    | F1 (weighted) | {m.get('test_f1', 0):.4f} |
    | Precision (weighted) | {m.get('test_precision', 0):.4f} |
    | Recall (weighted) | {m.get('test_recall', 0):.4f} |
    | ROC-AUC | {m.get('test_roc_auc', '—')} |
    | Log-Loss | {m.get('test_log_loss', '—')} |

    ## Generalization
    | Metric | Train | Test | Gap |
    |---|---|---|---|
    | F1 | {m.get('train_f1', 0):.4f} | {m.get('test_f1', 0):.4f} | {gap} → {flag} |

    ## Optimal Threshold
    | Setting | Value |
    |---|---|
    | Best Decision Threshold | {best_t:.3f} |
    | F1 at Best Threshold | {best_f1_t:.4f} |

    > Adjusting the decision threshold from the default 0.5 to **{best_t:.3f}** maximises F1 on the minority class.

    ## Artifacts in `eval/`
    | File | Description |
    |---|---|
    | `confusion_matrix_heatmap.png` | Annotated confusion matrix with percentages |
    | `roc_curve.png` | ROC curve with AUC |
    | `pr_curve.png` | Precision-Recall curve with Average Precision |
    | `threshold_analysis.png` | F1/Prec/Recall vs decision threshold |
    | `class_metrics_bar.png` | Per-class Precision/Recall/F1 bar chart |
    | `feature_importance.png` | Feature importances (tree models only) |
    | `classification_report.txt` | Full sklearn classification report |
    | `classification_report.csv` | Classification report as CSV |
    | `model_summary.md` | This file |
    """).strip()


# ── Main ──────────────────────────────────────────────────────────────────────

def infer_model_type(params_str):
    has_smote = "BorderlineSMOTE" in params_str
    for name in ["VotingClassifier","StackingClassifier","GradientBoostingClassifier",
                 "HistGradientBoosting","AdaBoostClassifier","BaggingClassifier",
                 "ExtraTreesClassifier","ExtraTreeClassifier","RandomForestClassifier",
                 "DecisionTreeClassifier","KNeighborsClassifier","RidgeClassifier"]:
        if name in params_str:
            return name + (" + SMOTE" if has_smote else "")
    return "Unknown" + (" + SMOTE" if has_smote else "")


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()

    print("Loading data …")
    X_train, y_train, X_test, y_test = load_data()
    feature_names = X_test.columns.tolist()

    print("Building run→model map from disk …")
    run_to_pkl = build_run_to_model_map()
    print(f"  Found {len(run_to_pkl)} model pkl files matching runs.")

    exps = client.search_experiments()
    runs = client.search_runs(
        experiment_ids=[e.experiment_id for e in exps],
        max_results=200,
        filter_string="attributes.status = 'FINISHED'"
    )
    print(f"Found {len(runs)} finished runs.\n")

    success, skipped = 0, 0
    for idx, run in enumerate(runs, 1):
        run_name = run.data.tags.get("mlflow.runName", run.info.run_id[:8])
        run_id   = run.info.run_id
        print(f"[{idx}/{len(runs)}] {run_name} ({run_id[:8]})")

        pkl_path = run_to_pkl.get(run_id)
        if pkl_path is None:
            print(f"  ⚠ No pkl found — skipping.")
            skipped += 1
            continue

        try:
            model = load_model_from_pkl(pkl_path)
            print(f"  Loaded: {pkl_path.name}  ({type(model).__name__})")
        except Exception as e:
            print(f"  ⚠ Load failed: {e} — skipping.")
            skipped += 1
            continue

        model_type  = infer_model_type(str(run.data.params))

        # ── Predictions ──────────────────────────────────────────────────────
        try:
            y_pred = model.predict(X_test)
            if hasattr(model, "predict_proba"):
                y_score   = model.predict_proba(X_test)[:, 1]
                has_proba = True
            elif hasattr(model, "decision_function"):
                raw       = model.decision_function(X_test)
                y_score   = (raw - raw.min()) / (raw.max() - raw.min() + 1e-9)
                has_proba = True
            else:
                has_proba = False
                y_score   = None
        except Exception as e:
            print(f"  ⚠ Predict failed: {e} — skipping.")
            skipped += 1
            continue

        # ── Classification report ─────────────────────────────────────────────
        report_text = classification_report(y_test, y_pred,
                                            target_names=["no", "yes"], zero_division=0)
        report_dict = classification_report(y_test, y_pred,
                                            target_names=["no", "yes"], zero_division=0,
                                            output_dict=True)
        report_df = pd.DataFrame(report_dict).T.round(4)

        # Existing logged metrics
        m = run.data.metrics
        metrics_dict = {
            "test_accuracy":  m.get("test_accuracy_score", 0),
            "test_f1":        m.get("test_f1_score", 0),
            "test_precision": m.get("test_precision_score", 0),
            "test_recall":    m.get("test_recall_score", 0),
            "test_roc_auc":   m.get("test_roc_auc", "—"),
            "test_log_loss":  m.get("test_log_loss", "—"),
            "train_f1":       m.get("train_f1_score", 0),
        }

        # ── Generate & log artifacts ──────────────────────────────────────────
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)

            plot_confusion_matrix(y_test, y_pred, ["no", "yes"],
                                  tmp / "confusion_matrix_heatmap.png",
                                  f"Confusion Matrix — {run_name}")
            print("  ✓ confusion_matrix_heatmap")

            best_t, best_f1_t = 0.5, 0.0
            if has_proba:
                plot_roc(y_test, y_score, tmp / "roc_curve.png",
                         f"ROC Curve — {run_name}")
                print("  ✓ roc_curve")

                plot_pr_curve(y_test, y_score, tmp / "pr_curve.png",
                              f"Precision-Recall — {run_name}")
                print("  ✓ pr_curve")

                best_t, best_f1_t = plot_threshold_analysis(
                    y_test, y_score, tmp / "threshold_analysis.png",
                    f"Threshold Analysis — {run_name}")
                print(f"  ✓ threshold_analysis  (best_t={best_t:.2f})")

            plot_class_metrics_bar(report_dict, tmp / "class_metrics_bar.png",
                                   f"Per-Class Metrics — {run_name}")
            print("  ✓ class_metrics_bar")

            fi_ok = plot_feature_importance(model, feature_names,
                                            tmp / "feature_importance.png",
                                            f"Feature Importance — {run_name}")
            print(f"  {'✓' if fi_ok else '-'} feature_importance{'(skipped)' if not fi_ok else ''}")

            (tmp / "classification_report.txt").write_text(report_text, encoding="utf-8")
            report_df.to_csv(tmp / "classification_report.csv")
            print("  ✓ classification_report (txt + csv)")

            summary = build_model_summary_md(run, metrics_dict, model_type, best_t, best_f1_t)
            (tmp / "model_summary.md").write_text(summary, encoding="utf-8")
            print("  ✓ model_summary.md")

            # Log artifacts directly to disk (bypass mlflow-artifacts HTTP issue)
            art_base = PROJECT_ROOT / run.info.artifact_uri.replace(
                "mlflow-artifacts:/", "mlartifacts/")
            dest = art_base / ARTIFACT_FOLDER
            dest.mkdir(parents=True, exist_ok=True)
            import shutil
            for f in tmp.iterdir():
                shutil.copy2(f, dest / f.name)

            # Also update MLflow run with new metrics via start_run + log
            with mlflow.start_run(run_id=run_id):
                if has_proba:
                    mlflow.log_metric("best_f1_threshold", best_t)
                    mlflow.log_metric("best_f1_at_threshold", best_f1_t)

        print(f"  ✅ Done → {dest}\n")
        success += 1

    print(f"\n=== Finished: {success} succeeded, {skipped} skipped ===")


if __name__ == "__main__":
    main()
