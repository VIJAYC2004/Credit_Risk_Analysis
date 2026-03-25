from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_FIG_DIR = PROJECT_ROOT / "reports" / "figures"


def plot_confusion_matrix(cm, labels, filename: str):
    REPORTS_FIG_DIR.mkdir(parents=True, exist_ok=True)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    fig, ax = plt.subplots()
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    plt.tight_layout()
    fig.savefig(REPORTS_FIG_DIR / filename, dpi=150)


def plot_roc_curve(fpr, tpr, filename: str):
    REPORTS_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, label="ROC curve")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    plt.tight_layout()
    fig.savefig(REPORTS_FIG_DIR / filename, dpi=150)
