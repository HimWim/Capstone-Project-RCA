from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


@torch.no_grad()
def evaluate_model(model, loader, *, device: torch.device, threshold: Optional[float] = None) -> Dict[str, Any]:
    model.eval()
    ys = []
    probs = []
    for batch in loader:
        y = batch["y"].to(device)
        for k in ("seq_tokens", "seq_mask", "counts", "time_feats"):
            if k in batch:
                batch[k] = batch[k].to(device)
        logits = model(batch)
        p = torch.softmax(logits, dim=-1)[:, 1]
        ys.append(y.detach().cpu().numpy())
        probs.append(p.detach().cpu().numpy())

    y_true = np.concatenate(ys, axis=0)
    y_prob = np.concatenate(probs, axis=0)
    if threshold is None:
        y_pred = (y_prob >= 0.5).astype(np.int64)
    else:
        y_pred = (y_prob >= float(threshold)).astype(np.int64)

    out: Dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    try:
        out["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    except Exception:
        out["roc_auc"] = None
    try:
        out["avg_precision"] = float(average_precision_score(y_true, y_prob))
    except Exception:
        out["avg_precision"] = None
    out["y_true"] = y_true
    out["y_prob"] = y_prob
    out["y_pred"] = y_pred
    return out


def save_eval_artifacts(
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    out_dir: Path,
    prefix: str,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics: Dict[str, Any] = {}

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    metrics["confusion_matrix"] = cm.tolist()

    report = classification_report(y_true, y_pred, target_names=["Normal", "Anomaly"], digits=4, zero_division=0)
    (out_dir / f"{prefix}_classification_report.txt").write_text(report, encoding="utf-8")

    # Confusion matrix plot
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Normal", "Anomaly"], yticklabels=["Normal", "Anomaly"])
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(out_dir / f"{prefix}_confusion_matrix.png", dpi=160)
    plt.close()

    # ROC
    try:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)
        plt.figure(figsize=(5, 4))
        plt.plot(fpr, tpr, label=f"AUC={auc:.4f}")
        plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
        plt.title("ROC Curve")
        plt.xlabel("FPR")
        plt.ylabel("TPR")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / f"{prefix}_roc_curve.png", dpi=160)
        plt.close()
        metrics["roc_auc"] = float(auc)
    except Exception:
        metrics["roc_auc"] = None

    # PR
    try:
        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        ap = average_precision_score(y_true, y_prob)
        plt.figure(figsize=(5, 4))
        plt.plot(rec, prec, label=f"AP={ap:.4f}")
        plt.title("Precision-Recall Curve")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / f"{prefix}_pr_curve.png", dpi=160)
        plt.close()
        metrics["avg_precision"] = float(ap)
    except Exception:
        metrics["avg_precision"] = None

    metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
    metrics["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
    metrics["recall"] = float(recall_score(y_true, y_pred, zero_division=0))
    metrics["f1"] = float(f1_score(y_true, y_pred, zero_division=0))

    return metrics


def _corrupt_sequence(
    seq_tokens: np.ndarray,
    seq_mask: np.ndarray,
    *,
    level: float,
    mode: str,
    pad_token_id: int = 0,
    disorder_window: float = 0.25,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Corrupt a *single* padded sequence (L,) with mask (L,).
    Modes:
      - loss: remove random events
      - dup: duplicate random events
      - disorder: shuffle a contiguous window
    Returns new (tokens, mask) padded to same length.
    """
    tokens = seq_tokens[seq_mask.astype(bool)]
    tokens = tokens[tokens != pad_token_id]
    n = int(tokens.shape[0])
    if n <= 1:
        return seq_tokens, seq_mask

    k = max(1, int(round(level * n)))
    if mode == "loss":
        keep = np.ones(n, dtype=bool)
        drop_idx = rng.choice(n, size=min(k, n - 1), replace=False)
        keep[drop_idx] = False
        new = tokens[keep]
    elif mode == "dup":
        dup_idx = rng.choice(n, size=k, replace=True)
        new = np.concatenate([tokens, tokens[dup_idx]], axis=0)
    else:  # disorder
        win = max(2, int(round(disorder_window * n)))
        start = int(rng.integers(0, max(1, n - win + 1)))
        end = min(n, start + win)
        new = tokens.copy()
        sub = new[start:end].copy()
        rng.shuffle(sub)
        new[start:end] = sub

    L = int(seq_tokens.shape[0])
    new = new[:L]
    out_tokens = np.full((L,), pad_token_id, dtype=seq_tokens.dtype)
    out_mask = np.zeros((L,), dtype=seq_mask.dtype)
    out_tokens[: new.shape[0]] = new
    out_mask[: new.shape[0]] = 1
    return out_tokens, out_mask


def noise_test_f1(
    *,
    model,
    loader,
    device: torch.device,
    corruption: str,
    levels: list[float],
    pad_token_id: int = 0,
    disorder_window: float = 0.25,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Evaluate F1 under sequence corruption. Only affects seq branch inputs.
    """
    results: Dict[str, float] = {}
    rng = np.random.default_rng(seed)
    model.eval()

    for level in levels:
        ys = []
        probs = []
        for batch in loader:
            y = batch["y"].to(device)
            batch2 = {k: v.clone() for k, v in batch.items() if k in ("seq_tokens", "seq_mask", "counts", "time_feats")}
            if "seq_tokens" in batch2 and "seq_mask" in batch2:
                st = batch2["seq_tokens"].cpu().numpy()
                sm = batch2["seq_mask"].cpu().numpy()
                for i in range(st.shape[0]):
                    st[i], sm[i] = _corrupt_sequence(
                        st[i],
                        sm[i],
                        level=float(level),
                        mode=corruption,
                        pad_token_id=pad_token_id,
                        disorder_window=disorder_window,
                        rng=rng,
                    )
                batch2["seq_tokens"] = torch.tensor(st, dtype=torch.long)
                batch2["seq_mask"] = torch.tensor(sm, dtype=torch.long)

            for k in batch2:
                batch2[k] = batch2[k].to(device)
            logits = model(batch2)
            p = torch.softmax(logits, dim=-1)[:, 1]
            ys.append(y.detach().cpu().numpy())
            probs.append(p.detach().cpu().numpy())

        y_true = np.concatenate(ys, axis=0)
        y_prob = np.concatenate(probs, axis=0)
        y_pred = (y_prob >= 0.5).astype(np.int64)
        results[f"{corruption}@{level:.2f}"] = float(f1_score(y_true, y_pred, zero_division=0))

    return results


@torch.no_grad()
def modality_ablation_f1(
    *,
    model,
    loader,
    device: torch.device,
    ablate: str,
) -> float:
    """
    Cheap "feature importance" proxy via modality ablation:
      - ablate='sequence' -> zero-out seq_mask (no tokens)
      - ablate='counts' -> zero-out counts
      - ablate='time' -> zero-out time_feats
    Returns F1 on the provided loader.
    """
    model.eval()
    ys = []
    probs = []
    for batch in loader:
        y = batch["y"].to(device)
        batch2 = {k: v.clone() for k, v in batch.items() if k in ("seq_tokens", "seq_mask", "counts", "time_feats")}
        if ablate == "sequence" and "seq_mask" in batch2:
            batch2["seq_mask"].zero_()
        elif ablate == "counts" and "counts" in batch2:
            batch2["counts"].zero_()
        elif ablate == "time" and "time_feats" in batch2:
            batch2["time_feats"].zero_()

        for k in batch2:
            batch2[k] = batch2[k].to(device)
        logits = model(batch2)
        p = torch.softmax(logits, dim=-1)[:, 1]
        ys.append(y.detach().cpu().numpy())
        probs.append(p.detach().cpu().numpy())

    y_true = np.concatenate(ys, axis=0)
    y_prob = np.concatenate(probs, axis=0)
    y_pred = (y_prob >= 0.5).astype(np.int64)
    return float(f1_score(y_true, y_pred, zero_division=0))

