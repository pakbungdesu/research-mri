import argparse
from pathlib import Path

import numpy as np
import pandas as pd

_METRICS = (
    ("loss", "Loss", 1.0, "{:.4f}"),
    ("acc", "Accuracy (%)", 100.0, "{:.2f}%"),
    ("qwk", "QWK", 1.0, "{:.4f}"),
)


def load_history(source):
    """Loads training history from a run directory, history CSV path, or DataFrame."""
    if isinstance(source, pd.DataFrame):
        df = source.copy()
    else:
        path = Path(source)
        if path.is_dir():
            path = path / "history.csv"
        if not path.is_file():
            raise FileNotFoundError(f"history.csv not found: {path}")
        df = pd.read_csv(path)
    if df.empty:
        raise ValueError("Training history is empty.")
    return df


def _aggregate_by_epoch(df, col):
    """Returns epoch, mean, std arrays ignoring NaN values."""
    valid = df[["epoch", col]].dropna()
    if valid.empty:
        return None
    grouped = valid.groupby("epoch")[col]
    epochs = grouped.mean().index.to_numpy()
    means = grouped.mean().to_numpy(dtype=float)
    stds = grouped.std(ddof=0).fillna(0.0).to_numpy(dtype=float)
    return epochs, means, stds


def _is_pure_zeroshot(df):
    return (
        "epoch" in df.columns
        and (df["epoch"] == 0).all()
        and ("train_loss" not in df.columns or df["train_loss"].isna().all())
    )


def plot_training_curves(
    source,
    save_path=None,
    show_folds=True,
    show=True,
    title=None,
):
    """
    Plots Train and Validation Loss, Accuracy (%), and QWK vs. Epoch from a run's
    `history.csv` (or DataFrame). Aggregates multi-fold runs as mean ± 1 std.
    """
    import matplotlib.pyplot as plt

    df = load_history(source)
    run_dir = Path(source) if (isinstance(source, (str, Path)) and Path(source).is_dir()) else None
    if save_path is None and run_dir is not None:
        save_path = run_dir / "training_curves.png"

    has_val = "val_loss" in df.columns and df["val_loss"].notna().any()
    has_folds = "fold" in df.columns and df["fold"].nunique() > 1
    zeroshot = _is_pure_zeroshot(df)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    colors = {"train": "#1f77b4", "val": "#ff7f0e"}

    for ax, (key, ylabel, scale, fmt) in zip(axes, _METRICS):
        if zeroshot:
            col = f"val_{key}"
            if col in df.columns and df[col].notna().any():
                val = float(df[col].mean()) * scale
                ax.axhline(val, color=colors["val"], linestyle="--", linewidth=2.0, label=f"Zero-shot ({fmt.format(val)})")
                ax.set_xlabel("Zero-Shot (no training)")
            ax.set_ylabel(ylabel)
            ax.set_title(ylabel)
            ax.grid(True, alpha=0.3)
            ax.legend(loc="best")
            continue

        for split, label_prefix in (("train", "Train"), ("val", "Val")):
            if split == "val" and not has_val:
                continue
            col = f"{split}_{key}"
            if col not in df.columns:
                continue

            if show_folds and has_folds:
                for _, fdf in df.groupby("fold"):
                    sub = fdf[["epoch", col]].dropna()
                    if not sub.empty:
                        ax.plot(
                            sub["epoch"],
                            sub[col] * scale,
                            color=colors[split],
                            alpha=0.22,
                            linewidth=1.0,
                        )

            agg = _aggregate_by_epoch(df, col)
            if agg is None:
                continue
            epochs, means, stds = agg
            means = means * scale
            stds = stds * scale
            ax.plot(
                epochs,
                means,
                color=colors[split],
                linewidth=2.2,
                marker="o" if len(epochs) == 1 else None,
                label=f"{label_prefix} (mean)" if has_folds else label_prefix,
            )
            if has_folds and len(epochs) > 1:
                ax.fill_between(
                    epochs,
                    means - stds,
                    means + stds,
                    color=colors[split],
                    alpha=0.14,
                )

            if split == "val" and key == "qwk" and len(epochs) > 0:
                best_idx = int(np.argmax(means))
                best_ep = epochs[best_idx]
                best_val = means[best_idx]
                ax.scatter([best_ep], [best_val], color=colors["val"], s=55, zorder=5, edgecolor="black")
                ax.axvline(best_ep, color=colors["val"], linestyle=":", alpha=0.6)
                ax.annotate(
                    f"Best ep {int(best_ep)}\n{fmt.format(best_val)}",
                    xy=(best_ep, best_val),
                    xytext=(6, -18),
                    textcoords="offset points",
                    fontsize=8,
                )

        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")

    fig_title = title or (run_dir.name if run_dir is not None else "Training Curves")
    fig.suptitle(fig_title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved training curve plot to: {save_path}")

    if show:
        plt.show()
    return fig, axes


def plot_runs_comparison(
    runs,
    split="val",
    save_path=None,
    show=True,
    title=None,
):
    """
    Overlays Loss, Accuracy (%), and QWK across multiple runs (`runs` as list of
    (label, run_dir_or_csv) or dict {label: run_dir_or_csv}).
    Pure zero-shot runs are shown as horizontal dashed reference lines.
    """
    import matplotlib.pyplot as plt

    if split not in ("train", "val"):
        raise ValueError("split must be 'train' or 'val'")
    items = list(runs.items()) if isinstance(runs, dict) else list(runs)
    if not items:
        raise ValueError("runs must contain at least one (label, source) entry.")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    palette = plt.get_cmap("tab10")

    for run_idx, (label, source) in enumerate(items):
        df = load_history(source)
        color = palette(run_idx % 10)
        zeroshot = _is_pure_zeroshot(df)

        for ax, (key, ylabel, scale, fmt) in zip(axes, _METRICS):
            col = f"{split}_{key}"
            if col not in df.columns or df[col].isna().all():
                continue
            if zeroshot:
                val = float(df[col].mean()) * scale
                ax.axhline(
                    val,
                    color=color,
                    linestyle="--",
                    linewidth=1.8,
                    label=f"{label} ({fmt.format(val)})",
                )
            else:
                agg = _aggregate_by_epoch(df, col)
                if agg is None:
                    continue
                epochs, means, stds = agg
                means = means * scale
                stds = stds * scale
                ax.plot(epochs, means, color=color, linewidth=2.0, label=label)
                if df["fold"].nunique() > 1 if "fold" in df.columns else False:
                    ax.fill_between(epochs, means - stds, means + stds, color=color, alpha=0.10)

    for ax, (_, ylabel, _, _) in zip(axes, _METRICS):
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{split.capitalize()} {ylabel}")
        ax.grid(True, alpha=0.3)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(loc="best", fontsize=8.5)

    fig.suptitle(title or f"Model Comparison ({split.capitalize()} Curves)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved comparison plot to: {save_path}")

    if show:
        plt.show()
    return fig, axes


def _parse_args():
    parser = argparse.ArgumentParser(description="Plot training curves from history.csv files.")
    parser.add_argument("runs", nargs="+", help="Run directory or history.csv path(s).")
    parser.add_argument("--split", choices=["train", "val"], default="val")
    parser.add_argument("--compare", type=str, default=None, help="Output path for multi-run comparison PNG.")
    parser.add_argument("--no-folds", action="store_true", help="Hide individual fold curves.")
    parser.add_argument("--no-show", action="store_true", help="Save figures without opening interactive windows.")
    return parser.parse_args()


def main():
    args = _parse_args()
    show = not args.no_show
    if len(args.runs) == 1 and args.compare is None:
        plot_training_curves(args.runs[0], show_folds=not args.no_folds, show=show)
        return

    labeled = [(Path(p).stem if Path(p).is_file() else Path(p).name, p) for p in args.runs]
    plot_runs_comparison(labeled, split=args.split, save_path=args.compare, show=show)


if __name__ == "__main__":
    main()
