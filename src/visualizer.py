"""Matplotlib charts rendered to base64 PNGs for the web pages."""
import base64
import io

import matplotlib
matplotlib.use("Agg")  # no display needed (works on servers / Kaggle)
import matplotlib.pyplot as plt

GREEN, GREY, BLUE, ORANGE = "#2e7d32", "#b0bec5", "#1565c0", "#ef6c00"


def _to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class ChartBuilder:
    @staticmethod
    def probability_chart(top: list, title: str) -> str:
        """Horizontal bar chart of the top-k class probabilities (required Matplotlib visual)."""
        labels = [t["label"] for t in top][::-1]
        vals = [t["prob"] * 100 for t in top][::-1]
        colors = [GREY] * (len(vals) - 1) + [GREEN]
        fig, ax = plt.subplots(figsize=(6.4, 3.2))
        bars = ax.barh(labels, vals, color=colors)
        for b, v in zip(bars, vals):
            ax.text(min(v + 1, 88), b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=9)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Confidence (%)")
        ax.set_title(title, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        return _to_b64(fig)

    @staticmethod
    def comparison_chart(class_names: list, results: dict) -> str:
        """Grouped bars: each model's probability for the union of its top classes."""
        keep = []
        for r in results.values():
            for t in r["top"][:3]:
                if t["label"] not in keep:
                    keep.append(t["label"])
        fig, ax = plt.subplots(figsize=(7, 3.4))
        w = 0.8 / max(len(results), 1)
        for i, (name, r) in enumerate(results.items()):
            lookup = {t["label"]: t["prob"] * 100 for t in r["all"]}
            ax.bar([x + i * w for x in range(len(keep))], [lookup.get(k, 0) for k in keep], w,
                   label=name, color=[BLUE, ORANGE, GREEN][i % 3])
        ax.set_xticks([x + w * (len(results) - 1) / 2 for x in range(len(keep))])
        ax.set_xticklabels(keep, rotation=25, ha="right", fontsize=8)
        ax.set_ylabel("Confidence (%)")
        ax.set_title("Model comparison on this image", fontsize=11)
        ax.legend()
        ax.spines[["top", "right"]].set_visible(False)
        return _to_b64(fig)

    @staticmethod
    def history_charts(history: dict) -> dict:
        """Accuracy/loss curves per model from training_history.json. Tolerates a few layouts."""
        per_model = history if all(isinstance(v, dict) for v in history.values()) else {"model": history}
        charts = {}
        for metric, label in (("accuracy", "Accuracy"), ("loss", "Loss")):
            fig, ax = plt.subplots(figsize=(6, 3.4))
            drew = False
            for name, h in per_model.items():
                for key, style in ((metric, "-"), ("val_" + metric, "--")):
                    if key in h and isinstance(h[key], list) and h[key]:
                        ax.plot(range(1, len(h[key]) + 1), h[key], style, label=f"{name} {key}")
                        drew = True
            if not drew:
                plt.close(fig)
                continue
            ax.set_xlabel("Epoch")
            ax.set_ylabel(label)
            ax.set_title(f"Training {label.lower()}", fontsize=11)
            ax.legend(fontsize=7)
            ax.spines[["top", "right"]].set_visible(False)
            charts[metric] = _to_b64(fig)
        return charts
