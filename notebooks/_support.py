"""Presentation helpers only; research and model logic stay in src/."""

from __future__ import annotations

import html
import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from IPython.display import HTML, display

NOTEBOOKS = Path(__file__).resolve().parent
ROOT = NOTEBOOKS.parent
COLORS = {"encoder": "#236b8e", "decoder": "#a45528", "neutral": "#526675"}


def evidence(name):
    """Read a portable recorded measurement, not a newly executed experiment."""
    return json.loads((NOTEBOOKS / "evidence" / f"{name}.json").read_text(encoding="utf-8"))


def style_plots():
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlesize": 12,
                         "axes.labelsize": 10, "font.size": 10, "svg.fonttype": "none",
                         "svg.hashsalt": "siyaq-notebooks"})


def show_pairs(rows, *, prediction=None, limit=5):
    """Escape dataset content and give Arabic its own reading direction."""
    columns = [("source", "English source", "ltr"), ("reference", "Arabic reference", "rtl")]
    if prediction:
        columns.append((prediction, "Generated Arabic", "rtl"))
    head = "".join(f"<th style='padding:10px;text-align:left'>{label}</th>" for _, label, _ in columns)
    body = []
    for row in rows[:limit]:
        cells = []
        for key, _, direction in columns:
            value = row.get(key, row.get("target", "") if key == "reference" else "")
            cells.append(f"<td dir='{direction}' style='padding:10px;vertical-align:top'>"
                         f"{html.escape(str(value))}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    display(HTML("<table style='width:100%;border-collapse:collapse'><thead><tr>" + head
                 + "</tr></thead><tbody>" + "".join(body) + "</tbody></table>"))


def _box(ax, xy, text, *, width=3.35, height=0.62, color="neutral"):
    x, y = xy
    ax.add_patch(FancyBboxPatch((x - width / 2, y - height / 2), width, height,
                               boxstyle="round,pad=0.07", facecolor=COLORS[color],
                               edgecolor="none", alpha=0.10))
    ax.text(x, y, text, ha="center", va="center", fontsize=10, color="#233541")


def _arrow(ax, start, end, *, label=None, color="neutral", curved=False):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12,
                                linewidth=1.2, color=COLORS[color],
                                connectionstyle="arc3,rad=-0.18" if curved else "arc3"))
    if label:
        ax.text((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + 0.12, label,
                ha="center", va="bottom", fontsize=9, color=COLORS[color],
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})


def transformer_overview():
    """Draw the implemented post-norm architecture, with explicit data routes."""
    config = json.loads((ROOT / "configs/smoke_training.json").read_text())["model"]
    width = config["embed_size"]
    hidden = width * config["forward_expansion"]
    fig, ax = plt.subplots(figsize=(11, 9))
    ax.set(xlim=(-0.3, 10.3), ylim=(-0.8, 10.5))
    ax.axis("off")
    ax.set_title("SIYAQ Transformer: encoder memory conditions the Arabic decoder", pad=20)
    encoder = [(0.0, "English token IDs  [B, S]"),
               (1.15, f"Embedding x sqrt({width}) + positions"),
               (2.6, "Bidirectional self-attention"),
               (3.65, "Residual + dropout + LayerNorm"),
               (4.7, f"Position-wise FFN  {width} → {hidden} → {width}"),
               (5.75, "Residual + dropout + LayerNorm"),
               (7.2, f"Encoder memory  [B, S, {width}]")]
    decoder = [(0.0, "Shifted Arabic token IDs  [B, T]"),
               (1.15, f"Embedding x sqrt({width}) + positions"),
               (2.6, "Masked self-attention: past tokens only"),
               (3.65, "Residual + dropout + LayerNorm"),
               (4.7, "Cross-attention: Q decoder, K/V memory"),
               (5.75, "Residual + dropout + LayerNorm"),
               (6.8, f"Position-wise FFN  {width} → {hidden} → {width}"),
               (7.85, "Residual + dropout + LayerNorm"),
               (9.1, f"Linear → vocabulary logits  [B, T, {config['trg_vocab_size']}]")]
    for x, nodes, color in [(2.0, encoder, "encoder"), (8.0, decoder, "decoder")]:
        for y, label in nodes:
            _box(ax, (x, y), label, color=color)
        for (y1, _), (y2, _) in zip(nodes, nodes[1:]):
            _arrow(ax, (x, y1 + 0.38), (x, y2 - 0.38), color=color)
    _arrow(ax, (3.78, 7.2), (6.2, 4.7), color="encoder", label="K and V", curved=True)
    ax.text(0.1, 6.1, f"Encoder block × {config['num_layers']}", color=COLORS["encoder"], fontsize=10,
            ha="left", va="bottom")
    ax.text(6.1, 8.2, f"Decoder block × {config['num_layers']}", color=COLORS["decoder"], fontsize=10,
            ha="left", va="bottom")
    ax.text(5, -0.65, "Block repetition excludes embeddings and the final vocabulary projection. "
            f"All attention uses {config['heads']} heads.",
            ha="center", va="center", fontsize=10)
    fig.tight_layout()
    return fig


def process_flow(kind):
    flows = {
        "project": [("Remote UN Parquet", "Pinned revision; range reads"),
                    ("Clean and split", "Quarantine + global lexical deduplication"),
                    ("Shared BPE and batches", "Train-only vocabulary; masks; teacher forcing"),
                    ("Transformer training", "Bounded updates; checkpoint identities"),
                    ("Greedy inference", "BOS → generated prefix → EOS")],
        "inference": [("FastAPI app :8765", "Validate text and forward request"),
                      ("Model worker :8766", "Owns checkpoint + frozen tokenizer"),
                      ("Encoder once", "English IDs → source memory"),
                      ("Decoder repeatedly", "Prefix → logits → argmax → append"),
                      ("Arabic response", "Stop at EOS or explicit token cap")],
    }
    nodes = flows[kind]
    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.set(xlim=(-0.2, 10.6), ylim=(-0.5, 1.8))
    ax.axis("off")
    for i, (title, subtitle) in enumerate(nodes):
        x = i * 2.15 + 0.9
        _box(ax, (x, 0.9), title, width=1.85, height=0.65)
        ax.text(x, 0.05, textwrap.fill(subtitle, width=23),
                ha="center", va="center", fontsize=9, wrap=True)
        if i < len(nodes) - 1:
            _arrow(ax, (x + 0.99, 0.9), (x + 1.16, 0.9))
    fig.tight_layout()
    return fig


def residual_path():
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.set(xlim=(-0.3, 10.9), ylim=(-0.5, 2.3))
    ax.axis("off")
    ax.set_title("Post-norm residual sublayer: keep x, transform a branch, then normalize")
    nodes = [(0.4, "x"), (2.7, "Attention or FFN"), (5.0, "Dropout"), (7.3, "Add"), (9.7, "LayerNorm")]
    for x, label in nodes:
        _box(ax, (x, 0.5), label, width=0.7 if label == "x" else 1.65)
    for (x1, label), (x2, _) in zip(nodes, nodes[1:]):
        _arrow(ax, (x1 + (0.45 if label == "x" else 0.9), 0.5), (x2 - 0.9, 0.5))
    ax.plot([0.4, 0.4, 7.3], [0.9, 1.65, 1.65], color=COLORS["neutral"], linewidth=1.2)
    _arrow(ax, (7.3, 1.65), (7.3, 0.9))
    ax.text(3.8, 1.8, "Residual path carries the original token features", ha="center", fontsize=10)
    ax.text(7.3, -0.2, "x + sublayer contribution", ha="center", fontsize=9)
    fig.tight_layout()
    return fig


def heatmap(values, *, title, xlabel="Key position", ylabel="Query position", binary=False):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    image = ax.imshow(values, aspect="auto", cmap="Blues", vmin=0, vmax=1 if binary else None)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    fig.colorbar(image, ax=ax, label="1 = blocked" if binary else "Value")
    fig.tight_layout()
    return fig
