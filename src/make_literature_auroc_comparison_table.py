#!/usr/bin/env python3
"""Generate poster-ready literature AUROC comparison table."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "Poster" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SOTA = 0.9640

rows = [
    ("Vieira", "Published reported", 0.9130),
    ("Li et al.", "Published reported", 0.9360),
    ("Hettiarachchi et al.", "Published reported", 0.9380),
    ("Chakir et al.", "Published reported", 0.9510),
    ("Calzoni et al.", "Reported SOTA", 0.9640),
    ("Final fusion, best seed", "This study", 0.9689),
    ("Final fusion, 3-seed mean", "This study", 0.9617),
    ("Final fusion, 5-seed mean", "This study", 0.9482),
]

df = pd.DataFrame(rows, columns=["Method", "Result type", "AUROC"])
df["Delta vs SOTA"] = df["AUROC"] - SOTA
df["AUROC"] = df["AUROC"].map(lambda x: f"{x:.4f}")
df["Delta vs SOTA"] = df["Delta vs SOTA"].map(lambda x: f"{x:+.4f}")
df.to_csv(OUT_DIR / "literature_auroc_comparison_table.csv", index=False)

fig, ax = plt.subplots(figsize=(8.2, 8.2))
ax.axis("off")

table = ax.table(
    cellText=df.values,
    colLabels=df.columns,
    cellLoc="center",
    colLoc="center",
    loc="center",
    colWidths=[0.39, 0.24, 0.16, 0.19],
)
table.auto_set_font_size(False)
table.set_fontsize(9.2)
table.scale(1, 2.20)

for (r, c), cell in table.get_celld().items():
    cell.set_edgecolor("#d1d5db")
    cell.set_linewidth(0.7)
    if r == 0:
        cell.set_facecolor("#0f766e")
        cell.get_text().set_color("white")
        cell.get_text().set_fontweight("bold")
        continue

    method = df.iloc[r - 1]["Method"]
    result_type = df.iloc[r - 1]["Result type"]
    if "This study" in result_type:
        cell.set_facecolor("#e8f6f3")
    elif "SOTA" in result_type:
        cell.set_facecolor("#fff3e6")
    else:
        cell.set_facecolor("#ffffff")

    if c == 0:
        cell.get_text().set_ha("left")
    if method.startswith("Final") or "SOTA" in result_type:
        cell.get_text().set_fontweight("bold")
    if c == 3:
        text = df.iloc[r - 1]["Delta vs SOTA"]
        if text.startswith("+"):
            cell.get_text().set_color("#15803d")
            cell.get_text().set_fontweight("bold")
        elif text.startswith("-"):
            cell.get_text().set_color("#b45309")

ax.set_title("Literature AUROC Comparison", fontsize=17, fontweight="bold", pad=12)
fig.text(
    0.5,
    0.073,
    "Published values are reported AUROC from Calzoni et al. Table 5; protocols may differ across papers.",
    ha="center",
    fontsize=8.2,
    color="#374151",
)

for ext in ("png", "pdf"):
    fig.savefig(OUT_DIR / f"literature_auroc_comparison_table.{ext}", dpi=240)
plt.close(fig)

print(OUT_DIR / "literature_auroc_comparison_table.png")
