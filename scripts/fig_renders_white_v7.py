"""Publication version of the IFC render figure: white ground, cropped, (a)-(f) panel letters only."""
import os, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/fw"
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 9})

def crop(p, pad=40):
    im = Image.open(p).convert("RGB"); a = np.asarray(im).astype(float)
    bg = np.median(np.concatenate([a[:20].reshape(-1, 3), a[-20:].reshape(-1, 3)]), 0)
    m = np.abs(a - bg).sum(2) > 45
    ys, xs = np.where(m); y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    im = im.crop((max(0, x0 - pad), max(0, y0 - pad), min(im.width, x1 + pad), min(im.height, y1 + pad)))
    # map the ground tone to pure white so the page background is white
    a = np.asarray(im).astype(float); scale = 255.0 / np.maximum(bg, 1)
    return np.clip(a * scale, 0, 255).astype(np.uint8)

cases = ["Harare", "Regensburg", "Xian"]
fig, axs = plt.subplots(3, 2, figsize=(7.2, 8.6), gridspec_kw=dict(hspace=0.12, wspace=0.08))
k = 0
for i, c in enumerate(cases):
    for j, d in enumerate(("D0", "B1_best")):
        ax = axs[i, j]; ax.axis("off")
        ax.imshow(crop(os.path.join(ROOT, "outputs", c.lower(), "bim_v3", f"{c}_{d}_render_white.png")))
        ax.text(0.0, 1.0, f"({'abcdef'[k]})", transform=ax.transAxes, ha="left", va="top", fontsize=10, weight="bold"); k += 1
        if i == 0: ax.set_title(["As drawn or found (D0)", "Best B1 design"][j], fontsize=10, pad=6)
        if j == 0: ax.text(-0.04, 0.5, ["Harare dwelling", "Regensburg office", "Xi'an residential"][i], transform=ax.transAxes, rotation=90, ha="right", va="center", fontsize=10)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, f"fig02_bim_renders_white.{ext}"), dpi=600, bbox_inches="tight", facecolor="white")
print("ok")
