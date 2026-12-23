"""Generate all publication-grade figures for the DermaMNIST MO-NAS LaTeX report."""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec

OUT_DIR = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# Global typography and clean academic styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.2,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Consistent colorblind-friendly palette across all figures
PALETTE = {
    "Baseline": "#374151",   # Dark Slate
    "Random":   "#6B7280",   # Medium Gray
    "NSGA-II":  "#E67E22",   # Warm Orange
    "MOEA/D":   "#2563EB",   # Royal Blue
    "SPEA2":    "#059669",   # Emerald Green
}

MARKERS = {
    "Baseline": "*",
    "Random":   "s",
    "NSGA-II":  "^",
    "MOEA/D":   "o",
    "SPEA2":    "D",
}


def make_fig1_dermamnist_overview():
    """Fig 1: Sample images from all 7 classes + class imbalance bar chart."""
    npz_path = os.path.join(os.path.dirname(__file__), "..", "data", "dermamnist_64.npz")
    data = np.load(npz_path)
    imgs = data["train_images"]
    labels = data["train_labels"].reshape(-1)

    classes = [
        (0, "AKIEC", "Actinic keratoses", 327, 3.27),
        (1, "BCC",   "Basal cell carcinoma", 514, 5.13),
        (2, "BKL",   "Benign keratosis", 1099, 10.97),
        (3, "DF",    "Dermatofibroma", 115, 1.15),
        (4, "MEL",   "Melanoma (ác tính)", 1113, 11.11),
        (5, "NV",    "Melanocytic nevi", 6705, 66.95),
        (6, "VASC",  "Vascular lesions", 142, 1.42),
    ]

    fig = plt.figure(figsize=(11.5, 4.4))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.25)

    # Left panel: 2x4 grid of sample images (7 classes + 1 legend/note cell)
    gs_left = gridspec.GridSpecFromSubplotSpec(2, 4, subplot_spec=gs[0], wspace=0.14, hspace=0.35)
    rng = np.random.default_rng(42)
    for idx, (cid, code, name, total, pct) in enumerate(classes):
        ax = fig.add_subplot(gs_left[idx // 4, idx % 4])
        candidates = np.where(labels == cid)[0]
        # Pick a clear, well-centered sample deterministically
        chosen = candidates[min(5, len(candidates) - 1)]
        ax.imshow(imgs[chosen])
        ax.set_title(f"{cid}: {code}\n({pct:.2f}%)", fontsize=8.8, pad=3, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor("#CBD5E1")
            spine.set_linewidth(0.8)

    # 8th cell: dataset summary card
    ax_info = fig.add_subplot(gs_left[1, 3])
    ax_info.axis("off")
    ax_info.text(
        0.5, 0.5,
        "DermaMNIST\n64×64 RGB\n\nTổng: 10.015 ảnh\nTrain: 7.007\nVal: 1.003\nTest: 2.005\n\nLệch lớp:\n58,7 : 1",
        ha="center", va="center", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor="#94A3B8", lw=1.0),
    )

    # Right panel: horizontal bar chart of class distribution
    ax_bar = fig.add_subplot(gs[1])
    y_pos = np.arange(len(classes))
    totals = [c[3] for c in classes]
    pcts = [c[4] for c in classes]
    bar_labels = [f"{c[1]} ({c[0]})" for c in classes]
    colors = ["#DC2626" if c[1] in ("DF", "VASC") else ("#2563EB" if c[1] == "NV" else "#64748B") for c in classes]

    bars = ax_bar.barh(y_pos, totals, color=colors, edgecolor="white", height=0.65)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(bar_labels, fontweight="bold")
    ax_bar.invert_yaxis()
    ax_bar.set_xlabel("Tổng số ảnh (Train + Val + Test)")
    ax_bar.set_title("Phân bố 7 lớp bệnh lý (Mất cân bằng 58,7:1)")
    ax_bar.set_xlim(0, 8100)
    ax_bar.grid(axis="x", linestyle="--", alpha=0.4)

    for bar, total, pct in zip(bars, totals, pcts):
        ax_bar.text(
            bar.get_width() + 100, bar.get_y() + bar.get_height() / 2,
            f"{total:,} ({pct:.2f}%)".replace(",", "."),
            va="center", ha="left", fontsize=8.8, color="#1E293B"
        )

    legend_handles = [
        mpatches.Patch(color="#2563EB", label="Lớp đa số (NV: 66,95%)"),
        mpatches.Patch(color="#DC2626", label="Lớp cực hiếm (< 1,5%)"),
        mpatches.Patch(color="#64748B", label="Các lớp còn lại"),
    ]
    ax_bar.legend(handles=legend_handles, loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    out_path = os.path.join(OUT_DIR, "fig_dermamnist_overview.png")
    fig.savefig(out_path)
    plt.close(fig)
    print("Saved:", out_path)


def make_fig2_val_comparison():
    """Fig 2: Coverage heatmap + Kernel 5x5 ratio per stage across 4 methods."""
    methods = ["Random", "NSGA-II", "MOEA/D", "SPEA2"]
    cov = np.array([
        [np.nan, 0.400, 0.200, 0.125],
        [0.429, np.nan, 0.100, 0.000],
        [0.571, 0.600, np.nan, 0.500],
        [0.571, 0.600, 0.500, np.nan],
    ])

    k5_ratios = {
        "Random":  [0.86, 0.43, 0.29, 0.43],
        "NSGA-II": [1.00, 0.80, 0.00, 0.20],
        "MOEA/D":  [0.10, 0.30, 0.70, 0.00],
        "SPEA2":   [0.00, 0.50, 0.88, 0.75],
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), gridspec_kw={"width_ratios": [0.95, 1.25], "wspace": 0.42})

    # Left: Coverage heatmap
    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad(color="#F1F5F9")
    im = ax1.imshow(cov, cmap=cmap, vmin=0.0, vmax=0.70, aspect="auto")
    ax1.set_xticks(range(4))
    ax1.set_xticklabels(methods, fontweight="bold")
    ax1.set_yticks(range(4))
    ax1.set_yticklabels(methods, fontweight="bold")
    ax1.set_xlabel("Thuật toán bị trội (B)")
    ax1.set_ylabel("Thuật toán trội (A)")
    ax1.set_title("Ma trận Two-set Coverage C(A, B)")
    for spine in ax1.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor("#CBD5E1")

    for i in range(4):
        for j in range(4):
            if i == j:
                ax1.text(j, i, "—", ha="center", va="center", color="#94A3B8", fontsize=11)
            else:
                val = cov[i, j]
                txt_color = "white" if val >= 0.48 else "#0F172A"
                ax1.text(j, i, f"{val:.3f}".replace(".", ","), ha="center", va="center",
                         color=txt_color, fontweight="bold", fontsize=10)

    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Tỷ lệ bị trội C(A, B)", fontsize=9)

    # Right: Kernel 5x5 ratio by stage
    stages = ["Stage 1\n(64×64)", "Stage 2\n(32×32)", "Stage 3\n(16×16)", "Stage 4\n(8×8)"]
    x = np.arange(len(stages))
    width = 0.19

    for idx, m in enumerate(methods):
        vals = [v * 100 for v in k5_ratios[m]]
        offset = (idx - 1.5) * width
        bars = ax2.bar(x + offset, vals, width, label=m, color=PALETTE[m], edgecolor="white", linewidth=0.7)
        for b, v in zip(bars, vals):
            if v > 0:
                ax2.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}%",
                         ha="center", va="bottom", fontsize=7.6, color="#1E293B")

    ax2.set_xticks(x)
    ax2.set_xticklabels(stages, fontweight="bold")
    ax2.set_ylabel("Tỷ lệ chọn kernel 5×5 trên Pareto front (%)")
    ax2.set_ylim(0, 128)
    ax2.set_title("Phân bố kernel 5×5 theo Stage (Nhận thức phần cứng)")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(loc="upper right", ncol=2, frameon=True, facecolor="white")

    # Annotation highlighting Stage 1 hardware-aware learning
    ax2.annotate(
        "MOEA/D (10%) & SPEA2 (0%)\ntránh 5×5 ở tầng 64×64 tốn MACs",
        xy=(0.2, 12), xytext=(0.42, 95),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.3),
        fontsize=8.2, color="#065F46", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ECFDF5", edgecolor="#10B981", lw=0.8),
    )

    out_path = os.path.join(OUT_DIR, "fig_val_comparison.png")
    fig.savefig(out_path)
    plt.close(fig)
    print("Saved:", out_path)


def make_fig3_test_pareto():
    """Fig 3: 12 Global Test Pareto Front points vs ResNet-18 Baseline (AUC vs Params & MACs)."""
    # Exact values from Table tab:global-test-pareto
    points = [
        # (method, arch_id, test_auc, params_M, macs_M)
        ("Baseline", "ResNet-18",    0.937435, 11.172423, 2221.67),
        ("Random",   "a56a6f3b",     0.942952,  8.911303, 1908.15),
        ("SPEA2",    "24b42c39",     0.942022,  3.124903,  872.81),
        ("MOEA/D",   "c888593a",     0.938265,  0.870567,  409.34),
        ("MOEA/D",   "3e2b297a",     0.937929,  0.796583,  333.84),
        ("MOEA/D",   "53a00827",     0.936254,  0.487047,  406.59),
        ("NSGA-II",  "af7356ed",     0.935971,  0.895255,  238.75),
        ("SPEA2",    "e14ef080",     0.934900,  0.852199,  212.21),
        ("Random",   "4ef80a59",     0.933665,  0.666007,  325.78),
        ("SPEA2",    "baa1fc31",     0.932231,  0.819431,  178.65),
        ("MOEA/D",   "3e8abf47",     0.931546,  0.688871,  314.97),
        ("MOEA/D",   "2b6b1451",     0.927449,  0.805735,  258.34),
        ("SPEA2",    "51a60b71",     0.924029,  0.327911,  128.32),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.7), sharey=True, gridspec_kw={"wspace": 0.12})

    base_auc, base_params, base_macs = 0.937435, 11.172423, 2221.67

    for ax, x_idx, xlabel, base_x, xlim in [
        (ax1, 3, "Số tham số — Params (Triệu, thang log)", base_params, (0.25, 16.0)),
        (ax2, 4, "Chi phí tính toán — MACs (Triệu, thang log)", base_macs, (100.0, 3200.0)),
    ]:
        # Shaded dominance region over ResNet-18
        ax.axhspan(base_auc, 0.9455, xmin=0, xmax=1, color="#ECFDF5", alpha=0.55, zorder=0)
        ax.axhline(base_auc, color="#374151", linestyle="--", linewidth=1.0, alpha=0.7, zorder=1)
        ax.axvline(base_x, color="#374151", linestyle=":", linewidth=1.0, alpha=0.7, zorder=1)

        for method in ["Random", "NSGA-II", "MOEA/D", "SPEA2", "Baseline"]:
            sub = [p for p in points if p[0] == method]
            xs = [p[x_idx] for p in sub]
            ys = [p[2] for p in sub]
            size = 220 if method == "Baseline" else 78
            ax.scatter(
                xs, ys,
                c=PALETTE[method], marker=MARKERS[method], s=size,
                edgecolors="white" if method != "Baseline" else "#111827",
                linewidths=1.0, label=method, zorder=4
            )

        ax.set_xscale("log")
        ax.set_xlim(*xlim)
        ax.set_ylim(0.922, 0.9455)
        ax.set_xlabel(xlabel)
        ax.grid(True, which="major", linestyle="--", alpha=0.35)

    ax1.set_ylabel("Test Macro ROC AUC OvR (↑)")
    ax1.set_title("Mặt Pareto Test: AUC vs. Số tham số")
    ax2.set_title("Mặt Pareto Test: AUC vs. Chi phí MACs")

    # Zone shading on ax2
    ax2.axvspan(100, 220, color="#D1FAE5", alpha=0.28, zorder=0)
    ax2.text(148, 0.9447, "Siêu nhẹ\n(SPEA2)", ha="center", va="top", fontsize=8.2, color="#065F46", fontweight="bold")
    ax2.axvspan(230, 420, color="#DBEAFE", alpha=0.28, zorder=0)
    ax2.text(310, 0.9447, "Cân bằng\n(MOEA/D)", ha="center", va="top", fontsize=8.2, color="#1E40AF", fontweight="bold")

    # Clean non-overlapping annotations on ax1
    ann1 = [
        ("ResNet-18", (11.17, 0.937435), (6.0, 0.9345)),
        ("a56a6f3b\n(0,9430)", (8.91, 0.942952), (4.6, 0.9430)),
        ("24b42c39\n(-72% P)", (3.12, 0.942022), (1.75, 0.9425)),
        ("c888593a", (0.87, 0.938265), (1.28, 0.9395)),
        ("3e2b297a", (0.80, 0.937929), (0.31, 0.9395)),
        ("53a00827", (0.49, 0.936254), (0.28, 0.9355)),
        ("af7356ed", (0.90, 0.935971), (1.35, 0.9355)),
        ("51a60b71\n(-97,1% P)", (0.33, 0.924029), (0.48, 0.9240)),
    ]
    for txt, xy, xytext in ann1:
        ax1.annotate(txt, xy=xy, xytext=xytext, fontsize=7.8, color="#1E293B",
                     arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.8))

    # Clean non-overlapping annotations on ax2
    ann2 = [
        ("ResNet-18", (2221.67, 0.937435), (1150, 0.9345)),
        ("a56a6f3b", (1908.15, 0.942952), (1080, 0.9433)),
        ("24b42c39\n(-60,7% MACs)", (872.81, 0.942022), (430, 0.9424)),
        ("c888593a", (409.34, 0.938265), (530, 0.9392)),
        ("3e2b297a", (333.84, 0.937929), (155, 0.9395)),
        ("af7356ed", (238.75, 0.935971), (120, 0.9363)),
        ("51a60b71\n(-94,2% MACs)", (128.32, 0.924029), (200, 0.9245)),
    ]
    for txt, xy, xytext in ann2:
        ax2.annotate(txt, xy=xy, xytext=xytext, fontsize=7.8, color="#1E293B",
                     arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.8))

    ax1.text(0.28, 0.9442, "Vùng trội ResNet-18", fontsize=8.4, color="#065F46", fontweight="bold")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95)

    out_path = os.path.join(OUT_DIR, "fig_test_pareto.png")
    fig.savefig(out_path)
    plt.close(fig)
    print("Saved:", out_path)


def make_fig4_hpo_tradeoff():
    """Fig 4: Per-Architecture GA HPO trade-off (Delta Test AUC vs Delta Macro F1 & Macro Recall)."""
    labels = [
        "ResNet-18\n(Baseline)",
        "4ef80a59\n(Random)",
        "af7356ed\n(NSGA-II)",
        "c888593a\n(MOEA/D)",
        "7aa04117\n(SPEA2)",
    ]
    d_auc = [0.001119, 0.005655, 0.000716, -0.000839, 0.006988]
    d_f1  = [3.09, 5.85, 0.06, -2.48, 2.62]       # percentage points
    d_rec = [5.16, 8.14, 0.69, 1.90, 3.35]        # percentage points
    alphas = ["α=0,295\n(ep 21)", "α=0,322\n(ep 21)", "α=0,073\n(ep 22)", "α=0,313\n(ep 16!)", "α=0,000\n(ep 21)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3), gridspec_kw={"wspace": 0.22})
    x = np.arange(len(labels))

    # Left: Delta Test AUC (x10^-3)
    d_auc_milli = [v * 1000 for v in d_auc]
    bar_colors = ["#059669" if v >= 0 else "#DC2626" for v in d_auc_milli]
    bars1 = ax1.bar(x, d_auc_milli, width=0.56, color=bar_colors, edgecolor="white")
    ax1.axhline(0, color="#334155", linewidth=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylabel("Δ Test Macro AUC (×10⁻³)")
    ax1.set_ylim(-2.4, 8.8)
    ax1.set_title("Thay đổi Test AUC sau Per-Architecture GA HPO")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    for b, v, a_txt in zip(bars1, d_auc_milli, alphas):
        va = "bottom" if v >= 0 else "top"
        dy = 0.25 if v >= 0 else -0.25
        sign = "+" if v >= 0 else ""
        ax1.text(b.get_x() + b.get_width() / 2, v + dy, f"{sign}{v:.2f}\n{a_txt}",
                 ha="center", va=va, fontsize=7.8,
                 color="#991B1B" if v < 0 else "#065F46", fontweight="bold")

    # Right: Delta Macro F1 & Macro Recall
    w = 0.34
    b_f1 = ax2.bar(x - w / 2, d_f1, width=w, label="Δ Macro F1 (%)", color="#2563EB", edgecolor="white")
    b_rec = ax2.bar(x + w / 2, d_rec, width=w, label="Δ Macro Recall (%)", color="#0D9488", edgecolor="white")
    ax2.axhline(0, color="#334155", linewidth=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylabel("Thay đổi chỉ số (điểm phần trăm)")
    ax2.set_ylim(-3.8, 9.8)
    ax2.set_title("Đánh đổi Macro F1 và Macro Recall (Lớp thiểu số)")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(loc="upper right", frameon=True, facecolor="white")

    for bars in (b_f1, b_rec):
        for b in bars:
            v = b.get_height()
            va = "bottom" if v >= 0 else "top"
            dy = 0.20 if v >= 0 else -0.22
            sign = "+" if v >= 0 else ""
            ax2.text(b.get_x() + b.get_width() / 2, v + dy, f"{sign}{v:.2f}",
                     ha="center", va=va, fontsize=7.8, color="#1E293B")

    out_path = os.path.join(OUT_DIR, "fig_hpo_tradeoff.png")
    fig.savefig(out_path)
    plt.close(fig)
    print("Saved:", out_path)


def make_fig5_activation_search():
    """Fig 5: Activation control on ResNet-18 + 13-gene vs 14-gene 3D HV dilution across 3 algorithms."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.4), gridspec_kw={"wspace": 0.42})

    # Left: 4 activations on fixed ResNet-18
    acts = ["ReLU", "LeakyReLU", "SiLU", "GELU"]
    val_aucs = [0.936641, 0.938050, 0.934009, 0.937866]
    val_f1s  = [0.518913, 0.513700, 0.525098, 0.530088]

    x = np.arange(len(acts))
    bars = ax1.bar(x, val_aucs, width=0.48, color=["#64748B", "#059669", "#94A3B8", "#2563EB"], alpha=0.88, label="Val Macro AUC")
    ax1.set_ylim(0.932, 0.940)
    ax1.set_xticks(x)
    ax1.set_xticklabels(acts, fontweight="bold")
    ax1.set_ylabel("Validation Macro AUC (↑)", color="#0F172A")
    ax1.set_title("Đối chứng 4 hàm kích hoạt trên ResNet-18")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    for b, v in zip(bars, val_aucs):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.00018, f"{v:.4f}".replace(".", ","),
                 ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(x, val_f1s, color="#DC2626", marker="o", linewidth=2.0, markersize=7, label="Val Macro F1")
    ax1_r.set_ylim(0.505, 0.538)
    ax1_r.set_ylabel("Validation Macro F1 (↑)", color="#DC2626")
    ax1_r.tick_params(axis="y", colors="#DC2626")
    for xi, f1v in zip(x, val_f1s):
        ax1_r.text(xi, f1v + 0.0012, f"{f1v:.3f}".replace(".", ","), ha="center", va="bottom", fontsize=8.0, color="#DC2626")

    # Combined legend for ax1
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower left", frameon=True, facecolor="white")

    # Right: 3D Hypervolume comparison (13-gene fixed ReLU vs 14-gene activation search)
    algos = ["NSGA-II\n(Batch 16)", "MOEA/D\n(Batch 64)", "SPEA2\n(Batch 64)"]
    hv_13 = [0.9317, 0.9257, 0.9376]
    hv_14 = [0.9206, 0.9230, 0.9294]
    cov_13_14 = ["C(13g,14g)=80%", "C(13g,14g)=67%", "C(13g,14g)=55%"]

    x2 = np.arange(len(algos))
    w = 0.34
    b13 = ax2.bar(x2 - w / 2, hv_13, width=w, label="13 gene (ReLU cố định)", color="#059669", edgecolor="white")
    b14 = ax2.bar(x2 + w / 2, hv_14, width=w, label="14 gene (4 hàm kích hoạt)", color="#E67E22", edgecolor="white")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(algos, fontweight="bold")
    ax2.set_ylim(0.910, 0.9465)
    ax2.set_ylabel("3D Hypervolume trên Validation (↑)")
    ax2.set_title("Hiệu ứng pha loãng ngân sách (B=60): 13 gene vs. 14 gene")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95)

    for b, v in zip(b13, hv_13):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.0005, f"{v:.4f}".replace(".", ","),
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#065F46")
    for b, v in zip(b14, hv_14):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.0005, f"{v:.4f}".replace(".", ","),
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#9A3412")

    # Coverage callout badges above each pair
    for xi, v13, v14, c_txt in zip(x2, hv_13, hv_14, cov_13_14):
        diff = (v14 - v13) * 1000
        y_top = max(v13, v14) + 0.0036
        ax2.text(
            xi, y_top,
            f"ΔHV = {diff:.1f}×10⁻³\n{c_txt}".replace(".", ","),
            ha="center", va="bottom", fontsize=7.6, color="#1E293B",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8),
        )

    out_path = os.path.join(OUT_DIR, "fig_activation_search.png")
    fig.savefig(out_path)
    plt.close(fig)
    print("Saved:", out_path)


def make_fig6_gem5_microarch():
    """Fig 6: gem5 ARM O3 Latency vs Test AUC + Memory-Bound Microarchitectural Paradox."""
    models = [
        # (method, id, latency_ms, test_auc, macs_M, instr_M, ipc, dram_total_MiB, bus_pct)
        ("NSGA-II", "af7356ed",  8.511, 0.935971,  238.75,  64.60, 3.165,  29.18, 18.66),
        ("MOEA/D",  "3e2b297a", 14.893, 0.937929,  333.84,  64.75, 1.813,  96.83, 35.40),
        ("MOEA/D",  "53a00827", 16.422, 0.936254,  406.59,  48.57, 1.234, 121.86, 40.46),
        ("MOEA/D",  "c888593a", 17.603, 0.938265,  409.34,  72.38, 1.715, 119.63, 36.98),
        ("SPEA2",   "24b42c39", 34.239, 0.942022,  872.81, 252.12, 3.071, 143.34, 22.83),
        ("Random",  "a56a6f3b", 70.458, 0.942952, 1908.15, 449.33, 2.659, 340.27, 26.33),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6), gridspec_kw={"width_ratios": [1.05, 1.15], "wspace": 0.26})

    # Left: Latency (ms) vs Test AUC with FPS budget bands
    ax1.axvspan(0, 10, color="#ECFDF5", alpha=0.6, zorder=0)
    ax1.text(5.0, 0.9438, ">115\nFPS", ha="center", va="top", fontsize=7.8, color="#065F46", fontweight="bold")
    ax1.axvspan(14, 19, color="#EFF6FF", alpha=0.7, zorder=0)
    ax1.text(16.5, 0.9438, "55–67\nFPS", ha="center", va="top", fontsize=7.8, color="#1E40AF", fontweight="bold")

    # Pareto curve (exclude dominated 53a00827 in latency-AUC space)
    pareto_pts = [m for m in models if m[1] != "53a00827"]
    ax1.plot([m[2] for m in pareto_pts], [m[3] for m in pareto_pts],
             linestyle="--", color="#94A3B8", linewidth=1.2, zorder=2)

    for m in models:
        ax1.scatter(m[2], m[3], c=PALETTE[m[0]], marker=MARKERS[m[0]], s=95,
                    edgecolors="white", linewidths=1.0, label=m[0], zorder=4)

    # Deduplicate legend
    handles, lbls = ax1.get_legend_handles_labels()
    by_lbl = dict(zip(lbls, handles))
    ax1.legend(by_lbl.values(), by_lbl.keys(), loc="lower right", frameon=True, facecolor="white")

    ann_gem5 = [
        ("af7356ed\n(8,51 ms)", (8.511, 0.935971), (11.5, 0.9356)),
        ("3e2b297a\n(14,89 ms)", (14.893, 0.937929), (2.2, 0.9390)),
        ("53a00827\n(16,42 ms, bị trội)", (16.422, 0.936254), (24.0, 0.9363)),
        ("c888593a\n(17,60 ms)", (17.603, 0.938265), (25.5, 0.9385)),
        ("24b42c39\n(34,24 ms, ~29 FPS)", (34.239, 0.942022), (37.0, 0.9404)),
        ("a56a6f3b\n(70,46 ms)", (70.458, 0.942952), (51.0, 0.9432)),
    ]
    for txt, xy, xytext in ann_gem5:
        ax1.annotate(txt, xy=xy, xytext=xytext, fontsize=7.8, color="#1E293B",
                     arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.8))

    ax1.set_xlim(0, 78)
    ax1.set_ylim(0.9348, 0.9442)
    ax1.set_xlabel("Độ trễ suy luận trên gem5 ARM O3 (ms) (↓)")
    ax1.set_ylabel("Test Macro ROC AUC OvR (↑)")
    ax1.set_title("Đánh đổi Độ trễ thực tế vs. Test AUC (Raspberry Pi 5)")
    ax1.grid(True, linestyle="--", alpha=0.35)

    # Right: Microarchitectural Paradox for the 4 lightweight models
    light = models[:4]
    x = np.arange(len(light))
    x_labels = [f"{m[1]}\n({m[0]})" for m in light]
    lat = [m[2] for m in light]
    instr = [m[5] for m in light]
    dram = [m[7] for m in light]
    ipc = [m[6] for m in light]

    w = 0.25
    b1 = ax2.bar(x - w, lat, width=w, color="#DC2626", label="Độ trễ (ms)")
    b2 = ax2.bar(x, instr, width=w, color="#2563EB", label="Số lệnh CPU (M)")
    b3 = ax2.bar(x + w, dram, width=w, color="#F59E0B", label="Lưu lượng DRAM (MiB)")

    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, fontsize=8.6, fontweight="bold")
    ax2.set_ylabel("Giá trị đo đạc (ms / Triệu lệnh / MiB)")
    ax2.set_ylim(0, 148)
    ax2.set_title("Nghịch lý vi kiến trúc: Ít lệnh hơn nhưng chậm gần gấp đôi")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    for b in b1:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.8, f"{b.get_height():.1f}",
                 ha="center", va="bottom", fontsize=7.5, color="#991B1B", fontweight="bold")
    for b in b2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.8, f"{b.get_height():.1f}",
                 ha="center", va="bottom", fontsize=7.5, color="#1E40AF")
    for b in b3:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.8, f"{b.get_height():.1f}",
                 ha="center", va="bottom", fontsize=7.5, color="#B45309")

    # Twin axis for IPC
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(x, ipc, color="#059669", marker="D", linewidth=2.2, markersize=7, label="IPC (↑)", zorder=5)
    ax2_r.set_ylim(0, 4.3)
    ax2_r.set_ylabel("Hiệu suất đường ống — IPC (↑)", color="#059669")
    ax2_r.tick_params(axis="y", colors="#059669")
    ipc_offsets = [0.22, 0.24, -0.34, -0.34]
    for xi, ipcv, dy in zip(x, ipc, ipc_offsets):
        ax2_r.text(xi, ipcv + dy, f"IPC={ipcv:.2f}".replace(".", ","),
                   ha="center", va="center", fontsize=7.8, color="#065F46", fontweight="bold",
                   bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#10B981", alpha=0.92, lw=0.7),
                   zorder=6)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, fontsize=8.0, frameon=True, facecolor="white")

    out_path = os.path.join(OUT_DIR, "fig_gem5_microarch.png")
    fig.savefig(out_path)
    plt.close(fig)
    print("Saved:", out_path)


if __name__ == "__main__":
    make_fig1_dermamnist_overview()
    make_fig2_val_comparison()
    make_fig3_test_pareto()
    make_fig4_hpo_tradeoff()
    make_fig5_activation_search()
    make_fig6_gem5_microarch()
    print("All 6 figures generated successfully.")
