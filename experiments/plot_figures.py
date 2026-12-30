"""Generate all 6 publication-quality 300-DPI figures for the Perturb-RSI LaTeX report."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIG_DIR = RESULTS / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Configure clean Chinese + Academic sans/serif typography on Windows
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25
plt.rcParams["grid.linestyle"] = "--"

PALETTE = {
    "rsi": "#1B4F72",      # deep navy blue
    "archive": "#2E86C1",  # medium blue
    "greedy": "#D4AC0D",   # ochre gold
    "random": "#7D3C98",   # muted purple
    "unguarded": "#C0392B",# crimson red
    "baseline": "#7F8C8D", # slate gray
    "green": "#1E8449",    # forest green
    "orange": "#D35400",   # burnt orange
    "teal": "#117A65",     # dark teal
}


def make_fig1_architecture() -> None:
    """Fig 1: Perturb-RSI Dual-Loop Leakage-Guarded Architecture Diagram."""
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 6.4)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_color="#111111", lw=1.6, fs_title=9.5, fs_body=8.0):
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top",
                fontsize=fs_title, fontweight="bold", color=title_color)
        if body:
            ax.text(x + w / 2, y + h - 0.58, body, ha="center", va="top",
                    fontsize=fs_body, color="#222222", linespacing=1.32)

    def arrow(x1, y1, x2, y2, color="#333333", label="", lx=None, ly=None, rad=0.0, ls="-", lw=1.5):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=6,head_width=3.5",
            color=color, linestyle=ls, linewidth=lw,
        )
        ax.add_patch(arr)
        if label:
            tx = (x1 + x2) / 2 if lx is None else lx
            ty = (y1 + y2) / 2 if ly is None else ly
            ax.text(tx, ty, label, ha="center", va="center", fontsize=7.6,
                    color=color, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))

    # Title banner
    ax.text(5.75, 6.18, "Perturb-RSI：面向单细胞扰动响应预测的双层防泄漏递归自我改进闭环架构",
            ha="center", va="center", fontsize=12.0, fontweight="bold", color="#154360")

    # Meta-Loop Box (Top)
    box(0.35, 4.35, 4.65, 1.45,
        "元层二阶递归策略  $\\mathcal{M}_t$（Recursive Meta-Policy）",
        "• 诊断—算子亲和力矩阵 $\\Omega_t$（从零先验 $\\Omega_0=0$ 自主习得）\n"
        "• 动态宏算子库 Macro Library（从优胜谱系合成复合编辑）\n"
        "• 元效率监控、探索温度 $\\tau_t$ 自适应与退化回滚（Meta-Rollback）",
        fc="#EBF5FB", ec="#1B4F72", title_color="#1B4F72")

    # QD Archive Box (Top Right-Center)
    box(5.45, 4.35, 3.15, 1.45,
        "质量—多样性档案库 $\\mathcal{A}_t$",
        "• 4×4 MAP-Elites 行为网格\n"
        "  （结构复杂度 × 建模范式）\n"
        "• 保留 Stepping-Stone 演化谱系\n"
        "• 防局部最优与严格回滚门控",
        fc="#E8F8F5", ec="#117A65", title_color="#117A65")

    # Outer Harness Box (Middle Left)
    box(0.35, 2.20, 4.65, 1.65,
        "外环可执行生信框架  $H_t$（Executable BioHarness）",
        "• 清洗层：仅训练折供体残差中心化 + Mixscape EM 逃逸细胞过滤\n"
        "• 先验层：训练折 GRN 虚假边裁剪 + 多跳图传播 + 谱特征融合\n"
        "• 架构层：图残差 MLP + 低秩双线性上位效应头 + 靶基因敲低先验\n"
        "• 目标层：Systema 残差对齐损失 + DE 加权 + 多模型集成",
        fc="#FEF9E7", ec="#B7950B", title_color="#7D6608")

    # Inner Loop Box (Bottom Left)
    box(0.35, 0.30, 4.65, 1.40,
        "内环参数与自训练飞轮  $\\theta_t$（Inner Weight & Self-Training）",
        "• 仅在训练集（供体 D0, D1；38 单基因 + 28 双基因扰动）上执行\n"
        "• 解析反向传播 AdamW + 余弦退火训练神经网络参数 $\\theta_t$\n"
        "• 锚定真实数据的验证过滤累积自训练（避免替换式模型坍缩）",
        fc="#F4ECF7", ec="#6C3483", title_color="#5B2C6F")

    # Auditor + Verifier Box (Middle Center-Right)
    box(5.45, 1.75, 3.15, 2.10,
        "防泄漏审计与自主生物验证器",
        "【硬门控审计 Auditor】\n"
        "  供体/扰动零泄漏 + 坍缩方差下界\n"
        "【可观测 Val-Eval（供体 D0–D2）】\n"
        "  DE-r / Systema-r / 组合 / 方向\n"
        "【结构化失效诊断向量 d_t】\n"
        "  逃逸衰减、批次漂移、图噪、上位欠拟合",
        fc="#FDEDEC", ec="#B03A2E", title_color="#922B21")

    # Data Partition Box (Bottom Center-Right)
    box(5.45, 0.30, 3.15, 1.05,
        "严格隔离数据集（Train / Val）",
        "Train：D0–D1（66 扰动）\nVal-Eval：D0–D2（28 未见扰动）",
        fc="#F8F9F9", ec="#566573", title_color="#2C3E50")

    # Sealed Test-OOD Firewall (Far Right)
    ax.plot([8.95, 8.95], [0.20, 5.85], color="#C0392B", linestyle="--", linewidth=2.0)
    ax.text(8.95, 3.05, "严\n格\n防\n火\n墙\n（零反馈）", ha="center", va="center", fontsize=8.0,
            color="#C0392B", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", fc="#FDEDEC", ec="#C0392B", lw=1.0))

    box(9.30, 1.10, 1.95, 4.15,
        "完全封存测试集\nTest-OOD",
        "• 未见供体 D3\n"
        "• 14 未见单基因\n"
        "• 14 未见双基因\n"
        "  （含双未见组合）\n\n"
        "仅在演化结束后\n一次性启封审计：\n"
        "• 真实因果 DE-r\n"
        "• Systema 特异性\n"
        "• 非加性上位效应\n"
        "• 簇级 95% CI",
        fc="#F2F3F4", ec="#2C3E50", title_color="#1C2833", lw=1.8, fs_title=9.2, fs_body=7.8)

    # Connecting arrows
    arrow(2.65, 4.35, 2.65, 3.88, color="#1B4F72", label="提出变异 $H'_t$", lx=1.72, ly=4.11)
    arrow(5.45, 5.05, 5.02, 5.05, color="#117A65", label="父代\n采样", lx=5.23, ly=5.36)
    arrow(2.65, 2.20, 2.65, 1.72, color="#7D6608", label="配置网络与自训练", lx=1.65, ly=1.96)
    arrow(5.02, 1.05, 5.45, 2.20, color="#6C3483", label="产出 $\\theta_t$ 与\n执行轨迹", lx=5.12, ly=1.45, rad=-0.12)
    arrow(7.02, 1.35, 7.02, 1.75, color="#566573", label="仅可观测细胞", lx=7.68, ly=1.54)
    arrow(7.02, 3.85, 7.02, 4.35, color="#117A65", label="审计通过入库 /\n否则回滚", lx=7.88, ly=4.10)
    arrow(5.45, 3.60, 4.78, 4.35, color="#B03A2E", label="诊断 $d_t$ 与 $\\Delta J$\n更新 $\\mathcal{M}_t \\to \\mathcal{M}_{t+1}$", lx=5.28, ly=4.08, rad=-0.08)
    arrow(8.62, 4.95, 9.28, 4.20, color="#2C3E50", ls=":", label="终版冠军\n一次性评估", lx=8.95, ly=4.90)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_architecture.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2_ablation_trajectory() -> None:
    """Fig 2: Exp 1 Trajectory & Multi-Metric Sealed Test-OOD Ablation Comparison."""
    traj = pd.read_csv(RESULTS / "exp1_exp2_trajectories.csv")
    d12 = json.loads((RESULTS / "exp1_exp2_summary.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.08, 1.15]})

    # Left: Trajectory of Sealed Test-OOD DE-Pearson (mean ± std across 5 seeds)
    plot_specs = [
        ("perturb_rsi", "Perturb-RSI（完整双层+元递归）", PALETTE["rsi"], "-", 2.3),
        ("archive_no_meta", "Archive-NoMeta（QD档案无元更新）", PALETTE["archive"], "--", 1.8),
        ("random_search", "Random-Search（等预算随机采样）", PALETTE["random"], ":", 1.8),
        ("greedy_single_loop", "Greedy-SingleLoop（单轨贪心爬山）", PALETTE["greedy"], "-.", 1.8),
    ]
    for mode, label, color, ls, lw in plot_specs:
        sub = traj[traj["mode"] == mode]
        g = sub.groupby("step")["test_de_pearson"].agg(["mean", "std"]).reset_index()
        ax1.plot(g["step"], g["mean"], label=label, color=color, linestyle=ls, linewidth=lw)
        ax1.fill_between(g["step"], g["mean"] - g["std"], g["mean"] + g["std"], color=color, alpha=0.11)

    ridge_de = d12["summary_table"]["Ridge-Linear"]["de_pearson"]["mean"]
    sys_de = d12["summary_table"]["Systematic-Shift"]["de_pearson"]["mean"]
    ax1.axhline(sys_de, color="#95A5A6", linestyle="--", linewidth=1.2, label=f"Systematic-Shift 恒定基线 ({sys_de:.3f})")
    ax1.axhline(ridge_de, color="#566573", linestyle=":", linewidth=1.3, label=f"Ridge-Linear 线性基线 ({ridge_de:.3f})")

    ax1.set_title("(a) 留出未见供体/扰动测试集演化轨迹（5 随机种子均值±标准差）", fontsize=10.2, fontweight="bold")
    ax1.set_xlabel("RSI 外部演化迭代步数 $t$", fontsize=9.5)
    ax1.set_ylabel("密封测试集差异基因相关系数 DE-Pearson", fontsize=9.5)
    ax1.set_xlim(0, 32)
    ax1.set_ylim(0.38, 0.90)
    ax1.legend(loc="lower right", fontsize=7.6, framealpha=0.92)

    # Right: Multi-metric grouped bar chart exposing All-Gene inflation vs true Systema & Epistasis
    methods = [
        ("Control-Mean", "Control\nMean"),
        ("Systematic-Shift", "System.\nShift"),
        ("Ridge-Linear", "Ridge\nLinear"),
        ("Seed-H0", "Seed\n$H_0$"),
        ("greedy_single_loop", "Greedy\n1-Loop"),
        ("archive_no_meta", "Archive\nNoMeta"),
        ("perturb_rsi", "Perturb-\nRSI"),
    ]
    metrics = [
        ("all_gene_pearson", "全基因 Pearson（易虚高）", "#BDC3C7"),
        ("de_pearson", "差异基因 DE-Pearson", PALETTE["archive"]),
        ("systema_pearson", "Systema 剥离偏移相关性", PALETTE["rsi"]),
        ("epistasis_pearson", "双基因上位效应相关性", PALETTE["green"]),
    ]

    x = np.arange(len(methods))
    width = 0.20
    for j, (mk, mlabel, col) in enumerate(metrics):
        means = [d12["summary_table"][m][mk]["mean"] for m, _ in methods]
        stds = [d12["summary_table"][m][mk]["std"] for m, _ in methods]
        offset = (j - 1.5) * width
        bars = ax2.bar(x + offset, means, width=width, yerr=stds, capsize=2.2,
                       label=mlabel, color=col, edgecolor="white", linewidth=0.5, error_kw={"lw": 0.9})

    ax2.axhline(0.0, color="#333333", linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in methods], fontsize=8.3)
    ax2.set_ylabel("密封 Test-OOD 评测指标", fontsize=9.5)
    ax2.set_ylim(-0.18, 1.24)
    ax2.set_title("(b) 固定基线、消融变体与 Perturb-RSI 多维指标对比", fontsize=10.2, fontweight="bold")
    ax2.legend(loc="upper center", fontsize=7.6, ncol=2, framealpha=0.95)

    # Annotate Control-Mean inflation callout
    ax2.annotate("零预测全基因\nr = 0.942 虚高!", xy=(0 - 1.5 * width, 0.942),
                 xytext=(0.75, 0.72), fontsize=7.5, color="#922B21", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#922B21", lw=1.0),
                 bbox=dict(boxstyle="round,pad=0.18", fc="#FDEDEC", ec="#C0392B", lw=0.7))

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_ablation_trajectory.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3_goodhart_trap() -> None:
    """Fig 3: Exp 2 Goodhart's Law / Reward-Hacking Counter-Experiment."""
    traj = pd.read_csv(RESULTS / "exp1_exp2_trajectories.csv")
    d12 = json.loads((RESULTS / "exp1_exp2_summary.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5))

    # Left: Dual curves showing proxy score vs sealed Test-OOD Systema-Pearson
    for mode, lbl_val, lbl_test, col in [
        ("unguarded_rsi", "Unguarded-RSI：内部代理分数（全基因）", "Unguarded-RSI：密封 Test-OOD Systema-r", PALETTE["unguarded"]),
        ("perturb_rsi", "Guarded Perturb-RSI：内部防泄漏验证分数", "Guarded Perturb-RSI：密封 Test-OOD Systema-r", PALETTE["rsi"]),
    ]:
        sub = traj[traj["mode"] == mode]
        gv = sub.groupby("step")["best_val_score"].agg(["mean", "std"]).reset_index()
        gt = sub.groupby("step")["test_systema_pearson"].agg(["mean", "std"]).reset_index()
        ax1.plot(gv["step"], gv["mean"], color=col, linestyle="--", linewidth=1.9, label=lbl_val)
        ax1.plot(gt["step"], gt["mean"], color=col, linestyle="-", linewidth=2.3, label=lbl_test)
        ax1.fill_between(gt["step"], gt["mean"] - gt["std"], gt["mean"] + gt["std"], color=col, alpha=0.12)

    # Goodhart gap bracket at step 32
    u_val32 = d12["summary_table"]["unguarded_rsi"]["best_val_score"]["mean"]
    u_sys32 = d12["summary_table"]["unguarded_rsi"]["systema_pearson"]["mean"]
    ax1.annotate("", xy=(31.2, u_sys32), xytext=(31.2, u_val32),
                 arrowprops=dict(arrowstyle="<->", color="#922B21", lw=1.6))
    ax1.text(29.8, (u_val32 + u_sys32) / 2, f"古德哈特\n背离间隙\nΔ={u_val32 - u_sys32:.2f}",
             ha="right", va="center", fontsize=8.0, color="#922B21", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.2", fc="#FDEDEC", ec="#C0392B", lw=0.8))

    ax1.set_title("(a) 内部代理分数与密封真实特异性相关性背离演化", fontsize=10.2, fontweight="bold")
    ax1.set_xlabel("迭代步数 $t$", fontsize=9.5)
    ax1.set_ylabel("分数 / Systema 相关系数", fontsize=9.5)
    ax1.set_xlim(0, 32.5)
    ax1.set_ylim(0.10, 1.02)
    ax1.legend(loc="lower right", fontsize=7.6, framealpha=0.92)

    # Right: Per-seed paired comparison (Internal Proxy vs Sealed Test Systema-r & DE-r)
    seeds = d12["seeds"]
    u_sys = d12["summary_table"]["unguarded_rsi"]["systema_pearson"]["values"]
    g_sys = d12["summary_table"]["perturb_rsi"]["systema_pearson"]["values"]
    u_de = d12["summary_table"]["unguarded_rsi"]["de_pearson"]["values"]
    g_de = d12["summary_table"]["perturb_rsi"]["de_pearson"]["values"]

    y_pos = np.arange(len(seeds))
    h = 0.34
    ax2.barh(y_pos + h / 2, g_sys, height=h, color=PALETTE["rsi"], label="Guarded Perturb-RSI (Systema-r)")
    ax2.barh(y_pos - h / 2, u_sys, height=h, color=PALETTE["unguarded"], alpha=0.85, label="Unguarded-RSI (Systema-r)")

    for i in range(len(seeds)):
        ax2.text(g_sys[i] + 0.012, y_pos[i] + h / 2, f"{g_sys[i]:.3f} (DE={g_de[i]:.2f})",
                 va="center", fontsize=7.6, color=PALETTE["rsi"], fontweight="bold")
        ax2.text(u_sys[i] + 0.012, y_pos[i] - h / 2, f"{u_sys[i]:.3f} (DE={u_de[i]:.2f})",
                 va="center", fontsize=7.6, color=PALETTE["unguarded"])

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([f"Seed {s}" for s in seeds], fontsize=8.8)
    ax2.set_xlim(0, 1.08)
    ax2.set_ylim(-0.6, 5.15)
    ax2.set_xlabel("密封 Test-OOD Systema 相关性（括号附 DE-r）", fontsize=9.5)
    ax2.set_title("(b) 5 个随机种子下无护栏奖励劫持导致的特异性塌陷", fontsize=10.2, fontweight="bold")
    ax2.legend(loc="upper right", ncol=2, fontsize=7.6, framealpha=0.95)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_goodhart_trap.png", bbox_inches="tight")
    plt.close(fig)


def make_fig4_model_collapse() -> None:
    """Fig 4: Exp 3 Inner-Loop Model Collapse (Replacement vs. Accumulation)."""
    df = pd.read_csv(RESULTS / "exp3_model_collapse.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.4))

    # Left: DE-r, Systema-r, and Epistasis-r over generations 0..7
    metrics_left = [
        ("test_de_pearson", "DE-Pearson", "o"),
        ("test_systema_pearson", "Systema-Pearson", "s"),
        ("test_epistasis_pearson", "Epistasis-Pearson", "^"),
    ]
    for st_mode, col, ls, prefix in [
        ("accumulate_filtered_em", PALETTE["green"], "-", "累积锚定过滤"),
        ("replace_collapse", PALETTE["unguarded"], "--", "替换式自消费"),
    ]:
        sub = df[df["st_mode"] == st_mode]
        for mk, mlbl, marker in metrics_left:
            g = sub.groupby("generation")[mk].agg(["mean", "std"]).reset_index()
            ax1.plot(g["generation"], g["mean"], color=col, linestyle=ls, marker=marker,
                     markersize=4.8, linewidth=1.9, label=f"{prefix}：{mlbl}")
            ax1.fill_between(g["generation"], g["mean"] - g["std"], g["mean"] + g["std"], color=col, alpha=0.08)

    ax1.axhline(0.0, color="#333333", linewidth=0.8)
    ax1.set_title("(a) 内环 7 代递归自训练下的分布外预测保真度演化", fontsize=10.2, fontweight="bold")
    ax1.set_xlabel("内环自训练代数 $g$", fontsize=9.5)
    ax1.set_ylabel("密封 Test-OOD 相关系数", fontsize=9.5)
    ax1.set_xticks(range(0, 8))
    ax1.set_ylim(-0.42, 0.95)
    ax1.legend(loc="lower center", fontsize=7.4, ncol=2, framealpha=0.95)

    # Right: Tail distribution spread & DE-MSE
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    for st_mode, col, prefix in [
        ("accumulate_filtered_em", PALETTE["green"], "累积锚定过滤"),
        ("replace_collapse", PALETTE["unguarded"], "替换式自消费"),
    ]:
        sub = df[df["st_mode"] == st_mode]
        gt = sub.groupby("generation")["pred_tail_spread"].agg(["mean", "std"]).reset_index()
        gm = sub.groupby("generation")["test_de_mse"].agg(["mean", "std"]).reset_index()
        ax2.plot(gt["generation"], gt["mean"], color=col, linestyle="-", marker="o",
                 linewidth=2.1, label=f"{prefix}：尾部展宽 (P95−P5)")
        ax2.fill_between(gt["generation"], gt["mean"] - gt["std"], gt["mean"] + gt["std"], color=col, alpha=0.10)
        ax2_r.plot(gm["generation"], gm["mean"], color=col, linestyle=":", marker="D",
                   markersize=4.5, linewidth=1.8, label=f"{prefix}：DE-MSE (右轴)")

    ax2.set_title("(b) 尾部表达分布截断与 DE-MSE 恶化机制验证", fontsize=10.2, fontweight="bold")
    ax2.set_xlabel("内环自训练代数 $g$", fontsize=9.5)
    ax2.set_ylabel("预测偏移分布尾部展宽（95% − 5% 分位距）", fontsize=9.2)
    ax2_r.set_ylabel("密封 Test-OOD DE-MSE（越低越好）", fontsize=9.2)
    ax2.set_xticks(range(0, 8))
    ax2.set_ylim(0.40, 0.74)
    ax2_r.set_ylim(0.16, 0.36)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="center right", fontsize=7.5, framealpha=0.92)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_model_collapse.png", bbox_inches="tight")
    plt.close(fig)


def make_fig5_meta_transfer_affinity() -> None:
    """Fig 5: Exp 4 Second-Order Recursion (Domain A -> B Transfer) & Learned Affinity Heatmap."""
    df4 = pd.read_csv(RESULTS / "exp4_meta_transfer.csv")
    d4 = json.loads((RESULTS / "exp4_meta_transfer_summary.json").read_text(encoding="utf-8"))
    d12 = json.loads((RESULTS / "exp1_exp2_summary.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Left: Domain A -> Domain B transfer curves
    specs = [
        ("transferred_MT_frozen", "迁移元策略 $M_T$（冻结，达 0.72 仅需 1.8 步）", PALETTE["rsi"], "-", 2.3),
        ("transferred_MT_adapt", "迁移元策略 $M_T$（继续适应，1.8 步；末态标准差降 67.7%）", PALETTE["teal"], "-.", 2.0),
        ("fresh_M0", "从零初始化 $M_0$（达 0.72 需 3.8 步）", PALETTE["orange"], "--", 2.0),
    ]
    for mode, label, col, ls, lw in specs:
        sub = df4[df4["transfer_mode"] == mode]
        g = sub.groupby("step")["test_de_pearson"].agg(["mean", "std"]).reset_index()
        ax1.plot(g["step"], g["mean"], color=col, linestyle=ls, linewidth=lw, label=label)
        ax1.fill_between(g["step"], g["mean"] - g["std"], g["mean"] + g["std"], color=col, alpha=0.11)

    ax1.axhline(0.72, color="#7F8C8D", linestyle=":", linewidth=1.2, label="加速评估阈值 DE-r = 0.72")
    ax1.axhline(d4["domain_b_ridge_de_pearson_mean"], color="#566573", linestyle="--", linewidth=1.0,
                label=f"Domain B Ridge 基线 ({d4['domain_b_ridge_de_pearson_mean']:.3f})")
    ax1.axvspan(1, 12, color="#EBF5FB", alpha=0.45, zorder=0)
    ax1.text(6.6, 0.615, "前 12 步样本效率窗口\n$M_T$ 均值 0.817 vs $M_0$ 0.768\n(+0.049，达标加速 2.1×)",
             ha="center", va="center", fontsize=7.8, color="#154360", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#1B4F72", lw=0.8))

    ax1.set_title("(a) 跨生物域元策略迁移（Domain A → 全新 Domain B）", fontsize=10.0, fontweight="bold")
    ax1.set_xlabel("Domain B 演化迭代步数 $t$", fontsize=9.3)
    ax1.set_ylabel("Domain B 密封 Test-OOD DE-Pearson", fontsize=9.3)
    ax1.set_xlim(0, 24)
    ax1.set_ylim(0.35, 0.91)
    ax1.legend(loc="lower right", fontsize=7.2, framealpha=0.92)

    # Right: Average learned Diagnostic-to-Operator Affinity Matrix Omega_T across 5 seeds
    all_mps = d12["all_seed_meta_policies"]
    diag_keys = list(all_mps[0]["affinity"].keys())
    ops = list(all_mps[0]["operators"])

    # Compute mean affinity matrix (6 x 14) and sort operators by mean op_prior
    mean_prior = {op: float(np.mean([mp["op_prior"][op] for mp in all_mps])) for op in ops}
    sorted_ops = sorted(ops, key=lambda o: mean_prior[o], reverse=True)
    # Keep top 8 + bottom 2 distractors for crisp readability
    selected_ops = sorted_ops[:8] + sorted_ops[-2:]
    mat = np.zeros((len(diag_keys), len(selected_ops)), dtype=np.float64)
    for i, dk in enumerate(diag_keys):
        for j, op in enumerate(selected_ops):
            mat[i, j] = float(np.mean([mp["affinity"][dk][op] for mp in all_mps]))

    diag_zh = {
        "escape_attenuation": "逃逸衰减",
        "donor_batch_drift": "供体漂移",
        "prior_graph_noise": "先验图噪",
        "epistasis_underfit": "上位欠拟合",
        "systematic_collapse": "系统性坍缩",
        "residual_variance_gap": "残差方差缺口",
    }
    op_short = {
        "op_enable_knockdown_prior": "敲低先验",
        "op_add_grn_svd_feats": "GRN谱特征",
        "op_enable_graph_multihop": "多跳图传播",
        "op_enable_bilinear_epistasis": "双线性上位",
        "op_enable_escape_em": "EM逃逸过滤",
        "op_enable_donor_resid": "供体残差化",
        "op_enable_graph_denoise": "先验图去噪",
        "op_switch_systema_loss": "Systema损失",
        "op_enable_accum_self_train": "累积自训练",
        "op_boost_regularization": "正则增强",
        "op_scale_ensemble": "集成扩展",
        "op_weaken_reg_overfit": "弱正则(干扰)",
        "op_switch_all_gene_loss": "全基因MSE(干扰)",
        "op_simplify_linear_baseline": "退化线性(干扰)",
    }

    vmax = float(np.max(np.abs(mat))) + 1e-6
    im = ax2.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax2.set_xticks(range(len(selected_ops)))
    ax2.set_xticklabels([op_short.get(o, o) for o in selected_ops], rotation=35, ha="right", fontsize=8.0)
    ax2.set_yticks(range(len(diag_keys)))
    ax2.set_yticklabels([diag_zh.get(d, d) for d in diag_keys], fontsize=8.4)
    ax2.grid(False)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_col = "white" if abs(val) > vmax * 0.55 else "#111111"
            ax2.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=6.8, color=txt_col)

    cbar = fig.colorbar(im, ax=ax2, fraction=0.042, pad=0.03)
    cbar.set_label("学得亲和力权重 $\\bar{\\Omega}_T$（红正蓝负）", fontsize=8.3)
    ax2.set_title("(b) 从零先验自主习得的诊断—算子亲和力矩阵 $\\bar{\\Omega}_T$", fontsize=10.0, fontweight="bold")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig5_meta_transfer_affinity.png", bbox_inches="tight")
    plt.close(fig)


def make_fig6_mechanism_and_ood_audit() -> None:
    """Fig 6: Exp 5 Biological Component Ladder & Per-Perturbation Sealed Test-OOD Audit."""
    d5 = json.loads((RESULTS / "exp5_mechanism_audit.json").read_text(encoding="utf-8"))
    ood = pd.read_csv(RESULTS / "exp5_per_perturbation_ood.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: Biological mechanism upgrade ladder
    stages = d5["stage_ladder"]
    labels = [
        "S0\nSeed $H_0$",
        "S1\n+供体残差\n+EM逃逸过滤",
        "S2\n+先验图去噪\n+2跳图传播",
        "S3\n+双线性上位\n+Systema损失",
        "S4\nPerturb-RSI\n自主演化冠军",
    ]
    x = np.arange(len(stages))
    ax1.plot(x, [s["de_pearson"] for s in stages], marker="o", linewidth=2.2, color=PALETTE["rsi"], label="DE-Pearson (全部未见扰动)")
    ax1.plot(x, [s["systema_pearson"] for s in stages], marker="s", linewidth=2.2, color=PALETTE["teal"], label="Systema-Pearson (剥离偏移)")
    ax1.plot(x, [s["combo_de_pearson"] for s in stages], marker="^", linewidth=2.0, linestyle="--", color=PALETTE["orange"], label="Combo DE-Pearson (双基因组合)")
    ax1.plot(x, [s["de_mse"] for s in stages], marker="D", linewidth=1.8, linestyle=":", color=PALETTE["unguarded"], label="DE-MSE（越低越好）")

    for i, s in enumerate(stages):
        ax1.text(i, s["de_pearson"] + 0.028, f"{s['de_pearson']:.2f}", ha="center", fontsize=7.8, color=PALETTE["rsi"], fontweight="bold")
        y_off = 0.032 if i == 2 else -0.055
        ax1.text(i, s["systema_pearson"] + y_off, f"{s['systema_pearson']:.2f}", ha="center", fontsize=7.6, color=PALETTE["teal"])

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylim(0.10, 0.98)
    ax1.set_ylabel("密封 Test-OOD 指标值", fontsize=9.5)
    ax1.set_title("(a) 单细胞扰动生物机制阶梯分解与自主演化逼近度", fontsize=10.1, fontweight="bold")
    ax1.legend(loc="center right", fontsize=7.5, framealpha=0.92)

    # Right: Per-perturbation paired scatter on completely sealed Test-OOD (28 unseen perts in Donor 3)
    s0 = ood[ood["stage"] == "S0_Seed_H0"].set_index("pert")
    s4 = ood[ood["stage"] == "S4_Evolved_PerturbRSI_Champion"].set_index("pert")
    singles = s0.index[~s0["is_combo"]]
    combos = s0.index[s0["is_combo"]]

    ax2.scatter(s0.loc[singles, "systema_pearson"], s4.loc[singles, "systema_pearson"],
                s=52, color=PALETTE["rsi"], alpha=0.85, edgecolors="white", linewidth=0.6, label="未见单基因扰动 (n=14)")
    ax2.scatter(s0.loc[combos, "systema_pearson"], s4.loc[combos, "systema_pearson"],
                s=58, marker="^", color=PALETTE["orange"], alpha=0.88, edgecolors="white", linewidth=0.6, label="未见双基因组合扰动 (n=14)")

    lims = [-0.25, 1.02]
    ax2.plot(lims, lims, color="#7F8C8D", linestyle="--", linewidth=1.2, label="无改进对角线 ($y=x$)")
    improved = int((s4["systema_pearson"] > s0["systema_pearson"]).sum())
    ax2.text(0.55, 0.05, f"未见供体 D3 上逐扰动胜率：\n{improved}/{len(s0)} ({100*improved/len(s0):.1f}%)\n均值跃升 +{float((s4['systema_pearson']-s0['systema_pearson']).mean()):.3f}",
             ha="center", va="center", fontsize=8.0, color="#154360", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.24", fc="#EBF5FB", ec="#1B4F72", lw=0.8))

    ax2.set_xlim(lims)
    ax2.set_ylim(lims)
    ax2.set_xlabel("初始种子 Seed-$H_0$ Systema-Pearson", fontsize=9.3)
    ax2.set_ylabel("Perturb-RSI 自主演化冠军 Systema-Pearson", fontsize=9.3)
    ax2.set_title("(b) 密封测试集 28 个未见扰动逐样本性能跃迁（Seed 42）", fontsize=10.1, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=7.6, framealpha=0.92)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig6_mechanism_and_ood_audit.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    make_fig1_architecture()
    make_fig2_ablation_trajectory()
    make_fig3_goodhart_trap()
    make_fig4_model_collapse()
    make_fig5_meta_transfer_affinity()
    make_fig6_mechanism_and_ood_audit()
    print(f"All 6 figures generated cleanly in {FIG_DIR}")


if __name__ == "__main__":
    main()
