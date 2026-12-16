"""Generate all figures used in the paper from the experiment outputs."""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Noto Serif SC", "Source Han Serif SC", "SimSun", "DejaVu Serif"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200
plt.rcParams["savefig.dpi"] = 300

INK = "#1d1a15"
MUTED = "#7b7264"
TEAL = "#2f5a44"
BLUE = "#a33a26"
AMBER = "#93631a"
ROSE = "#a33a26"
VIOLET = "#3f5a78"
GRID = "#e6dfd0"


# --------------------------------------------------------------------------- fig1
def fig_framework() -> None:
    fig, ax = plt.subplots(figsize=(8.9, 4.25))
    ax.set_xlim(0, 128)
    ax.set_ylim(0, 60)
    ax.axis("off")

    def box(x, y, w, h, title, lines=None, fc="#ffffff", ec="#b9ae99", tc=INK, fs=10.0, lw=1.2):
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.1",
                               facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 2.0, title, ha="center", va="top", fontsize=fs*0.80, color=tc, fontweight="bold")
        if lines:
            n = len(lines)
            span = max(h - 5.2, 1.0)
            for i, line in enumerate(lines):
                yy = y + h - 5.4 - (span - 1.4) * (i / max(n - 1, 1)) if n > 1 else y + h / 2 - 1
                ax.text(x + w / 2, yy, line, ha="center", va="top", fontsize=6.7, color="#4a4336")

    def arrow(x1, y1, x2, y2, color="#5a5242", lw=1.1, ls="-"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8,
                                     linewidth=lw, color=color, linestyle=ls, shrinkA=0, shrinkB=0))

    lanes = [(2, 17, "输入", "#f4efe3"), (22, 25, "① 大模型语义引导", "#f8efe9"),
             (50, 33, "② 启发式双通道搜索", "#eef1e8"), (85.5, 17, "③ 遗传优化", "#f3ede0"),
             (105, 21, "④ 校准与幻觉抑制", "#f7eddb")]
    for (x, w, label, color) in lanes:
        ax.add_patch(Rectangle((x, 5), w, 48.5, facecolor=color, edgecolor="none", alpha=0.85, zorder=0))
        ax.text(x + 1.0, 51.6, label, fontsize=7.4, color=MUTED, fontweight="bold")

    box(3.5, 36, 14, 13, "问题 q", ["自然语言问题", "主题实体 e_q（给定）"], fs=9.8)
    box(3.5, 14, 14, 15, "检索子图 G_q", ["约 4.1k 条三元组", "202 个候选关系", "1–2 跳路径"], fs=9.8)
    box(23.5, 35.5, 22, 13.5, "本地大模型（1 次调用）",
        ["输入：q + 指令模板", "输出：关系短语假设 rels", "答案类型 type · 跳数 hops", "Qwen3.5-9B · 零样本"], fs=9.5)
    box(23.5, 13.5, 22, 16, "关系语义先验 p(r)",
        ["关系名动词化 + IDF 加权", "s_lex(q,r)：词法重叠", "s_llm(q,r)：LLM 短语匹配", "p(r)=0.4·s_lex+0.6·s_llm"],
        ec="#8fb3a0", fs=9.5)
    box(51.5, 34.5, 29, 14.5, "A* 启发式搜索",
        ["代价 g = Σ(1−p(r)) + 度数惩罚", "h = 剩余跳数下界", "预算 600 次扩展"], ec="#c99183", fs=9.5)
    box(51.5, 14, 29, 14.5, "MCTS（PUCT）",
        ["先验引导树扩展", "Q + c·P·√N/(1+N)", "300 次模拟 · 分支上限 16"], ec="#c99183", fs=9.5)
    box(67, 29.2, 13.8, 4.3, "", ["候选路径池 ≤40 条"], fc="#fbf7ec", ec="#b9ae99", fs=8.6)
    box(86.5, 14, 15.5, 34, "遗传算法",
        ["染色体：关系序列", "(r1, r2, …, rh)", "适应度：路径证据", "交叉：单点重组", "变异：关系替换/增跳",
         "修复：沿图解码", "种群 24 · 12 代"], ec="#a99f8c", fs=9.5)
    box(106, 34.5, 19.5, 14.5, "答案级证据特征",
        ["最优/多路径先验", "类型、跳数、度数", "对比检索正/负证据", "遗传支持度（16 维）"], ec="#cfa86a", fs=9.5)
    box(106, 12.5, 19.5, 16.5, "小样本校准与输出",
        ["40 题少样本 Logistic", "校准 P(correct)", "P ≥ τ：输出答案 + 路径", "P < τ：拒答"], ec="#cfa86a", fs=9.5)

    arrow(17.6, 42.5, 23.2, 42.5)
    arrow(34.5, 35.2, 34.5, 29.9, color=TEAL)
    arrow(17.6, 21.5, 23.2, 21.5)
    arrow(45.8, 23.5, 51.2, 41.0, color=TEAL)
    arrow(45.8, 21.0, 51.2, 21.0, color=TEAL)
    ax.text(47.2, 32.0, "p(r)", fontsize=6.8, color=TEAL, ha="center")
    arrow(65.5, 34.3, 68.0, 33.6, color=BLUE)
    arrow(65.5, 28.6, 68.0, 29.2, color=BLUE)
    arrow(80.9, 31.3, 86.2, 33.0, color=VIOLET)
    arrow(102.1, 42.0, 105.8, 42.0)
    arrow(115.7, 34.2, 115.7, 29.3)
    ax.text(64, 3.4, "输出：Top-1 答案、校准置信度与可核验的支撑路径（主题实体 → … → 答案）；低置信时拒答以抑制幻觉",
            ha="center", fontsize=6.8, color=MUTED)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(FIG, "fig1_framework.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- fig2
def fig_main() -> None:
    import csv

    rows = list(csv.DictReader(open(os.path.join(RES, "main_results.csv"), encoding="utf-8-sig")))
    keep = ["beam_lex", "astar_lex", "mcts_lex", "hybrid_ga_lex", "hybrid_llm", "hybrid_ga_llm", "full_raw", "full"]
    name_map = {
        "beam_lex": "Beam（词法）", "astar_lex": "A*（词法）", "mcts_lex": "MCTS（词法）",
        "hybrid_ga_lex": "A*+MCTS+GA（词法）", "hybrid_llm": "A*+MCTS+LLM", "hybrid_ga_llm": "A*+MCTS+GA+LLM",
        "full_raw": "HGL-Path（未校准）", "full": "HGL-Path（完整）",
    }
    rows = [r for r in rows if r["method"] in keep]
    rows.sort(key=lambda r: keep.index(r["method"]))
    labels = [name_map[r["method"]] for r in rows]
    hits = [float(r["hits1"]) * 100 for r in rows]
    pool = [float(r["pool_recall"]) * 100 for r in rows]

    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    y = np.arange(len(labels))
    h = 0.38
    b1 = ax.barh(y + h / 2, hits, height=h, color=TEAL, label="Hits@1")
    b2 = ax.barh(y - h / 2, pool, height=h, color="#d5c4a1", label="Pool Recall@40")
    for rect, v in zip(b1, hits):
        ax.text(v + 1.2, rect.get_y() + rect.get_height() / 2, f"{v:.1f}", va="center", fontsize=5.8, color=INK)
    for rect, v in zip(b2, pool):
        ax.text(v + 1.2, rect.get_y() + rect.get_height() / 2, f"{v:.1f}", va="center", fontsize=5.8, color="#5a5242")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.4)
    ax.invert_yaxis()
    ax.set_xlim(0, 90)
    ax.tick_params(axis="x", labelsize=6.0)
    ax.set_xlabel("百分比 (%)", fontsize=6.6, color="#4a4336")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=5.9, frameon=False,
              handlelength=1.1, columnspacing=0.6)
    fig.tight_layout(pad=0.25)
    fig.savefig(os.path.join(FIG, "fig2_main_results.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- fig3
def _risk_curve(records, thresholds=np.linspace(0.05, 0.95, 19)):
    ok = np.array([1.0 if r["top1_correct"] else 0.0 for r in records])
    conf = np.array([r["conf"] for r in records], dtype=float)
    covs, accs = [], []
    for t in thresholds:
        m = conf >= t
        covs.append(m.mean())
        accs.append(ok[m].mean() if m.any() else np.nan)
    return np.array(covs), np.array(accs)


def fig_calibration() -> None:
    preds = json.load(open(os.path.join(RES, "predictions.json"), encoding="utf-8"))
    full, raw = preds["full"], preds["full_raw"]
    fig, axes = plt.subplots(2, 1, figsize=(3.6, 4.5), gridspec_kw={"height_ratios": [1, 1.05]})

    # (a) reliability diagram
    ax = axes[0]
    bins = np.linspace(0, 1, 9)

    def reliability(recs, color, marker, label):
        ok = np.array([1.0 if r["top1_correct"] else 0.0 for r in recs])
        conf = np.clip(np.array([r["conf"] for r in recs], dtype=float), 0, 1)
        xs, ys = [], []
        for i in range(len(bins) - 1):
            m = (conf >= bins[i]) & (conf < bins[i + 1] if i < len(bins) - 2 else conf <= bins[i + 1])
            if m.sum() >= 3:
                xs.append(conf[m].mean())
                ys.append(ok[m].mean())
        ax.plot(xs, ys, marker=marker, color=color, linewidth=1.1, markersize=3.0, label=label)

    reliability(raw, AMBER, "o", "未校准原始分数（ECE=0.395）")
    reliability(full, "#a33a26", "s", "HGL-Path 校准后（ECE=0.164）")
    ax.plot([0, 1], [0, 1], "--", color="#b9ae99", linewidth=0.8, label="理想校准")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("预测置信度", fontsize=6.4, color="#4a4336")
    ax.set_ylabel("实际准确率", fontsize=6.4, color="#4a4336")
    ax.set_title("(a) 可靠性图", fontsize=7.4, color=INK, pad=3)
    ax.tick_params(labelsize=5.8)
    ax.grid(color=GRID, linewidth=0.5)
    ax.legend(fontsize=5.2, frameon=False, loc="upper left")
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)

    # (b) risk-coverage
    ax = axes[1]
    for recs, color, ls, label in [
        (raw, AMBER, "-", "未校准原始分数"),
        (preds["full_no_ret"], TEAL, "--", "去除对比式检索"),
        (full, "#a33a26", "-", "HGL-Path（完整）"),
        (preds["hybrid_ga_llm"], VIOLET, ":", "未校准、无检索"),
    ]:
        cov, acc = _risk_curve(recs)
        ax.plot(cov * 100, acc * 100, color=color, linestyle=ls, linewidth=1.2, label=label)
    ax.set_xlabel("覆盖率 Coverage (%)", fontsize=6.4, color="#4a4336")
    ax.set_ylabel("被采纳答案的准确率 (%)", fontsize=6.1, color="#4a4336")
    ax.set_title("(b) 风险—覆盖曲线", fontsize=7.4, color=INK, pad=3)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.tick_params(labelsize=5.8)
    ax.grid(color=GRID, linewidth=0.5)
    ax.legend(fontsize=5.2, frameon=False, loc="lower right")
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)

    fig.tight_layout(pad=0.3, h_pad=0.9)
    fig.savefig(os.path.join(FIG, "fig3_calibration.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- fig4
def fig_ablation() -> None:
    import csv

    rows = {}
    for r in csv.DictReader(open(os.path.join(RES, "ablation_all.csv"), encoding="utf-8-sig")):
        rows[r["method"]] = r
    variants = [
        ("full_lex", "去除 LLM\n语义引导"),
        ("full_noga", "去除遗传\n算法"),
        ("full_no_ret", "去除对比式\n检索增强"),
        ("full_raw", "去除小样本\n特征校准"),
        ("full", "HGL-Path\n（完整）"),
    ]
    names = [v[1] for v in variants]
    hits = [float(rows[v[0]]["hits1"]) * 100 for v in variants]
    aurc = [float(rows[v[0]]["aurc"]) * 100 for v in variants]
    x = np.arange(len(variants))
    fig, axes = plt.subplots(1, 2, figsize=(4.3, 2.35))
    colors = ["#c6bca8", "#c6bca8", "#c6bca8", "#c6bca8", "#a33a26"]
    b = axes[0].bar(x, hits, color=colors, width=0.56)
    for rect, v in zip(b, hits):
        axes[0].text(rect.get_x() + rect.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", fontsize=5.4, color=INK)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, fontsize=4.9)
    axes[0].set_ylabel("Hits@1 (%)", fontsize=6.0, color="#4a4336")
    axes[0].set_ylim(0, 44)
    axes[0].tick_params(axis="y", labelsize=5.4)
    axes[0].set_title("(a) Top-1 准确率", fontsize=6.6, color=INK, pad=3)
    axes[0].grid(axis="y", color=GRID, linewidth=0.5)
    axes[0].set_axisbelow(True)

    b2 = axes[1].bar(x, aurc, color=colors, width=0.56)
    for rect, v in zip(b2, aurc):
        axes[1].text(rect.get_x() + rect.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", fontsize=5.4, color=INK)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, fontsize=4.9)
    axes[1].set_ylabel("AURC (%) ↓", fontsize=6.0, color="#4a4336")
    axes[1].set_ylim(0, 76)
    axes[1].tick_params(axis="y", labelsize=5.4)
    axes[1].set_title("(b) 风险—覆盖面积（越低越好）", fontsize=6.6, color=INK, pad=3)
    axes[1].grid(axis="y", color=GRID, linewidth=0.5)
    axes[1].set_axisbelow(True)
    for ax in axes:
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
    fig.tight_layout(pad=0.25, w_pad=0.7)
    fig.savefig(os.path.join(FIG, "fig4_ablation.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig_framework()
    fig_main()
    fig_calibration()
    fig_ablation()
    print("figures written to", FIG)
