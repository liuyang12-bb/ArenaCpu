"""Render the exploratory Philly slices separately from the small-job cluster."""
import argparse
import csv
from pathlib import Path

from task3_1_plot import plt, fontManager, MaxNLocator, NAVY, MUTED, LIGHT, TEAL, RUST
from task3_3_matrix import BASE

BLUE = "#35649d"
INK = "#173348"


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def save(fig, root, name):
    for ext in ("png", "pdf"):
        fig.savefig(root / f"{name}.{ext}", facecolor="white")
    plt.close(fig)


def rule(fig, y, lw=1, x0=.04, x1=.96):
    fig.add_artist(plt.Line2D([x0, x1], [y, y], color=LIGHT, lw=lw, transform=fig.transFigure))


def dist(ax, y, values, avg, color):
    ax.plot([min(values), max(values)], [y, y], color=color, alpha=.28, lw=3,
            solid_capstyle="round", zorder=1)
    for k, value in enumerate(values):
        ax.scatter(value, y+(k-2)*.064, s=17, color=color, alpha=.6, linewidths=0, zorder=2)
    ax.scatter(avg, y, s=53, marker="D", color=color, linewidths=.8, edgecolors="white", zorder=3)


def philly(folder):
    def subset(file):
        return [r for r in read(folder / file) if r["scenario"] == "philly" and r["cpu"] == "6"]
    data = {(r["level"], r["control"]): r for r in subset("slices.csv")}
    points = subset("by_seed.csv")
    keys = [("all", "全部作业"), ("1-4", "1–4 卡"), ("8-16", "8–16 卡"),
            ("low", "低于 50%"), ("medium", "50% 至 <75%"), ("high", "至少 75%"),
            ("moe", "MoE"), ("bert", "BERT"), ("wide_resnet", "Wide-ResNet")]
    use = [r for r in points if r["control"] == "share" and r["level"] in dict(keys)]
    if len(use) != 5 * len(keys):
        raise ValueError("Missing or ambiguous Philly slice")
    fig = plt.figure(figsize=(14, 8.25), facecolor="white", dpi=140)
    fig.text(.04, .922, "Philly  |  小卡数作业完成得更快，大卡数作业少排队", fontsize=18.5,
             weight="bold", color=INK)
    fig.text(.04, .866, "同一批 952 个作业一起调度，按输入条件分别统计。前三项对比 Arena-Share，末列对比 Retry-only。",
             fontsize=11, color=MUTED)
    for x, h, align in [(.04, "分组", "left"), (.275, "作业数", "right"), (.322, "平均 JCT 缩短比例", "left"),
                         (.673, "P95 JCT 缩短", "right"), (.839, "平均排队变化（秒）", "right"),
                         (.96, "主动分配增益¹", "right")]:
        fig.text(x, .785, h, ha=align, fontsize=10.8, color=NAVY, weight="bold")
    rule(fig, .761)
    dy = .061
    y0 = .721
    ax = fig.add_axes([.31, y0-8.5*dy, .19, 9*dy])
    ax.set_ylim(8.5, -.5)
    ax.set_xlim(-11, 16)
    ax.spines[:].set_visible(False)
    ax.set_xticks([-10, -5, 0, 5, 10, 15])
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:g}%")
    ax.set_yticks([])
    ax.tick_params(length=0, colors=MUTED, labelsize=8.5, pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=LIGHT, lw=.7)
    ax.axvline(0, color=MUTED, lw=1.1, zorder=0)
    for row, (key, title) in enumerate(keys):
        pos = y0 - dy * row
        if row in (1, 3, 6):
            rule(fig, pos+.5*dy)
        if row in (0, 1, 3, 6):
            label, size = {0: ("全段", 1), 1: ("初始请求", 2), 3: ("参考需求²", 3), 6: ("模型族", 3)}[row]
            fig.text(.04, pos-(size-1)*dy/2, label, color=MUTED, va="center", fontsize=10.7)
        base, active = data[key, "share"], data[key, "retry_only"]
        mean, tail, extra = (float(base["mean_jct_gain_pct"]), float(base["p95_jct_gain_pct"]),
                             float(active["mean_jct_gain_pct"]))
        values = [float(r["mean_jct_gain_pct"]) for r in use if r["level"] == key]
        if len(values) != 5 or min(values) < -11 or max(values) > 16:
            raise ValueError("Unexpected number or range of seeds")
        color = RUST if mean < 0 else TEAL
        dist(ax, row, values, mean, color)
        fig.text(.135, pos, title, color=INK, fontsize=10.8, va="center", weight="bold" if not row else "normal")
        fig.text(.275, pos, base["min_jobs"], color=MUTED, ha="right", va="center", fontsize=10.5)
        for x, value, clr in ((.571, mean, TEAL), (.673, tail, TEAL), (.96, extra, BLUE)):
            fig.text(x, pos, f"{value:+.2f}%", color=clr if value >= 0 else RUST,
                     fontsize=11, ha="right", va="center", weight="bold")
        a, b = (float(base[k]) for k in ("control_mean_queue_s", "mean_queue_s"))
        fig.text(.839, pos, f"{a:.1f}  →  {b:.1f}" if a or b else "0  →  0",
                 color=INK, fontsize=10.6, ha="right", va="center")
    rule(fig, .144)
    fig.text(.04, .103, "每卡 6 核、62.5 GB，半合成主机响应。圆点是五组标签，菱形是均值，横线是范围。正值表示缩短，负值表示变慢。",
             color=MUTED, fontsize=9.5)
    fig.text(.04, .057, "¹ 固定排序和重试规则后，主动分配相对共享配额的平均 JCT 改善。   ² 按先前提交的请求卡数和参考时长估算，分母为 1,280 卡。",
             color=MUTED, fontsize=9.5)
    save(fig, folder, "philly")


def crossed(folder):
    """Compare all cells of the same request-size by reference-demand split."""
    rows = {(v["scenario"], v["level"]): v for v in read(folder / "crossed.csv")
            if v["cpu"] == "6" and v["control"] == "share"}
    levels = ["low", "medium", "high"]
    fig = plt.figure(figsize=(13.4, 7.3), dpi=138, facecolor="white")
    fig.text(.04, .918, "Philly  |  按提交时的参考需求和初始请求卡数比较", fontsize=18,
             color=INK, weight="bold")
    fig.text(.04, .855, "每卡 6 核，952 个作业完整回放。柱高为组合策略相对 Arena-Share 的五组标签平均缩短率，向下表示变慢。",
             fontsize=10.8, color=MUTED)
    for i, (label, color) in enumerate([("1–4 卡", TEAL), ("8–16 卡", BLUE)]):
        x = .755 + i*.115
        fig.add_artist(plt.Rectangle((x, .755), .016, .019, color=color, transform=fig.transFigure))
        fig.text(x+.023, .754, label, color=INK, fontsize=10.3)
    for col, (metric, title) in enumerate([("mean_jct_gain_pct", "平均 JCT 缩短比例"),
                                            ("p95_jct_gain_pct", "P95 JCT 缩短比例")]):
        left = .08 + .477 * col
        fig.text(left, .756, title, fontsize=12.5, weight="bold", color=INK)
        ax = fig.add_axes([left, .32, .395, .405])
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.set_ylim(-5, 23)
        ax.set_xlim(-.5, 2.5)
        ax.set_yticks([-5, 0, 5, 10, 15, 20])
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}%")
        ax.grid(axis="y", color=LIGHT, lw=.75)
        ax.axhline(0, lw=1, color=MUTED)
        ax.tick_params(length=0, colors=MUTED, labelsize=9.5, pad=7)
        labels = []
        for j, (lev, caption) in enumerate(zip(levels, ["低于 50%", "50% 至 <75%", "至少 75%"])):
            sizes = []
            for k, (g, color) in enumerate([("1-4", TEAL), ("8-16", BLUE)]):
                r = rows["philly", f"{g}_{lev}"]
                sizes.append(r["min_jobs"])
                x, value = j + (k-.5)*.36, float(r[metric])
                ax.bar(x, value, width=.315, color=color)
                ax.text(x, value + (.6 if value >= 0 else -.6), f"{value:.2f}%",
                        color=color if value >= 0 else RUST, fontsize=10, weight="bold",
                        ha="center", va="bottom" if value >= 0 else "top")
            labels.append(caption+"\n"+" / ".join(sizes)+" 个")
        ax.set_xticks(range(3), labels)
    rule(fig, .207)
    fig.text(.04, .153, "同为高参考需求下的 1–4 卡作业，平均 JCT 在 Philly 开发段和四倍到达的 Helios 上分别缩短 "
             + " 和 ".join(f"{float(rows[k, '1-4_high']['mean_jct_gain_pct']):.2f}%" for k in ("dev", "helios4"))
             + "。", fontsize=10.3, weight="bold", color=INK)
    fig.text(.04, .099, "横轴用先前作业的初始卡数和参考时长估算提交时需求，占 1,280 卡的比例。组内数量按 1–4 卡 / 8–16 卡排列。",
             fontsize=9.6, color=MUTED)
    fig.text(.04, .049, "探索性分组，半合成主机响应，作业同时参与调度。小作业在该窗口两种策略下均未排队。全段平均 JCT 缩短 6.93%。",
             fontsize=9.6, color=MUTED)
    save(fig, folder, "demand")


def small(folder):
    cases = [(str(n), c) for n in (1, 4, 8) for c in ("share", "retry_only")]
    rows = {(r["factor"], r["control"]): r for r in read(folder / "summary.csv")
            if r["policy"] == "joint_retry"}
    raw = read(folder / "by_seed.csv")
    fig = plt.figure(figsize=(14.5, 7.15), facecolor="white", dpi=132)
    fig.text(.04, .915, "Helios  |  同一批 1–4 卡作业单独回放，改变到达速度", fontsize=18, weight="bold", color=INK)
    fig.text(.04, .857, "256 个作业，320 张模拟 GPU，每卡 6 核、62.5 GB。每档比较整套策略和主动分配各自的收益。",
             fontsize=10.8, color=MUTED)
    columns = [("mean_jct_gain_pct", "平均 JCT 缩短比例"), ("p95_jct_gain_pct", "P95 JCT 缩短比例"),
               ("mean_queue_reduction_s", "每作业减少等待（秒）")]
    fig.text(.04, .755, "到达速度", fontsize=10.8, color=INK, weight="bold")
    fig.text(.124, .755, "比较项", fontsize=10.8, color=INK, weight="bold")
    for index, (key, title) in enumerate(columns):
        left = .224 + index * .253
        fig.text(left, .755, title, fontsize=11, color=INK, weight="bold")
        ax = fig.add_axes([left, .225, .163, .493])
        ax.set_ylim(5.5, -.5)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=LIGHT, lw=.7)
        ax.axvline(0, color=MUTED, lw=1.1, zorder=0)
        ax.tick_params(length=0, labelsize=9, colors=MUTED, pad=7)
        if not index:
            ax.axvline(10, color=RUST, alpha=.7, lw=1.3, ls="--", zorder=0)
        axis_values = [0., 10.] if not index else [0.]
        for i, pair in enumerate(cases):
            detail = [r for r in raw if (r["factor"], r["control"]) == pair and r["policy"] == "joint_retry"]
            if sorted(int(v["seed"]) for v in detail) != list(range(3311, 3316)):
                raise ValueError(f"Missing seeds in {pair}")
            points = [float(v[key]) for v in detail]
            center = float(rows[pair][key])
            axis_values.extend(points)
            color = TEAL if i % 2 == 0 else BLUE
            dist(ax, i, points, center, color)
            label = f"{center:+.2f}%" if index != 2 else (f"{center:+.1f}" if center else "0")
            ax.text(1.43, i, label, transform=ax.get_yaxis_transform(), va="center", ha="right",
                    weight="bold", color=color if center >= 0 else RUST, fontsize=10.8)
            if not index:
                if i % 2 == 0:
                    ax.text(-1.12, i+.5, pair[0]+"×", transform=ax.get_yaxis_transform(), va="center",
                            color=INK, fontsize=14, weight="bold")
                ax.text(-.61, i, "整套策略" if not i % 2 else "主动分配", transform=ax.get_yaxis_transform(),
                        va="center", fontsize=10.5, weight="bold", color=color)
        delta = max(axis_values) - min(axis_values) or 1.
        ax.set_xlim(min(axis_values) - .07*delta, max(axis_values) + .07*delta)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        if index < 2:
            ax.xaxis.set_major_formatter(lambda x, _: f"{x:g}%")
    for y in (.718, .718-.493/3, .718-2*.493/3):
        rule(fig, y)
    fig.text(.04, .101, "整套策略对比 Arena-Share，主动分配对比 Retry-only。圆点为五组主机响应标签，菱形为均值，横线为范围。虚线标出 10% 目标。",
             fontsize=9.9, color=MUTED)
    fig.text(.04, .052, "正值表示缩短，负值表示变慢。三档均使用相同的配置可行性复核。该组是人工构造的补充实验，单独报告。",
             fontsize=9.9, color=MUTED)
    save(fig, folder, "arrivals")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BASE)
    args = parser.parse_args()
    zh = next(n for n in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "SimSun")
              if n in {font.name for font in fontManager.ttflist})
    plt.rcParams.update({"font.sans-serif": [zh, "DejaVu Sans"], "pdf.fonttype": 42})
    philly(args.root / "scenarios")
    crossed(args.root / "scenarios")
    if (args.root / "small_checked/summary.csv").exists():
        small(args.root / "small_checked")


if __name__ == "__main__":
    main()
