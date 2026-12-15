"""One panel per batch with all-window JCT gains and the cost relative to Priority."""
import argparse
import csv
from math import ceil, floor, isclose
from pathlib import Path

from task2_8_prepare import digest, read_json
from task3_1_audit import require
from task3_7_plot import BLUE, GOLD, LIGHT, MUTED, NAVY, RUST, TEAL, canvas, clean, finish, style
import task4_3_matrix as m


STAGES = {"dev": "开发组 · 历史连续窗", "test": "主组 · 合成连续窗", "short": "短窗组 · 合成突发窗"}


def checked(base):
    plan = read_json(base/"freeze.json")
    info = read_json(base/"analysis.json")
    require(info["freeze_sha256"] == digest(base/"freeze.json") and info["stage"] == plan["stage"]
            and info["audit_sha256"] == digest(base/"audit.json") and info["seeds"] == plan["seeds"],
            "Analysis or design changed")

    def rows(name):
        path = base/(name+".csv")
        require(digest(path) == info["output_sha256"][path.name], "Changed "+path.name)
        with path.open(encoding="utf8") as stream:
            return list(csv.DictReader(stream))
    summary = rows("summary")
    pairs = rows("pairs")
    table = {(r["policy"], r["control"]): r for r in summary}
    individual = {(r["policy"], r["control"], int(r["seed"])): r for r in pairs}
    require(len(summary) == len(table) and set(table) == {tuple(k) for k in info["comparisons"]}
            and len(pairs) == len(individual) and set(individual) ==
            {(p, c, s) for p, c in table for s in plan["seeds"]}, "Incomplete paired table")
    data = []
    for p in plan["policies"][1:]:
        row = table[p, "share"]
        effect = table[p, "priority"] if p != "priority" else None
        if effect:
            require(all(row[k] == effect[k] for k in ("mean_jct_s", "p95_jct_s", "mean_queue_s")),
                    "Unmatched policy estimates")
        gains = [float(individual[p, "share", s]["gain_pct"]) for s in plan["seeds"]]
        require(len(gains) == int(row["windows"]) and
                int(row["jobs"]) == plan["jobs"]*len(gains), "Missing jobs or windows")
        data.append((p, row, effect, gains))
    require(len({r["control_mean_jct_s"] for _, r, _, _ in data}) == 1, "Different Share reference")
    return plan, data


def bounds(data):
    values = [0, 20, 25, 30]
    for _, row, _, gains in data:
        values.extend(gains)
        values.extend(float(row[k]) for k in ("lo95", "hi95", "gain_pct") if row[k] not in (None, ""))
    left, right = min(values), max(values)
    pad = max(1, .045*(right-left))
    step = next((s for s in (5, 10, 15, 20, 25, 50, 100, 200) if (right-left)/s <= 7),
                10*ceil((right-left)/60))
    ticks = [i*step for i in range(ceil(left/step), floor(right/step)+1)]
    return left-pad, right+pad, ticks


def figure(plan, data):
    style()
    stage = plan["stage"]
    title = "各调度策略对平均 JCT、P95 和排队时间的影响"
    reference = float(data[0][1]["control_mean_jct_s"])/60
    n, count = len(data), len(plan["seeds"])
    note = f"单卡作业占 30%，名义负载 3 倍，每卡 6 核。共 {count} 窗，每窗 {plan['jobs']} 个作业，包含排空阶段。"
    if stage != "dev":
        note += f"  Noise 仅对 {plan['primary'].title()} 重启排序的时长估计加入 ±30% 内的扰动。"
    fig = canvas(title,
                 f"Arena-Share 的平均 JCT 为 {reference:.1f} 分钟。左图比较相对 Share 的降幅，右侧三列比较相对 Priority 的变化。正值表示节省。",
                 "Task 4.3    /    "+STAGES[stage], note, 6.9)
    ax = fig.add_axes([.129, .205, .333, .472])
    clean(ax, "", True)
    ax.set_ylim(n-.5, -.5)
    ax.set_yticks(range(n), [p.title() for p, *_ in data])
    for label in ax.get_yticklabels():
        label.set_color(NAVY)
        label.set_fontweight("bold")
        label.set_fontsize(11)
    lo, hi, ticks = bounds(data)
    ax.set_xlim(lo, hi)
    ax.set_xticks(ticks, [f"{x}%" for x in ticks])
    ax.axvline(0, color=MUTED, lw=1)
    ax.axvline(25, color=GOLD, ls="--", lw=1.15)
    table = fig.add_axes([.483, .205, .484, .472])
    table.set_xlim(0, 1)
    table.set_ylim(ax.get_ylim())
    table.set_axis_off()
    fig.text(.129, .745, "平均 JCT 降幅     /     相对 Share", fontsize=11.4, weight="bold", color=NAVY)
    fig.text(.825, .75, "相对 Priority 节省", fontsize=11.4, ha="center", weight="bold", color=NAVY)
    positions = [.06, .205, .36, .55, .726, .915]
    for x, title in zip(positions, ("合并降幅", "超过 25%", "均值（分）", "均值降幅", "P95（分）", "排队（分）"),
                        strict=True):
        table.text(x, 1.047, title, transform=table.transAxes, ha="center", va="center",
                   weight="bold", color=MUTED, fontsize=9.5)
    for x in (.282, .455):
        table.axvline(x, color=LIGHT, lw=1)
    for i, (policy, r, effect, gains) in enumerate(data):
        for panel in (ax, table):
            panel.axhline(i+.5, color=LIGHT, lw=.9)
            if policy in ("priority", "noise"):
                panel.axhspan(i-.5, i+.5, color="#f0f5f9" if policy == "priority" else "#fcf6eb", zorder=-3)
        color = BLUE if policy == "priority" else GOLD if policy == "noise" else TEAL
        point = float(r["gain_pct"])
        if r["lo95"] not in (None, ""):
            ax.plot((float(r["lo95"]), float(r["hi95"])), (i, i), lw=2.5, color=color,
                    solid_capstyle="round", zorder=3)
        ax.scatter(gains, [i+.201]*count, facecolors="white", edgecolors=color, linewidths=.95, s=23, zorder=3)
        ax.scatter(point, i, facecolors=color, edgecolors="white", linewidths=1, s=89, zorder=4)
        values = [f"{point:+.2f}%", f"{r['over25_hits']}/{count}", f"{float(r['mean_jct_s'])/60:.1f}"]
        for x, value in zip(positions[:3], values, strict=True):
            table.text(x, i, value, ha="center", va="center", fontsize=10.8, weight="bold" if x < .1 else "normal",
                       color=color if x < .1 else NAVY)
        for x, field, div in zip(positions[3:], ("gain_pct", "p95_jct_saved_s", "mean_queue_saved_s"),
                                 (1, 60, 60), strict=True):
            value = float(effect[field])/div if effect else 0
            shade = MUTED if isclose(value, 0, abs_tol=.005) else TEAL if value > 0 else RUST
            label = "—" if not effect else ("0.00" if abs(value) < .005 else f"{value:+.2f}")
            if effect and field == "gain_pct":
                label += "%"
            table.text(x, i, label, color=shade, ha="center", va="center", fontsize=10.8,
                       weight="bold" if field == "gain_pct" else "normal")
    fig.text(.042, .095, "空心圆表示逐窗降幅，实心点表示合并全部作业后的降幅，横线表示按窗口配对重抽的 95% 描述性区间。虚线标出 25% 门槛。",
             color=MUTED, fontsize=9.8)
    return fig


def plot(base):
    finish(figure(*checked(base)), base, "comparison")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=m.BASE)
    plot(parser.parse_args().base.resolve())
