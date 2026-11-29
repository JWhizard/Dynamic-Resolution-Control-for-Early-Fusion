"""Plot the main accuracy, latency and energy results from the tables in data/.

Writes one PNG per figure to data/figures/. Colors: amber = primary series, slate = comparison.
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DATA = Path(__file__).resolve().parents[2] / "data"
FIGURES = DATA / "figures"
AMBER, TEAL, SLATE, RUST, STEEL = "#E8833A", "#2A9D8F", "#5B6B7F", "#B9473A", "#8AA1B1"
NAMES = {"yolo26n_ms": "YOLO26n", "fasterrcnn": "Faster R-CNN", "retinanet": "RetinaNet"}
FAMILIES = ["yolo26n_ms", "fasterrcnn", "retinanet"]


def _rows(name):
    with open(DATA / f"{name}.csv", newline="") as f:
        return list(csv.DictReader(f))


def _style(ax, title, ylabel):
    ax.set_title(title, fontsize=11, loc="left")
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#E3E6EA", linewidth=0.8)
    ax.set_axisbelow(True)


def _grouped(ax, labels, series, fmt="{:.1f}"):
    """series: list of (legend label, values, color)."""
    width = 0.8 / len(series)
    for i, (label, values, color) in enumerate(series):
        xs = [x + (i - (len(series) - 1) / 2) * width for x in range(len(labels))]
        bars = ax.bar(xs, values, width, label=label, color=color)
        ax.bar_label(bars, labels=[fmt.format(v) for v in values], fontsize=8, padding=2)
    ax.set_xticks(range(len(labels)), labels)
    if len(series) > 1:
        ax.legend(frameon=False, fontsize=9)


def _save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def m3fd_accuracy():
    rows = {r["model"]: r for r in _rows("m3fd_heldout")}
    fig, ax = plt.subplots(figsize=(6, 4))
    _grouped(ax, [NAMES[m] for m in FAMILIES], [
        ("AP", [float(rows[m]["AP_pct"]) for m in FAMILIES], AMBER),
        ("AP-small", [float(rows[m]["AP_small_pct"]) for m in FAMILIES], TEAL)])
    _style(ax, "M3FD held-out test (419 pairs), fixed 576 px", "COCO AP (%)")
    return _save(fig, "fig1_m3fd_accuracy")


def kaist_policies():
    policies = ["fixed:480", "fixed:544", "fixed:576", "fixed:640", "sequence", "guarded", "aimd", "deadline"]
    rows = {(r["model"], r["policy"]): r for r in _rows("kaist_policies") if r["environment"] == "all"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, model in zip(axes, FAMILIES):
        values = [float(rows[model, p]["macro_person_AP_pct"]) for p in policies]
        colors = [SLATE if p.startswith("fixed") else AMBER for p in policies]
        bars = ax.bar(range(len(policies)), values, color=colors)
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in values], fontsize=7, padding=2)
        ax.set_xticks(range(len(policies)), [p.replace("fixed:", "") for p in policies], rotation=45, fontsize=8)
        _style(ax, NAMES[model], "Macro person AP (%)" if model == FAMILIES[0] else "")
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(color=SLATE, label="fixed input (px)"), Patch(color=AMBER, label="adaptive policy")],
                   frameon=False, fontsize=8)
    fig.suptitle("KAIST, six full day/night sequences: frozen M3FD models", fontsize=12, x=0.01, ha="left")
    return _save(fig, "fig2_kaist_policies")


def kaist_drops():
    rows = {(r["model"], r["policy"]): r for r in _rows("kaist_policies") if r["environment"] == "all"}
    fig, ax = plt.subplots(figsize=(6, 4))
    _grouped(ax, [NAMES[m] for m in FAMILIES], [
        ("fixed 576", [float(rows[m, "fixed:576"]["dropped_pct"]) for m in FAMILIES], SLATE),
        ("guarded", [float(rows[m, "guarded"]["dropped_pct"]) for m in FAMILIES], AMBER)])
    _style(ax, "KAIST on Jetson Orin: dropped arrivals (20 Hz source)", "Dropped arrivals (%)")
    return _save(fig, "fig3_kaist_drops")


def rgbt_tiny_transfer():
    rows = {(r["model"], r["dataset"]): r for r in _rows("rgbt_tiny_transfer")}
    fig, ax = plt.subplots(figsize=(6, 4))
    _grouped(ax, [NAMES[m] for m in FAMILIES], [
        ("M3FD", [float(rows[m, "M3FD"]["AP_pct"]) for m in FAMILIES], TEAL),
        ("RGBT-Tiny", [float(rows[m, "RGBT_Tiny"]["AP_pct"]) for m in FAMILIES], RUST)], fmt="{:.3f}")
    _style(ax, "Frozen transfer: bus, car, person; fixed 576 px", "Shared-class AP (%)")
    return _save(fig, "fig4_rgbt_tiny_transfer")


def rgbt_tiny_detail():
    rows = _rows("rgbt_tiny_detail")
    labels = [r["action"].replace("fixed:", "fixed ").replace("tiles:640", "4 tiles @640") for r in rows]
    fig, ax = plt.subplots(figsize=(6, 4))
    _grouped(ax, labels, [
        ("Overall AP", [float(r["AP_pct"]) for r in rows], AMBER),
        ("Pedestrian recall", [float(r["pedestrian_recall_pct"]) for r in rows], SLATE)])
    _style(ax, "Target-trained YOLO26n, 4,419 RGBT-Tiny validation pairs", "%")
    return _save(fig, "fig5_rgbt_tiny_detail")


def platform_cost():
    rows = {(r["platform"], r["model"]): r for r in _rows("platform_cost")}
    fig, ax = plt.subplots(figsize=(6, 4))
    _grouped(ax, [NAMES[m] for m in FAMILIES], [
        ("Jetson AGX Orin (TensorRT)", [float(rows["orin", m]["mean_service_ms"]) for m in FAMILIES], AMBER),
        ("RTX 6000 Ada (PyTorch)", [float(rows["workstation", m]["mean_service_ms"]) for m in FAMILIES], SLATE)])
    _style(ax, "Matched inputs, fixed 576 px, 3 fresh processes each", "Mean service (ms)")
    return _save(fig, "fig6_platform_cost")


def contention():
    rows = {(r["model"], r["condition"]): r for r in _rows("contention") if r["policy"] == "fixed:576"}
    fig, ax = plt.subplots(figsize=(6, 4))
    _grouped(ax, [NAMES[m] for m in FAMILIES], [
        (label, [float(rows[m, cond]["middle_third_mean_ms"]) for m in FAMILIES], color)
        for cond, label, color in [("quiet", "Quiet", STEEL), ("cpu", "CPU contention", TEAL), ("gpu", "GPU contention", RUST)]])
    _style(ax, "Contention window (middle third), fixed 576 px", "Mean service (ms)")
    return _save(fig, "fig7_contention")


def camera_replay():
    rows = [r for r in _rows("camera_replay") if r["mode"] == "offline"]
    rows.sort(key=lambda r: float(r["mean_service_ms"]))
    fig, ax = plt.subplots(figsize=(6, 4))
    _grouped(ax, [NAMES[r["model"]] for r in rows], [
        ("Mean service", [float(r["mean_service_ms"]) for r in rows], AMBER),
        ("Mean run p95", [float(r["mean_run_p95_ms"]) for r in rows], SLATE)])
    _style(ax, "Own camera replay on Jetson, 1,048 pairs, offline", "ms")
    return _save(fig, "fig8_camera_replay")


FIGS = [m3fd_accuracy, kaist_policies, kaist_drops, rgbt_tiny_transfer, rgbt_tiny_detail,
        platform_cost, contention, camera_replay]


def main():
    for fig in FIGS:
        print("wrote", fig().relative_to(DATA.parent))


if __name__ == "__main__":
    main()
