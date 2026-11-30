"""Build the small result tables in data/ from the saved study summaries in results/processed/.

Every table here is derived from a committed summary file; nothing is re-measured.
Each output row keeps its source so a reader can trace a number back to its study report.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "processed"
DATA = ROOT / "data"

SOURCES = {
    "m3fd_heldout": RESULTS / "heldout_families_20261116" / "comparison.csv",
    "kaist_policies": RESULTS / "kaist_long_video_20261118" / "analysis_20261119" / "summary.csv",
    "rgbt_tiny_transfer": RESULTS / "rgbt_tiny_comparison_20261123" / "comparison.csv",
    "rgbt_tiny_scale": RESULTS / "rgbt_tiny_comparison_20261123" / "dataset_statistics.json",
    "rgbt_tiny_detail": RESULTS / "rgbt_detail_20261129" / "summary.json",
    "rgbt_tiny_pedestrian": RESULTS / "rgbt_tiny_diagnostics_20261129" / "operating_points.json",
    "platform_cost": RESULTS / "platform_comparison_20261123" / "summary.csv",
    "contention": RESULTS / "contention_20261129" / "summary.json",
    "camera_replay": RESULTS / "camera_replays_20261129" / "summary.json",
    "rgbt_refinement": RESULTS / "rgbt_refinement_20261129" / "summary.json",
    "rgbt_controller_development": RESULTS / "reliability_development_20261129" / "summary.json",
    "rgbt_final_holdout": RESULTS / "final_holdout_20261129" / "summary.json",
}


def _read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(name, rows, fields):
    path = DATA / f"{name}.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: row[k] for k in fields})
    return path


def _pct(x):
    # Six decimals so later rounding to the 2-3 decimals quoted in the report is not double rounding.
    return round(100 * float(x), 6)


def m3fd_heldout():
    rows = [dict(model=r["model"], test_pairs=int(r["test_pairs"]), input_px=int(r["resolution"]),
                 AP_pct=_pct(r["AP"]), AP50_pct=_pct(r["AP50"]), AP_small_pct=_pct(r["AP_small"]))
            for r in _read_csv(SOURCES["m3fd_heldout"])]
    return _write_csv("m3fd_heldout", rows, ["model", "test_pairs", "input_px", "AP_pct", "AP50_pct", "AP_small_pct"])


def kaist_policies():
    keep = []
    for r in _read_csv(SOURCES["kaist_policies"]):
        if r["condition"] != "thread_reduction":
            continue
        keep.append(dict(model=r["model"], policy=r["policy"], environment=r["environment"],
                         sequences=int(r["sequences"]), source_frames=int(r["source_frames"]),
                         macro_person_AP_pct=_pct(r["macro_causal_AP"]),
                         worst_sequence_AP_pct=_pct(r["worst_sequence_causal_AP"]),
                         dropped_pct=_pct(r["dropped_fraction"]),
                         mean_service_ms=round(float(r["mean_service_ms"]), 3),
                         J_per_completed=round(float(r["J_per_completed_inference"]), 4)))
    return _write_csv("kaist_policies", keep, list(keep[0]))


def rgbt_tiny_transfer():
    rows = [dict(model=r["model"], dataset=r["dataset"], AP_pct=_pct(r["AP"]), AP50_pct=_pct(r["AP50"]),
                 AP_small_pct=_pct(r["AP_small"]), AP_bus_pct=_pct(r["AP_bus"]), AP_car_pct=_pct(r["AP_car"]),
                 AP_person_pct=_pct(r["AP_person"]))
            for r in _read_csv(SOURCES["rgbt_tiny_transfer"])]
    return _write_csv("rgbt_tiny_transfer", rows, list(rows[0]))


def rgbt_tiny_scale():
    stats = json.loads(SOURCES["rgbt_tiny_scale"].read_text())
    rows = [dict(dataset=name, images=stats[name]["images"], boxes=stats[name]["boxes"],
                 below_16px_pct=_pct(stats[name]["fraction_below_16_squared"]),
                 below_32px_pct=_pct(stats[name]["fraction_below_32_squared"]))
            for name in ["M3FD", "RGBT_Tiny"]]
    return _write_csv("rgbt_tiny_scale", rows, list(rows[0]))


def rgbt_tiny_detail():
    order = {"fixed:640": 0, "fixed:960": 1, "fixed:1280": 2, "tiles:640": 3}
    rows = [dict(action=r["action"], frames=r["frames"], AP_pct=_pct(r["metrics"]["AP"]),
                 pedestrian_recall_pct=_pct(r["metrics"]["person_recall50_conf25"]),
                 mean_ms=round(r["mean_ms"], 3), p95_ms=round(r["p95_ms"], 3))
            for r in json.loads(SOURCES["rgbt_tiny_detail"].read_text())]
    rows.sort(key=lambda r: order.get(r["action"], 99))
    return _write_csv("rgbt_tiny_detail", rows, list(rows[0]))


def rgbt_tiny_pedestrian():
    """Pedestrian matches vs confidence threshold (IoU 0.5, fixed 640, validation split)."""
    points = json.loads(SOURCES["rgbt_tiny_pedestrian"].read_text())["640"]["pedestrian"]
    rows = [dict(confidence=float(t), true_positives=v["tp"], false_positives=v["fp"], ground_truth=v["gt"],
                 recall_pct=_pct(v["recall"]), precision_pct=_pct(v["precision"]))
            for t, v in sorted(points.items(), key=lambda kv: float(kv[0]))]
    return _write_csv("rgbt_tiny_pedestrian", rows, list(rows[0]))


def platform_cost():
    rows = [dict(platform=r["platform"], model=r["model"], backend=r["backend"], runs=int(r["runs"]),
                 mean_service_ms=round(float(r["mean_service_ms"]), 3),
                 mean_run_p95_ms=round(float(r["mean_run_p95_ms"]), 3),
                 J_per_frame=round(float(r["mean_J_per_frame"]), 4), energy_scope=r["energy_scope"])
            for r in _read_csv(SOURCES["platform_cost"])]
    return _write_csv("platform_cost", rows, list(rows[0]))


def contention():
    rows = [dict(model=r["model"], policy=r["policy"], condition=r["condition"], repetitions=r["n"],
                 middle_third_mean_ms=round(r["phase1_mean_ms"], 3),
                 middle_third_p95_mean_ms=round(r["phase1_p95_mean_ms"], 3),
                 middle_third_AP_pct=_pct(r["phase1_AP_mean"]),
                 over_25ms_budget_pct=_pct(r["phase1_over_budget_mean"]))
            for r in json.loads(SOURCES["contention"].read_text())]
    return _write_csv("contention", rows, list(rows[0]))


def camera_replay():
    rows = [dict(model=r["model"], mode=r["mode"], repetitions=r["repetitions"],
                 mean_service_ms=round(r["mean_service_ms"], 3), mean_run_p95_ms=round(r["mean_run_p95_ms"], 3),
                 processed=r["total_processed"], skipped=r["total_dropped"],
                 host_rail_J_per_frame=round(r["mean_named_rail_J_per_processed"], 4))
            for r in json.loads(SOURCES["camera_replay"].read_text())]
    return _write_csv("camera_replay", rows, list(rows[0]))


def target_table(name, split):
    rows=[]
    for r in json.loads(SOURCES[name].read_text()):
        row=dict(case=r.get('name',r.get('policy')),split=split,frames=r['frames'],
                 AP_pct=_pct(r['metrics']['AP']),AP_small_pct=_pct(r['metrics']['AP_small']),
                 pedestrian_recall_pct=_pct(r['metrics']['person_recall50_conf25']),
                 mean_ms=round(r['mean_ms'],6),p95_ms=round(r['p95_ms'],6),GPU_J_per_frame=round(r['J_per_frame'],6))
        for cls,ap in r['metrics']['AP_per_class'].items():row['AP_'+cls+'_pct']=_pct(ap) if ap is not None else ''
        rows.append(row)
    return _write_csv(name,rows,list(rows[0]))


def rgbt_refinement():return target_table('rgbt_refinement','validation')
def rgbt_controller_development():return target_table('rgbt_controller_development','validation')
def rgbt_final_holdout():return target_table('rgbt_final_holdout','fresh_holdout')


EXPORTS = [m3fd_heldout, kaist_policies, rgbt_tiny_transfer, rgbt_tiny_scale, rgbt_tiny_detail,
           rgbt_tiny_pedestrian, platform_cost, contention, camera_replay,
           rgbt_refinement, rgbt_controller_development, rgbt_final_holdout]


def main():
    missing = [str(p.relative_to(ROOT)) for p in SOURCES.values() if not p.exists()]
    if missing:
        raise SystemExit("Missing study summaries:\n  " + "\n  ".join(missing))
    DATA.mkdir(exist_ok=True)
    for export in EXPORTS:
        print("wrote", export().relative_to(ROOT))


if __name__ == "__main__":
    main()
