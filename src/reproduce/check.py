"""Check that the tables in data/ reproduce the headline numbers quoted in the report and slides.

Each check names the claim, the table it comes from, the value quoted in the write-up and the
rounding used there. A failure means the write-up and the saved results disagree.
"""
import csv
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"


def _rows(name):
    with open(DATA / f"{name}.csv", newline="") as f:
        return list(csv.DictReader(f))


def _get(name, column, **match):
    hits = [r for r in _rows(name) if all(r[k] == v for k, v in match.items())]
    if len(hits) != 1:
        raise LookupError(f"{name}: expected one row for {match}, found {len(hits)}")
    return float(hits[0][column])


# (claim, table, column, row filter, quoted value, decimals used when quoting)
CHECKS = [
    ("M3FD test AP, YOLO26n", "m3fd_heldout", "AP_pct", dict(model="yolo26n_ms"), 41.21, 2),
    ("M3FD test AP, Faster R-CNN", "m3fd_heldout", "AP_pct", dict(model="fasterrcnn"), 40.16, 2),
    ("M3FD test AP, RetinaNet", "m3fd_heldout", "AP_pct", dict(model="retinanet"), 30.37, 2),
    ("M3FD test AP-small, Faster R-CNN", "m3fd_heldout", "AP_small_pct", dict(model="fasterrcnn"), 18.38, 2),
    ("KAIST YOLO26n fixed 480 macro person AP", "kaist_policies", "macro_person_AP_pct",
     dict(model="yolo26n_ms", policy="fixed:480", environment="all"), 2.742, 3),
    ("KAIST YOLO26n sequence policy macro person AP", "kaist_policies", "macro_person_AP_pct",
     dict(model="yolo26n_ms", policy="sequence", environment="all"), 1.558, 3),
    ("KAIST Faster R-CNN sequence policy drops", "kaist_policies", "dropped_pct",
     dict(model="fasterrcnn", policy="sequence", environment="all"), 63.61, 2),
    ("Shared-class AP on M3FD, Faster R-CNN", "rgbt_tiny_transfer", "AP_pct",
     dict(model="fasterrcnn", dataset="M3FD"), 51.904, 3),
    ("Shared-class AP on RGBT-Tiny, Faster R-CNN", "rgbt_tiny_transfer", "AP_pct",
     dict(model="fasterrcnn", dataset="RGBT_Tiny"), 0.114, 3),
    ("Objects under 16x16 px, RGBT-Tiny", "rgbt_tiny_scale", "below_16px_pct", dict(dataset="RGBT_Tiny"), 80.26, 2),
    ("Objects under 16x16 px, M3FD", "rgbt_tiny_scale", "below_16px_pct", dict(dataset="M3FD"), 8.25, 2),
    ("Target-trained YOLO26n AP at fixed 640", "rgbt_tiny_detail", "AP_pct", dict(action="fixed:640"), 15.511, 3),
    ("Target-trained pedestrian recall at fixed 640", "rgbt_tiny_detail", "pedestrian_recall_pct",
     dict(action="fixed:640"), 1.046, 3),
    ("Pedestrians matched at confidence 0.25 (of 10,229)", "rgbt_tiny_pedestrian", "true_positives",
     dict(confidence="0.25"), 107, 0),
    ("Pedestrian false positives at confidence 0.001", "rgbt_tiny_pedestrian", "false_positives",
     dict(confidence="0.001"), 54190, 0),
    ("Orin YOLO26n mean service", "platform_cost", "mean_service_ms", dict(platform="orin", model="yolo26n_ms"), 26.19, 2),
    ("Workstation YOLO26n mean service", "platform_cost", "mean_service_ms",
     dict(platform="workstation", model="yolo26n_ms"), 4.19, 2),
    ("RetinaNet fixed 576 service, quiet", "contention", "middle_third_mean_ms",
     dict(model="retinanet", policy="fixed:576", condition="quiet"), 51.1, 1),
    ("RetinaNet fixed 576 service, GPU contention", "contention", "middle_third_mean_ms",
     dict(model="retinanet", policy="fixed:576", condition="gpu"), 68.0, 1),
    ("Camera replay YOLO26n offline service", "camera_replay", "mean_service_ms",
     dict(model="yolo26n_ms", mode="offline"), 34.28, 2),
    ("Stock refinement validation AP", "rgbt_refinement", "AP_pct", dict(case="stock"), 15.286, 3),
    ("P2 refinement validation AP", "rgbt_refinement", "AP_pct", dict(case="p2"), 6.458, 3),
    ("Frozen probe16 development AP", "rgbt_controller_development", "AP_pct", dict(case="probe:16"), 16.259, 3),
    ("Frozen holdout fixed640 AP", "rgbt_final_holdout", "AP_pct", dict(case="fixed:640"), 11.223, 3),
    ("Frozen holdout probe16 AP", "rgbt_final_holdout", "AP_pct", dict(case="probe:16"), 9.909, 3),
]


def main():
    failures = 0
    for claim, table, column, match, quoted, decimals in CHECKS:
        value = _get(table, column, **match)
        ok = round(value, decimals) == round(quoted, decimals)
        failures += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {claim}: data {value:.{decimals}f}, quoted {quoted:.{decimals}f}  ({table}.csv)")
    print(f"\n{len(CHECKS) - failures}/{len(CHECKS)} headline numbers reproduced from data/")
    return failures


if __name__ == "__main__":
    raise SystemExit(1 if main() else 0)
