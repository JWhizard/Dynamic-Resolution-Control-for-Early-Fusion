"""Export controller traces and dataset example frames for the paper from the raw artifact archive.

This is the one step that needs the raw artifacts (see data/README.md); its outputs are committed:
  data/controller_traces/*.csv      per-frame resolution, service time, threads and people counts
  paper/figures/*.jpg               downscaled RGB/thermal example frames
  paper/figures/samples.json        ground-truth boxes for those frames, normalized to [0, 1]

Usage:
  python src/reproduce/export_paper_media.py --artifacts /media/imsel/4TBSSD/EMCH585_Artifacts \
      --picks DIR_WITH_M3FD_AND_RGBT_PICKS
The M3FD and RGBT-Tiny picks (frames + boxes.json) come from the selection script recorded in
paper/figures/samples.json under "provenance".
"""
import argparse
import csv
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
TRACES = ROOT / "data" / "controller_traces"
FIGS = ROOT / "paper" / "figures"
PERSON_CLASS = 4      # detector class id for people (KAIST manifests: class_to_category {"4": 1})
SCORE = 0.25          # confidence used for "people detected", as in the person-recall metric

RUNS = {
    "kaist_set08_yolo26n_guarded": "kaist_long_video_20261118/runs/015_yolo26n_ms_guarded_thread_reduction_set08_V000.json",
    "kaist_set07_retinanet_aimd": "kaist_long_video_20261118/runs/012_retinanet_aimd_thread_reduction_set07_V000.json",
}
KAIST_FRAMES = {
    "kaist_day": ("set08_V000", "I00859"),
    "kaist_night": ("set11_V000", "I00099"),
}
CAMERA_PAIR = 500
WIDTH = 520  # px; enough for a quarter-page panel at print resolution


def export_trace(artifacts, name, rel):
    run = json.loads((artifacts / rel).read_text())
    seq = run["rows"][0]["sequence"].replace("/", "_")
    ann = json.loads((artifacts / "kaist_long_video_20261118/evaluation" / seq / "annotations.json").read_text())
    gt = {}
    for a in ann["annotations"]:
        if not a["iscrowd"]:
            gt[a["image_id"]] = gt.get(a["image_id"], 0) + 1
    t0 = run["rows"][0]["start"]
    TRACES.mkdir(parents=True, exist_ok=True)
    path = TRACES / f"{name}.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["t_s", "image_id", "resolution", "service_ms", "budget_ms", "budget_miss", "threads",
                    "people_detected", "people_labeled"])
        for r in run["rows"]:
            people = sum(1 for d in r["detections"] if int(d[5]) == PERSON_CLASS and d[4] >= SCORE)
            w.writerow([round(r["start"] - t0, 3), r["image_id"], r["resolution"], round(r["service_ms"], 2),
                        run["arguments"]["budget_ms"], int(r["budget_miss"]), r["threads"], people, gt.get(r["image_id"], 0)])
    return path


def save(img, name):
    img = img.convert("RGB")
    img = img.resize((WIDTH, round(img.height * WIDTH / img.width)), Image.LANCZOS)
    FIGS.mkdir(parents=True, exist_ok=True)
    img.save(FIGS / f"{name}.jpg", quality=88)


def norm(boxes, w, h, labels=None):
    out = []
    for b in boxes:
        name, x1, y1, x2, y2 = b
        out.append([labels.get(name, name) if labels else name, round(x1 / w, 4), round(y1 / h, 4), round(x2 / w, 4), round(y2 / h, 4)])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--artifacts", type=Path, required=True)
    p.add_argument("--picks", type=Path, required=True)
    a = p.parse_args()

    for name, rel in RUNS.items():
        print("wrote", export_trace(a.artifacts, name, rel).relative_to(ROOT))

    samples = {}
    picks = json.loads((a.picks / "boxes.json").read_text())
    m3 = picks["m3fd"]
    save(Image.open(a.picks / "m3fd_rgb.png"), "m3fd_rgb")
    save(Image.open(a.picks / "m3fd_ir.png"), "m3fd_ir")
    m3_names = {"People": "person", "Car": "car", "Bus": "bus", "Truck": "truck", "Motorcycle": "motorcycle", "Lamp": "lamp"}
    samples["m3fd"] = dict(source=f"M3FD test image {m3['id']}", boxes=norm(m3["boxes"], m3["width"], m3["height"], m3_names),
                           thermal_boxes=True)
    rt = picks["rgbt"]
    save(Image.open(a.picks / "rgbt_rgb.jpg"), "rgbt_rgb")
    save(Image.open(a.picks / "rgbt_ir.jpg"), "rgbt_ir")
    samples["rgbt"] = dict(source=f"RGBT-Tiny test {rt['file']}", boxes=norm(rt["boxes"], rt["width"], rt["height"]),
                           thermal_boxes=False)

    for name, (seq, frame) in KAIST_FRAMES.items():
        ann = json.loads((a.artifacts / "kaist_long_video_20261118/evaluation" / seq / "annotations.json").read_text())
        img = next(i for i in ann["images"] if i["file_name"].endswith(f"/visible/{frame}.jpg"))
        vis = Path(img["file_name"])
        save(Image.open(vis), f"{name}_rgb")
        save(Image.open(Path(str(vis).replace("/visible/", "/lwir/"))), f"{name}_ir")
        boxes = [["person", x["bbox"][0], x["bbox"][1], x["bbox"][0] + x["bbox"][2], x["bbox"][1] + x["bbox"][3]]
                 for x in ann["annotations"] if x["image_id"] == img["id"] and not x["iscrowd"]]
        samples[name] = dict(source=f"KAIST {seq.replace('_', '/')} {frame}", boxes=norm(boxes, img["width"], img["height"]),
                             thermal_boxes=True)

    cam = a.artifacts / "m364c_session_20261129/paired"
    save(Image.open(cam / f"rgb_{CAMERA_PAIR:06d}.jpg"), "camera_rgb")
    save(Image.open(cam / f"thermal_{CAMERA_PAIR:06d}.jpg"), "camera_ir")
    samples["camera"] = dict(source=f"Own M364C recording, retained pair {CAMERA_PAIR} (unlabeled)", boxes=[], thermal_boxes=False)

    samples["provenance"] = ("M3FD/RGBT-Tiny frames chosen on the workstation as the test image with the most classes "
                             "(M3FD: 6-25 objects; RGBT-Tiny: 15-40 objects, then most pedestrians); KAIST frames are "
                             "those with the most labeled non-crowd people at least 40 px tall in each sequence.")
    (FIGS / "samples.json").write_text(json.dumps(samples, indent=1) + "\n")
    print("wrote", (FIGS / "samples.json").relative_to(ROOT), "and", len(list(FIGS.glob("*.jpg"))), "images")


if __name__ == "__main__":
    main()
