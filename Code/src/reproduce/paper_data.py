"""Write the numbers, plot data and table rows used by the IEEE paper (paper/main.tex).

Everything is derived from the tables in data/ (see export_data.py), so the paper, the slides and
check.py share one source. Outputs go to paper/generated/:
  numbers.tex          \\newcommand macros for every number quoted in the text
  *.dat                whitespace-separated tables read by pgfplots
  table_*.tex          body rows of the results tables
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT = ROOT / "paper" / "generated"
FAMILIES = ["yolo26n_ms", "fasterrcnn", "retinanet"]
LABEL = {"yolo26n_ms": "YOLO26n", "fasterrcnn": "Faster-R-CNN", "retinanet": "RetinaNet"}
TEXNAME = {"yolo26n_ms": "YOLO26n", "fasterrcnn": "Faster R-CNN", "retinanet": "RetinaNet"}
MACRO = {"yolo26n_ms": "Yolo", "fasterrcnn": "Frcnn", "retinanet": "Retina"}
POLICIES = ["fixed:480", "fixed:544", "fixed:576", "fixed:640", "sequence", "guarded", "aimd", "deadline"]

# Study-scale counts quoted in the paper; each is stated in the named study report.
COUNTS = {
    "KaistCases": "162",            # results/processed/kaist_long_video_20261118/analysis_20261119/REPORT.md
    "KaistFrameEvals": "455{,}571",  # same report
    "KaistPairs": "16{,}873",        # same report
    "RgbtEvals": "37{,}770",         # results/processed/rgbt_tiny_comparison_20261123/REPORT.md
    "RgbtPairs": "46{,}701",         # docs/RGBT_TINY_TRAINING_PROTOCOL.md
    "RgbtTrain": "20{,}218",
    "RgbtVal": "4{,}419",
    "RgbtHoldout": "4{,}294",
    "JetsonGpuCases": "72",          # results/processed/family_trt_20261116/
    "ContentionCases": "54",         # results/processed/contention_20261129/REPORT.md
    "ReplayTrials": "12",            # results/processed/camera_replays_20261129/REPORT.md
    "ReplayPairs": "1{,}048",
    "MthreefdPairs": "4{,}200",
    "MthreefdSplit": "2{,}940/841/419",
    "PlatformFrames": "2{,}160",     # results/processed/platform_comparison_20261123/REPORT.md
}


def rows(name):
    with open(DATA / f"{name}.csv", newline="") as f:
        return list(csv.DictReader(f))


def index(name, *keys, where=None):
    out = {}
    for r in rows(name):
        if where and any(r[k] != v for k, v in where.items()):
            continue
        out[tuple(r[k] for k in keys) if len(keys) > 1 else r[keys[0]]] = r
    return out


def f(x, d=1):
    return f"{float(x):.{d}f}"


def thousands(n):
    return f"{int(n):,}".replace(",", "{,}")


def write_dat(name, header, lines):
    (OUT / f"{name}.dat").write_text(" ".join(header) + "\n" + "\n".join(" ".join(map(str, l)) for l in lines) + "\n")


TRACES = {"Yolo": "kaist_set08_yolo26n_guarded", "Retina": "kaist_set07_retinanet_aimd"}
EXAMPLE_FRAME_IMAGE_ID = "4926"   # KAIST set08/V000 I00859, the daytime example frame in the dataset gallery

# Gallery: dataset columns, and box colors by class (thermal-safe, visible on dark and bright frames).
GALLERY = [("m3fd", "M3FD (source)"), ("kaist_day", "KAIST day"), ("kaist_night", "KAIST night"),
           ("rgbt", "RGBT-Tiny"), ("camera", "FLIR M364C")]
BOX_COLOR = {"person": "amber", "pedestrian": "amber", "car": "boxcar", "bus": "boxbus", "truck": "boxbus"}


def traces(m):
    """Controller traces: change points for the resolution step plot, every frame for the rest."""
    for key, name in TRACES.items():
        r = rows(f"controller_traces/{name}")
        res_lines, last = [], None
        for x in r:
            if x["resolution"] != last:
                res_lines.append([x["t_s"], x["resolution"]])
                last = x["resolution"]
        res_lines.append([r[-1]["t_s"], r[-1]["resolution"]])
        write_dat(f"trace_{key.lower()}_res", ["t", "res"], res_lines)
        write_dat(f"trace_{key.lower()}", ["t", "service", "detected", "labeled"],
                  [[x["t_s"], x["service_ms"], x["people_detected"], x["people_labeled"]] for x in r])
        threads = [x["threads"] for x in r]
        edges = [r[i]["t_s"] for i in range(1, len(r)) if threads[i] != threads[i - 1]]
        m[f"Trace{key}LowStart"], m[f"Trace{key}LowEnd"] = edges[0], edges[1]
        m[f"Trace{key}End"] = r[-1]["t_s"]
        switches = sum(1 for a, b in zip(r, r[1:]) if a["resolution"] != b["resolution"])
        m[f"Trace{key}Switches"] = str(switches)
        m[f"Trace{key}Frames"] = thousands(len(r))
        m[f"Trace{key}Misses"] = f(100 * sum(int(x["budget_miss"]) for x in r) / len(r), 0)
        m[f"Trace{key}MaxService"] = f(max(float(x["service_ms"]) for x in r), 0)
        m[f"Trace{key}Resolutions"] = str(len({x["resolution"] for x in r}))
        share = {res: 100 * sum(1 for x in r if x["resolution"] == res) / len(r) for res in ["480", "544", "576", "640"]}
        for res, pct in share.items():
            m[f"Trace{key}Share{['FourEighty', 'FiveFortyFour', 'FiveSeventySix', 'SixForty'][['480', '544', '576', '640'].index(res)]}"] = f(pct, 0)
        lo, hi = float(edges[0]), float(edges[1])
        phase = {"High": [float(x["service_ms"]) for x in r if not lo <= float(x["t_s"]) < hi],
                 "Low": [float(x["service_ms"]) for x in r if lo <= float(x["t_s"]) < hi]}
        for k2, v in phase.items():
            m[f"Trace{key}Service{k2}Threads"] = f(sum(v) / len(v))
        for res, word in zip(["480", "544", "576", "640"], ["FourEighty", "FiveFortyFour", "FiveSeventySix", "SixForty"]):
            s = [x for x in r if x["resolution"] == res]
            if s:
                m[f"Trace{key}People{word}"] = f(sum(int(x["people_labeled"]) for x in s) / len(s), 2)
                m[f"Trace{key}Service{word}"] = f(sum(float(x["service_ms"]) for x in s) / len(s))
        if key == "Yolo":
            ex = next(x for x in r if x["image_id"] == EXAMPLE_FRAME_IMAGE_ID)
            m["TraceExampleTime"] = f(ex["t_s"], 1)
            m["TraceExampleRes"] = ex["resolution"]
            m["TraceExampleDetected"], m["TraceExampleLabeled"] = ex["people_detected"], ex["people_labeled"]


def gallery(m):
    """TikZ code placing every example frame with its ground-truth boxes (no hand-placed coordinates)."""
    import json
    from PIL import Image
    samples = json.loads((ROOT / "paper" / "figures" / "samples.json").read_text())
    W, gap = 3.36, 0.14  # cm per panel; five columns plus row labels fit \textwidth
    sizes = {k: Image.open(ROOT / "paper" / "figures" / f"{k}_rgb.jpg").size for k, _ in GALLERY}
    heights = {k: W * h / w for k, (w, h) in sizes.items()}
    row_h = max(heights.values())
    lines = []
    for i, (key, title) in enumerate(GALLERY):
        x0 = i * (W + gap)
        lines.append(f"\\node[anchor=south, font=\\footnotesize\\bfseries] at ({x0 + W / 2:.3f},0.05) {{{title}}};")
        for row, mod in enumerate(["rgb", "ir"]):
            h = heights[key]
            top = -row * (row_h + gap) - (row_h - h) / 2
            lines.append(f"\\node[anchor=north west, inner sep=0] at ({x0:.3f},{top:.3f}) "
                         f"{{\\includegraphics[width={W}cm,height={h:.3f}cm]{{figures/{key}_{mod}.jpg}}}};")
            if mod == "rgb" or samples[key]["thermal_boxes"]:
                # Unregistered views (own camera) carry separate thermal boxes.
                boxes = samples[key].get("ir_boxes", samples[key]["boxes"]) if mod == "ir" else samples[key]["boxes"]
                for name, x1, y1, x2, y2 in boxes:
                    color = BOX_COLOR.get(name, "white")
                    lines.append(f"\\draw[{color}, line width=0.45pt] ({x0 + x1 * W:.3f},{top - y1 * h:.3f}) rectangle "
                                 f"({x0 + x2 * W:.3f},{top - y2 * h:.3f});")
    for row, label in enumerate(["RGB", "Thermal"]):
        y = -row * (row_h + gap) - row_h / 2
        lines.append(f"\\node[rotate=90, anchor=south, font=\\footnotesize\\bfseries] at (-0.05,{y:.3f}) {{{label}}};")
    (OUT / "gallery.tex").write_text("% Generated by src/reproduce/paper_data.py from paper/figures/samples.json.\n" + "\n".join(lines) + "\n")
    m["GalleryKaistDayPeople"] = str(len(samples["kaist_day"]["boxes"]))
    m["GalleryKaistNightPeople"] = str(len(samples["kaist_night"]["boxes"]))
    m["GalleryRgbtObjects"] = str(len(samples["rgbt"]["boxes"]))
    m["GalleryMtfObjects"] = str(len(samples["m3fd"]["boxes"]))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m = dict(COUNTS)
    traces(m)
    gallery(m)

    # ---- M3FD source accuracy
    m3 = index("m3fd_heldout", "model")
    for k in FAMILIES:
        m[f"Mtf{MACRO[k]}AP"] = f(m3[k]["AP_pct"])
        m[f"Mtf{MACRO[k]}APs"] = f(m3[k]["AP_small_pct"])
    write_dat("m3fd", ["model", "AP", "APs"], [[LABEL[k], m3[k]["AP_pct"], m3[k]["AP_small_pct"]] for k in FAMILIES])

    # ---- KAIST policies (all sequences)
    ka = index("kaist_policies", "model", "policy", where={"environment": "all"})
    kday = index("kaist_policies", "model", "policy", where={"environment": "day"})
    knight = index("kaist_policies", "model", "policy", where={"environment": "night"})
    for k in FAMILIES:
        write_dat(f"kaist_{MACRO[k].lower()}_fixed", ["x", "AP"],
                  [[i, ka[k, p]["macro_person_AP_pct"]] for i, p in enumerate(POLICIES) if p.startswith("fixed")])
        write_dat(f"kaist_{MACRO[k].lower()}_adaptive", ["x", "AP"],
                  [[i, ka[k, p]["macro_person_AP_pct"]] for i, p in enumerate(POLICIES) if not p.startswith("fixed")])
    m["KaistYoloFixedFourEightyAP"] = f(ka["yolo26n_ms", "fixed:480"]["macro_person_AP_pct"], 2)
    m["KaistYoloSequenceAP"] = f(ka["yolo26n_ms", "sequence"]["macro_person_AP_pct"], 2)
    m["KaistYoloDayAP"] = f(kday["yolo26n_ms", "fixed:480"]["macro_person_AP_pct"], 2)
    m["KaistYoloNightAP"] = f(knight["yolo26n_ms", "fixed:480"]["macro_person_AP_pct"], 2)
    adaptive = ["sequence", "guarded", "aimd", "deadline"]
    m["KaistYoloAdaptiveMinAP"] = f(min(float(ka["yolo26n_ms", p]["macro_person_AP_pct"]) for p in adaptive), 2)
    m["KaistYoloAdaptiveMaxAP"] = f(max(float(ka["yolo26n_ms", p]["macro_person_AP_pct"]) for p in adaptive), 2)
    for k in FAMILIES:
        fx, gd = ka[k, "fixed:576"], ka[k, "guarded"]
        m[f"Kaist{MACRO[k]}FixedDrops"] = f(fx["dropped_pct"])
        m[f"Kaist{MACRO[k]}GuardedDrops"] = f(gd["dropped_pct"], 2 if k == "yolo26n_ms" else 1)
        m[f"Kaist{MACRO[k]}ServiceCut"] = f(100 * (1 - float(gd["mean_service_ms"]) / float(fx["mean_service_ms"])), 0)
        m[f"Kaist{MACRO[k]}EnergyCut"] = f(100 * (1 - float(gd["J_per_completed"]) / float(fx["J_per_completed"])), 0)
    for k in FAMILIES:
        fam = MACRO[k].lower()
        write_dat(f"kaist_{fam}_daynight", ["x", "day", "night"],
                  [[i, kday[k, p]["macro_person_AP_pct"], knight[k, p]["macro_person_AP_pct"]] for i, p in enumerate(POLICIES)])
        # Change of every policy relative to fixed 576 (energy per completed inference and AP), in percent.
        base = ka[k, "fixed:576"]
        for group, keep in [("fixed", lambda p: p.startswith("fixed") and p != "fixed:576"),
                            ("adaptive", lambda p: not p.startswith("fixed"))]:
            write_dat(f"kaist_{fam}_delta_{group}", ["dE", "dAP", "policy"],
                      [[f(100 * (float(ka[k, p]["J_per_completed"]) / float(base["J_per_completed"]) - 1), 2),
                        f(100 * (float(ka[k, p]["macro_person_AP_pct"]) / float(base["macro_person_AP_pct"]) - 1), 2),
                        p.replace("fixed:", "")] for p in POLICIES if keep(p)])
    write_dat("kaist_drops", ["x", "yolo", "frcnn", "retina"],
              [[i] + [ka[k, p]["dropped_pct"] for k in FAMILIES] for i, p in enumerate(POLICIES)])
    budgeted = ["guarded", "aimd", "deadline"]  # policies that react to measured cost
    cuts = [100 * (1 - float(ka["retinanet", p]["J_per_completed"]) / float(ka["retinanet", "fixed:576"]["J_per_completed"]))
            for p in budgeted]
    m["KaistRetinaBudgetedEnergyCutMin"], m["KaistRetinaBudgetedEnergyCutMax"] = f(min(cuts), 0), f(max(cuts), 0)
    m["KaistDayBeatsNight"] = str(sum(1 for k in FAMILIES for p in POLICIES
                                      if float(kday[k, p]["macro_person_AP_pct"]) > float(knight[k, p]["macro_person_AP_pct"])))
    m["KaistDayNightCases"] = str(len(FAMILIES) * len(POLICIES))
    m["KaistGuardedRetinaAPChange"] = f(float(ka["retinanet", "guarded"]["macro_person_AP_pct"])
                                        - float(ka["retinanet", "fixed:576"]["macro_person_AP_pct"]), 3)

    lines = []
    for k in FAMILIES:
        for p, name in [("fixed:576", "Fixed 576"), ("guarded", "Guarded")]:
            r = ka[k, p]
            lines.append(f"{TEXNAME[k] if p == 'fixed:576' else ''} & {name} & {f(r['macro_person_AP_pct'], 2)} & "
                         f"{f(r['mean_service_ms'])} & {f(r['dropped_pct'])} & {f(r['J_per_completed'], 2)} \\\\")
        if k != FAMILIES[-1]:
            lines.append("\\midrule")
    (OUT / "table_kaist.tex").write_text("\n".join(lines) + "\n")

    # ---- RGBT-Tiny transfer, scale, detail, pedestrians
    tr = index("rgbt_tiny_transfer", "model", "dataset")
    for k in FAMILIES:
        m[f"Tr{MACRO[k]}MtfAP"] = f(tr[k, "M3FD"]["AP_pct"])
        m[f"Tr{MACRO[k]}RgbtAP"] = f(tr[k, "RGBT_Tiny"]["AP_pct"], 3)
    write_dat("transfer", ["model", "M3FD", "RGBT"],
              [[LABEL[k], tr[k, "M3FD"]["AP_pct"], tr[k, "RGBT_Tiny"]["AP_pct"]] for k in FAMILIES])
    sc = index("rgbt_tiny_scale", "dataset")
    m["ScaleMtf"] = f(sc["M3FD"]["below_16px_pct"])
    m["ScaleRgbt"] = f(sc["RGBT_Tiny"]["below_16px_pct"])
    m["ScaleMtfThirtyTwo"] = f(sc["M3FD"]["below_32px_pct"])
    m["ScaleRgbtThirtyTwo"] = f(sc["RGBT_Tiny"]["below_32px_pct"])
    write_dat("scale", ["bin", "M3FD", "RGBT"],
              [["16", sc["M3FD"]["below_16px_pct"], sc["RGBT_Tiny"]["below_16px_pct"]],
               ["32", sc["M3FD"]["below_32px_pct"], sc["RGBT_Tiny"]["below_32px_pct"]]])
    de = index("rgbt_tiny_detail", "action")
    for a, n in [("fixed:640", "SixForty"), ("fixed:960", "NineSixty"), ("fixed:1280", "TwelveEighty"), ("tiles:640", "Tiles")]:
        m[f"Detail{n}AP"] = f(de[a]["AP_pct"])
        m[f"Detail{n}Recall"] = f(de[a]["pedestrian_recall_pct"], 2)
        m[f"Detail{n}Pninetyfive"] = f(de[a]["p95_ms"])
    write_dat("detail", ["action", "AP", "recall"],
              [[a.replace("fixed:", "").replace("tiles:640", "Tiles"), de[a]["AP_pct"], de[a]["pedestrian_recall_pct"]]
               for a in ["fixed:640", "fixed:960", "fixed:1280", "tiles:640"]])
    pe = index("rgbt_tiny_pedestrian", "confidence")
    m["PedTpQuarter"] = thousands(pe["0.25"]["true_positives"])
    m["PedGt"] = thousands(pe["0.25"]["ground_truth"])
    m["PedRecallQuarter"] = f(pe["0.25"]["recall_pct"], 2)
    m["PedRecallLow"] = f(pe["0.001"]["recall_pct"])
    m["PedFpLow"] = thousands(pe["0.001"]["false_positives"])
    write_dat("pedestrian", ["conf", "recall", "precision"],
              [[r["confidence"], r["recall_pct"], r["precision_pct"]] for r in rows("rgbt_tiny_pedestrian")])

    # ---- Platform cost
    pc = index("platform_cost", "platform", "model")
    ratios = []
    for k in FAMILIES:
        o, w = pc["orin", k], pc["workstation", k]
        m[f"Orin{MACRO[k]}Ms"] = f(o["mean_service_ms"])
        m[f"Ws{MACRO[k]}Ms"] = f(w["mean_service_ms"])
        m[f"Orin{MACRO[k]}J"] = f(o["J_per_frame"], 2)
        m[f"Ws{MACRO[k]}J"] = f(w["J_per_frame"], 2)
        ratios.append(float(o["mean_service_ms"]) / float(w["mean_service_ms"]))
    m["PlatformRatioMin"] = f(min(ratios))
    m["PlatformRatioMax"] = f(max(ratios))
    write_dat("platform", ["model", "orin", "ws"],
              [[LABEL[k], pc["orin", k]["mean_service_ms"], pc["workstation", k]["mean_service_ms"]] for k in FAMILIES])

    # ---- Contention (middle third)
    ct = index("contention", "model", "policy", "condition")
    for k in FAMILIES:
        q, c, g = (float(ct[k, "fixed:576", x]["middle_third_mean_ms"]) for x in ["quiet", "cpu", "gpu"])
        m[f"Ct{MACRO[k]}Quiet"], m[f"Ct{MACRO[k]}Cpu"], m[f"Ct{MACRO[k]}Gpu"] = f(q), f(c), f(g)
        m[f"Ct{MACRO[k]}GpuSlow"] = f(100 * (g / q - 1), 0)
        m[f"Ct{MACRO[k]}APDrop"] = f(float(ct[k, "fixed:576", "quiet"]["middle_third_AP_pct"])
                                     - float(ct[k, "guarded", "quiet"]["middle_third_AP_pct"]), 2)
    quiet_all = [float(ct[k, p, "quiet"]["middle_third_mean_ms"]) for k in FAMILIES for p in ["fixed:576", "guarded"]]
    m["CtQuietMin"], m["CtQuietMax"] = f(min(quiet_all), 0), f(max(quiet_all), 0)
    m["CtOverBudget"] = f(min(float(r["over_25ms_budget_pct"]) for r in rows("contention")), 0)
    write_dat("contention", ["model", "quiet", "cpu", "gpu"],
              [[LABEL[k]] + [ct[k, "fixed:576", x]["middle_third_mean_ms"] for x in ["quiet", "cpu", "gpu"]] for k in FAMILIES])
    lines = []
    for k in FAMILIES:
        fx, gd = ct[k, "fixed:576", "quiet"], ct[k, "guarded", "quiet"]
        drop = float(fx["middle_third_AP_pct"]) - float(gd["middle_third_AP_pct"])
        lines.append(f"{TEXNAME[k]} & {f(fx['middle_third_AP_pct'], 2)} & {f(gd['middle_third_AP_pct'], 2)} & "
                     f"$-${f(drop, 2)} & {f(fx['middle_third_mean_ms'])} / {f(gd['middle_third_mean_ms'])} & "
                     f"{f(ct[k, 'fixed:576', 'gpu']['middle_third_mean_ms'])} / {f(ct[k, 'guarded', 'gpu']['middle_third_mean_ms'])} \\\\")
    (OUT / "table_contention.tex").write_text("\n".join(lines) + "\n")

    # ---- Camera replay
    cr = index("camera_replay", "model", "mode")
    for k in FAMILIES:
        r = cr[k, "offline"]
        m[f"Cam{MACRO[k]}Ms"] = f(r["mean_service_ms"])
        m[f"Cam{MACRO[k]}Pninetyfive"] = f(r["mean_run_p95_ms"])
        m[f"Cam{MACRO[k]}J"] = f(r["host_rail_J_per_frame"], 2)
    rt = cr["yolo26n_ms", "realtime"]
    m["CamRealtimeMs"], m["CamRealtimePninetyfive"] = f(rt["mean_service_ms"]), f(rt["mean_run_p95_ms"])
    m["CamRealtimeSkipped"] = rt["skipped"]
    order = sorted(FAMILIES, key=lambda k: float(cr[k, "offline"]["mean_service_ms"]))
    write_dat("camera", ["model", "service", "p95"],
              [[LABEL[k], cr[k, "offline"]["mean_service_ms"], cr[k, "offline"]["mean_run_p95_ms"]] for k in order])

    # ---- Reviewed, frozen RGBT-Tiny final evaluation (not model selection).
    final = index('rgbt_final_holdout', 'case')
    fixed, probe = final['fixed:640'], final['probe:16']
    m['FinalFixedAP'] = f(fixed['AP_pct'], 3)
    m['FinalProbeAP'] = f(probe['AP_pct'], 3)
    m['FinalAPDelta'] = f(float(probe['AP_pct']) - float(fixed['AP_pct']), 3)
    m['FinalServiceIncrease'] = f(100 * (float(probe['mean_ms']) / float(fixed['mean_ms']) - 1), 2)
    lines = []
    for policy in ['fixed:480', 'fixed:640', 'fixed:960', 'no-probe', 'probe:16', 'validation-mix-random']:
        row = final[policy]
        label = {'probe:16': 'Probe16', 'validation-mix-random': 'Val.-mix random',
                 'no-probe': 'No-probe'}.get(policy, policy.replace('fixed:', 'Fixed '))
        cells = [label, f(row['AP_pct'], 3), f(row['AP_small_pct'], 3),
                 f(row['pedestrian_recall_pct'], 3), f(row['mean_ms'], 2),
                 f(row['p95_ms'], 2), f(row['GPU_J_per_frame'], 3)]
        lines.append(' & '.join(cells) + r' \\')
    (OUT / 'table_final_holdout.tex').write_text('\n'.join(lines) + '\n')

    # ---- AdaScale head-to-head on KAIST (same session; fixed 576/640, guarded, AdaScale).
    ada = index("kaist_adascale", "model", "policy", where={"environment": "all"})
    pair = index("kaist_adascale_paired", "model", "policy", "reference")
    reg = index("adascale_regressor", "model")
    ada_policies = [("fixed:576", "Fixed 576"), ("fixed:640", "Fixed 640"), ("guarded", "Guarded"), ("adascale", "AdaScale")]
    lines = []
    for k in FAMILIES:
        for i, (p, name) in enumerate(ada_policies):
            r = ada[k, p]
            lines.append(f"{TEXNAME[k] if i == 0 else ''} & {name} & {f(r['macro_person_AP_pct'], 2)} & "
                         f"{f(r['mean_resolution_px'], 0)} & {f(r['mean_service_ms'])} & {f(r['dropped_pct'])} & "
                         f"{f(r['J_per_completed'], 2)} \\\\")
        if k != FAMILIES[-1]:
            lines.append("\\midrule")
    (OUT / "table_adascale.tex").write_text("\n".join(lines) + "\n")
    for k in FAMILIES:
        M = MACRO[k]
        for p, tag in [("fixed:576", "FixedFive"), ("fixed:640", "FixedSix"), ("guarded", "Guarded"), ("adascale", "Ada")]:
            m[f"Ada{M}{tag}AP"] = f(ada[k, p]["macro_person_AP_pct"], 2)
            m[f"Ada{M}{tag}Service"] = f(ada[k, p]["mean_service_ms"])
            m[f"Ada{M}{tag}Drops"] = f(ada[k, p]["dropped_pct"])
            m[f"Ada{M}{tag}Px"] = f(ada[k, p]["mean_resolution_px"], 0)
            m[f"Ada{M}{tag}ShareFour"] = f(ada[k, p]["share_480_pct"], 0)
            m[f"Ada{M}{tag}Switches"] = str(ada[k, p]["switches"])
        for ref, tag in [("fixed:576", "VsFixed"), ("guarded", "VsGuarded"), ("fixed:640", "VsSix")]:
            q = pair[k, "adascale", ref]
            m[f"Ada{M}{tag}APChange"] = f(q["AP_change_points"], 2)
            m[f"Ada{M}{tag}APLo"] = f(q["AP_change_points_lo"], 2)
            m[f"Ada{M}{tag}APHi"] = f(q["AP_change_points_hi"], 2)
            m[f"Ada{M}{tag}ServiceChange"] = f(q["service_change_percent"], 0)
            m[f"Ada{M}{tag}EnergyChange"] = f(q["energy_per_source_change_percent"], 0)
            m[f"Ada{M}{tag}DropChange"] = f(q["drop_change_points"], 1)
        m[f"AdaReg{M}Exact"] = f(reg[k]["val_exact_scale_pct"], 0)
        m[f"AdaReg{M}LabelSix"] = f(reg[k]["label_640_pct"], 0)
        m[f"AdaReg{M}LabelFour"] = f(reg[k]["label_480_pct"], 0)
        m[f"AdaReg{M}OverheadMs"] = f(reg[k]["mean_added_gpu_ms"], 1)
        m[f"AdaReg{M}OverheadPct"] = f(reg[k]["mean_added_gpu_pct"], 0)
    m["AdaCases"] = str(sum(int(r["sequences"]) for r in rows("kaist_adascale") if r["environment"] == "all"))

    text = "% Generated by src/reproduce/paper_data.py from data/*.csv. Do not edit by hand.\n"
    text += "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(m.items()))
    (OUT / "numbers.tex").write_text(text)
    print(f"wrote {len(m)} number macros and plot/table files to {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
