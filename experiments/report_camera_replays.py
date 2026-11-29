"""Report repeated camera replay timing, preserving pairing/accuracy limitations."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if not (a.input/'COMPLETED.json').exists():raise ValueError('Camera replay block incomplete')
    rows=json.loads((a.input/'summary.json').read_text());plan=json.loads((a.input/'plan.json').read_text());groups=defaultdict(list)
    for row in rows:groups[(row['job']['model']['name'],row['job']['mode'])].append(row)
    if len(rows)!=12 or len(groups)!=4 or any(len(v)!=3 for v in groups.values()):raise ValueError('Missing or duplicate replay cases')
    a.output.mkdir(parents=True,exist_ok=False);summary=[]
    for (model,mode),reps in sorted(groups.items()):
        if {r['job']['repetition'] for r in reps}!={0,1,2}:raise ValueError('Missing repetition')
        if any(r['input_frames']!=plan['source_frames'] or r['processed_frames']+r['dropped_frames']!=r['input_frames'] for r in reps):raise ValueError('Input accounting mismatch')
        p95=[r['summary']['service_ms']['p95'] for r in reps]
        summary.append(dict(model=model,mode=mode,repetitions=3,
            mean_service_ms=float(np.mean([r['summary']['service_ms']['mean'] for r in reps])),
            mean_run_p95_ms=float(np.mean(p95)),run_p95_range_ms=[min(p95),max(p95)],
            total_processed=sum(r['processed_frames'] for r in reps),total_dropped=sum(r['dropped_frames'] for r in reps),
            mean_named_rail_J_per_processed=float(np.mean([r['summary']['energy']['named_rail_sum_joules_per_frame'] for r in reps]))))
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');(a.output/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    lines=['# Repeated M364C camera replay timing','',
        f"Completed 12 fresh-process trials on the same {plan['source_frames']} retained pairs spanning {plan['source_span_s']:.3f} source seconds. Nine offline trials cover all three detector families, and three wall-clock YOLO trials replay the retained hardware-timestamp arrival intervals. These are unannotated replay measurements, not a live full-frame-rate or detection-accuracy test.",'',
        '| Model | Mode | Mean service ms | Mean run p95 ms | Run p95 range ms | Processed across 3 runs | Skipped arrivals | Host rail J/processed |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        lines.append(f"| {r['model']} | {r['mode']} | {r['mean_service_ms']:.2f} | {r['mean_run_p95_ms']:.2f} | {r['run_p95_range_ms'][0]:.2f}–{r['run_p95_range_ms'][1]:.2f} | {r['total_processed']} | {r['total_dropped']} | {r['mean_named_rail_J_per_processed']:.3f} |")
    lines+=['','p95 values are means/ranges of run-specific percentiles, not confidence intervals. Offline execution is shorter than source duration. Wall-clock runs include idle gaps in the sparse retained input timeline; energy per processed frame therefore includes that waiting. It is not directly comparable to maximum-throughput offline energy.','',
        'The capture retained 1,048 of 2,725 RGB frames through timestamp pairing within 50 ms; those earlier pairing exclusions are not detector drops. Applying the existing calibration does not verify registration or synchronized exposure. All three repetitions reuse one initially indoor scene, without human labels, independent weather/location coverage or a stable-p99 claim.','',
        'Named rail energy includes the shared host and C++ camera acquisition. Browser detector inference paused during this block and its previous running state was restored by the runner. No external meter cross-check was performed. The TensorRT backends use the previously gated fixed576 deployments; no new model fitting occurred.','',
        f"Full traces, stage costs, engine/input hashes, rail samples and logs: `{a.input}`."]
    (a.output/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
