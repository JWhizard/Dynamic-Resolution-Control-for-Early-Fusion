"""Summarize completed, matched, fresh-process resource interventions."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if not (a.input/'COMPLETED.json').exists():raise ValueError('Study is incomplete')
    records=json.loads((a.input/'summary.json').read_text());plan=json.loads((a.input/'plan.json').read_text())
    def key(row):
        j=row['job'];return j['model']['name'],j['policy'],j['condition'],j['repetition']
    indexed={key(r):r for r in records}
    expected={(j['model']['name'],j['policy'],j['condition'],j['repetition']) for j in plan['jobs']}
    if len(indexed)!=54 or set(indexed)!=expected:raise ValueError('Missing or duplicate resource cases')
    a.output.mkdir(parents=True,exist_ok=False);summary=[];deltas=[]
    for model in sorted({k[0] for k in indexed}):
        for policy in ['fixed:576','guarded']:
            for condition in ['quiet','cpu','gpu']:
                rows=[indexed[model,policy,condition,r] for r in range(3)]
                phase=[row['phases']['1'] for row in rows];p95=[row['p95_ms'] for row in phase]
                summary.append(dict(model=model,policy=policy,condition=condition,n=3,
                    phase1_mean_ms=float(np.mean([r['mean_ms'] for r in phase])),phase1_p95_mean_ms=float(np.mean(p95)),
                    phase1_p95_min_ms=min(p95),phase1_p95_max_ms=max(p95),
                    phase1_AP_mean=float(np.mean([r['metrics']['AP'] for r in phase])),
                    phase1_over_budget_mean=float(np.mean([r['over_budget_fraction'] for r in phase])),
                    mean_profile_ms=float(np.mean([r['profile_ms'] for r in rows]))))
                if condition!='quiet':
                    paired=[(indexed[model,policy,condition,r]['phases']['1'],indexed[model,policy,'quiet',r]['phases']['1']) for r in range(3)]
                    differences=[x['p95_ms']-y['p95_ms'] for x,y in paired]
                    deltas.append(dict(model=model,policy=policy,condition=condition,
                        paired_p95_delta_mean_ms=float(np.mean(differences)),paired_p95_delta_range_ms=[min(differences),max(differences)],
                        paired_AP_delta_mean_pp=100*float(np.mean([x['metrics']['AP']-y['metrics']['AP'] for x,y in paired]))))
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');(a.output/'paired_deltas.json').write_text(json.dumps(deltas,indent=2)+'\n')
    (a.output/'validation.json').write_text(json.dumps(dict(expected_cases=54,completed_cases=len(records),fresh_process_repetitions=3,
        frames_per_case=len(plan['frames']),holdout_evaluated=False,paired_by='model,policy,repetition; same validation frames and phase boundaries'),indent=2)+'\n')
    lines=['# Actual CPU and GPU contention across detector families','',
        'All 54 predeclared cases completed: three frozen detector families, fixed576 and the existing guarded controller, quiet/CPU/GPU conditions, and three fresh-process repetitions. Inputs are the same M3FD validation pairs in every case. This is a labeled offline resource study, not continuous-video streaming or independent environment coverage.','',
        'Contention is active only in the middle frame third. CPU intervention uses two owned busy processes on inference cores; GPU intervention uses an owned 2048×2048 FP32 matrix workload on the same selected GPU. The requested GPU duty is approximately 90%; it is not a claim that the driver measured 90% utilization. Each worker is stopped by owned-process cleanup before the final quiet third.','',
        '| Model | Policy | Middle-third condition | Mean service ms | Mean run p95 ms | Run p95 range ms | AP % | Above 25 ms % |',
        '|---|---|---|---:|---:|---:|---:|---:|']
    for r in summary:
        lines.append(f"| {r['model']} | {r['policy']} | {r['condition']} | {r['phase1_mean_ms']:.2f} | {r['phase1_p95_mean_ms']:.2f} | {r['phase1_p95_min_ms']:.2f}–{r['phase1_p95_max_ms']:.2f} | {100*r['phase1_AP_mean']:.3f} | {100*r['phase1_over_budget_mean']:.1f} |")
    lines+=['','p95 entries are means and ranges of three run-specific percentiles, not pooled percentiles or confidence intervals. Paired deltas in `paired_deltas.json` compare matching repetition indices with the quiet control, using identical middle-third frames. The source image groups and frame counts are unchanged by repetition.','',
        'Service includes native PNG reading/decoding, transfer, inference and policy update. Initial profiling excludes PNG decoding, while subsequent controller feedback includes it; this is the existing local control contract. Profiling wall time and intervention setup are recorded separately. GPU energy in raw artifacts includes the owned GPU contender and its startup/cleanup, so it is not isolated detector energy. Source-pretrained checkpoints, action spaces and the 25 ms budget remain frozen.','',
        'These local controls do not reproduce ApproxDet or Chanakya. No broader robustness, stable-tail, novel-controller or camera accuracy claim follows from this block alone.','',
        f"Raw evidence: `{a.input}`. Frozen plan, intervention worker PIDs, phase telemetry, predictions, per-frame costs and job logs remain in that archive."]
    (a.output/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
