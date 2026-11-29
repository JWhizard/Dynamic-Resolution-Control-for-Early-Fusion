"""Describe completed prototype development tradeoffs without promoting them to test results."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if not (a.input/'COMPLETED.json').exists():raise ValueError('Development study incomplete')
    rows=json.loads((a.input/'summary.json').read_text());candidate=json.loads((a.input/'DEVELOPMENT_CANDIDATE.json').read_text());plan=json.loads((a.input/'plan.json').read_text())
    if hashlib.sha256((a.input/'plan.json').read_bytes()).hexdigest()!=candidate['plan_sha256']:raise ValueError('Candidate plan mismatch')
    if len(rows)!=8 or len({r['policy'] for r in rows})!=8 or candidate['holdout_evaluated']:raise ValueError('Unexpected development cases')
    selected=next(r for r in rows if r['policy']==candidate['policy']);fixed=max([r for r in rows if r['policy'].startswith('fixed:')],key=lambda r:r['metrics']['AP'])
    delta=dict(candidate=selected['policy'],strongest_fixed=fixed['policy'],detector=plan['chosen_detector']['name'],
        AP_delta_pp=100*(selected['metrics']['AP']-fixed['metrics']['AP']),
        pedestrian_recall_delta_pp=100*(selected['metrics']['person_recall50_conf25']-fixed['metrics']['person_recall50_conf25']),
        mean_service_change_pct=100*(selected['mean_ms']/fixed['mean_ms']-1),holdout_evaluated=False)
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'comparison.json').write_text(json.dumps(delta,indent=2)+'\n');(a.output/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
    (a.output/'DEVELOPMENT_CANDIDATE.json').write_text(json.dumps(candidate,indent=2)+'\n')
    lines=['# Probing controller development results','',
        f"All eight development cases completed with the validation-selected **{delta['detector']}** detector. The selected probing candidate is **{delta['candidate']}**; the strongest observed fixed reference is **{delta['strongest_fixed']}**. No fresh holdout was read or scored.",'',
        '| Policy | Seven-class AP % | Pedestrian AP % | Pedestrian recall % | Mean service ms | p95 ms | GPU J/frame | Unserved probes |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in sorted(rows,key=lambda x:x['policy']):
        lines.append(f"| {r['policy']} | {100*r['metrics']['AP']:.3f} | {100*r['metrics']['AP_per_class']['pedestrian']:.3f} | {100*r['metrics']['person_recall50_conf25']:.3f} | {r['mean_ms']:.2f} | {r['p95_ms']:.2f} | {r['J_per_frame']:.3f} | {r['unserved_probes']} |")
    lines+=['',f"Relative to the strongest fixed reference, the selected candidate changes AP by **{delta['AP_delta_pp']:+.3f} percentage points**, pedestrian recall by **{delta['pedestrian_recall_delta_pp']:+.3f} points**, and mean service by **{delta['mean_service_change_pct']:+.2f}%**. These are observed development tradeoffs, not evidence of a general or statistically established improvement.",'',
        'The detector is selected by fixed640 validation AP among the original checkpoint and two bounded refinement arms. Probe periods 4/8/16 are selected by validation AP among p95≤25 ms cases, with lower mean cost as a tie-break; if none is feasible, the fastest p95 is retained with infeasibility explicit. The random control uses the selected validation action probabilities, not a guaranteed measured cost match.','',
        'Service charges decode, current-frame novelty features, transfer, inference and policy updates. Ten warmups per action on a training frame and the profiling wall cost are separate. GPU-device NVML energy omits CPU energy. One run per policy provides no repeat-run uncertainty; this offline quiet-GPU block does not establish real-time drops or target-controller robustness under resource contention.','',
        'The prototype requests probes despite empty detection feedback, but the frequency of requests does not prove that those probes detect missed targets. The no-probe ablation and per-class scores are retained. Final source, detector, settings, comparisons and inference/arrival conditions must be reviewed and locked before the one-time fresh holdout evaluation. No automatic unlock occurred.','',
        f"Full per-frame decisions, predictions, costs, profiling and input/source hashes: `{a.input}`."]
    (a.output/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
