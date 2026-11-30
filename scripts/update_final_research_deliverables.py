"""Update the dated research draft and decks from audited final summaries.

Run once after report_final_holdout. Existing animated GIF payloads are checked
byte-for-byte when the PowerPoint packages are saved.
"""
import json
from pathlib import Path
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[1]


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from pptx import Presentation
    from pptx.util import Inches,Pt
    from pptx.dml.color import RGBColor
    final=ROOT/'results/processed/final_holdout_20261129'
    rows=json.loads((final/'summary.json').read_text())
    protocol=json.loads((final/'FINAL_PROTOCOL.json').read_text())
    if not json.loads((final/'validation.json').read_text())['passed']:raise ValueError('Final integrity audit required')
    chosen=next(r for r in rows if r['policy']==protocol['probe']);fixed=next(r for r in rows if r['policy']==protocol['strongest_fixed'])
    delta=100*(chosen['metrics']['AP']-fixed['metrics']['AP']);cost=100*(chosen['mean_ms']/fixed['mean_ms']-1)
    out=ROOT/'docs/deliverables';figure=out/'figures_20261129/final_holdout.png'
    ordered=sorted(rows,key=lambda r:r['policy']);labels=[r['policy'] for r in ordered]
    fig,axes=plt.subplots(1,2,figsize=(11,4.2))
    for ax,values,title in [(axes[0],[100*r['metrics']['AP'] for r in ordered],'Seven-class COCO AP (%)'),(axes[1],[r['mean_ms'] for r in ordered],'Mean offline service (ms)')]:
        ax.barh(labels,values,color=['#0c8585' if r['policy']==protocol['probe'] else '#4b559b' for r in ordered]);ax.set_title(title);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('Frozen fresh holdout: 4,294 pairs, ten capture groups; one run per case',fontsize=12)
    fig.tight_layout();fig.savefig(figure,dpi=180);plt.close(fig)
    draft=out/'CONFERENCE_PAPER_DRAFT_20261129.md';text=draft.read_text()
    text=text.replace('experimental claims remain to be confirmed. New controller results and fresh\nholdout evaluation are pending.','experimental claims remain to be confirmed. The frozen six-case fresh holdout\nevaluation and integrity review are complete; this remains an unsubmitted draft.')
    text=text.replace('Current findings are developmental; a reserved group-disjoint holdout\nwill support confirmation after the method and protocol are frozen.',f'The frozen six-case evaluation on 4,294 fresh holdout pairs changes AP by {delta:+.3f}\npercentage points and mean service by {cost:+.2f}% for the validation-selected probe\ncandidate relative to fixed640. Single-seed training, ten conservative groups and\nsingle-run timing limit generalization.')
    text=text.replace('novel-controller contribution requires the additional validation, ablations and\nuntouched-data evaluation now planned; novelty and superiority are not assumed.','novel-controller contribution is not established by the completed validation,\nablations and fresh holdout block; novelty and general superiority are not assumed.')
    text=text.replace('Tests verify periodic behavior, empty-feedback recovery attempts, budget\ninfeasibility and the no-probing ablation. Effectiveness remains unmeasured.','Tests verify periodic behavior, empty-feedback recovery attempts, budget\ninfeasibility and the no-probing ablation. Development and frozen holdout outcomes\nare reported below; probe requests alone do not establish missed-target recovery.')
    start=text.index('The queued detector study compares')
    end=text.index('A separate 54-case',start)
    refinement=(ROOT/'results/processed/rgbt_refinement_20261129/REPORT.md').read_text()
    table=refinement[refinement.index('| Checkpoint'):refinement.index('\n\nThe original model')]
    development=(ROOT/'results/processed/reliability_development_20261129/REPORT.md').read_text()
    devtable=development[development.index('| Policy'):development.index('\n\nRelative')]
    replacement='### Bounded detector refinement\n\n'+table+'\n\nThe original model wins the frozen fixed640 validation-AP rule. Stock continuation\nand stride-four P2 both lower overall AP. These are exploratory seed42 arms, each\ncapped at 12 epochs or 45 minutes; this is not architecture-only causal evidence.\nOriginal costs come from controller development; refinement costs are separate\nexact-scoring runs. All three use the same validation inputs and native scorer.\n\n### Probing development controls\n\n'+devtable+'\n\nThe frozen rule selects probe period 16 using validation AP among p95≤25 ms\ncases, breaking ties by mean service. Development AP rises 0.748 points relative\nto fixed640, while mean service rises 24.42%. No-probe and seeded random controls\nremain reported. Random probabilities match the validation-selected action mix;\nthis is not measured cost matching. The existing online cost update can carry\ndetail-action use beyond requested probe frames through its fallback/dwell\nbehavior; requested-probe counts are not an action-frequency claim.\n\n### Actual resource contention\n\n'
    text=text[:start]+replacement+text[end:]
    final_report=(final/'REPORT.md').read_text()
    result_section=final_report[final_report.index('Six predeclared'):final_report.index('Remaining physical/external')]
    result_section=result_section.replace('## Paired capture-group uncertainty','### Paired capture-group uncertainty')
    text=text.replace('## Camera study and limits of current evidence','## Frozen fresh holdout evaluation\n\n'+result_section+'\n![Frozen holdout accuracy and offline service](figures_20261129/final_holdout.png)\n\n## Camera study and limits of current evidence')
    text=text.replace('Human-checked camera labels, diverse captures, complete published-baseline\ncomparisons and the reserved final holdout remain necessary for stronger claims.','Human-checked camera labels, diverse captures and complete published-baseline\ncomparisons remain necessary for stronger claims. The fresh holdout is now scored\nunder an immutable protocol; no additional method tuning follows these scores.')
    text=text.replace('The final manuscript should integrate completed resource, refinement and probing\nresults, then add the single frozen holdout evaluation. Instructor/venue\nrequirements, author details and final claim review precede submission.','Completed resource, refinement, controller and final holdout evidence is integrated\nhere. Physical capture/review, ApproxDet original case data (unavailable to the user),\ntrained published-policy assets and hardware reprofiling remain open. Instructor\ntemplate/page-limit/current-rubric/date clarification, venue/authorship, presenter,\nvideo and final submission decisions remain pending. No submission is authorized.\n\nPrimary research descriptions were rechecked November 29 against the linked\nAdaScale (MLSys 2019), ApproxDet (SenSys 2020), Chanakya (NeurIPS 2023) and\nRGBT-Tiny author/proceedings pages. Local controls are not faithful reproductions.')
    draft.write_text(text)
    review_blocks=[
        ('Detector refinement: retain the original', ['Fixed640 validation AP: original 15.511%; stock 15.286%; P2 6.458%.','Same 4,419 validation pairs; exact native-coordinate scoring.','Seed42 bounded refinement is exploratory; no architecture-only causal claim.','Checkpoint, four-channel stem, seven classes and strides verified.']),
        ('Probing development: gain costs more service', ['Eight cases; every case covers all 4,419 validation inputs.','Frozen selection: original detector, probe period 16; fixed640 reference.','Probe16 AP 16.259% vs fixed640 15.511%; mean service +24.42%.','No-probe and seeded validation-mix-random retained; no guaranteed cost match.']),
        ('Fresh holdout: frozen once before access', [f"4,294 pairs / ten groups / six cases; {protocol['probe']} on original detector.",f"Probe AP {100*chosen['metrics']['AP']:.3f}% vs validation-reference AP {100*fixed['metrics']['AP']:.3f}%.",f"AP delta {delta:+.3f} points; mean service change {cost:+.2f}%.",'Fixed480/640/960, no-probe and random controls preserved; no test-based selection.']),
        ('What remains outside software completion', ['Single training seed and one timing run/case; ten conservative capture groups.','Paired group bootstrap describes group-mix sensitivity, not broad robustness.','Camera staging, exposure/landmarks and human labels require physical review.','ApproxDet data unavailable; published assets/profiling and instructor/venue details pending.'])]
    for filename in ['EMCH585_PROGRESS_REVIEW_20261129.pptx','EMCH585_FINAL_PRESENTATION_20261129.pptx']:
        path=out/filename
        with ZipFile(path) as z:before={n:z.read(n) for n in z.namelist() if n.endswith('.gif')}
        prs=Presentation(path)
        replacements={
            'Queued research and conference paper direction':'Completed research and remaining requirements',
            'Effectiveness of the new probing controller (validation still running)':'General effectiveness of probing beyond this frozen evaluation',
            'Fresh RGBT-Tiny holdout (4,294 pairs) is still sealed\nIt is scored once, after the final protocol is frozen':'Fresh RGBT-Tiny holdout: 4,294 pairs scored once\nSix cases frozen before access; no further method tuning',
            '20,218 train / 4,419 validation / 4,294 reserved holdout':'20,218 train / 4,419 validation / 4,294 final holdout',
            '4,294 sealed holdout':'4,294 final holdout',
            'Running now':'Completed software',
            'Held back':'Frozen final evaluation',
            'Controller validation follows detector refinement; final holdout scoring follows a locked protocol.':'Eight development cases and six separate frozen holdout cases completed.',
            'one indoor view, no people':'one indoor view, unannotated',
            'Indoor, no people, no labels; separate day/night is not a transition':'One indoor pilot, no verified labels; varied captures remain pending',
            'Stock vs. P2 detector refinement (12 epochs or 45 min per arm)':'Stock/P2 exact scoring complete; original detector retained',
            'Probing controller validation with no-probe and random controls':'Eight development cases complete, including no-probe/random',
            'Then: freeze everything, score the sealed holdout once':'Six frozen holdout cases complete; hashes/counts audited',
            'Fresh RGBT-Tiny holdout (4,294 pairs) is still sealed':'Fresh RGBT-Tiny holdout: 4,294 pairs scored once',
            'It is scored once, after the final protocol is frozen':'Six cases frozen before access; no further method tuning',
            'Actual CPU/GPU contention: three families, two controls, three conditions, three repeats.':'Completed: 54 CPU/GPU contention cases across three families.',
            'Two detector refinements: stock/P2, each capped at 12 epochs or 45 minutes.':'Stock/P2 exact scoring complete; neither improves overall AP.',
            'Probing prototype':'Completed probing prototype',
            'Stock vs. P2 detector refinement (12 epochs or 45 min per arm)\nProbing controller validation with no-probe and random controls\nThen: freeze everything, score the sealed holdout once':'Original retained after stock/P2 exact scoring\nEight development cases and six frozen holdout cases\nFinal hashes, counts and paired group uncertainty audited',
        }
        for slide in prs.slides:
            for shape in slide.shapes:
                if not shape.has_text_frame:continue
                for paragraph in shape.text_frame.paragraphs:
                    value=paragraph.text
                    for old,new in replacements.items():value=value.replace(old,new)
                    if value!=paragraph.text:
                        if paragraph.runs:
                            paragraph.runs[0].text=value
                            for run in paragraph.runs[1:]:run.text=''
                        else:paragraph.text=value
        for slide in prs.slides:
            if not slide.has_notes_slide:
                continue
            notes=slide.notes_slide.notes_text_frame
            value=notes.text
            value=value.replace(
                'Separate what is running now from what needs new data or equipment. The fresh holdout stays sealed until the detector, controller, baselines and protocol are frozen; it is scored once.',
                'The software evaluations are complete: detector refinements, eight development controls, and six final cases frozen before holdout access. Camera staging, exposure/landmark checks and human labels remain open. No further method tuning follows the holdout.')
            value=value.replace(
                'If asked about the controller: it is a prototype under validation, and the fresh holdout is still sealed.',
                'The prototype gains validation AP but loses 1.314 pooled AP points on the frozen holdout versus fixed640, with 30.81% higher mean service. Preserve this negative result and the single-run limitations.')
            if value!=notes.text:
                notes.text=value
        # The old remaining-work slide is superseded by the audited result
        # slides appended below; retain its layout and replace its body.
        if 'PROGRESS' in filename:
            slide=prs.slides[14]
            for shape in slide.shapes:
                if shape.has_text_frame and 'Finish faithful published' in shape.text:
                    shape.text='Completed: stock/P2 comparison, eight controller development cases and frozen holdout.\nRemaining: original published assets/data and comparable profiling.\nPhysical: staged camera sessions, verified exposure/landmarks and human labels.\nInstructor template, venue/authorship, presenter/video and submission remain pending.'
        def add(title,body=None,picture=None):
            layout=min(prs.slide_layouts,key=lambda candidate:len(candidate.placeholders))
            slide=prs.slides.add_slide(layout);slide.background.fill.solid();slide.background.fill.fore_color.rgb=RGBColor(12,20,34)
            def box(y,height,value,size,color):
                tf=slide.shapes.add_textbox(Inches(.6),Inches(y),prs.slide_width-Inches(1.2),Inches(height)).text_frame;tf.word_wrap=True
                for i,line in enumerate(value.split('\n')):
                    p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.text=line;p.font.size=Pt(size);p.font.color.rgb=RGBColor(*color);p.space_after=Pt(16)
            box(.35,.8,title,29,(86,224,204))
            if body:box(1.5,5.3,'\n'.join(body),23,(230,236,246))
            if picture:slide.shapes.add_picture(str(picture),Inches(.6),Inches(1.6),width=prs.slide_width-Inches(1.2))
            box(7.0,.3,'Unsubmitted research review | github.com/JWhizard/Dynamic-Resolution-Control-for-Early-Fusion',10,(180,190,205))
            slide.notes_slide.notes_text_frame.text=(
                title+'\n'+('\n'.join(body) if body else
                'Compare the six preregistered policies on the same 4,294 pairs. Accuracy bars are pooled seven-class AP; service bars are single-run offline means. Probing did not retain its validation gain; no tuning follows holdout.'))
        for title,body in review_blocks:add(title,body)
        add('Frozen holdout: accuracy and service',picture=figure)
        if 'PROGRESS' in filename:
            add('Completed resource and camera evidence',['54 resource cases: GPU contention raises heavy-model service 28–33%.','25 ms budget infeasible for native M3FD decode; guarded control loses AP.','12 camera replays completed on the same 1,048 retained indoor pairs.','Camera evidence measures timing/energy; exposure, alignment and labels unverified.'])
        prs.save(path)
        with ZipFile(path) as z:after={n:z.read(n) for n in z.namelist() if n.endswith('.gif')}
        if sorted(before.values())!=sorted(after.values()):raise ValueError('Animated GIF payload changed')
        print('Updated',path,'slides',len(prs.slides),'GIFs preserved',len(before))


if __name__=='__main__':main()
