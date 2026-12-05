"""Build self-contained browser slides and a matching recording script."""

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/progress_report_3_slides'


def code(path, first, last):
    lines = (ROOT / path).read_text().splitlines()
    return (f'<div class="file">{html.escape(path)} · lines {first}–{last}</div>'
            '<pre><code>' + html.escape('\n'.join(lines[first - 1:last])) + '</code></pre>')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((ROOT / 'reports/qwen_v2/results.json').read_text())['results']
    prediction = json.loads((ROOT / 'reports/qwen_v2/qwen_finetuned_results.json').read_text())['results'][0]['prediction']
    subset = {'header': {'claim_id': prediction['header']['claim_id']},
              'policy_details': {'policyholder_name': prediction['policy_details']['policyholder_name']},
              'incident_description': {key: prediction['incident_description'][key]
                                       for key in ['incident_type', 'estimated_damage_amount']}}
    rows = ''.join(f'<tr><td>{name}</td><td>{m["field_f1"]:.2%}</td><td>{m["schema_validity"]:.2%}</td><td>{m["avg_latency_s"]:.2f} s</td></tr>'
                   for name, m in zip(['GPT-4o', 'Base Qwen', 'Revised QLoRA Qwen'], metrics))
    slides = []

    def add(title, body, note, cue, source=''):
        slides.append({'title': title, 'body': body, 'note': note, 'cue': cue, 'source': source})

    add('Insurance claims extraction',
        '<p class="lead">Progress Report 3<br>Weeks 8 and 9</p><p class="byline">Aashish Panthi<br>Instructor: Ning Zhang</p><p class="closing">Revised training data and a second QLoRA experiment</p>',
        'Hi, I’m Aashish Panthi. This is my progress update for Weeks 8 and 9 of my insurance claims extraction project. I’m comparing GPT-4o with Qwen2.5-7B-Instruct, both before and after fine-tuning. In this demo, I’ll explain what changed in my second experiment, show the relevant code and a saved prediction, and then compare the results.',
        'Keep slide 1 visible. Introduce the project and the purpose of this update.')

    add('The extraction task',
        '<div class="columns"><div><p class="lead small">Claim narratives contain facts in many formats.</p><p>The model returns JSON containing claim details, policy information, insured objects, and incident details.</p><p class="accent">Every model uses the same schema and extraction prompt.</p></div><div>'
        + code('scripts/claims_schema.py', 65, 73) + '</div></div>',
        'The input is an unstructured insurance narrative, such as an email or phone transcript. The output is JSON with a fixed structure. Here, the InsuranceClaim class defines the main sections. Pydantic checks whether model outputs follow this structure. I use the same schema and extraction prompt across the model conditions. Schema compliance measures whether the response follows the contract, while field F1 measures whether the extracted values match the references.',
        'Show slide 2, then switch to the editor. Open scripts/claims_schema.py at lines 65–73. Point to InsuranceClaim and CLAIM_SCHEMA. Return to slide 3.',
        'scripts/claims_schema.py:65–73')

    add('Revised synthetic training data',
        '<div class="statline"><span><strong>1,000</strong> training examples</span><span><strong>200</strong> validation examples</span></div>'
        + code('scripts/generate_training_data_v2.py', 212, 218)
        + '<p>Facts come first. The generator renders narratives and checks the labels against the schema.</p><p class="accent">Validation uses different document layouts. Some sentence templates remain shared.</p>',
        'My first adapter scored below base Qwen, so I reviewed its errors before changing the data. It often omitted dates, names, and property details. I then created a revised corpus with one thousand training examples and two hundred validation examples. This code creates structured facts first, renders them into a narrative, and validates the labels. I added more date formats, ownership language, and missing-information cases. Validation uses different document layouts, although it still shares some vocabulary and sentence templates with training. I also checked for exact overlap with the benchmark.',
        'Show slide 3, then open scripts/generate_training_data_v2.py. Show generate() at line 204 and focus on lines 212–218. Explain make_facts(), render(), and schema_errors(). Optionally show training_data_v2/README.md. Return to slide 4.',
        'scripts/generate_training_data_v2.py:204–227; training_data_v2/README.md; reports/qwen1000/error_review.md')

    add('QLoRA training code',
        '<div class="columns"><div>' + code('scripts/train_qwen.py', 146, 155)
        + '</div><div><p class="lead small">Two epochs<br>250 optimizer steps</p><p>RTX 6000 Ada GPU<br>Learning rate: 0.0001<br>Selected checkpoint: 75</p><p class="accent">Checkpoint selection uses synthetic validation loss.</p></div></div>',
        'For the second run, I kept the existing QLoRA training approach. This block loads the base model in four-bit NF4 format and attaches trainable LoRA adapters. The adapter rank is sixteen. In encode_example, prompt tokens receive a label of minus one hundred, which excludes them from the training loss. The model learns from the assistant’s JSON completion. The full run completed two epochs and two hundred fifty optimizer steps on an RTX 6000 Ada. The trainer selected checkpoint seventy-five using synthetic validation loss. Benchmark scores did not select the checkpoint.',
        'Show slide 4. In scripts/train_qwen.py show lines 146–155, then encode_example() at lines 44–63, especially labels at line 62. Finally show metric_for_best_model at line 179. Do not launch training. Return to slide 5.',
        'scripts/train_qwen.py:44–63,146–155,179; reports/qwen_v2/training_summary.json')

    add('A saved extraction example',
        '<div class="columns"><div><div class="file">Benchmark claim CLM-424063 · abridged facts</div><p class="lead small">Jennifer Garcia reports property damage.</p><p>The narrative gives claim ID CLM-424063 and describes intentional damage.</p><p>The contractor estimates repairs at <strong>$5,834</strong>.</p><p class="muted">This is a summary of the narrative.</p></div><div><div class="file">Selected fields from the actual saved prediction</div><pre><code>'
        + html.escape(json.dumps(subset, indent=2)) + '</code></pre></div></div>',
        'Here is an example from the frozen benchmark. Jennifer Garcia reports property damage, and the narrative gives a contractor’s repair estimate of five thousand eight hundred thirty-four dollars. These selected fields come from the revised adapter’s saved prediction. The model extracted the claim identifier, policyholder name, incident category, and repair amount shown here. I’m displaying a completed run’s saved response. This one example illustrates the output format, but I use all thirty claims to measure performance.',
        'Show slide 5. Open artifacts/dataset.json and search for CLM-424063. Point to the narrative and the $5,834 estimate. Then open reports/qwen_v2/qwen_finetuned_results.json, search for the same ID, and show the prediction object. Use the editor’s JSON formatting if needed. Return to slide 6.',
        'artifacts/dataset.json, claim index 0; reports/qwen_v2/qwen_finetuned_results.json, result index 0')

    add('Results on the 30-claim benchmark',
        '<table><thead><tr><th>Model</th><th>Field F1</th><th>Schema compliance</th><th>Mean latency</th></tr></thead><tbody>'
        + rows + '</tbody></table><p class="takeaway">Revised Qwen gains <strong>1.92 percentage points</strong> over the base rerun.</p><p>Adapted inference takes about <strong>1.71×</strong> as long. GPT-4o retains the highest observed F1.</p><p class="muted">Stored GPT-4o baseline. Qwen base and adapter share the new GPU run. API and local timing scopes differ.</p>',
        'Across the thirty claims, GPT-4o achieved ninety-one point nine one percent field F1. Base Qwen scored eighty-four point three nine percent, and the revised adapter scored eighty-six point three one percent. That is a gain of one point nine two percentage points over the base rerun. Schema compliance rose from ninety percent to ninety-six point six seven percent. However, average latency increased from seven point seven four seconds to thirteen point two zero seconds per claim. So the revised adapter improved the observed extraction score, but it remained slower and below GPT-4o.',
        'Keep slide 6 visible while explaining the table. Compare base and adapted Qwen first, then mention GPT-4o. Return to the table after the terminal demo if useful.',
        'reports/qwen_v2/results.json; reports/qwen_v2/README.md')

    add('Evaluation code and terminal demo',
        code('scripts/run_eval.py', 65, 73)
        + '<div class="file">Run from the project root</div><pre class="command"><code>python3 scripts/demo_saved_results.py</code></pre>'
        + '<p>Recomputes scores from saved raw responses. Uses recorded inference times. No GPU or API call.</p>',
        'The evaluator validates the raw model responses again, compares predictions with the reference answers, and aggregates the field scores. It also estimates F1 intervals with bootstrap resampling. I can reproduce the results locally using this command. The helper calls the existing evaluator and prints the three-model comparison. It does not run either language model or make API calls. The latency values come from the original inference runs, rather than the time this command takes to finish.',
        'Show slide 7. Open scripts/run_eval.py at lines 65–73 and point to validate_output(), score_example(), aggregate(), and bootstrap_ci(). Switch to a terminal in the project root. Run python3 scripts/demo_saved_results.py. Let the table remain visible while you finish this narration. Return to slide 8.',
        'scripts/run_eval.py:65–73; scripts/demo_saved_results.py')

    add('Challenges and limits',
        '<div class="columns"><div><h2>Execution</h2><p>Cloud GPU availability changed the hardware choice.</p><p>The first fine-tuning attempt lost accuracy despite better schema compliance.</p></div><div><h2>Interpretation</h2><p>Only 30 benchmark claims.</p><p>Benchmark errors informed the revised data design.</p><p>No paired uncertainty test yet for the 1.92-point gain.</p></div></div><p class="closing">The improvement needs confirmation on fresh evaluation claims.</p>',
        'GPU availability was one practical challenge, so the completed second run used an RTX 6000 Ada. The larger challenge is interpreting a modest gain on only thirty claims. I inspected benchmark errors to guide the revised data design, so this benchmark now serves as a development comparison. The new data did not exactly copy benchmark examples, but that does not make the evaluation fully independent. I also have not yet run a paired uncertainty analysis for the score difference. These limits prevent a strong claim about generalization.',
        'Keep slide 8 visible. Explain why fresh evaluation data matters. There is no need to show a cloud dashboard or reconnect to the GPU.',
        'reports/qwen_v2/README.md; reports/qwen1000/error_review.md')

    add('Next stage',
        '<ol><li>Review the revised adapter’s remaining field errors.</li><li>Estimate uncertainty in the gain with paired resampling.</li><li>Evaluate on fresh claims that did not guide the data design.</li><li>Use those results to decide whether another data revision helps.</li></ol>'
        + '<p class="closing">Current finding: higher observed field F1, with slower inference and a remaining gap to GPT-4o.</p>',
        'My next steps are to review the revised model’s remaining errors, especially object details and identifiers, and run a paired bootstrap comparison. I also plan to obtain or build a fresh evaluation set that did not influence the training-data design. Those results will guide whether another data revision is worthwhile. At this stage, I have a completed second experiment and reproducible outputs showing a modest observed F1 gain, along with a clear latency tradeoff. Thank you.',
        'Finish on slide 9. Keep completed results separate from planned work.',
        'Progress Report 3.md, plans for the next stage')

    # End the recording with live rescoring and the terminal table.
    evaluation = slides.pop(6)
    slides.append(evaluation)
    slides[6]['cue'] = 'Keep slide 7 visible. Explain why fresh evaluation data matters.'
    slides[7]['cue'] = 'Show slide 8 and explain the next stage. Then move to slide 9 for the final terminal demonstration.'
    slides[8]['cue'] = 'Show slide 9. Open scripts/run_eval.py at lines 65–73 and point to validate_output(), score_example(), aggregate(), and bootstrap_ci(). Run python3 scripts/demo_saved_results.py in the terminal. End the recording with the comparison table visible.'
    slides[4]['cue'] += ' Run python3 scripts/demo_saved_results.py --example in the terminal to display and validate the saved prediction, then return to slide 6.'
    slides[4]['note'] += ' I can run the example command to parse this saved response, check it against the schema, and score it against the reference. This performs validation and scoring locally without generating a new model response.'
    slides[8]['note'] += ' That completes the demo. The final table reproduces the recorded comparison, including the modest observed accuracy gain and slower adapted inference.'
    sections = []
    for index, slide in enumerate(slides, 1):
        sections.append(f'<section class="slide" aria-label="Slide {index}"><div class="eyebrow">PROGRESS REPORT 3</div><h1>{html.escape(slide["title"])}</h1><div class="content">{slide["body"]}</div><span class="page">{index:02d} / {len(slides):02d}</span><aside class="notes"><h2>What to show</h2><p>{html.escape(slide["cue"])}</p><h2>What to say</h2><p>{html.escape(slide["note"])}</p></aside></section>')
    css = '''*{box-sizing:border-box}body{margin:0;background:#101614;color:#17382f;font-family:Arial,Helvetica,sans-serif} .slide{display:none;background:#f4f3ed;width:1280px;height:720px;padding:46px 68px;position:relative;overflow:hidden;transform-origin:top left}.slide.active{display:block}.eyebrow{font-size:15px;letter-spacing:2px;color:#61756b;margin-bottom:20px}h1{font-size:43px;line-height:1.12;margin:0 0 32px;max-width:1120px;font-weight:700;letter-spacing:-1px}h2{font-size:25px;margin:0 0 22px}p{font-size:23px;line-height:1.45;margin:0 0 22px}.lead{font-size:38px;line-height:1.35}.lead.small{font-size:28px}.byline{margin-top:35px;color:#61756b}.closing{font-size:26px;border-top:2px solid #b9c8bd;padding-top:22px;margin-top:26px}.columns{display:grid;grid-template-columns:1fr 1.2fr;gap:44px;align-items:start}.accent{color:#26765e}.muted{font-size:17px;color:#61756b}.file{font-size:15px;color:#61756b;margin:0 0 10px}pre{margin:0 0 22px;padding:22px 24px;background:#15382e;color:#f2f5ed;white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.48;font-size:19px;tab-size:4}code{font-family:Menlo,Consolas,monospace}.columns pre{font-size:16px;line-height:1.5} .statline{display:flex;gap:80px;font-size:22px;margin-bottom:24px}.statline strong{font-size:38px;color:#26765e;margin-right:12px}table{width:100%;border-collapse:collapse;margin:40px 0 32px;font-size:24px}th{text-align:left;font-size:17px;color:#61756b;font-weight:400;padding:0 16px 18px}td{padding:24px 16px;border-top:1px solid #b9c8bd}tbody tr:last-child{background:#e1e9df;color:#154d38;font-weight:700}.takeaway{font-size:28px}.slide:nth-child(6) table{margin:24px 0}.slide:nth-child(6) td{padding:20px 16px}.slide:nth-child(6) p{margin-bottom:16px}.slide:nth-child(9) pre{font-size:17px;line-height:1.4;padding:16px 22px;margin-bottom:16px}.slide:nth-child(9) p{font-size:20px}.page{position:absolute;bottom:25px;right:46px;color:#61756b;font-size:14px}ol{padding-left:32px;font-size:28px;line-height:1.45}li{padding-left:10px;margin-bottom:22px}.notes{display:none}.notes p{font-size:19px}.show-notes .notes{display:block;position:absolute;inset:0;padding:40px 65px;background:#f4f3ed;z-index:3;overflow:auto}.show-notes .notes h2{margin-bottom:10px}.help{position:fixed;bottom:5px;left:12px;font-size:12px;color:#9aa99f;z-index:5}body.full .help{display:none}a{color:inherit} @media print{body{background:white}.slide,.slide.active{display:block;transform:none!important;page-break-after:always;break-after:page;width:1280px;height:720px}.help,.notes{display:none!important}@page{size:13.333in 7.5in;margin:0}}'''
    js = '''let current=0;const slides=[...document.querySelectorAll('.slide')];function size(){const scale=Math.min(innerWidth/1280,innerHeight/720);slides.forEach(s=>{s.style.transform=`scale(${scale})`;s.style.marginLeft=`${Math.max(0,(innerWidth-1280*scale)/2)}px`;});}function show(n){current=Math.max(0,Math.min(slides.length-1,n));slides.forEach((s,i)=>{s.classList.toggle('active',i===current);s.setAttribute('aria-hidden',i!==current);});location.hash=String(current+1);document.title=`Slide ${current+1} — Progress Report 3`;}addEventListener('resize',size);addEventListener('keydown',e=>{if(['ArrowRight','PageDown',' '].includes(e.key)){e.preventDefault();show(current+1)}else if(['ArrowLeft','PageUp'].includes(e.key)){e.preventDefault();show(current-1)}else if(e.key==='Home'){show(0)}else if(e.key==='End'){show(slides.length-1)}else if(e.key.toLowerCase()==='n'){document.body.classList.toggle('show-notes')}else if(e.key.toLowerCase()==='f'){if(document.fullscreenElement){document.exitFullscreen()}else{document.documentElement.requestFullscreen().catch(()=>{})}}});document.addEventListener('fullscreenchange',()=>document.body.classList.toggle('full',!!document.fullscreenElement));const start=Number(location.hash.slice(1));show(Number.isInteger(start)&&start>0?start-1:0);size();'''
    deck = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Progress Report 3</title><style>' + css + '</style></head><body>' + ''.join(sections) + '<div class="help">← → Slides &nbsp; F Full screen &nbsp; N Script (hide before recording)</div><script>' + js + '</script></body></html>'
    (OUT / 'slides.html').write_text(deck)
    script = ['# Progress Report 3: Demo script',
              '\nAim for about 6–8 minutes, including the editor and terminal walkthrough. Read the “Say” paragraphs naturally. The “Show” directions are cues, not narration.',
              '\n## Before recording',
              '\n1. Open `slides.html` in Chrome, Edge, or Safari. Use the arrow keys to navigate and F for full screen. N displays the script over the slide, so keep it off while recording. You can also print the slides to PDF from the browser.',
              '2. Open the project in your editor. Use a readable font size, around 20–24 px. Open the files listed below in tabs and fold unrelated code.',
              '3. Open a terminal in `/Users/aashishpanthi/Desktop/insurance-claims-extraction` and run `python3 scripts/demo_saved_results.py` once to check it. This read-only command recomputes scores from saved responses. It makes no model or API calls and does not change result files. Dependencies are already available in the checked local Python environment.',
              '4. Record the slides, editor, and terminal. Keep this script on another screen or device. The completed experiment does not require starting a cloud GPU.',
              '\n## Screen sequence',
              '\nSlides 1–2 → schema code → slide 3 → data generator → slide 4 → training code → slide 5 → claim, saved prediction, and live validation → slide 6 → slide 7 challenges → slide 8 next stage → slide 9 evaluator code → terminal comparison table at the end.',
              '\nUse these approximate times as pacing guidance, not a requirement.']
    times = ['0:00–0:25', '0:25–1:05', '1:05–1:55', '1:55–2:55', '2:55–3:50', '3:50–4:35', '4:35–5:30', '5:30–6:15', '6:15–6:50']
    for index, (slide, timing) in enumerate(zip(slides, times), 1):
        script.extend([f'\n## Slide {index}: {slide["title"]} ({timing})',
                       f'\n**Show:** {slide["cue"]}', f'\n**Say:**\n\n{slide["note"]}'])
        if slide['source']:
            script.append(f'\n**Source:** `{slide["source"]}`')
    script.extend(['\n## Example validation command (during slide 5)', '\n```bash\npython3 scripts/demo_saved_results.py --example\n```', '\nThis executes parsing, schema validation, and single-claim scoring on a saved response. It does not run model inference.', '\n## Final table command (end of recording)', '\n```bash\npython3 scripts/demo_saved_results.py\n```',
                   '\nExpected table:', '\n```text\nModel                   Claims    Field F1     Schema    Mean time\nGPT-4o                      30     91.91%   100.00%       3.95s\nBase Qwen                   30     84.39%    90.00%       7.74s\nRevised QLoRA Qwen          30     86.31%    96.67%      13.20s\n```',
                   '\nIf the instructor requires live model inference, this walkthrough only demonstrates saved predictions and live rescoring. Running the Qwen model itself requires a configured CUDA GPU.'])
    (OUT / 'narration_script.md').write_text('\n'.join(script) + '\n')
    (OUT / 'narration_script.txt').write_text('\n'.join(script) + '\n')
    print(f'Created {len(slides)} slides and matching scripts in {OUT}')


if __name__ == '__main__':
    main()
