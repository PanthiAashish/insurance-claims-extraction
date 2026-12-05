"""Create a five-slide browser deck and narration notes for Progress Report 4."""

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/progress_report_4_slides"


def esc(value):
    return html.escape(str(value))


def code(path, start, end):
    lines = (ROOT / path).read_text().splitlines()
    body = "\n".join(f"{i:>3}  {lines[i-1]}" for i in range(start, end + 1))
    return f'<div class="path">{esc(path)} · lines {start}–{end}</div><pre>{esc(body)}</pre>'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    claim = json.loads((ROOT / "artifacts/dataset.json").read_text())[1]
    reference = claim["ground_truth"]["insured_objects"][0]
    base = json.loads((ROOT / "reports/qwen_v2/qwen_results.json").read_text())["results"][1]["prediction"]["insured_objects"][0]
    adapted = json.loads((ROOT / "reports/qwen_v2/qwen_finetuned_results.json").read_text())["results"][1]["prediction"]["insured_objects"][0]
    assert (reference["make_model"], base["make_model"], adapted["make_model"]) == ("Townhouse", "Townhouse", None)

    slides = [
        ("Insurance claims extraction",
         '<p class="hero">What changed after Progress Report 3?</p><p class="lead">Aashish Panthi · Progress Report 4</p>'
         '<div class="flow"><span>Claim narrative</span><b>→</b><span>Qwen / GPT-4o</span><b>→</b><span>Structured JSON</span></div>'
         '<p class="bottom">This update: 30-claim error review and paired uncertainty analysis.</p>',
         "Introduce the research question: can synthetic-data fine-tuning improve Qwen's structured extraction? The previous report covered the second training run. This presentation focuses on the new analysis of its saved outputs."),

        ("One claim, one missed detail",
         '<div class="columns"><div><p class="label">Narrative excerpt · claim 2</p>'
         '<blockquote>“Their townhouse building at 2850 Main St. in Lexington … got hit.”</blockquote>'
         '<p class="small">Source: frozen 30-claim benchmark. Excerpt only.</p></div>'
         '<div><p class="label">insured_objects.0.make_model</p>'
         f'<div class="compare"><div>Reference <strong>{esc(reference["make_model"])}</strong></div>'
         f'<div>Base Qwen <strong>{esc(base["make_model"])}</strong></div>'
         '<div>Adapted Qwen <strong>null</strong></div></div>'
         '<p class="accent">The adapted response misses a detail stated in the narrative.</p></div></div>',
         "Show the source claim in artifacts/dataset.json if you want to demonstrate the full input. Then show the saved adapted response in reports/qwen_v2/qwen_finetuned_results.json. The townhouse example is claim 2, index 1. The model output is stored from the completed experiment; this video does not run live inference."),

        ("How the code scores that claim",
         '<div class="columns codecol"><div>' + code("scripts/extraction_utils.py", 61, 70) + '</div>'
         '<div>' + code("scripts/score_utils.py", 70, 81) + '</div></div>'
         '<p class="bottom">JSON/schema checks are separate from field F1. A missing value adds one false negative.</p>',
         "Point to validate_output, which parses and checks the raw response. Then point to score_example: predicted null versus reference Townhouse is a missed field and adds one false negative. Explain that a wrong value would add both a false positive and a false negative. Keep the code on screen for this part of the recording."),

        ("Error review across 30 claims",
         '<table><thead><tr><th>Mismatch</th><th>Base Qwen</th><th>Adapted Qwen</th></tr></thead>'
         '<tbody><tr><td>Wrong values</td><td>60</td><td>57</td></tr><tr><td>Missing values</td><td>19</td><td>14</td></tr>'
         '<tr><td>Extra values</td><td>19</td><td>10</td></tr><tr class="total"><td>Total</td><td>98</td><td>81</td></tr></tbody></table>'
         '<div class="twofacts"><p>Object IDs: <strong>16 → 8</strong> mismatches</p>'
         '<p>Object make/model: <strong>11 → 18</strong> mismatches</p></div>'
         '<p class="small">Complete per-field and per-claim tables: reports/qwen_v2/error_review.md</p>',
         "Open reports/qwen_v2/error_review.md and show the field table, then the 30 claim rows. Overall mismatches fell from 98 to 81. Object IDs improved, but make/model worsened. The adapted model still had no completely exact claim answers, compared with three for base Qwen."),

        ("The gain remains uncertain",
         '<p class="bigstat">+1.92 <span>F1 points</span></p>'
         '<p class="interval">95% paired bootstrap interval: <strong>−0.26 to +4.20 points</strong></p>'
         '<p class="explain">The interval crosses zero. These 30 claims do not establish a reliable gain.</p>'
         '<div class="next"><strong>Next:</strong> evaluate on at least 50 fresh claims that did not guide training-data design.</div>'
         '<p class="small">10,000 paired claim resamples · same claims for both Qwen models · seed 43</p>',
         "Show scripts/analyze_v2_pair.py and run python3 scripts/analyze_v2_pair.py in the terminal. Explain that both models use the same sampled claim indices. State the 1.92-point observed gain and the interval. The benchmark guided data design, so the next decisive step is a fresh independent evaluation. End on the repository URL: github.com/PanthiAashish/insurance-claims-extraction."),
    ]

    sections = []
    notes = ["# Progress Report 4 video guide", "", "Target length: 4–5 minutes. Use these five slides as the structure. Spend time in the editor and terminal on slides 2, 3, 4, and 5. These are saved outputs, not live model inference.", ""]
    for index, (title, body, speaker) in enumerate(slides, 1):
        sections.append(f'<section class="slide"><div class="eyebrow">PROGRESS REPORT 4</div><h1>{esc(title)}</h1>{body}<div class="page">{index} / 5</div><aside>{esc(speaker)}</aside></section>')
        notes += [f"## Slide {index}: {title}", "", speaker, ""]
    notes += ["## On-screen commands", "", "```bash", "python3 scripts/demo_saved_results.py --example", "python3 scripts/analyze_v2_pair.py", "```", "", "The first command shows a saved prediction's validation and score; the second prints the paired interval. Both make no model or API calls.", ""]
    css = """*{box-sizing:border-box}body{margin:0;background:#142b25;color:#183a30;font-family:Arial,Helvetica,sans-serif}.slide{display:none;width:1280px;height:720px;background:#f5f4ee;position:relative;padding:46px 68px;transform-origin:top left;overflow:hidden}.slide.active{display:block}.eyebrow{font-size:15px;letter-spacing:2px;color:#5e786b;margin-bottom:24px}h1{font-size:46px;line-height:1.1;margin:0 0 30px;letter-spacing:-1px}.hero{font-size:42px;line-height:1.2;margin:40px 0 12px}.lead{font-size:25px;color:#607568}.flow{display:flex;align-items:center;gap:23px;margin-top:70px;font-size:26px}.flow span{border-bottom:3px solid #2d8668;padding:12px 4px}.flow b{color:#2d8668}.bottom{position:absolute;bottom:70px;font-size:23px;max-width:1100px}.columns{display:grid;grid-template-columns:1fr 1fr;gap:50px}.label{color:#5e786b;font-size:20px;margin:15px 0 23px}blockquote{font-size:30px;line-height:1.4;margin:0;border-left:5px solid #2d8668;padding-left:22px}.compare{font-size:26px}.compare div{padding:13px 0;border-bottom:1px solid #bccbc2;display:flex;justify-content:space-between}.compare strong{color:#1f7055}.accent{color:#1f7055;font-size:22px;line-height:1.3;margin-top:28px}.small{font-size:17px;color:#5e786b;line-height:1.35}.codecol{grid-template-columns:1fr 1.2fr;gap:22px}.path{font-size:16px;color:#5e786b;margin:0 0 8px}pre{background:#17382e;color:#f3f6f0;padding:17px 19px;margin:0;white-space:pre-wrap;overflow:hidden;font:16px/1.45 Menlo,Consolas,monospace}.codecol pre{height:410px}.codecol + .bottom{font-size:20px}table{width:100%;border-collapse:collapse;font-size:25px;margin:24px 0 25px}th{text-align:left;font-size:19px;color:#5e786b;font-weight:400;padding:9px 14px}td{padding:16px 14px;border-top:1px solid #b9cabf}.total{font-weight:700;background:#dfeae0}.twofacts{display:flex;gap:75px;font-size:22px}.twofacts p{margin:5px 0 18px}.bigstat{font-size:103px;color:#1f7055;font-weight:700;margin:20px 0}.bigstat span{font-size:33px;color:#183a30}.interval{font-size:30px;margin:0 0 24px}.explain{font-size:27px;line-height:1.3;max-width:1100px}.next{margin-top:44px;font-size:25px;padding-top:22px;border-top:2px solid #b9cabf}.page{position:absolute;right:54px;bottom:28px;font-size:15px;color:#5e786b}aside{display:none}.show-notes aside{display:block;position:absolute;inset:0;background:#f5f4ee;padding:65px;font-size:28px;line-height:1.5;z-index:3}.help{position:fixed;bottom:7px;left:12px;color:#b6d3c0;font-size:12px}@media print{.slide,.slide.active{display:block;transform:none!important;page-break-after:always;break-after:page}.help,aside{display:none!important}@page{size:13.333in 7.5in;margin:0}}"""
    js = """let n=0,slides=[...document.querySelectorAll('.slide')];function size(){let s=Math.min(innerWidth/1280,innerHeight/720);for(let x of slides){x.style.transform=`scale(${s})`;x.style.marginLeft=`${Math.max(0,(innerWidth-1280*s)/2)}px`}}function show(i){n=Math.max(0,Math.min(4,i));slides.forEach((x,j)=>x.classList.toggle('active',j===n));location.hash=String(n+1)}addEventListener('resize',size);addEventListener('keydown',e=>{if(['ArrowRight','PageDown',' '].includes(e.key)){e.preventDefault();show(n+1)}if(['ArrowLeft','PageUp'].includes(e.key)){e.preventDefault();show(n-1)}if(e.key.toLowerCase()==='n')document.body.classList.toggle('show-notes');if(e.key.toLowerCase()==='f'){if(document.fullscreenElement)document.exitFullscreen();else document.documentElement.requestFullscreen()}});show(Math.max(0,Number(location.hash.slice(1))-1));size();"""
    page = f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Progress Report 4 slides</title><style>{css}</style></head><body>{"".join(sections)}<div class="help">← → slides · F full screen · N speaker notes</div><script>{js}</script></body></html>'
    (OUT / "slides.html").write_text(page)
    (OUT / "speaker_notes.md").write_text("\n".join(notes))
    print(f"Created {OUT / 'slides.html'} and speaker notes")


if __name__ == "__main__":
    main()
