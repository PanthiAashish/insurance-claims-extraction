#!/usr/bin/env python3
"""Render a short video walkthrough from saved project evidence."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports" / "progress_report_3_demo.mp4"
SIZE = (1920, 1080)
BG = "#0b1220"
PANEL = "#121e32"
WHITE = "#f4f7fb"
MUTED = "#aab8cc"
TEAL = "#51d6c2"
GOLD = "#ffc66d"
FONT_PATH = "/System/Library/Fonts/Supplemental/Arial.ttf"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_PATH
    if bold:
        path = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
    return ImageFont.truetype(path, size)


def wrap(text: str, face: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    line = ""
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    for word in words:
        candidate = f"{line} {word}".strip()
        if probe.textbbox((0, 0), candidate, font=face)[2] <= max_width:
            line = candidate
        else:
            if line:
                lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines


def paragraph(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str,
              face: ImageFont.FreeTypeFont, fill: str, width: int,
              gap: int = 15) -> int:
    x, y = xy
    for line in wrap(text, face, width):
        draw.text((x, y), line, font=face, fill=fill)
        y += face.size + gap
    return y


def base_frame(section: str, index: int) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", SIZE, BG)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((72, 60, 365, 112), radius=20, fill="#17374a")
    draw.text((96, 70), section.upper(), font=font(24, True), fill=TEAL)
    draw.text((1790, 75), f"{index:02d} / 06", font=font(24), fill=MUTED)
    draw.line((72, 1010, 1848, 1010), fill="#29374a", width=2)
    draw.text((76, 1025), "INSURANCE CLAIMS EXTRACTION  •  PROGRESS REPORT 3",
              font=font(20, True), fill=MUTED)
    return image, draw


def heading(draw: ImageDraw.ImageDraw, title: str, subtitle: str | None = None) -> int:
    draw.text((92, 160), title, font=font(58, True), fill=WHITE)
    if subtitle:
        return paragraph(draw, (96, 240), subtitle, font(30), MUTED, 1630, 8)
    return 245


def main() -> None:
    data = json.loads((ROOT / "artifacts" / "dataset.json").read_text())
    outputs = json.loads((ROOT / "reports" / "qwen_v2" / "qwen_finetuned_results.json").read_text())
    metrics = json.loads((ROOT / "reports" / "qwen_v2" / "results.json").read_text())
    claim = data[0]["claim_text"]
    prediction = outputs["results"][0]["prediction"]
    gpt, base, adapted = metrics["results"]

    frames: list[Image.Image] = []
    im, d = base_frame("Project demo", 1)
    d.text((96, 235), "From claim story to structured data", font=font(70, True), fill=WHITE)
    paragraph(d, (100, 365), "A short walkthrough of the revised Qwen fine-tuning experiment.",
              font(38), MUTED, 1500, 14)
    d.rounded_rectangle((100, 540, 1815, 840), radius=28, fill=PANEL)
    d.text((145, 590), "Input narrative", font=font(30, True), fill=TEAL)
    d.text((145, 660), "↓  QLoRA-adapted Qwen  ↓", font=font(40, True), fill=WHITE)
    d.text((145, 750), "Structured JSON + scored evaluation", font=font(34), fill=GOLD)
    frames.append(im)

    im, d = base_frame("Workflow", 2)
    heading(d, "What changed in the second experiment", "A revised synthetic corpus targeted broader claim styles and missing or varied facts.")
    labels = [("1,000", "training examples"), ("200", "validation examples"),
              ("2 epochs", "QLoRA fine-tuning"), ("30", "benchmark claims")]
    for i, (number, label) in enumerate(labels):
        x = 100 + i * 435
        d.rounded_rectangle((x, 430, x + 390, 680), radius=24, fill=PANEL)
        d.text((x + 34, 472), number, font=font(56, True), fill=TEAL)
        d.text((x + 34, 570), label, font=font(28), fill=WHITE)
    paragraph(d, (112, 770), "Checkpoint selection used synthetic validation loss. The benchmark was used for final evaluation.", font(30), MUTED, 1600)
    frames.append(im)

    im, d = base_frame("Example", 3)
    heading(d, "1. A claim arrives as free text")
    d.rounded_rectangle((92, 300, 1824, 850), radius=24, fill=PANEL)
    excerpt = "“I’m Jennifer Garcia, and I’m writing because… I’m the owner on Policy POL-787532354, with property coverage for my home at 6650 Broadway in Georgetown… My daughter and I came back to broken flowerpots and spray paint on our fence.”"
    paragraph(d, (140, 365), excerpt, font(37), WHITE, 1610, 18)
    d.text((140, 735), "Example narrative from the project's frozen benchmark", font=font(25), fill=MUTED)
    frames.append(im)

    im, d = base_frame("Example", 4)
    heading(d, "2. The model returns JSON")
    d.rounded_rectangle((92, 290, 1824, 850), radius=24, fill="#101a2a")
    fields = [
        ("claim_id", prediction["header"]["claim_id"]),
        ("policyholder_name", prediction["policy_details"]["policyholder_name"]),
        ("incident_type", prediction["incident_description"]["incident_type"]),
        ("damage_amount", f"${prediction['incident_description']['estimated_damage_amount']:,}"),
    ]
    y = 355
    for key, value in fields:
        d.text((145, y), f'"{key}"', font=font(34), fill=TEAL)
        d.text((700, y), f'"{value}"', font=font(34), fill=GOLD)
        y += 104
    d.text((145, 790), "Actual saved output for the example shown", font=font(25), fill=MUTED)
    frames.append(im)

    im, d = base_frame("Results", 5)
    heading(d, "Observed field F1 on 30 claims", "Higher is better. The result is promising, but the benchmark is small.")
    rows = [("GPT-4o", gpt["field_f1"], GOLD), ("Base Qwen", base["field_f1"], MUTED),
            ("Adapted Qwen", adapted["field_f1"], TEAL)]
    y = 390
    for label, score, color in rows:
        d.text((115, y), label, font=font(32, True), fill=WHITE)
        d.rounded_rectangle((450, y + 2, 1450, y + 52), radius=20, fill="#26364b")
        d.rounded_rectangle((450, y + 2, 450 + int(1000 * score), y + 52), radius=20, fill=color)
        d.text((1510, y - 5), f"{score*100:.2f}%", font=font(34, True), fill=WHITE)
        y += 138
    d.text((115, 830), "Adapted Qwen: +1.92 points vs same-run base; 13.20 s per claim vs 7.74 s.",
           font=font(26), fill=MUTED)
    frames.append(im)

    im, d = base_frame("Next", 6)
    heading(d, "Next: check whether the gain holds", "The next evaluation should use claims that did not shape the training data.")
    next_steps = ["Review the new model’s remaining errors",
                  "Estimate uncertainty with paired claim-level resampling",
                  "Evaluate on a fresh, untouched claim set"]
    y = 390
    for i, item in enumerate(next_steps, 1):
        d.ellipse((120, y, 178, y + 58), fill=TEAL)
        d.text((140, y + 8), str(i), font=font(30, True), fill=BG)
        d.text((220, y + 4), item, font=font(31), fill=WHITE)
        y += 135
    d.text((120, 850), "Current result: encouraging evidence, not yet proof of generalization.",
           font=font(29, True), fill=GOLD)
    frames.append(im)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="progress3_demo_") as tmp:
        temp = Path(tmp)
        concat = temp / "frames.txt"
        with concat.open("w") as stream:
            for i, frame in enumerate(frames):
                path = temp / f"frame_{i:02d}.png"
                frame.save(path)
                stream.write(f"file '{path.as_posix()}'\n")
                stream.write("duration 5\n")
            stream.write(f"file '{(temp / f'frame_{len(frames)-1:02d}.png').as_posix()}'\n")
        subprocess.run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(concat),
            "-vf", "scale=1920:1080,fps=30,format=yuv420p",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20",
            "-movflags", "+faststart", str(OUTPUT),
        ], check=True)
    print(f"Created {OUTPUT} ({OUTPUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
