"""Render the final slides with a timed computer-voice narration on macOS."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DECK = ROOT / 'reports/final_presentation/Final Presentation.pdf'
SCRIPT = ROOT / 'reports/final_presentation/narration.md'
OUTPUT = ROOT / 'reports/final_presentation/Final Presentation.mp4'


def sections(text: str) -> list[str]:
    parts = re.split(r'^## Slide \d+\s*$', text, flags=re.MULTILINE)
    return [' '.join(part.split()) for part in parts[1:]]


def run(*args):
    env = dict(os.environ)
    env['SWIFT_MODULE_CACHE_PATH'] = '/private/tmp/claims-swift-module-cache'
    env['CLANG_MODULE_CACHE_PATH'] = '/private/tmp/claims-clang-module-cache'
    result = subprocess.run(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, env=env)
    if result.returncode:
        raise RuntimeError(f'{args[0]} failed: {result.stderr[-1200:]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--voice', default='Samantha')
    parser.add_argument('--rate', type=int, default=155)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Output video exists; preserve it and choose a new path.')
    narration = sections(SCRIPT.read_text())
    if len(narration) != 8 or any(not part for part in narration):
        raise ValueError('Expected eight nonempty narration sections.')
    with tempfile.TemporaryDirectory(prefix='claims-final-video-', dir='/private/tmp') as temp:
        work = Path(temp)
        run('swift', str(ROOT / 'scripts/render_pdf_pages.swift'), str(DECK), str(work))
        list_lines = []
        for index, words in enumerate(narration, 1):
            stem = f'slide-{index:02d}'
            (work / f'{stem}.txt').write_text(words)
            audio = work / f'{stem}.aiff'
            video = work / f'{stem}.mp4'
            run('say', '-v', args.voice, '-r', str(args.rate), '-f', str(work / f'{stem}.txt'),
                '-o', str(audio))
            probe = subprocess.run(
                ['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                 '-of', 'default=noprint_wrappers=1:nokey=1', str(audio)],
                capture_output=True, text=True, check=True)
            if not probe.stdout.strip() or float(probe.stdout.strip()) < 10:
                raise RuntimeError(f'{stem}: synthesized narration is missing or unexpectedly short')
            run('ffmpeg', '-y', '-loop', '1', '-framerate', '1', '-i', str(work / f'{stem}.png'),
                '-i', str(audio), '-filter_complex',
                '[0:v]scale=1280:720,format=yuv420p[v];[1:a]apad=pad_dur=1[a]',
                '-map', '[v]', '-map', '[a]', '-r', '10', '-c:v', 'libx264',
                '-preset', 'veryfast', '-crf', '22', '-c:a', 'aac', '-b:a', '128k',
                '-shortest', str(video))
            list_lines.append(f"file '{video}'")
            print(f'Built narration segment {index}/{len(narration)}', flush=True)
        (work / 'segments.txt').write_text('\n'.join(list_lines) + '\n')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        run('ffmpeg', '-y', '-f', 'concat', '-safe', '0', '-i', str(work / 'segments.txt'),
            '-c', 'copy', '-movflags', '+faststart', str(args.output))
    print(f'Saved {args.output}')


if __name__ == '__main__':
    main()
