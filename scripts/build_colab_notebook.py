"""Build the inspectable Colab source folder and matching notebook."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from claims_schema import PROTOCOL_ID

ROOT = Path(__file__).resolve().parent.parent
DESTINATION = ROOT / "notebooks/qwen_baseline_colab.ipynb"
BUNDLE_DIRECTORY = ROOT / "generated/colab_bundle"
MANIFEST_NAME = "colab_bundle_manifest.json"
REQUIRED_FILES = [
    "claims_schema.py", "extraction_utils.py", "score_utils.py",
    "baseline_gpt4o.py", "baseline_qwen.py", "run_eval.py",
    "requirements.txt", "requirements-gpu.txt", "artifacts/dataset.json",
]
GPT_RESULT = "artifacts/gpt4o_results.json"


def project_file(name):
    """Resolve canonical files while keeping cloud bundles self-contained."""
    if name.endswith('.py') and '/' not in name:
        return ROOT / 'scripts' / name
    if name == 'cloud_training/README.md':
        return ROOT / 'docs' / name
    return ROOT / name


def source_cell(source: str):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": source.splitlines(keepends=True)}


def markdown_cell(source: str):
    return {"cell_type": "markdown", "metadata": {},
            "source": source.splitlines(keepends=True)}


def make_bundle() -> dict:
    files = list(REQUIRED_FILES)
    gpt_path = ROOT / GPT_RESULT
    if gpt_path.exists() and json.loads(gpt_path.read_text())["metadata"]["status"] == "complete":
        files.append(GPT_RESULT)

    BUNDLE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    checksums = {}
    for name in files:
        payload = project_file(name).read_bytes()
        (BUNDLE_DIRECTORY / Path(name).name).write_bytes(payload)
        checksums[name] = hashlib.sha256(payload).hexdigest()
    manifest = {"protocol": PROTOCOL_ID, "files": checksums}
    manifest_bytes = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode()
    (BUNDLE_DIRECTORY / MANIFEST_NAME).write_bytes(manifest_bytes)
    return {"files": checksums, "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest()}


def main():
    bundle = make_bundle()
    checksums = bundle["files"]
    uploaded_names = {Path(name).name for name in checksums} | {MANIFEST_NAME}
    target_paths = {Path(name).name: name for name in checksums}
    setup_code = (
        "import hashlib, json, pathlib, platform\n"
        "import torch\n"
        "from google.colab import files\n"
        "if not torch.cuda.is_available():\n"
        "    raise RuntimeError('Select a Colab T4/A100 GPU runtime before running this notebook.')\n"
        "if platform.system() == 'Darwin':\n"
        "    raise RuntimeError('Run this notebook in Colab, not on the Mac.')\n"
        "print('GPU:', torch.cuda.get_device_name(0))\n"
        "print('Select all files inside the local colab_bundle folder when prompted.')\n"
        "uploaded = files.upload()\n"
        f"expected_uploads = {sorted(uploaded_names)!r}\n"
        "if set(uploaded) != set(expected_uploads):\n"
        "    raise ValueError(f'Expected these files: {expected_uploads}')\n"
        f"expected_checksums = {checksums!r}\n"
        f"if hashlib.sha256(uploaded[{MANIFEST_NAME!r}]).hexdigest() != {bundle['manifest_sha256']!r}:\n"
        "    raise ValueError('The uploaded manifest does not match this notebook.')\n"
        f"manifest = json.loads(uploaded[{MANIFEST_NAME!r}])\n"
        "if manifest.get('files') != expected_checksums:\n"
        "    raise ValueError('The manifest file list or checksums do not match.')\n"
        "workdir = pathlib.Path('/content/insurance_claims')\n"
        "workdir.mkdir(parents=True, exist_ok=True)\n"
        f"target_paths = {target_paths!r}\n"
        "for filename, relative_path in target_paths.items():\n"
        "    if hashlib.sha256(uploaded[filename]).hexdigest() != expected_checksums[relative_path]:\n"
        "        raise ValueError(f'Checksum mismatch: {filename}')\n"
        "    target = workdir / relative_path\n"
        "    target.parent.mkdir(parents=True, exist_ok=True)\n"
        "    target.write_bytes(uploaded[filename])\n"
        "print(f'Prepared {len(target_paths)} inspectable source/data files.')\n"
    )
    has_gpt = GPT_RESULT in checksums
    evaluate_command = ["run_eval.py"] + ([] if has_gpt else ["--allow-partial"])
    evaluate_source = (
        "import subprocess, sys\n"
        f"subprocess.run([sys.executable] + {evaluate_command!r}, cwd=str(workdir), check=True)\n"
    )
    cells = [
        markdown_cell(
            "# Qwen2.5-7B insurance claims baseline\n\n"
            "In Colab, select **Runtime → Change runtime type → T4 GPU** (or A100), "
            "then **Runtime → Run all**. When prompted, open the local colab_bundle "
            "folder and select all its files together. The folder contains readable "
            "Python source, requirements, the frozen dataset, completed model results, "
            "and a checksum manifest. The notebook verifies every file before running.\n\n"
            + ("The completed GPT-4o results are included for a full comparison.\n"
               if has_gpt else "GPT-4o results were unavailable; this comparison is partial.\n")
        ),
        source_cell(setup_code),
        source_cell(
            "import subprocess, sys\n"
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', "
            "'-r', str(workdir / 'requirements-gpu.txt')], check=True)\n"
        ),
        source_cell(
            "subprocess.run([sys.executable, '-u', 'baseline_qwen.py'], "
            "cwd=str(workdir), check=True)\n"
        ),
        source_cell(evaluate_source),
        source_cell(
            "from google.colab import files\n"
            "files.download(str(workdir / 'artifacts/qwen_results.json'))\n"
            "files.download(str(workdir / 'artifacts/results.json'))\n"
        ),
    ]
    notebook = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "bundle_manifest_sha256": bundle["manifest_sha256"],
        },
        "nbformat": 4, "nbformat_minor": 5,
    }
    DESTINATION.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n")
    print(f"Built {DESTINATION.name} and the inspectable {BUNDLE_DIRECTORY.name}/ folder")


if __name__ == "__main__":
    main()
