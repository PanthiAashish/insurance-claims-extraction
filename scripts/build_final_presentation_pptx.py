"""Package the verified slide PDF as a PowerPoint with clickable source links.

The slide visuals come from the PDF, keeping the PDF and PowerPoint in sync.
Links on the code slides are native PowerPoint hyperlinks.
"""

from __future__ import annotations

import html
import os
import struct
import subprocess
import tempfile
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PRESENTATION_DIR = ROOT / "reports" / "final_presentation"
PDF = PRESENTATION_DIR / "Final Presentation.pdf"
PPTX = PRESENTATION_DIR / "Final Presentation.pptx"
GITHUB = "https://github.com/PanthiAashish/insurance-claims-extraction/blob/main/"
W, H = 12192000, 6858000

# Rectangles cover the visible source labels in the 908 x 510 slide preview.
LINKS = {
    1: [("Project repository", "https://github.com/PanthiAashish/insurance-claims-extraction", (45, 440, 650, 35))],
    4: [("Training code", GITHUB + "scripts/train_qwen.py", (50, 375, 730, 55))],
    5: [("Evaluation code", GITHUB + "scripts/run_eval.py", (50, 355, 760, 60))],
    6: [
        ("Scoring code", GITHUB + "scripts/score_utils.py", (48, 456, 115, 26)),
        ("Base Qwen results", GITHUB + "reports/final_eval/qwen_results.json", (165, 456, 108, 26)),
        ("Adapted Qwen results", GITHUB + "reports/final_eval/qwen_finetuned_results.json", (275, 456, 145, 26)),
    ],
    10: [("Project repository", "https://github.com/PanthiAashish/insurance-claims-extraction", (15, 440, 660, 35))],
}


def esc(value: str) -> str:
    return html.escape(value, quote=True)


def rels(items: list[tuple[str, str, str, bool]]) -> str:
    body = "".join(
        f'<Relationship Id="{rid}" Type="{typ}" Target="{esc(target)}"'
        + (' TargetMode="External"' if external else "") + "/>"
        for rid, typ, target, external in items
    )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + body + "</Relationships>"
    )


def group_base() -> str:
    return (
        '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/>'
        '<a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
    )


def slide_xml(index: int) -> str:
    overlays = []
    for shape_id, (label, _, (x, y, w, h)) in enumerate(LINKS.get(index, []), start=3):
        rid = f"rId{shape_id}"
        overlays.append(
            f'<p:sp><p:nvSpPr><p:cNvPr id="{shape_id}" name="{esc(label)}" '
            f'descr="Open {esc(label)} on GitHub"><a:hlinkClick r:id="{rid}"/></p:cNvPr>'
            '<p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr>'
            f'<a:xfrm><a:off x="{round(x * W / 908)}" y="{round(y * H / 510)}"/>'
            f'<a:ext cx="{round(w * W / 908)}" cy="{round(h * H / 510)}"/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/><a:ln><a:noFill/></a:ln>'
            '</p:spPr><p:txBody><a:bodyPr/><a:lstStyle/><a:p/></p:txBody></p:sp>'
        )
    image = (
        '<p:pic><p:nvPicPr><p:cNvPr id="2" name="Slide image"/>'
        '<p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
        '<p:blipFill><a:blip r:embed="rId2"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
        '<p:spPr><a:xfrm><a:off x="0" y="0"/>'
        f'<a:ext cx="{W}" cy="{H}"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>'
    )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        '<p:cSld><p:spTree>' + group_base() + image + "".join(overlays)
        + '</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>'
    )


def slide_rels(index: int) -> str:
    slide = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/"
    items = [
        ("rId1", slide + "slideLayout", "../slideLayouts/slideLayout1.xml", False),
        ("rId2", slide + "image", f"../media/slide-{index:02d}.png", False),
    ]
    items.extend(
        (f"rId{n}", slide + "hyperlink", url, True)
        for n, (_, url, _) in enumerate(LINKS.get(index, []), start=3)
    )
    return rels(items)


def build() -> None:
    with tempfile.TemporaryDirectory(prefix="claims-pptx-", dir="/private/tmp") as tmp:
        image_dir = Path(tmp) / "slides"
        cache_dir = Path(tmp) / "swift-cache"
        cache_dir.mkdir()
        render_env = os.environ.copy()
        render_env["SWIFT_MODULE_CACHE_PATH"] = str(cache_dir)
        render_env["CLANG_MODULE_CACHE_PATH"] = str(cache_dir)
        render = subprocess.run(
            ["swift", str(ROOT / "scripts" / "render_pdf_pages.swift"), str(PDF), str(image_dir)],
            cwd=ROOT, capture_output=True, text=True, env=render_env,
        )
        if render.returncode:
            raise RuntimeError(render.stderr or render.stdout)
        images = sorted(image_dir.glob("slide-*.png"))
        if len(images) != 10:
            raise ValueError(f"Expected 10 slides; found {len(images)}")
        for image in images:
            data = image.read_bytes()
            if data[:8] != b"\x89PNG\r\n\x1a\n":
                raise ValueError(f"Not a PNG: {image}")
            width, height = struct.unpack(">II", data[16:24])
            if abs(width / height - W / H) > 0.01:
                raise ValueError(f"Unexpected slide proportions: {image}")

        p = "http://schemas.openxmlformats.org/presentationml/2006/main"
        a = "http://schemas.openxmlformats.org/drawingml/2006/main"
        r = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
        slide_ids = "".join(f'<p:sldId id="{256+i}" r:id="rId{i+2}"/>' for i in range(10))
        presentation = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<p:presentation xmlns:p="{p}" xmlns:a="{a}" xmlns:r="{r}">'
            '<p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>'
            f'<p:sldIdLst>{slide_ids}</p:sldIdLst>'
            f'<p:sldSz cx="{W}" cy="{H}" type="screen16x9"/>'
            '<p:notesSz cx="6858000" cy="9144000"/></p:presentation>'
        )
        slide_rel_type = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/"
        presentation_rels = rels(
            [("rId1", slide_rel_type + "slideMaster", "slideMasters/slideMaster1.xml", False)]
            + [(f"rId{i+2}", slide_rel_type + "slide", f"slides/slide{i+1}.xml", False) for i in range(10)]
        )
        master = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<p:sldMaster xmlns:p="{p}" xmlns:a="{a}" xmlns:r="{r}">'
            f'<p:cSld><p:spTree>{group_base()}</p:spTree></p:cSld>'
            '<p:clrMap accent1="accent1" accent2="accent2" accent3="accent3" '
            'accent4="accent4" accent5="accent5" accent6="accent6" bg1="lt1" '
            'bg2="lt2" folHlink="folHlink" hlink="hlink" tx1="dk1" tx2="dk2"/>'
            '<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst>'
            '<p:txStyles><p:titleStyle/><p:bodyStyle/><p:otherStyle/></p:txStyles></p:sldMaster>'
        )
        layout = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<p:sldLayout xmlns:p="{p}" xmlns:a="{a}" xmlns:r="{r}" type="blank" preserve="1">'
            f'<p:cSld name="Blank"><p:spTree>{group_base()}</p:spTree></p:cSld>'
            '<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>'
        )
        theme = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<a:theme xmlns:a="{a}" name="Claims"><a:themeElements>'
            '<a:clrScheme name="Claims"><a:dk1><a:srgbClr val="122A44"/></a:dk1>'
            '<a:lt1><a:srgbClr val="FFFFFF"/></a:lt1>'
            '<a:dk2><a:srgbClr val="435466"/></a:dk2>'
            '<a:lt2><a:srgbClr val="F4F6F8"/></a:lt2>'
            '<a:accent1><a:srgbClr val="2874A6"/></a:accent1>'
            '<a:accent2><a:srgbClr val="D77A2B"/></a:accent2>'
            '<a:accent3><a:srgbClr val="6699BB"/></a:accent3>'
            '<a:accent4><a:srgbClr val="92B6CC"/></a:accent4>'
            '<a:accent5><a:srgbClr val="C5D9E5"/></a:accent5>'
            '<a:accent6><a:srgbClr val="E0EAF0"/></a:accent6>'
            '<a:hlink><a:srgbClr val="2874A6"/></a:hlink>'
            '<a:folHlink><a:srgbClr val="435466"/></a:folHlink></a:clrScheme>'
            '<a:fontScheme name="Claims"><a:majorFont><a:latin typeface="Arial"/>'
            '</a:majorFont><a:minorFont><a:latin typeface="Arial"/></a:minorFont></a:fontScheme>'
            '<a:fmtScheme name="Claims"><a:fillStyleLst><a:solidFill><a:schemeClr val="accent1"/>'
            '</a:solidFill></a:fillStyleLst><a:lnStyleLst><a:ln w="6350"><a:solidFill>'
            '<a:schemeClr val="accent1"/></a:solidFill></a:ln></a:lnStyleLst>'
            '<a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst>'
            '<a:bgFillStyleLst><a:solidFill><a:schemeClr val="lt1"/></a:solidFill>'
            '</a:bgFillStyleLst></a:fmtScheme></a:themeElements><a:objectDefaults/>'
            '<a:extraClrSchemeLst/></a:theme>'
        )
        content_types = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="png" ContentType="image/png"/>'
            '<Override PartName="/ppt/presentation.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>'
            '<Override PartName="/ppt/slideMasters/slideMaster1.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>'
            '<Override PartName="/ppt/slideLayouts/slideLayout1.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>'
            '<Override PartName="/ppt/theme/theme1.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>'
            + "".join(
                f'<Override PartName="/ppt/slides/slide{i}.xml" '
                'ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
                for i in range(1, 11)
            )
            + '</Types>'
        )
        package_rels = rels(
            [("rId1", slide_rel_type + "officeDocument", "ppt/presentation.xml", False)]
        )
        PPTX.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(PPTX, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("[Content_Types].xml", content_types)
            z.writestr("_rels/.rels", package_rels)
            z.writestr("ppt/presentation.xml", presentation)
            z.writestr("ppt/_rels/presentation.xml.rels", presentation_rels)
            z.writestr("ppt/slideMasters/slideMaster1.xml", master)
            z.writestr("ppt/slideMasters/_rels/slideMaster1.xml.rels", rels([
                ("rId1", slide_rel_type + "slideLayout", "../slideLayouts/slideLayout1.xml", False),
                ("rId2", slide_rel_type + "theme", "../theme/theme1.xml", False),
            ]))
            z.writestr("ppt/slideLayouts/slideLayout1.xml", layout)
            z.writestr("ppt/slideLayouts/_rels/slideLayout1.xml.rels", rels([
                ("rId1", slide_rel_type + "slideMaster", "../slideMasters/slideMaster1.xml", False)
            ]))
            z.writestr("ppt/theme/theme1.xml", theme)
            for i, image in enumerate(images, start=1):
                z.writestr(f"ppt/media/slide-{i:02d}.png", image.read_bytes())
                z.writestr(f"ppt/slides/slide{i}.xml", slide_xml(i))
                z.writestr(f"ppt/slides/_rels/slide{i}.xml.rels", slide_rels(i))
    print(PPTX)


if __name__ == "__main__":
    build()
