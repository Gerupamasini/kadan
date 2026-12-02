"""Package dist/ for hosts that serve only common web file types (e.g. a
claude.ai artifact page): run after `npm run build`.

    python3 scripts/package_artifact.py [out_dir]   (default: build/artifact)

* page.html: content-only page (title, meta, inlined CSS, body markup) that sets
  window.__assetSuffix = '.b64.txt' before loading the app bundle
* assets/*.bin -> assets/*.bin.b64.txt (base64 text); everything else copied
* files.json: published-path -> source-path map
"""
from __future__ import annotations

import base64
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    dist = ROOT / "dist"
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "build" / "artifact"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    html = (dist / "index.html").read_text(encoding="utf-8")
    css_href = re.search(r'<link rel="stylesheet"[^>]*href="\./(assets/[^"]+\.css)"', html).group(1)
    js_src = re.search(r'<script type="module"[^>]*src="\./(assets/[^"]+\.js)"', html).group(1)
    head = "\n".join(re.findall(r'<title>.*?</title>|<meta name="description"[^>]*>|<link rel="icon"[^>]*>', html, re.S))
    body = re.search(r"<body>(.*)</body>", html, re.S).group(1).strip()
    css = (dist / css_href).read_text(encoding="utf-8")
    page = (f"{head}\n<style>\n{css}\n</style>\n{body}\n"
            f"<script>window.__assetSuffix = '.b64.txt';</script>\n"
            f'<script type="module" src="{js_src}"></script>\n')
    (out / "page.html").write_text(page, encoding="utf-8")

    files = {}
    for p in sorted((dist / "assets").rglob("*")):
        if p.is_dir() or p.suffix == ".css":
            continue
        rel = p.relative_to(dist).as_posix()
        if p.suffix == ".bin":
            rel += ".b64.txt"
            dst = out / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(base64.b64encode(p.read_bytes()).decode("ascii"))
        else:
            dst = out / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
        files[rel] = str(dst)
    (out / "files.json").write_text(json.dumps(files, indent=1))
    total = sum(Path(v).stat().st_size for v in files.values())
    print(f"{out}: page {len(page)} B, {len(files)} files, {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
