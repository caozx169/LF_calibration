"""Pack Three.js (from local read-only bundle) and gzip-compressed verified V7 STLs
into v7_step_by_step_assembly_viewer.html cleanly without external network assets.
"""

from __future__ import annotations

import base64
import gzip
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
THREE_SOURCE = ROOT.parent / "v7-assembly-review" / "v7-assembly.html"
STL_DIR = ROOT / "v7_pla_stl"
TEMPLATE_HTML = Path(__file__).resolve().parent / "viewer_template.html"
VIEWER_HTML = ROOT / "v7_step_by_step_assembly_viewer.html"


def main() -> None:
    ref_html = THREE_SOURCE.read_text(encoding="utf-8")
    scripts = re.findall(r"<script>([\s\S]*?)</script>", ref_html)
    three_js = scripts[0]
    assert "Three.js Authors" in three_js, "Expected bundled Three.js in script[0]"

    manifest = json.loads((STL_DIR / "manifest.json").read_text(encoding="utf-8"))
    printed = []
    for item in manifest:
        # id matches C3, C4, C4b, C1L, C1R, C2L, C2R, C5L, C5R
        part_id = item["file"].split("_")[0]
        raw_bytes = (STL_DIR / item["file"]).read_bytes()
        gz_b64 = base64.b64encode(gzip.compress(raw_bytes, compresslevel=9)).decode("ascii")
        flat_mat = [v for row in item["xform_4x4"] for v in row]
        printed.append({
            "id": part_id,
            "file": item["file"],
            "matrix": flat_mat,
            "compressed": gz_b64,
        })

    printed_js = "const PRINTED = " + json.dumps(printed, separators=(",", ":")) + ";"

    html = TEMPLATE_HTML.read_text(encoding="utf-8")
    assert "/*__THREE_LIB__*/" in html and "/*__PRINTED_STLS__*/" in html, "Placeholders missing in viewer_template.html"
    html = html.replace("/*__THREE_LIB__*/", three_js).replace("/*__PRINTED_STLS__*/", printed_js)
    VIEWER_HTML.write_text(html, encoding="utf-8")
    print(f"Packed {len(printed)} verified STLs into {VIEWER_HTML} ({VIEWER_HTML.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
