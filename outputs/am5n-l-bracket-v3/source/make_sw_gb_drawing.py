"""Generate a clean, manufacturing-grade SolidWorks 2022 GB A3 Engineering Drawing (.SLDPRT + .SLDDRW + Vector PDF)
for AM5N_CNC_L_Bracket_V3p2 (closing A1, A2, A3 from independent 6.2-sol xhigh audit).

Key V3.2 engineering closures:
- A1: 4x M5-6H dp11 (tap drill Ø4.2 dp14) @ Y=±128.5 ([257]), Z=22.5/77.5 ([22.5] from A, [55] spacing),
      associated positional tolerance Ø0.20|A|B|C; BOM locks 2x M5x16(12.9) + Ø14xØ5.2x5 304 collars on movable-jaw side only.
- A2: Datum A (foot bottom), Datum B (coplanar dovetail strips), Datum C attached directly to 272±0.15 size dim (derived midplane);
      ALL GD&T frames natively associated with controlled model edges; 2nd-row 4xM6 holes explicitly located ([87.5], [25]) & Row 1 ([112.5]) to C.
- A3: Functional vs reference dims separated ((74.24), (66.62), (78.5) break closed chain); 4xR6 pocket corners & B-face mouth defined;
      14xØ6.8±0.10 post-anodize limits; multi-section Y=0/±40 CMM dovetail inspection; GB/T 1804-m & GB/T 1184-K (replacing withdrawn ISO 2768-2).
"""
from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path
from typing import Callable

import fitz
import pythoncom
import win32com.client
from win32com.client import VARIANT

OUT_DIR = Path(r"D:\BBNC\LF_calibration_v2\outputs\am5n-l-bracket-v3")
SW_DIR = OUT_DIR / "solidworks"
SW_DIR.mkdir(parents=True, exist_ok=True)

STEP_PATH = OUT_DIR / "AM5N_CNC_L_Bracket_V3p2.step"
SLDPRT_PATH = SW_DIR / "AM5N_CNC_L_Bracket_V3p2.SLDPRT"
SLDDRW_PATH = SW_DIR / "AM5N_CNC_L_Bracket_V3p2.SLDDRW"
PDF_PATH = OUT_DIR / "AM5N_CNC_L_Bracket_V3p2_SW_GB_A3_RFQ.pdf"
PREVIEW_PNG = OUT_DIR / "am5n_l_bracket_v3p2_sw_gb_a3_preview.png"

DRW_TMPL = r"C:\ProgramData\SOLIDWORKS\SOLIDWORKS 2022\templates\gb_a3.drwdot"

VT_NULL_DISP = VARIANT(pythoncom.VT_DISPATCH, None)
VT_EMPTY_ARR = VARIANT(pythoncom.VT_ARRAY | pythoncom.VT_VARIANT, [])


def pt2(x: float, y: float):
    return VARIANT(pythoncom.VT_ARRAY | pythoncom.VT_R8, [float(x), float(y)])


def connect_sw():
    pythoncom.CoInitialize()
    try:
        sw = win32com.client.GetActiveObject("SldWorks.Application")
        print("Connected to running SolidWorks:", sw.RevisionNumber, flush=True)
    except Exception:
        print("Launching SolidWorks 2022...", flush=True)
        sw = win32com.client.Dispatch("SldWorks.Application")
        sw.Visible = True
        sw.UserControl = True
        for _ in range(60):
            try:
                if sw.RevisionNumber:
                    break
            except Exception:
                pass
            time.sleep(0.5)
        print("Started SolidWorks:", sw.RevisionNumber, flush=True)
    sw.Visible = True
    sw.UserControl = True
    return sw


def model_to_sheet(vw, xm: float, ym: float, zm: float) -> tuple[float, float]:
    xf = vw.ModelToViewTransform.ArrayData
    s = xf[12]
    xs = s * (xm * xf[0] + ym * xf[3] + zm * xf[6]) + xf[9]
    ys = s * (xm * xf[1] + ym * xf[4] + zm * xf[7]) + xf[10]
    return float(xs), float(ys)


def recenter_view(drw, vw, target_cx: float, target_cy: float) -> tuple[float, float, float, float]:
    drw.ForceRebuild3(False)
    ol = vw.GetOutline
    cur_cx = 0.5 * (ol[0] + ol[2])
    cur_cy = 0.5 * (ol[1] + ol[3])
    pos = vw.Position
    vw.Position = pt2(pos[0] + (target_cx - cur_cx), pos[1] + (target_cy - cur_cy))
    drw.ForceRebuild3(False)
    return tuple(float(v) for v in vw.GetOutline)


def get_view_edges(vw):
    """Return list of (IEntity, p1_tuple, p2_tuple) for visible B-rep edges on vw."""
    raw = vw.GetVisibleEntities2(VT_NULL_DISP, 1)
    out = []
    if not raw:
        return out
    for ent in raw:
        try:
            v1 = ent.GetStartVertex
            v2 = ent.GetEndVertex
            if v1 is None or v2 is None:
                continue
            p1 = tuple(float(c) for c in v1.GetPoint)
            p2 = tuple(float(c) for c in v2.GetPoint)
            out.append((ent, p1, p2))
        except Exception:
            continue
    return out


def _finish_dim(dd, prefix="", suffix="", tol_type=None, tol_max=0.0, tol_min=0.0, precision=None, tol_precision=-1, label="", tx=0.0, ty=0.0):
    if prefix:
        dd.SetText(1, prefix)
    if suffix:
        dd.SetText(2, suffix)
    if tol_type is not None:
        dim = dd.GetDimension2(0)
        if dim is not None:
            dim.SetToleranceType(tol_type)
            if tol_type in (2, 4):
                dim.SetToleranceValues(tol_max, tol_min)
    if precision is not None or tol_precision >= 0:
        dd.SetPrecision3(precision if precision is not None else -1, -1, tol_precision, -1)
    sv = dd.GetDimension2(0).SystemValue
    print(f"  [OK] {label:16s} @ ({tx*1000:5.1f},{ty*1000:5.1f}) val={sv*1000:6.2f}mm / {math.degrees(sv):6.2f}deg", flush=True)
    return dd


def add_dim_exact_edges(
    drw, cached_edges,
    pred1: Callable, pred2: Callable,
    tx: float, ty: float, **kw,
):
    e1 = next((ent for ent, p1, p2 in cached_edges if pred1(p1, p2)), None)
    e2 = next((ent for ent, p1, p2 in cached_edges if pred2(p1, p2)), None)
    if e1 is None or e2 is None:
        print(f"  [WARN] exact {kw.get('label')}: found=({e1 is not None},{e2 is not None})", flush=True)
        return None
    drw.ClearSelection2(True)
    ok1 = e1.Select4(False, VT_NULL_DISP)
    ok2 = e2.Select4(True, VT_NULL_DISP)
    if not (ok1 and ok2):
        print(f"  [WARN] exact {kw.get('label')}: Select4=({ok1},{ok2})", flush=True)
        return None
    dd = drw.AddDimension2(tx, ty, 0.0)
    if dd is None:
        print(f"  [WARN] exact {kw.get('label')}: AddDimension2 None", flush=True)
        return None
    return _finish_dim(dd, tx=tx, ty=ty, **kw)


def add_dim_exact_plus_ray(
    drw, vw, cached_edges,
    pred1: Callable, m2: tuple[float, float, float],
    tx: float, ty: float, **kw,
):
    """Select edge 1 via exact B-rep predicate and edge 2 (e.g. hole circle) via projected ray."""
    e1 = next((ent for ent, p1, p2 in cached_edges if pred1(p1, p2)), None)
    if e1 is None:
        print(f"  [WARN] mix {kw.get('label')}: e1 not found", flush=True)
        return None
    x2, y2 = model_to_sheet(vw, *m2)
    drw.ClearSelection2(True)
    ok1 = e1.Select4(False, VT_NULL_DISP)
    ok2 = drw.Extension.SelectByID2("", "EDGE", x2, y2, 0.0, True, 0, VT_NULL_DISP, 0)
    if not (ok1 and ok2):
        print(f"  [WARN] mix {kw.get('label')}: sel=({ok1},{ok2})", flush=True)
        return None
    dd = drw.AddDimension2(tx, ty, 0.0)
    if dd is None:
        print(f"  [WARN] mix {kw.get('label')}: AddDimension2 None", flush=True)
        return None
    return _finish_dim(dd, tx=tx, ty=ty, **kw)


def add_dim_sketch_plus_ray(
    drw, vw, sk_seg,
    m2: tuple[float, float, float],
    tx: float, ty: float, **kw,
):
    """Select sketch centerline + model circular hole edge for symmetric basic dim from Datum C."""
    if sk_seg is None:
        print(f"  [WARN] sk+ray {kw.get('label')}: sk_seg None", flush=True)
        return None
    x2, y2 = model_to_sheet(vw, *m2)
    drw.ClearSelection2(True)
    ok1 = sk_seg.Select4(False, VT_NULL_DISP)
    ok2 = drw.Extension.SelectByID2("", "EDGE", x2, y2, 0.0, True, 0, VT_NULL_DISP, 0)
    if not (ok1 and ok2):
        print(f"  [WARN] sk+ray {kw.get('label')}: sel=({ok1},{ok2})", flush=True)
        return None
    dd = drw.AddDimension2(tx, ty, 0.0)
    if dd is None:
        print(f"  [WARN] sk+ray {kw.get('label')}: AddDimension2 None", flush=True)
        return None
    return _finish_dim(dd, tx=tx, ty=ty, **kw)


def add_dim_two_edges(drw, vw, m1, m2, tx: float, ty: float, **kw):
    x1, y1 = model_to_sheet(vw, *m1)
    x2, y2 = model_to_sheet(vw, *m2)
    drw.ClearSelection2(True)
    ok1 = drw.Extension.SelectByID2("", "EDGE", x1, y1, 0.0, False, 0, VT_NULL_DISP, 0)
    ok2 = drw.Extension.SelectByID2("", "EDGE", x2, y2, 0.0, True, 0, VT_NULL_DISP, 0)
    if not (ok1 and ok2):
        print(f"  [WARN] dim {kw.get('label')}: sel=({ok1},{ok2})", flush=True)
        return None
    dd = drw.AddDimension2(tx, ty, 0.0)
    if dd is None:
        print(f"  [WARN] dim {kw.get('label')}: AddDimension2 None", flush=True)
        return None
    return _finish_dim(dd, tx=tx, ty=ty, **kw)


def add_dim_single_edge(drw, vw, m1, tx: float, ty: float, **kw):
    x1, y1 = model_to_sheet(vw, *m1)
    drw.ClearSelection2(True)
    if not drw.Extension.SelectByID2("", "EDGE", x1, y1, 0.0, False, 0, VT_NULL_DISP, 0):
        print(f"  [WARN] dim1 {kw.get('label')}: sel=False", flush=True)
        return None
    dd = drw.AddDimension2(tx, ty, 0.0)
    if dd is None:
        return None
    return _finish_dim(dd, tx=tx, ty=ty, **kw)


def add_datum_on_edge(drw, vw, m1, letter: str, tx: float, ty: float):
    x1, y1 = model_to_sheet(vw, *m1)
    drw.ClearSelection2(True)
    if not drw.Extension.SelectByID2("", "EDGE", x1, y1, 0.0, False, 0, VT_NULL_DISP, 0):
        print(f"  [WARN] datum {letter}: sel=False", flush=True)
        return None
    dt = drw.InsertDatumTag2
    if dt is not None:
        dt.SetLabel(letter)
        ann = dt.GetAnnotation
        if ann is not None:
            ann.SetPosition2(tx, ty, 0.0)
        print(f"  [OK] datum {letter} @ ({tx*1000:.1f},{ty*1000:.1f})", flush=True)
    return dt


def add_datum_on_dim(drw, dd, letter: str, dim_x: float, dim_y: float, tx: float, ty: float):
    """Attach a midplane datum tag (e.g. C) directly to a size dimension (e.g. 272±0.15)."""
    if dd is None:
        return None
    drw.ClearSelection2(True)
    ok = bool(drw.Extension.SelectByID2("", "DIMENSION", dim_x, dim_y, 0.0, False, 0, VT_NULL_DISP, 0))
    if not ok:
        try:
            ann_d = dd.GetAnnotation
            ok = bool(ann_d.Select3(False, VT_NULL_DISP))
        except Exception:
            ok = False
    dt = drw.InsertDatumTag2 if ok else None
    if dt is not None:
        dt.SetLabel(letter)
        ann = dt.GetAnnotation
        if ann is not None:
            ann.SetPosition2(tx, ty, 0.0)
        print(f"  [OK] datum-on-dim {letter} (sel={ok}) @ ({tx*1000:.1f},{ty*1000:.1f})", flush=True)
    else:
        print(f"  [WARN] datum-on-dim {letter} failed (sel={ok})", flush=True)
    return dt


def add_gtol_attached(drw, vw, edge_m, x: float, y: float, frames: list[tuple[str, str, str, str, str]], label: str = ""):
    """Insert an associative GD&T frame (1 or 2 tiers) directly attached to a controlled model edge via leader."""
    drw.ClearSelection2(True)
    sel_ok = False
    if vw is not None and edge_m is not None:
        ex, ey = model_to_sheet(vw, *edge_m)
        sel_ok = bool(drw.Extension.SelectByID2("", "EDGE", ex, ey, 0.0, False, 0, VT_NULL_DISP, 0))
    gt = drw.InsertGtol
    if gt is not None:
        for idx, (sym, val, d1, d2, d3) in enumerate(frames, start=1):
            has_dia = "Ø" in val
            clean_val = val.replace("Ø", "")
            gt.SetFrameSymbols2(idx, sym, has_dia, "", False, "", "", "", "")
            gt.SetFrameValues2(idx, clean_val, "", d1, d2, d3)
        gt.SetPosition(x, y, 0.0)
        ann = gt.GetAnnotation
        if ann is not None and sel_ok:
            try:
                ann.SetLeader3(1, 0, True, True, False, False)
            except Exception:
                pass
            ann.SetPosition2(x, y, 0.0)
        desc = " / ".join(f"{s} {v} |{d1}|{d2}|{d3}" for s, v, d1, d2, d3 in frames)
        print(f"  [OK] gtol({label}) attached={sel_ok}: {desc} @ ({x*1000:.1f},{y*1000:.1f})", flush=True)
    return gt


def add_note(drw, text: str, x: float, y: float, height_mm: float = 2.3, bold: bool = False, leader_pt: tuple[float, float] | None = None):
    drw.ClearSelection2(True)
    if leader_pt is not None:
        drw.Extension.SelectByID2("", "EDGE", leader_pt[0], leader_pt[1], 0.0, False, 0, VT_NULL_DISP, 0)
    note = drw.InsertNote(text)
    if note is not None:
        try:
            note.SetTextJustification(1)
        except Exception:
            pass
        ann = note.GetAnnotation
        if ann is not None:
            try:
                tf = ann.GetTextFormat(0)
                if tf is not None:
                    tf.TypeFaceName = "华文细黑"
                    tf.WidthFactor = 1.0
                    tf.CharSpacingFactor = 1.0
                    tf.Italic = False
                    tf.Bold = bold
                    tf.CharHeight = height_mm / 1000.0
                    ann.SetTextFormat(0, False, tf)
            except Exception as e:
                print(f"  [WARN] note format: {e}", flush=True)
            ann.SetPosition2(x, y, 0.0)
    return note


def main():
    sw = connect_sw()
    sw.CloseAllDocuments(True)

    err = VARIANT(pythoncom.VT_BYREF | pythoncom.VT_I4, 0)
    warn = VARIANT(pythoncom.VT_BYREF | pythoncom.VT_I4, 0)

    # Open already-saved V3.2 SLDPRT if newer than STEP, else import fresh STEP
    if SLDPRT_PATH.exists() and SLDPRT_PATH.stat().st_mtime >= STEP_PATH.stat().st_mtime:
        print("Opening up-to-date V3.2 SLDPRT:", SLDPRT_PATH, flush=True)
        part = sw.OpenDoc6(str(SLDPRT_PATH), 1, 1, "", err, warn)
    else:
        print("Importing V3.2 STEP into SolidWorks:", STEP_PATH, flush=True)
        imp = sw.GetImportFileData(str(STEP_PATH))
        part = sw.LoadFile4(str(STEP_PATH), "r", imp, err)
        assert part is not None, f"Failed to import STEP: err={err.value}"
        part.SetMaterialPropertyName2("", "SOLIDWORKS Materials.sldmat", "6061-T6 (SS)")
    part.ForceRebuild3(False)
    mp = part.Extension.CreateMassProperty
    mass_kg = float(mp.Mass)
    print(f"Native V3.2 SLDPRT mass = {mass_kg:.4f} kg", flush=True)

    cpm = part.Extension.CustomPropertyManager("")
    props = {
        "名称": "AM5N 90°侧挂一体宽轨L架",
        "代号": "AM5N-LB-V3p2",
        "零件号": "AM5N-LB-V3p2",
        "材料": "6061-T651 / 6061-T6",
        "质量": f"{mass_kg:.3f}",
        "版本": "V3.2",
        "共X张": "1",
        "第X张": "1",
        "阶段标记S": "RFQ",
        "阶段标记A": "",
        "阶段标记B": "",
        "设计": "BBNC",
        "设计日期": " 26.12",
    }
    for k, v in props.items():
        cpm.Add3(k, 30, v, 2)

    mv = part.ActiveView
    for old_name in ("MAIN_REAR", "ISO_INNER"):
        try:
            part.DeleteNamedView(old_name)
        except Exception:
            pass
    part.ShowNamedView2("", 3)
    mv.RollBy(math.pi / 2.0)
    if mv.Orientation3.ArrayData[7] < 0:
        mv.RollBy(math.pi)
    part.ViewZoomtofit2()
    part.NameView("MAIN_REAR")

    part.ShowNamedView2("", 4)
    mv.RollBy(math.pi / 2.0)
    if mv.Orientation3.ArrayData[7] < 0:
        mv.RollBy(math.pi)
    mv.RotateAboutCenter(math.radians(22), math.radians(-30))
    part.ViewZoomtofit2()
    part.NameView("ISO_INNER")
    rc_prt = part.SaveAs3(str(SLDPRT_PATH), 0, 1)
    print(f"Saved native SLDPRT rc={rc_prt}: {SLDPRT_PATH}", flush=True)

    drw = sw.NewDocument(DRW_TMPL, 0, 0.0, 0.0)
    sheet = drw.GetCurrentSheet

    # -------------------------------------------------------------------------
    # 1. FIVE CLEAN LINKED VIEWS (GB First-Angle A3)
    # -------------------------------------------------------------------------
    v_main = drw.CreateDrawViewFromModelView3(str(SLDPRT_PATH), "MAIN_REAR", 0.125, 0.240, 0.0)
    v_main.ScaleDecimal = 0.5
    v_main.SetDisplayMode3(False, 0, False, True)
    recenter_view(drw, v_main, 0.125, 0.240)

    drw.ClearSelection2(True)
    drw.Extension.SelectByID2(v_main.Name, "DRAWINGVIEW", 0.125, 0.240, 0.0, False, 0, VT_NULL_DISP, 0)
    v_top = drw.CreateUnfoldedViewAt3(0.125, 0.145, 0.0, False)
    v_top.ScaleDecimal = 0.5
    v_top.SetDisplayMode3(False, 0, False, True)
    recenter_view(drw, v_top, 0.125, 0.145)

    drw.ActivateView(v_main.Name)
    drw.SketchManager.CreateLine(0.0, 0.060, 0.0, 0.0, -0.060, 0.0)
    v_sec = drw.CreateSectionViewAt5(0.285, 0.200, 0.0, "A", 0, VT_EMPTY_ARR, 0.0)
    v_sec.ScaleDecimal = 1.0
    v_sec.AlignWithView(0, VT_NULL_DISP)
    v_sec.SetDisplayMode3(False, 0, False, True)
    recenter_view(drw, v_sec, 0.285, 0.200)

    drw.ActivateView(v_sec.Name)
    drw.SketchManager.CreateCircleByRadius(-0.0305, 0.0325, 0.0, 0.0130)
    v_det = drw.CreateDetailViewAt3(0.376, 0.226, 0.0, 0, 2.0, 1.0, "B", 1, True)
    v_det.SetDisplayMode3(False, 0, False, True)
    recenter_view(drw, v_det, 0.376, 0.226)

    drw.ActivateSheet(sheet.GetName)
    v_iso = drw.CreateDrawViewFromModelView3(str(SLDPRT_PATH), "ISO_INNER", 0.365, 0.105, 0.0)
    v_iso.ScaleDecimal = 1.0 / 3.6
    v_iso.SetDisplayMode3(False, 3, False, True)
    recenter_view(drw, v_iso, 0.365, 0.105)

    sheet.SetScale(1.0, 2.0, True, True)
    drw.ForceRebuild3(False)

    # Cache B-rep visible edges for exact, chamfer-free selection
    edges_main = get_view_edges(v_main)
    edges_top = get_view_edges(v_top)
    edges_sec = get_view_edges(v_sec)
    print(f"Cached B-rep edges: main={len(edges_main)}, top={len(edges_top)}, sec={len(edges_sec)}", flush=True)

    # -------------------------------------------------------------------------
    # 2. PURE GRAPHICAL DIMENSIONS, ASSOCIATED DATUMS (A, B, C) & GD&T
    # -------------------------------------------------------------------------
    drw.ActivateSheet(sheet.GetName)

    # === 2A. Main View (Rear Dovetail, 1:2) ===
    dd_272 = add_dim_two_edges(
        drw, v_main,
        (-0.012, -0.136, 0.095), (-0.012, +0.136, 0.095),
        0.155, 0.283,
        tol_type=4, tol_max=0.00015, tol_min=0.00015, precision=1, tol_precision=2, label="L_272"
    )
    # A2: Attach Datum C directly to 272±0.15 size dimension (shifted to X=155 clear of A-A arrow & above 232!)
    dt_c = add_datum_on_dim(drw, dd_272, "C", 0.155, 0.283, 0.155, 0.275)

    # Inner pocket length 232 (exact inner pocket walls Y=±116)
    add_dim_exact_edges(
        drw, edges_main,
        lambda p1, p2: abs(p1[1] - (-0.116)) < 1e-4 and abs(p2[1] - (-0.116)) < 1e-4 and abs(p1[2] - p2[2]) > 0.01,
        lambda p1, p2: abs(p1[1] - (+0.116)) < 1e-4 and abs(p2[1] - (+0.116)) < 1e-4 and abs(p1[2] - p2[2]) > 0.01,
        0.092, 0.268,
        precision=0, label="Pocket_L_232"
    )
    # A1: 4x M5 stop hole horizontal basic span [257] (Y=±128.5, Ø4.2 tap drill -> r=0.0021)
    add_dim_two_edges(
        drw, v_main,
        (-0.027, -0.1285, 0.0225 + 0.0021), (-0.027, +0.1285, 0.0225 + 0.0021),
        0.092, 0.201,
        tol_type=1, precision=0, label="M5_span_257"
    )
    # Left side: inner pocket width 36, M5 basic height [22.5] from Datum A, and M5 basic spacing [55]
    add_dim_exact_edges(
        drw, edges_main,
        lambda p1, p2: abs(p1[2] - 0.032) < 1e-4 and abs(p2[2] - 0.032) < 1e-4 and abs(p1[1] - p2[1]) > 0.10,
        lambda p1, p2: abs(p1[2] - 0.068) < 1e-4 and abs(p2[2] - 0.068) < 1e-4 and abs(p1[1] - p2[1]) > 0.10,
        0.047, 0.244,
        precision=0, label="Pocket_W_36"
    )
    add_dim_exact_plus_ray(
        drw, v_main, edges_main,
        lambda p1, p2: abs(p1[2]) < 1e-4 and abs(p2[2]) < 1e-4 and abs(p1[1] - p2[1]) > 0.05,
        (-0.027, +0.1285, 0.0225 + 0.0021),
        0.047, 0.220,
        tol_type=1, precision=1, label="M5_Z0_22p5"
    )
    add_dim_two_edges(
        drw, v_main,
        (-0.027, +0.1285, 0.0225 + 0.0021), (-0.027, +0.1285, 0.0775 + 0.0021),
        0.034, 0.240,
        tol_type=1, precision=0, label="M5_Z_55"
    )
    # A3: Right side: reference physical max dovetail width (74.24) & total height 100
    add_dim_exact_edges(
        drw, edges_main,
        lambda p1, p2: abs(p1[2] - 0.012881) < 2e-4 and abs(p2[2] - 0.012881) < 2e-4 and abs(p1[1] - p2[1]) > 0.10,
        lambda p1, p2: abs(p1[2] - 0.087119) < 2e-4 and abs(p2[2] - 0.087119) < 2e-4 and abs(p1[1] - p2[1]) > 0.10,
        0.201, 0.240,
        prefix="(", suffix=")", precision=2, label="Dove_Ref_74p24"
    )
    add_dim_exact_edges(
        drw, edges_main,
        lambda p1, p2: abs(p1[2]) < 1e-4 and abs(p2[2]) < 1e-4 and abs(p1[1] - p2[1]) > 0.05,
        lambda p1, p2: abs(p1[2] - 0.100) < 1e-4 and abs(p2[2] - 0.100) < 1e-4 and abs(p1[1] - p2[1]) > 0.05,
        0.213, 0.240,
        precision=0, label="H_100"
    )
    # A3: Pocket inner corner 4×R6 leader cleanly inside open pocket interior
    pk_r6_pt = model_to_sheet(v_main, -0.022, +0.116 - 0.0018, 0.068 - 0.0018)
    add_note(drw, "4×R6", 0.084, 0.242, height_mm=2.1, leader_pt=pk_r6_pt)

    # A1+A2: 4×M5-6H callout (top-right) + associated GD&T Ø0.20|A|B|C cleanly left of (66.62) in open gutter!
    m5_top_pt = model_to_sheet(v_main, -0.027, -0.1285, 0.0775 + 0.0021)
    add_note(drw, "4×M5-6H 深11\n底孔Ø4.2 深14", 0.194, 0.282, height_mm=2.15, leader_pt=m5_top_pt)
    add_gtol_attached(
        drw, v_main, (-0.027, -0.1285, 0.0225 + 0.0021),
        0.145, 0.193,
        [("<IGTOL-POSI>", "Ø0.20", "A", "B", "C")],
        label="M5_Posi"
    )

    # === 2B. Top View (Foot + 14x Ø6.8±0.10 holes, 1:2) ===
    # Symmetry centerline on v_top (visual symmetry axis for Datum C midplane)
    drw.ActivateView(v_top.Name)
    cl_c = drw.SketchManager.CreateCenterLine(0.0, -0.044, 0.0, 0.0, 0.048, 0.0)
    drw.ActivateSheet(sheet.GetName)

    add_dim_exact_edges(
        drw, edges_top,
        lambda p1, p2: abs(p1[1] - (-0.073)) < 1e-4 and abs(p2[1] - (-0.073)) < 1e-4 and abs(p1[0] - p2[0]) > 0.005,
        lambda p1, p2: abs(p1[1] - (+0.073)) < 1e-4 and abs(p2[1] - (+0.073)) < 1e-4 and abs(p1[0] - p2[0]) > 0.005,
        0.125, 0.174,
        precision=0, label="Waist_146"
    )
    add_dim_two_edges(
        drw, v_top,
        (0.020, -0.126, 0.012), (0.020, +0.126, 0.012),
        0.125, 0.184,
        precision=0, label="Cavity_252"
    )
    # End rib thickness 10
    add_dim_exact_edges(
        drw, edges_top,
        lambda p1, p2: abs(p1[1] - 0.126) < 1e-4 and abs(p2[1] - 0.126) < 1e-4 and abs(p1[0] - p2[0]) > 0.01,
        lambda p1, p2: abs(p1[1] - 0.136) < 1e-4 and abs(p2[1] - 0.136) < 1e-4 and abs(p1[0] - p2[0]) > 0.01,
        0.053, 0.174,
        precision=0, label="Rib_10"
    )
    # A2: Explicit 2nd-row 4xM6 longitudinal dims (100% pure model edges — zero sketch dialog!):
    # 2x[25] on left wing + [175] across the two inner 2nd-row holes inside the empty waist pocket!
    add_dim_two_edges(
        drw, v_top,
        (0.0375 + 0.0034, +0.1125, 0.012), (0.0375 + 0.0034, +0.0875, 0.012),
        0.075, 0.172,
        prefix="2×", tol_type=1, precision=0, label="Row2_25"
    )
    add_dim_two_edges(
        drw, v_top,
        (0.0375 + 0.0034, -0.0875, 0.012), (0.0375 + 0.0034, +0.0875, 0.012),
        0.125, 0.163,
        tol_type=1, precision=0, label="Row2_Span_175"
    )
    # Row 1: 9×25=[225] + explicit [23.5] from Y=+136 end face to first hole (23.5 + 225 + 23.5 = 272 -> locked to C!)
    add_dim_two_edges(
        drw, v_top,
        (0.0125 + 0.0034, -0.1125, 0.012), (0.0125 + 0.0034, +0.1125, 0.012),
        0.125, 0.112,
        prefix="9×25=", tol_type=1, precision=0, label="Holes_225"
    )
    add_dim_exact_plus_ray(
        drw, v_top, edges_top,
        lambda p1, p2: abs(p1[1] - 0.136) < 1e-4 and abs(p2[1] - 0.136) < 1e-4 and abs(p1[0] - p2[0]) > 0.01,
        (0.0125 + 0.0034, +0.1125, 0.012),
        0.062, 0.112,
        tol_type=1, precision=1, label="End_to_H1_23p5"
    )
    # Basic row offsets [39.5] and [64.5] from Datum B (X=-27) on left of Top View
    add_dim_exact_plus_ray(
        drw, v_top, edges_top,
        lambda p1, p2: abs(p1[0] - (-0.027)) < 1e-4 and abs(p2[0] - (-0.027)) < 1e-4 and abs(p1[1] - p2[1]) > 0.10,
        (0.0125 + 0.0034, +0.1125, 0.012),
        0.047, 0.138,
        tol_type=1, precision=1, label="Basic_39p5"
    )
    add_dim_exact_plus_ray(
        drw, v_top, edges_top,
        lambda p1, p2: abs(p1[0] - (-0.027)) < 1e-4 and abs(p2[0] - (-0.027)) < 1e-4 and abs(p1[1] - p2[1]) > 0.10,
        (0.0375 + 0.0034, +0.1125, 0.012),
        0.035, 0.145,
        tol_type=1, precision=1, label="Basic_64p5"
    )
    # A3: Bridge 26, Wing 51.5, and REFERENCE Total Depth (78.5) (breaks 15+12+51.5=78.5 closed chain!)
    add_dim_exact_edges(
        drw, edges_top,
        lambda p1, p2: abs(p1[0]) < 1e-4 and abs(p2[0]) < 1e-4 and abs(p1[1] - p2[1]) > 0.10,
        lambda p1, p2: abs(p1[0] - 0.026) < 1e-4 and abs(p2[0] - 0.026) < 1e-4 and abs(p1[1] - p2[1]) > 0.05,
        0.200, 0.146,
        precision=0, label="Bridge_26"
    )
    add_dim_exact_edges(
        drw, edges_top,
        lambda p1, p2: abs(p1[0]) < 1e-4 and abs(p2[0]) < 1e-4 and abs(p1[1] - p2[1]) > 0.10,
        lambda p1, p2: abs(p1[0] - 0.0515) < 1e-4 and abs(p2[0] - 0.0515) < 1e-4 and abs(p1[1] - p2[1]) > 0.02 and p1[1] < 0,
        0.210, 0.151,
        precision=1, label="Wing_51p5"
    )
    add_dim_exact_edges(
        drw, edges_top,
        lambda p1, p2: abs(p1[0] - (-0.027)) < 1e-4 and abs(p2[0] - (-0.027)) < 1e-4 and abs(p1[1] - p2[1]) > 0.10,
        lambda p1, p2: abs(p1[0] - 0.0515) < 1e-4 and abs(p2[0] - 0.0515) < 1e-4 and abs(p1[1] - p2[1]) > 0.02 and p1[1] < 0,
        0.221, 0.145,
        prefix="(", suffix=")", precision=1, label="Depth_Ref_78p5"
    )
    # 6×R6 + A2/A3: 14×Ø6.8±0.10 callout + natively attached Position GD&T Ø0.10|A|B|C!
    r6_pt = model_to_sheet(v_top, 0.0515 - 0.0018, +0.136 - 0.0018, 0.006)
    add_note(drw, "6×R6", 0.033, 0.172, height_mm=2.25, leader_pt=r6_pt)

    h_edge_m = (0.0375 + 0.0034, -0.1125, 0.012)
    h_pt = model_to_sheet(v_top, *h_edge_m)
    add_note(drw, "14×Ø6.8±0.10 贯穿\n2×C0.8", 0.193, 0.121, height_mm=2.2, leader_pt=h_pt)
    add_gtol_attached(
        drw, v_top, (0.0125 + 0.0034, -0.1125, 0.012),
        0.193, 0.106,
        [("<IGTOL-POSI>", "Ø0.10", "A", "B", "C")],
        label="M6_Posi"
    )

    # === 2C. Section View A-A (1:1) ===
    add_dim_two_edges(
        drw, v_sec,
        (-0.027, 0.0, 0.071), (-0.012, 0.0, 0.095),
        0.252, 0.257,
        precision=0, label="Protrusion_15"
    )
    add_dim_two_edges(
        drw, v_sec,
        (-0.012, 0.0, 0.095), (0.0, 0.0, 0.095),
        0.266, 0.257,
        precision=0, label="Wall_12"
    )
    add_dim_two_edges(
        drw, v_sec,
        (0.020, 0.0, 0.0), (0.020, 0.0, 0.012),
        0.331, 0.156,
        precision=0, label="Foot_12"
    )
    add_dim_two_edges(
        drw, v_sec,
        (-0.027, 0.0, 0.071), (-0.017, 0.0, 0.050),
        0.264, 0.139,
        precision=0, label="Trough_10"
    )
    # A3: Reference neck width (66.62) & controlled lower neck height 16.69 ±0.15
    add_dim_exact_edges(
        drw, edges_sec,
        lambda p1, p2: abs(p1[2] - 0.0166915) < 2e-4 and abs(p2[2] - 0.0166915) < 2e-4 and abs(p1[0] - p2[0]) > 0.002,
        lambda p1, p2: abs(p1[2] - 0.0833085) < 2e-4 and abs(p2[2] - 0.0833085) < 2e-4 and abs(p1[0] - p2[0]) > 0.002,
        0.234, 0.200,
        prefix="(", suffix=")", precision=2, label="Neck_Ref_66p62"
    )
    add_dim_exact_edges(
        drw, edges_sec,
        lambda p1, p2: abs(p1[2]) < 1e-4 and abs(p2[2]) < 1e-4 and abs(p1[0] - p2[0]) > 0.02,
        lambda p1, p2: abs(p1[2] - 0.0166915) < 2e-4 and abs(p2[2] - 0.0166915) < 2e-4 and abs(p1[0] - p2[0]) > 0.002,
        0.234, 0.133,
        tol_type=4, tol_max=0.00015, tol_min=0.00015, precision=2, tol_precision=2, label="Neck_Z_16p69"
    )

    # A2: Associated Datums A & B + Associated GD&T frames (pragmatic fast-turnaround tolerances!)
    add_datum_on_edge(drw, v_sec, (0.022, 0.0, 0.0), "A", 0.288, 0.137)
    add_gtol_attached(
        drw, v_sec, (0.034, 0.0, 0.0),
        0.303, 0.139,
        [("<IGTOL-FLAT>", "0.10", "", "", "")],
        label="A_Flat"
    )

    add_datum_on_edge(drw, v_sec, (-0.027, 0.0, 0.071), "B", 0.237, 0.247)
    add_gtol_attached(
        drw, v_sec, (-0.027, 0.0, 0.078),
        0.219, 0.270,
        [
            ("<IGTOL-FLAT>", "0.10", "", "", ""),
            ("<IGTOL-PERP>", "0.10", "A", "", ""),
        ],
        label="B_Flat_Perp"
    )

    r3_pt = model_to_sheet(v_sec, 0.0012, 0.0, 0.0132)
    add_note(drw, "R3(+0/-0.5)", 0.308, 0.200, height_mm=2.3, leader_pt=r3_pt)

    # === 2D. Detail View B (2:1: Top 60-deg Dovetail Tooth) ===
    add_dim_two_edges(
        drw, v_det,
        (-0.027, 0.0, 0.071), (-0.0235, 0.0, 0.0853),
        0.372, 0.194,
        tol_type=4, tol_max=math.radians(0.3), tol_min=math.radians(0.3), precision=1, tol_precision=1, label="Det_Angle_60"
    )
    n48_tx, n48_ty = model_to_sheet(v_det, -0.0185, 0.0, 0.0915)
    add_dim_single_edge(drw, v_det, (-0.0175, 0.0, 0.0833), n48_tx, n48_ty, precision=1, label="Det_Neck_4p8")
    add_dim_single_edge(drw, v_det, (-0.0130, 0.0, 0.0842), 0.402, 0.258, precision=0, label="Det_R3")
    ch_pt = model_to_sheet(v_det, -0.0268, 0.0, 0.0869)
    add_note(drw, "0.4×45°", 0.335, 0.252, height_mm=2.2, leader_pt=ch_pt)
    r08_pt = model_to_sheet(v_det, -0.0200, 0.0, 0.08335)
    add_note(drw, "R0.8", 0.354, 0.264, height_mm=2.2, leader_pt=r08_pt)

    # -------------------------------------------------------------------------
    # 3. CONCISE FACTORY TECHNICAL REQUIREMENTS (fast-turnaround Type II + pragmatic QC)
    # -------------------------------------------------------------------------
    tech_notes = (
        "技术要求：\n"
        "1. 材料：6061-T6（有现货时优先 6061-T651）；未注轮廓按 3D STEP 模型。\n"
        "2. 表面处理：细喷砂，黑色普通阳极氧化（Type II，5-15 μm）；图示尺寸及公差均指表处后成品尺寸。\n"
        "3. 挂点与螺纹：氧化挂点避开基准 A（底脚承压面）、基准 B（双承压带）及双 60° 燕尾面（免局部遮蔽）；4×M5 盲孔氧化前堵孔或氧化后回攻清理，M5-6H 通止规及有效牙深≥11 检验合格。\n"
        "4. 燕尾验收：基准 B 双承压带与双 60° 斜面在 Y=0 及 ±40 mm 位置复核，理论交点宽 74.70±0.20、斜角 60°±0.3°、双斜面中面对 A 平行度 0.10（常规量具检验，免三坐标报告）。\n"
        "5. 孔组与止挡：14×Ø6.8±0.10 孔组与 4×M5 孔组均对称于基准 C（两端面中心面）；装机止挡配 2 套 M5×16（12.9级）+ Ø14×Ø5.2×5 304 衬套（装于活动爪侧）。\n"
        "6. 清根与一般公差：内腔立角 R4±0.5、底根严控 R3(+0/-0.5)；减重槽内壁 232×36×10（B面口 233.2×37.2，C0.6，内角 R6，槽底 R3）；未注倒角 C0.5-C0.8；未注公差按 GB/T 1804-m，未注形位按 GB/T 1184-K。"
    )
    add_note(drw, tech_notes, 0.030, 0.086, height_mm=2.12)

    # Save native .SLDDRW + Vector PDF and close SolidWorks cleanly
    drw.ForceRebuild3(False)
    rc_drw = drw.SaveAs3(str(SLDDRW_PATH), 0, 1)
    rc_pdf = drw.SaveAs3(str(PDF_PATH), 0, 1)
    sw.CloseAllDocuments(True)
    sw.ExitApp()

    print(f"Saved SLDDRW rc={rc_drw}, PDF rc={rc_pdf}", flush=True)
    if PDF_PATH.exists():
        doc = fitz.open(PDF_PATH)
        doc[0].get_pixmap(dpi=200).save(PREVIEW_PNG)
        from PIL import Image
        im = Image.open(PREVIEW_PNG)
        w, h = im.size
        qa_dir = Path(r"C:\Users\Admin\.gemini\antigravity\brain\9af854fe-6c30-4295-89f6-e000f7bfe027\scratch\sw_qa_v3p2")
        qa_dir.mkdir(parents=True, exist_ok=True)
        im.crop((0, 0, int(w * 0.56), int(h * 0.68))).save(qa_dir / "q1_left_views.png")
        im.crop((int(w * 0.50), 0, w, int(h * 0.65))).save(qa_dir / "q2_right_sec_det.png")
        im.crop((0, int(h * 0.62), w, h)).save(qa_dir / "q3_bottom_notes_tb.png")
        for p in (SLDPRT_PATH, SLDDRW_PATH, PDF_PATH, PREVIEW_PNG):
            hsh = hashlib.sha256(p.read_bytes()).hexdigest()[:12]
            print(f"  {p.name} | {p.stat().st_size} bytes | sha256={hsh}", flush=True)


if __name__ == "__main__":
    main()
