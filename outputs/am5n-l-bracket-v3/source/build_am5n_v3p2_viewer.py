"""Build self-contained offline 3D WebGL Assembly Viewer (am5n_l_bracket_v3p2_viewer.html)
packing real meshes of:
  - AM5N_CNC_L_Bracket_V3p2.step (V3.2 integral 60 deg Losmandy L-bracket)
  - Official ZWO AM5N_dual_saddle_assembly_20240306.STEP (body, animated movable jaws, animated knobs)
  - Real V7.2 8x PLA STLs (outputs/v7-pla-print/v7_pla_stl/)
  - Procedural LBTEK MBB-3030 breadboard, 14x M6+Ø16 washers, 2x M5+Ø14x5 stops, DC/USB-C plug keep-outs,
    MARS-6500 camera, Nikon 70-200mm f/2.8E lens, dual EAFN, and AM5N mount head reference.

Zero CDN / zero external network assets (reuses bundled Three.js from outputs/v7-assembly-review/v7-assembly.html).
"""
from __future__ import annotations

import base64
import gzip
import json
import re
import sys
import tempfile
from pathlib import Path

if any("uv\\cache\\archive-v0" in p or "uv/cache/archive-v0" in p for p in sys.path):
    sys.path = [p for p in sys.path if "envs\\soap\\Lib\\site-packages" not in p and "envs/soap/Lib/site-packages" not in p]

import build123d as bd
import numpy as np
import trimesh

OUT_DIR = Path(r"D:\BBNC\LF_calibration_v2\outputs\am5n-l-bracket-v3")
THREE_SOURCE = Path(r"D:\BBNC\LF_calibration_v2\outputs\v7-assembly-review\v7-assembly.html")
STEP_V32 = OUT_DIR / "AM5N_CNC_L_Bracket_V3p2.step"
STEP_ZWO = OUT_DIR / "vendor_reference" / "AM5N_dual_saddle_assembly_20240306.STEP"
V7_DIR = Path(r"D:\BBNC\LF_calibration_v2\outputs\v7-pla-print\v7_pla_stl")
VIEWER_HTML = OUT_DIR / "am5n_l_bracket_v3p2_viewer.html"


def export_gz_stl(shape, tol=0.10, ang=0.22) -> tuple[str, int]:
    with tempfile.NamedTemporaryFile(suffix=".stl", delete=False) as tf:
        tmp = Path(tf.name)
    try:
        bd.export_stl(shape, str(tmp), tolerance=tol, angular_tolerance=ang)
        raw = tmp.read_bytes()
        m = trimesh.load_mesh(tmp)
        n_tris = int(len(m.faces))
    finally:
        tmp.unlink(missing_ok=True)
    b64 = base64.b64encode(gzip.compress(raw, compresslevel=9)).decode("ascii")
    return b64, n_tris


def pack_meshes() -> dict:
    print("Loading V3.2 STEP & Official ZWO AM5N STEP...", flush=True)
    v3_solid = list(bd.import_step(STEP_V32).solids())[0]
    z_assy = bd.import_step(STEP_ZWO)
    z_solids = list(z_assy.solids())
    s_body = z_solids[0]
    s_jaws = bd.Compound(children=[z_solids[6], z_solids[8]])
    s_knobs = bd.Compound(children=[z_solids[7], z_solids[10], z_solids[5], z_solids[9], z_solids[2], z_solids[3]])

    # Exact double-precision jaw alignment to V3.2 Datum B (X=-27.0, rail center Z=50.0, W=74.700)
    y_seat = 21.500
    def jaw_x(sol):
        best = max(
            (
                f for f in sol.faces()
                if f.geom_type == bd.GeomType.PLANE and f.area > 50.0
                and abs(f.normal_at(f.center()).X) > 0.8 and abs(f.normal_at(f.center()).Y) > 0.4
                and f.bounding_box().max.Y > 24.0
            ),
            key=lambda f: f.area,
        )
        c = best.center()
        n = best.normal_at(c)
        return float(c.X - (n.Y / n.X) * (y_seat - c.Y))

    x_fix = jaw_x(s_body)
    x_mov_step = jaw_x(z_solids[6])
    xc = x_fix + 0.5 * 74.700
    dx_clamp = (x_fix + 74.700) - x_mov_step

    def zwo_to_v3_orient_a(sh, dx=0.0):
        s = sh.moved(bd.Location((dx, 0, 0))) if abs(dx) > 1e-9 else sh
        s = s.moved(bd.Location((-xc, -y_seat, 0)))
        s = s.rotate(bd.Axis.Z, -90).rotate(bd.Axis.X, -90)
        return s.moved(bd.Location((-27.0, 0.0, 50.0)))

    body_a = zwo_to_v3_orient_a(s_body, 0.0)
    jaws_a = zwo_to_v3_orient_a(s_jaws, dx_clamp)
    knobs_a = zwo_to_v3_orient_a(s_knobs, dx_clamp)

    meshes = {}
    for key, sh, tol, ang in [
        ("L_V3p2", v3_solid, 0.08, 0.22),
        ("AM5N_BODY", body_a, 0.14, 0.28),
        ("AM5N_JAWS", jaws_a, 0.14, 0.28),
        ("AM5N_KNOBS", knobs_a, 0.20, 0.35),
    ]:
        b64, ntris = export_gz_stl(sh, tol=tol, ang=ang)
        meshes[key] = {"gz_b64": b64, "tris": ntris}
        print(f"  Packed {key:12s}: {ntris:6d} tris, {len(b64)//1024:4d} KB b64", flush=True)

    # Pack real V7.2 8x PLA STLs already transformed into V3.2 local frame (X_m = X_b + 150, Y_m = Y_b, Z_m = Z_b)
    manifest = json.loads((V7_DIR / "manifest.json").read_text(encoding="utf-8"))
    x_opt, y_f = 12.5, -2.5
    M_map = np.array([
        [1.0, 0.0, 0.0, x_opt + 150.0],
        [0.0, 0.0, 1.0, y_f],
        [0.0, 1.0, 0.0, 100.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    v7_list = []
    for item in manifest:
        if item.get("is_tool"):
            continue
        pid = item["file"].split("_")[0]
        m = trimesh.load_mesh(V7_DIR / item["file"])
        M_tot = M_map @ np.array(item["xform_4x4"], dtype=np.float64)
        m.apply_transform(M_tot)
        raw = m.export(file_type="stl")
        b64 = base64.b64encode(gzip.compress(raw, compresslevel=9)).decode("ascii")
        v7_list.append({"id": pid, "file": item["file"], "gz_b64": b64, "tris": int(len(m.faces))})
        print(f"  Packed V7 {pid:8s}: {len(m.faces):6d} tris, {len(b64)//1024:4d} KB b64", flush=True)
    meshes["V7_LIST"] = v7_list
    return meshes


HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AM5N CNC L型支架 V3.2 · 三维装配与接口交互查看器</title>
<style>
  *{box-sizing:border-box}
  html,body{margin:0;padding:0;height:100%;background:#0e151a;color:#eaf2f6;font:13.5px/1.5 "Microsoft YaHei UI","Inter",system-ui,sans-serif;overflow:hidden}
  button,input,select{font:inherit;color:inherit}
  .app{display:flex;flex-direction:column;height:100vh;padding:10px 12px;gap:8px}
  .topbar{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px 14px;padding:8px 14px;background:#162129;border:1px solid #2b3e4a;border-radius:10px;flex:0 0 auto}
  .title-main{font-size:16px;font-weight:700;letter-spacing:-0.01em;color:#f4f9fc}
  .title-sub{font-size:11.5px;color:#93aab7}
  .status-pill{padding:3px 10px;border-radius:999px;font-size:11.5px;font-weight:700;background:#2f2514;color:#f4c977;border:1px solid #8a6427;letter-spacing:.02em}
  .main{display:grid;grid-template-columns:minmax(0,1fr) 360px;gap:10px;flex:1 1 auto;min-height:0}
  @media(max-width:1050px){.main{grid-template-columns:1fr;overflow-y:auto}}
  .stage{display:flex;flex-direction:column;background:#152028;border:1px solid #2b3e4a;border-radius:10px;overflow:hidden;min-height:0}
  .toolbar{display:flex;flex-wrap:wrap;gap:6px 10px;align-items:center;padding:8px 12px;border-bottom:1px solid #2b3e4a;background:#18252f;font-size:12px}
  .btn{padding:4px 10px;border-radius:6px;border:1px solid #354c5a;background:#1d2d38;cursor:pointer;font-size:12px;transition:background .15s,border-color .15s}
  .btn:hover{background:#273c4a;border-color:#54839c}
  .btn.active{background:#196278;border-color:#5ec4d4;color:#fff;font-weight:600}
  #canvas-host{position:relative;flex:1 1 auto;min-height:420px;background:radial-gradient(ellipse at 50% 45%,#243744 0%,#141f27 68%,#0d151b 100%);overflow:hidden}
  #canvas-host canvas{display:block;width:100%;height:100%;cursor:grab;touch-action:none}
  #canvas-host canvas:active{cursor:grabbing}
  .hud-tl{position:absolute;left:12px;top:10px;padding:7px 11px;border-radius:8px;background:rgba(14,22,28,0.82);border:1px solid rgba(94,196,212,0.36);font-size:12px;pointer-events:none;max-width:62%}
  .hud-tl b{color:#7de0ee}
  .hud-tr{position:absolute;right:12px;top:10px;padding:7px 10px;border-radius:8px;background:rgba(14,22,28,0.82);border:1px solid rgba(255,255,255,0.12);font-size:11.5px;pointer-events:none;display:flex;flex-direction:column;gap:4px}
  .lg{display:flex;align-items:center;gap:6px}
  .dot{width:10px;height:10px;border-radius:2px;display:inline-block;flex:0 0 10px}
  .hud-bl{position:absolute;left:12px;bottom:10px;padding:4px 9px;border-radius:6px;background:rgba(14,22,28,0.74);font-size:11px;color:#aac0cb;pointer-events:none}
  .hud-br{position:absolute;right:12px;bottom:10px;display:flex;gap:5px;flex-wrap:wrap}
  .controls-bar{display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center;padding:9px 12px;border-top:1px solid #2b3e4a;background:#18252f;font-size:12px}
  .ctrl{display:inline-flex;align-items:center;gap:7px}
  .ctrl input[type=range]{accent-color:#5ec4d4;width:128px;cursor:pointer}
  .mono{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-variant-numeric:tabular-nums}
  .side{display:flex;flex-direction:column;gap:10px;background:#162129;border:1px solid #2b3e4a;border-radius:10px;padding:12px 14px;overflow-y:auto;min-height:0}
  .sec{border-top:1px solid #273844;padding-top:9px}
  .sec:first-child{border-top:0;padding-top:0}
  .sec h3{margin:0 0 6px;font-size:13px;color:#ffd08a;font-weight:700}
  .chk-grid{display:grid;grid-template-columns:1fr 1fr;gap:5px 8px;font-size:12px}
  .chk{display:flex;align-items:center;gap:6px;cursor:pointer;color:#c7d8e0}
  .chk input{accent-color:#5ec4d4;cursor:pointer}
  .kv{display:grid;grid-template-columns:auto 1fr;gap:3px 10px;font-size:12px;color:#c2d4dd}
  .kv .k{color:#89a3b1}
  .kv .v{text-align:right;font-weight:600;color:#eef6fa}
  .ok-box{padding:8px 10px;border-radius:7px;background:#152a23;border:1px solid #2c6852;font-size:12px;color:#b2e8ce;line-height:1.5}
  .warn-box{padding:8px 10px;border-radius:7px;background:#2a2215;border:1px solid #785828;font-size:12px;color:#f4d59c;line-height:1.5}
  .pick-box{padding:8px 10px;border-radius:7px;background:#1b2a34;border:1px solid #355466;font-size:12px;line-height:1.5}
  .step-btns{display:grid;grid-template-columns:1fr 1fr;gap:5px}
</style>
</head>
<body>
<div class="app">
  <div class="topbar">
    <div>
      <div class="title-main">AM5N CNC 一体宽轨 L 型支架 V3.2 · 三维装配与接口查看器</div>
      <div class="title-sub">真实 B-rep 实体叠合：V3.2 L架 × 振旺原厂 AM5N 双层鞍座 STEP × LBTEK MBB-3030 × V7.2 电动变焦光场系统（总重 9.00 kg）</div>
    </div>
    <span class="status-pill">V3.2 PRE-RELEASE REVIEW VIEWER — NOT FOR MANUFACTURING</span>
  </div>

  <div class="main">
    <div class="stage">
      <div class="toolbar">
        <span style="color:#8da6b4;font-weight:600">视角与剖析：</span>
        <button type="button" class="btn active" data-cam="iso">整机等轴</button>
        <button type="button" class="btn" data-cam="dovetail">60° 燕尾剖切特写</button>
        <button type="button" class="btn" data-cam="stops">M5 止挡 &amp; DC 口特写</button>
        <button type="button" class="btn" data-cam="foot">14×M6 底脚俯视</button>
        <button type="button" class="btn" data-cam="rear">背面看鞍座/旋钮</button>
        <button type="button" class="btn" data-cam="side">右侧整机侧视</button>
        <span style="margin-left:auto;display:inline-flex;gap:5px">
          <button type="button" class="btn active" id="btn-ori-a">装法 A · 旋钮朝上 (+Z 推荐)</button>
          <button type="button" class="btn" id="btn-ori-b">装法 B · 旋钮朝下 (-Z)</button>
        </span>
      </div>

      <div id="canvas-host">
        <div class="hud-tl" id="hud-banner">正在解码真实三维实体网格...</div>
        <div class="hud-tr">
          <div class="lg"><span class="dot" style="background:#4b83b5"></span>V3.2 一体 CNC L 架 (6061-T6)</div>
          <div class="lg"><span class="dot" style="background:#c43b3b"></span>ZWO AM5N 原厂鞍座主体 (固定爪)</div>
          <div class="lg"><span class="dot" style="background:#e86b52"></span>AM5N 双活动夹爪 &amp; 锁紧旋钮</div>
          <div class="lg"><span class="dot" style="background:#42d48f"></span>2× M5×16 + Ø14×5 304 止挡套</div>
          <div class="lg"><span class="dot" style="background:#f59e0b"></span>12V DC / USB-C 插头净空包络</div>
          <div class="lg"><span class="dot" style="background:#38bdf8"></span>LBTEK MBB-3030 &amp; 14× M6+Ø16垫</div>
          <div class="lg"><span class="dot" style="background:#94a3b8"></span>V7.2 PLA + 相机/70-200E + AM5N机身</div>
        </div>
        <div class="hud-bl">左键拖动旋转 · 右键或 Shift+左键平移 · 滚轮缩放 · 点击任意零件查看尺寸与配合关系</div>
        <div class="hud-br">
          <button type="button" class="btn" id="btn-clip">开启 Y=+37mm 燕尾实时剖切</button>
          <button type="button" class="btn" id="btn-reset">复位全部滑块</button>
        </div>
      </div>

      <div class="controls-bar">
        <label class="ctrl">导轨滑移 <input id="rng-slide" type="range" min="-57.3" max="57.3" step="0.1" value="0"> <span class="mono" id="val-slide" style="width:62px">0.0 mm</span></label>
        <label class="ctrl">夹爪开合 <input id="rng-jaw" type="range" min="74.7" max="78.0" step="0.1" value="74.7"> <span class="mono" id="val-jaw" style="width:94px;white-space:nowrap">74.7 mm 夹紧</span></label>
        <label class="ctrl">爆炸拆解 <input id="rng-exp" type="range" min="0" max="100" step="1" value="0"> <span class="mono" id="val-exp" style="width:36px">0%</span></label>
        <label class="ctrl">云台俯仰 <input id="rng-pitch" type="range" min="-45" max="60" step="1" value="0"> <span class="mono" id="val-pitch" style="width:38px">0°</span></label>
      </div>
    </div>

    <aside class="side">
      <div class="sec">
        <h3>一键演示安装关系</h3>
        <div class="step-btns">
          <button type="button" class="btn" id="demo-clamp">1. 锁紧 74.7mm 贴合</button>
          <button type="button" class="btn" id="demo-stop-pos">2. 滑到 +Y 止挡极限</button>
          <button type="button" class="btn" id="demo-stop-neg">3. 滑到 -Y 止挡极限</button>
          <button type="button" class="btn" id="demo-explode">4. 爆炸看装拆顺序</button>
        </div>
      </div>

      <div class="sec">
        <h3>图层显隐</h3>
        <div class="chk-grid">
          <label class="chk"><input type="checkbox" id="chk-l" checked>V3.2 CNC L 架</label>
          <label class="chk"><input type="checkbox" id="chk-saddle" checked>AM5N 原厂鞍座</label>
          <label class="chk"><input type="checkbox" id="chk-am5head" checked>AM5N 机身参考</label>
          <label class="chk"><input type="checkbox" id="chk-fasteners" checked>14×M6 + 2×M5止挡</label>
          <label class="chk"><input type="checkbox" id="chk-ports" checked>DC / USB-C 插头</label>
          <label class="chk"><input type="checkbox" id="chk-mbb" checked>MBB-3030 面包板</label>
          <label class="chk"><input type="checkbox" id="chk-v7" checked>V7.2 支架与机镜</label>
          <label class="chk"><input type="checkbox" id="chk-ghost">L 架半透明透视</label>
        </div>
      </div>

      <div class="sec">
        <h3>实时状态与关键尺寸（原厂 STEP 实测）</h3>
        <div class="kv">
          <span class="k">当前装法</span><span class="v" id="st-ori">A · 旋钮朝上 (+Z 推荐)</span>
          <span class="k">燕尾理论锐宽 / 角度</span><span class="v mono">74.70 ±0.10 mm / 60°</span>
          <span class="k">原厂鞍座开合范围</span><span class="v mono">72.6 – 78.0 mm (余 +2.1/+3.3)</span>
          <span class="k">三维布尔干涉体积</span><span class="v mono" style="color:#6ee7b7">0.0000 mm³</span>
          <span class="k">活动止挡实测行程</span><span class="v mono" id="st-travel">±57.30 mm (满载 12.6 mm²)</span>
          <span class="k">止挡距 12V DC 孔</span><span class="v mono" style="color:#6ee7b7">56.6 mm (DC侧空置无挡)</span>
          <span class="k">旋钮距 L架 / 面包板</span><span class="v mono" id="st-knob">14.56 / 105.4 mm</span>
          <span class="k">整机质量 / 弯矩</span><span class="v mono">9.00 kg / 13.3–17.7 N·m</span>
        </div>
      </div>

      <div class="sec">
        <h3>当前点选零件详情</h3>
        <div class="pick-box" id="pick-info">在左侧 3D 画布中点击任意零件、鞍座、止挡套、螺栓或插头查看详细安装说明。</div>
      </div>

      <div class="sec">
        <h3>装机顺序要点（A1–A3 已闭合）</h3>
        <div class="ok-box">
          <b>1. 装法 A（推荐）：</b>AM5N 鞍座旋钮朝上（+Z），下方用一体固定爪直接托住 9 kg 重力；旋钮在支架顶面以上完全敞开。<br>
          <b>2. 2× M5 止挡：</b>只在<b>活动爪那一侧</b>（装法 A 用上排 Z=77.5 两孔）锁 2 套 <b>M5×16 (12.9级) + Ø14×5 304 衬套</b>，直接顶死在鞍座无口实心端面上，下排 DC 口一侧留空不装。<br>
          <b>3. 14× M6 底脚：</b>配 Ø16×1.5 平垫 + M6×25 拧入 MBB-3030 约 11.5 mm（底根 R3 留足 1.5 mm 垫圈余量）。
        </div>
      </div>
    </aside>
  </div>
</div>

<script>/*__THREE_LIB__*/</script>
<script>/*__PACKED_MESHES__*/</script>
<script>
(() => {
'use strict';
const el = id => document.getElementById(id);
const V = (x=0,y=0,z=0) => new THREE.Vector3(x,y,z);
// Coordinate helper: V3.2 Mechanical (X_m, Y_m, Z_m) -> Three.js (x_gl = X_m, y_gl = Z_m, z_gl = -Y_m)
const M2G = (xm, ym, zm) => new THREE.Vector3(xm, zm, -ym);

async function decodeGzStl(b64) {
  const binStr = atob(b64);
  const bytes = new Uint8Array(binStr.length);
  for (let i = 0; i < binStr.length; i++) bytes[i] = binStr.charCodeAt(i);
  const ds = new DecompressionStream('gzip');
  const writer = ds.writable.getWriter();
  writer.write(bytes);
  writer.close();
  const ab = await new Response(ds.readable).arrayBuffer();
  const dv = new DataView(ab);
  const count = dv.getUint32(80, true);
  const pos = new Float32Array(count * 9);
  const nrm = new Float32Array(count * 9);
  let off = 84;
  for (let i = 0; i < count; i++) {
    const nx = dv.getFloat32(off, true), ny = dv.getFloat32(off+4, true), nz = dv.getFloat32(off+8, true);
    off += 12;
    for (let k = 0; k < 3; k++) {
      const vx = dv.getFloat32(off, true), vy = dv.getFloat32(off+4, true), vz = dv.getFloat32(off+8, true);
      off += 12;
      const idx = i * 9 + k * 3;
      // Map (X_m, Y_m, Z_m) -> (X_m, Z_m, -Y_m) (det = +1)
      pos[idx] = vx; pos[idx+1] = vz; pos[idx+2] = -vy;
      nrm[idx] = nx; nrm[idx+1] = nz; nrm[idx+2] = -ny;
    }
    off += 2;
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.BufferAttribute(nrm, 3));
  g.computeBoundingSphere();
  return g;
}

const PART_INFO = {
  L_V3p2: {
    name: 'AM5N CNC 一体宽轨 L 型支架 V3.2',
    spec: '78.5 × 272 × 100 mm · 6061-T651/T6 · 1.869 kg · 黑色硬氧 Type III (25–40 μm)',
    note: '背面集成 60° Losmandy 宽轨（理论锐宽 74.70±0.10，直斜面 6.41 mm，0.4×45° 倒钝）；底脚 14×Ø6.8±0.10 贯穿孔，内腔立角 R4 / 底根 R3(+0/-0.5)。'
  },
  AM5N_BODY: {
    name: 'ZWO AM5N 原厂双层鞍座主体（真实官方 STEP）',
    spec: '130 × 95 × 27.3 mm · 固定 60° 夹爪高 5.8 mm · 基准 B 双承压带 Y=21.5',
    note: '下方一体固定爪承托 9 kg 重力；固定侧承压带宽 6.37 mm、活动侧 7.07 mm；实测与 V3.2 三维布尔干涉为 0.0000 mm³。'
  },
  AM5N_JAWS: {
    name: 'ZWO AM5N 双活动夹爪（真实官方 STEP）',
    spec: '开合范围 72.6 – 78.0 mm · 60° 斜面接触长 5.30 mm · 背面退让 0.30 mm',
    note: '夹紧 V3.2 (74.70 mm) 时距最小闭合余 +2.10 mm、距全开余 +3.30 mm；可拖动下方“夹爪开合”滑块直观观察张开行程。'
  },
  AM5N_KNOBS: {
    name: 'AM5N 双锁紧旋钮（真实官方 STEP）',
    spec: '装法 A 距 L 架 14.56 mm、距面包板 105.4 mm · 全开位置 Z=103–128 mm',
    note: '推荐旋钮朝上（装法 A），拧紧空间完全敞开；即便反装旋钮朝下（装法 B），离 MBB-3030 面包板也仍有 26.13 mm 净空。'
  },
  AM5N_HEAD: {
    name: 'ZWO AM5N 谐波云台机身（按原厂尺寸图参考）',
    spec: '103 × 98 × 178 mm · 无重锤额定 15 kg / 30 N·m（本套总载 9.00 kg / 13.3–17.7 N·m）',
    note: '在经纬/侧挂模式下，赤纬端竖直侧挂，L 架把竖直鞍座转成水平面包板承载平面；拖动“云台俯仰”滑块可预览俯仰扫掠。'
  },
  M5_STOP: {
    name: '防脱止挡组件 × 2 套（V3.2 A1 修订定型）',
    spec: 'ISO 4762 M5×16 (12.9级) + 304 衬套 Ø14×Ø5.2×5.0 · 装于活动爪侧 Y=±128.5',
    note: '两端可调行程 ±57.3 mm；精准顶在鞍座无口实心端面上（投影承压 12.6–17.3 mm²，单颗 M5 剪切强度 >9 kN），距 12V DC 口 56.6 mm 彻底无干涉。'
  },
  M6_BOLT: {
    name: '底脚联接螺栓 × 14 套',
    spec: 'M6×25 (12.9级) + Ø16×1.5 平垫 · 前排 10 颗 + 翼部 4 颗',
    note: '穿透 12 mm 底脚 + 1.5 mm 平垫后拧入 MBB-3030 约 11.5 mm；14 颗垫圈边缘距 R3 底根均留有 ≥1.50 mm 完整平面余量。'
  },
  PORT_DC: {
    name: '鞍座 12V DC 5521 供电口与直插头包络',
    spec: '位于固定爪一侧 +Y 端面（距基准 B 7.7 mm）· 示意 Ø11×28 mm 直头',
    note: '因下排 DC 侧 M5 孔空置不装止挡，该端 DC 插拔空间完全畅通；实际走线仍建议配弯头 5521 电源线减少外伸。'
  },
  PORT_USBC: {
    name: '鞍座 USB-C 过轴口与插头包络',
    spec: '位于 +Y 端面居中（距基准 B 15.9 mm）· 示意 12×6×24 mm 插头',
    note: '深藏在 Vixen 槽底下方，与 L 架和止挡均有 >15 mm 宽裕净空。'
  },
  MBB3030: {
    name: '麓邦 LBTEK MBB-3030 光学面包板',
    spec: '300 × 300 × 12.7 mm · 6061-T6 黑色阳极 · 12×12 M6 孔阵（25 mm 距，边距 12.5 mm）',
    note: 'L 架立壁内面紧贴面包板左缘 X=0，14 孔全部精准落孔；C1L 距 L 架中桥最近净空 18.50 mm。'
  },
  V7_RIG: {
    name: 'V7.2 电动变焦光场相机系统（8 件真实 PLA STL + 机镜）',
    spec: 'MARS-6500 (1.31 kg) + Nikon 70–200E (1.43 kg) + 双 EAFN · 光轴高 Z=100 mm',
    note: '侧挂前别忘落实两项 V7.2 联动改造：C1L/C1R 内侧垫圈边拓宽 2–3 mm，以及 C4 增加相机反向压紧约束（避免俯仰卸载压到 F 卡口）。'
  }
};

const host = el('canvas-host');
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.localClippingEnabled = false;
host.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(36, 1.5, 1, 4000);
scene.add(new THREE.AmbientLight(0xe6f2fa, 0.90));
const dir1 = new THREE.DirectionalLight(0xffffff, 0.95); dir1.position.set(280, 420, 320); scene.add(dir1);
const dir2 = new THREE.DirectionalLight(0x9bd4f2, 0.65); dir2.position.set(-340, 240, -280); scene.add(dir2);
const dir3 = new THREE.DirectionalLight(0xffe6cc, 0.42); dir3.position.set(-180, -220, 220); scene.add(dir3);

// Real-time clipping plane at Y_m = +37.0 mm -> z_gl = -37.0 mm (normal pointing +z_gl keeps Y_m <= +37.0)
const clipPlane = new THREE.Plane(new THREE.Vector3(0, 0, 1), 37.0);

const pitchPivot = new THREE.Group();
// Rotate around approximate AM5N DEC/altitude axis at X_m = -77, Z_m = 50 -> (x_gl=-77, y_gl=50, z_gl=0)
pitchPivot.position.set(-77, 50, 0);
scene.add(pitchPivot);

const world = new THREE.Group();
world.position.set(77, -50, 0);
pitchPivot.add(world);

// Sub-groups for live motion!
const saddleOrientGroup = new THREE.Group(); // Flips 180 deg around X_gl at rail center (X_m=-27, Z_m=50) for Orient A vs B!
saddleOrientGroup.position.set(-27, 50, 0);
world.add(saddleOrientGroup);

const saddleInner = new THREE.Group();
saddleInner.position.set(27, -50, 0);
saddleOrientGroup.add(saddleInner);

const am5HeadGroup = new THREE.Group();
saddleInner.add(am5HeadGroup);

const saddleBodyGroup = new THREE.Group();
saddleInner.add(saddleBodyGroup);

const saddleMovGroup = new THREE.Group(); // Moves along +y_gl (+Z_m in Orient A) with jaw opening!
saddleInner.add(saddleMovGroup);

const portsGroup = new THREE.Group();
saddleInner.add(portsGroup);

// Sliding payload group (L-bracket + MBB-3030 + 14xM6 + 2xM5 stops + V7.2) slides along Y_m (-z_gl)!
const railSlideGroup = new THREE.Group();
world.add(railSlideGroup);

const lBracketGroup = new THREE.Group();
railSlideGroup.add(lBracketGroup);

const m5StopsGroup = new THREE.Group();
railSlideGroup.add(m5StopsGroup);

const m6BoltsGroup = new THREE.Group();
railSlideGroup.add(m6BoltsGroup);

const mbbGroup = new THREE.Group();
railSlideGroup.add(mbbGroup);

const v7Group = new THREE.Group();
railSlideGroup.add(v7Group);

// Subtle grid floor far below
const grid = new THREE.GridHelper(640, 32, 0x324957, 0x1e2e38);
grid.position.set(60, -110, 0);
scene.add(grid);

function tagPick(obj, pid) {
  obj.traverse(n => { n.userData.pid = pid; });
  return obj;
}

const state = {
  slideMm: 0.0,
  jawMm: 74.7,
  explode: 0.0,
  pitchDeg: 0.0,
  orient: 'A',
  clip: false,
  ghostL: false,
};

let lMeshMat = null;
const m5StopNodes = []; // [{grp, ySign}]

function buildProceduralGeometry() {
  // 1. AM5N Harmonic Mount Head schematic (behind saddle X_m = -50.5 to -150, Z_m centered at 50)
  const headMat = new THREE.MeshStandardMaterial({ color: 0x556470, roughness: 0.55, metalness: 0.35, transparent: true, opacity: 0.36, clippingPlanes: [clipPlane] });
  const decPuck = new THREE.Mesh(new THREE.CylinderGeometry(49, 49, 26, 36), headMat);
  decPuck.rotation.z = Math.PI / 2;
  decPuck.position.copy(M2G(-50.5 - 13, 0, 50));
  am5HeadGroup.add(decPuck);
  const bodyBox = new THREE.Mesh(new THREE.BoxGeometry(98, 103, 102), headMat);
  bodyBox.position.copy(M2G(-50.5 - 26 - 49, 0, 50));
  am5HeadGroup.add(bodyBox);
  const raCol = new THREE.Mesh(new THREE.CylinderGeometry(44, 52, 95, 32), headMat);
  raCol.position.copy(M2G(-125, 0, -45));
  am5HeadGroup.add(raCol);
  tagPick(am5HeadGroup, 'AM5N_HEAD');

  // 2. DC 12V & USB-C Plug Keep-Out Models on +Y_m (+65) saddle end face (in Orient A)
  const dcMat = new THREE.MeshStandardMaterial({ color: 0xf59e0b, roughness: 0.35, metalness: 0.1, transparent: true, opacity: 0.72 });
  const dcPlug = new THREE.Mesh(new THREE.CylinderGeometry(5.5, 5.5, 28, 20), dcMat);
  dcPlug.rotation.x = Math.PI / 2;
  dcPlug.position.copy(M2G(-34.70, 65.0 + 14.0, 14.15));
  tagPick(dcPlug, 'PORT_DC');
  portsGroup.add(dcPlug);

  const usbMat = new THREE.MeshStandardMaterial({ color: 0x06b6d4, roughness: 0.35, metalness: 0.1, transparent: true, opacity: 0.72 });
  const usbPlug = new THREE.Mesh(new THREE.BoxGeometry(6.0, 12.0, 24.0), usbMat);
  usbPlug.position.copy(M2G(-42.89, 65.0 + 12.0, 49.40));
  tagPick(usbPlug, 'PORT_USBC');
  portsGroup.add(usbPlug);

  // 3. LBTEK MBB-3030 Breadboard (300x300x12.7 mm, X_m in [0,300], Y_m in [-150,150], Z_m in [-12.7, 0])
  const mbbMat = new THREE.MeshStandardMaterial({ color: 0x202b33, roughness: 0.65, metalness: 0.45 });
  const boardMesh = new THREE.Mesh(new THREE.BoxGeometry(300, 12.7, 300), mbbMat);
  boardMesh.position.copy(M2G(150, 0, -6.35));
  mbbGroup.add(boardMesh);
  // Subtle edge wireframe + 12x12 M6 hole markers on top face Z_m = +0.1
  const edgeGeo = new THREE.EdgesGeometry(new THREE.BoxGeometry(300.2, 12.9, 300.2));
  const edgeLine = new THREE.LineSegments(edgeGeo, new THREE.LineBasicMaterial({ color: 0x4ea3c7, transparent: true, opacity: 0.55 }));
  edgeLine.position.copy(M2G(150, 0, -6.35));
  mbbGroup.add(edgeLine);

  const holeGeo = new THREE.CircleGeometry(2.6, 10);
  holeGeo.rotateX(-Math.PI / 2);
  const holeMat = new THREE.MeshBasicMaterial({ color: 0x647b8c });
  const inst = new THREE.InstancedMesh(holeGeo, holeMat, 144);
  const dummy = new THREE.Object3D();
  let idx = 0;
  for (let ix = 0; ix < 12; ix++) {
    for (let iy = 0; iy < 12; iy++) {
      dummy.position.copy(M2G(12.5 + ix * 25.0, -137.5 + iy * 25.0, 0.12));
      dummy.updateMatrix();
      inst.setMatrixAt(idx++, dummy.matrix);
    }
  }
  inst.instanceMatrix.needsUpdate = true;
  mbbGroup.add(inst);
  tagPick(mbbGroup, 'MBB3030');

  // 4. 14x M6x25 SHCS + Ø16x1.5 Flat Washers on L-bracket foot
  const footHoles = [];
  for (const y of [-112.5,-87.5,-62.5,-37.5,-12.5,12.5,37.5,62.5,87.5,112.5]) footHoles.push([12.5, y]);
  for (const y of [-112.5,-87.5,87.5,112.5]) footHoles.push([37.5, y]);
  const steelMat = new THREE.MeshStandardMaterial({ color: 0xd0dbe3, roughness: 0.28, metalness: 0.78 });
  const blackBoltMat = new THREE.MeshStandardMaterial({ color: 0x3b4852, roughness: 0.35, metalness: 0.72 });
  const wGeo = new THREE.CylinderGeometry(8.0, 8.0, 1.5, 20);
  const headGeo = new THREE.CylinderGeometry(5.0, 5.0, 6.0, 18);
  const shankGeo = new THREE.CylinderGeometry(3.0, 3.0, 25.0, 14);
  for (const [hx, hy] of footHoles) {
    const g = new THREE.Group();
    const w = new THREE.Mesh(wGeo, steelMat); w.position.copy(M2G(hx, hy, 12.75));
    const hd = new THREE.Mesh(headGeo, blackBoltMat); hd.position.copy(M2G(hx, hy, 16.5));
    const sh = new THREE.Mesh(shankGeo, blackBoltMat); sh.position.copy(M2G(hx, hy, 13.5 - 12.5));
    g.add(w, hd, sh);
    m6BoltsGroup.add(g);
  }
  tagPick(m6BoltsGroup, 'M6_BOLT');

  // 5. 2x Active M5x16 (12.9) SHCS + Ø14x5 304 Stop Collars (auto-switch Z=77.5 vs Z=22.5!)
  const collarMat = new THREE.MeshStandardMaterial({ color: 0x34d399, roughness: 0.28, metalness: 0.65 });
  const m5HeadMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.32, metalness: 0.78 });
  for (const ySign of [-1, 1]) {
    const sg = new THREE.Group();
    const col = new THREE.Mesh(new THREE.CylinderGeometry(7.0, 7.0, 5.0, 24), collarMat);
    col.rotation.z = Math.PI / 2;
    col.position.set(-29.5, 0, 0);
    const m5h = new THREE.Mesh(new THREE.CylinderGeometry(4.25, 4.25, 5.0, 18), m5HeadMat);
    m5h.rotation.z = Math.PI / 2;
    m5h.position.set(-34.5, 0, 0);
    const m5s = new THREE.Mesh(new THREE.CylinderGeometry(2.5, 2.5, 16.0, 14), m5HeadMat);
    m5s.rotation.z = Math.PI / 2;
    m5s.position.set(-24.0, 0, 0);
    sg.add(col, m5h, m5s);
    sg.position.set(0, 77.5, -ySign * 128.5);
    tagPick(sg, 'M5_STOP');
    m5StopsGroup.add(sg);
    m5StopNodes.push({ grp: sg, ySign });
  }

  // 6. Schematic MARS-6500 Camera + Nikon 70-200mm f/2.8E Lens + Dual ZWO EAFN (X_m=162.5, Y_m=-2.5, Z_m=100)
  const camMat = new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.48, metalness: 0.42 });
  const cam = new THREE.Mesh(new THREE.BoxGeometry(85, 85, 141.2), camMat);
  cam.position.copy(M2G(162.5, -2.5 - 70.6, 100.0));
  v7Group.add(cam);
  const lensMat = new THREE.MeshStandardMaterial({ color: 0x1e252b, roughness: 0.42, metalness: 0.50 });
  const lens = new THREE.Mesh(new THREE.CylinderGeometry(44.2, 37.5, 202.5, 32), lensMat);
  lens.rotation.x = Math.PI / 2;
  lens.position.copy(M2G(162.5, -2.5 + 101.25, 100.0));
  v7Group.add(lens);
  const ringMat = new THREE.MeshStandardMaterial({ color: 0xd4a442, roughness: 0.35, metalness: 0.65 });
  const goldRing = new THREE.Mesh(new THREE.CylinderGeometry(44.6, 44.6, 4.0, 32), ringMat);
  goldRing.rotation.x = Math.PI / 2;
  goldRing.position.copy(M2G(162.5, -2.5 + 186.0, 100.0));
  v7Group.add(goldRing);
  const eafMat = new THREE.MeshStandardMaterial({ color: 0xb93838, roughness: 0.38, metalness: 0.55 });
  for (const [ex, ey] of [[162.5 - 67.2, 48], [162.5 + 67.2, 108]]) {
    const eaf = new THREE.Mesh(new THREE.BoxGeometry(41, 52, 60), eafMat);
    eaf.position.copy(M2G(ex, ey, 95));
    v7Group.add(eaf);
  }
  tagPick(v7Group, 'V7_RIG');
}

function applyState() {
  // Orientation A (Knobs UP +Z) vs B (Knobs DOWN -Z)
  saddleOrientGroup.rotation.x = (state.orient === 'A') ? 0 : Math.PI;
  const activeStopZ = (state.orient === 'A') ? 77.5 : 22.5;
  for (const n of m5StopNodes) n.grp.position.y = activeStopZ;

  // Pitch rotation around AM5N DEC axis
  pitchPivot.rotation.x = THREE.MathUtils.degToRad(state.pitchDeg);

  // Movable jaw opening (74.70 clamped -> 78.00 open = +3.3 mm along +Z_m in saddle local frame)
  const djaw = state.jawMm - 74.7;
  saddleMovGroup.position.y = djaw;

  // Explode & Rail Slide
  const ex = state.explode / 100.0;
  railSlideGroup.position.z = -state.slideMm; // +Y_m slide moves -z_gl
  saddleOrientGroup.position.x = -27.0 - ex * 55.0;
  lBracketGroup.position.y = ex * 28.0;
  m5StopsGroup.position.y = ex * 28.0;
  m5StopsGroup.position.x = -ex * 26.0;
  m6BoltsGroup.position.y = ex * 65.0;
  v7Group.position.y = ex * 75.0;

  // Clipping plane toggle
  renderer.localClippingEnabled = state.clip;
  el('btn-clip').classList.toggle('active', state.clip);
  el('btn-clip').textContent = state.clip ? '关闭 Y=+37mm 剖切面' : '开启 Y=+37mm 燕尾实时剖切';

  // Ghost L-bracket toggle
  if (lMeshMat) {
    lMeshMat.transparent = state.ghostL;
    lMeshMat.opacity = state.ghostL ? 0.36 : 1.0;
    lMeshMat.depthWrite = !state.ghostL;
    lMeshMat.needsUpdate = true;
  }

  // Visibility checkboxes
  lBracketGroup.visible = el('chk-l').checked;
  saddleBodyGroup.visible = el('chk-saddle').checked;
  saddleMovGroup.visible = el('chk-saddle').checked;
  am5HeadGroup.visible = el('chk-am5head').checked;
  m6BoltsGroup.visible = el('chk-fasteners').checked;
  m5StopsGroup.visible = el('chk-fasteners').checked;
  portsGroup.visible = el('chk-ports').checked;
  mbbGroup.visible = el('chk-mbb').checked;
  v7Group.visible = el('chk-v7').checked;

  // HUD & inspector live readouts
  el('val-slide').textContent = `${state.slideMm >= 0 ? '+' : ''}${state.slideMm.toFixed(1)} mm`;
  el('val-jaw').textContent = `${state.jawMm.toFixed(1)} mm ${state.jawMm <= 74.75 ? '夹紧' : '张开'}`;
  el('val-exp').textContent = `${Math.round(state.explode)}%`;
  el('val-pitch').textContent = `${state.pitchDeg}°`;
  el('st-ori').textContent = state.orient === 'A' ? 'A · 旋钮朝上 (+Z 推荐)' : 'B · 旋钮朝下 (-Z)';
  el('st-knob').textContent = state.orient === 'A' ? '14.56 / 105.4 mm' : '14.56 / 26.13 mm';
  el('btn-ori-a').classList.toggle('active', state.orient === 'A');
  el('btn-ori-b').classList.toggle('active', state.orient === 'B');
  const nearStop = Math.abs(state.slideMm) >= 56.8;
  el('hud-banner').innerHTML = nearStop
    ? `<b>已顶到 ${state.slideMm > 0 ? '-Y' : '+Y'} 端 M5+Ø14×5 止挡极限（±57.3 mm）</b> · 顶靠鞍座实心端面，DC 口留空 56.6 mm`
    : `<b>V3.2 三维实装</b> · 装法 ${state.orient} · 滑移 ${state.slideMm >= 0 ? '+' : ''}${state.slideMm.toFixed(1)} mm · 夹爪 ${state.jawMm.toFixed(1)} mm${state.clip ? ' · <b>已开启 Y=+37mm 剖切</b>' : ''}`;
}

// Orbit Camera (default looks from front-left so L-bracket, AM5N saddle, knobs, 14xM6, M5 stop & DC port are all unobstructed!)
const camState = { theta: 2.38, phi: 0.34, dist: 500, target: M2G(35, 10, 52) };
const camGoal = { active: false, theta: 2.38, phi: 0.34, dist: 500, target: M2G(35, 10, 52) };

function updateCamera() {
  const ct = Math.cos(camState.theta), st = Math.sin(camState.theta);
  const cp = Math.cos(camState.phi), sp = Math.sin(camState.phi);
  camera.position.set(
    camState.target.x + camState.dist * cp * st,
    camState.target.y + camState.dist * sp,
    camState.target.z + camState.dist * cp * ct
  );
  camera.lookAt(camState.target);
}

const PRESETS = {
  iso:      { theta: 2.38, phi: 0.34, dist: 500, target: M2G(35, 10, 52), clip: false },
  dovetail: { theta: 2.98, phi: 0.06, dist: 165, target: M2G(-22, 37, 50), clip: true },
  stops:    { theta: 3.72, phi: 0.22, dist: 190, target: M2G(-28, 72, 48), clip: false },
  foot:     { theta: 0.02, phi: 1.46, dist: 410, target: M2G(45, 0, 12), clip: false },
  rear:     { theta: -1.18, phi: 0.28, dist: 380, target: M2G(-35, 0, 60), clip: false },
  side:     { theta: 1.54, phi: 0.08, dist: 520, target: M2G(100, 15, 65), clip: false },
};

function goPreset(key) {
  const p = PRESETS[key];
  if (!p) return;
  document.querySelectorAll('[data-cam]').forEach(b => b.classList.toggle('active', b.dataset.cam === key));
  camGoal.theta = p.theta; camGoal.phi = p.phi; camGoal.dist = p.dist;
  camGoal.target.copy(p.target);
  camGoal.active = true;
  if (typeof p.clip === 'boolean') {
    state.clip = p.clip;
    applyState();
  }
}

document.querySelectorAll('[data-cam]').forEach(b => b.addEventListener('click', () => goPreset(b.dataset.cam)));
el('btn-ori-a').addEventListener('click', () => { state.orient = 'A'; applyState(); });
el('btn-ori-b').addEventListener('click', () => { state.orient = 'B'; applyState(); });
el('btn-clip').addEventListener('click', () => { state.clip = !state.clip; applyState(); });
el('btn-reset').addEventListener('click', () => {
  state.slideMm = 0; state.jawMm = 74.7; state.explode = 0; state.pitchDeg = 0; state.clip = false;
  el('rng-slide').value = 0; el('rng-jaw').value = 74.7; el('rng-exp').value = 0; el('rng-pitch').value = 0;
  applyState(); goPreset('iso');
});
el('rng-slide').addEventListener('input', e => { state.slideMm = Number(e.target.value); applyState(); });
el('rng-jaw').addEventListener('input', e => { state.jawMm = Number(e.target.value); applyState(); });
el('rng-exp').addEventListener('input', e => { state.explode = Number(e.target.value); applyState(); });
el('rng-pitch').addEventListener('input', e => { state.pitchDeg = Number(e.target.value); applyState(); });
['chk-l','chk-saddle','chk-am5head','chk-fasteners','chk-ports','chk-mbb','chk-v7'].forEach(id => el(id).addEventListener('change', applyState));
el('chk-ghost').addEventListener('change', e => { state.ghostL = e.target.checked; applyState(); });

// Demo quick buttons
el('demo-clamp').addEventListener('click', () => {
  state.slideMm = 0; state.jawMm = 74.7; state.explode = 0; state.pitchDeg = 0;
  el('rng-slide').value = 0; el('rng-jaw').value = 74.7; el('rng-exp').value = 0; el('rng-pitch').value = 0;
  goPreset('dovetail'); applyState();
});
el('demo-stop-pos').addEventListener('click', () => {
  state.slideMm = -57.3; state.jawMm = 74.7; state.explode = 0;
  el('rng-slide').value = -57.3; el('rng-jaw').value = 74.7; el('rng-exp').value = 0;
  state.clip = false; goPreset('stops'); applyState();
});
el('demo-stop-neg').addEventListener('click', () => {
  state.slideMm = +57.3; state.jawMm = 74.7; state.explode = 0;
  el('rng-slide').value = 57.3; el('rng-jaw').value = 74.7; el('rng-exp').value = 0;
  state.clip = false;
  camGoal.theta = -2.60; camGoal.phi = 0.22; camGoal.dist = 210;
  camGoal.target.copy(M2G(-30, -68, 55)); camGoal.active = true;
  applyState();
});
el('demo-explode').addEventListener('click', () => {
  state.slideMm = 0; state.jawMm = 78.0; state.explode = 75; state.clip = false;
  el('rng-slide').value = 0; el('rng-jaw').value = 78.0; el('rng-exp').value = 75;
  goPreset('iso'); applyState();
});

// Pointer orbit / pan / pick
let dragMode = null, downX = 0, downY = 0, moved = false;
const raycaster = new THREE.Raycaster();
const cvs = renderer.domElement;
cvs.addEventListener('contextmenu', e => e.preventDefault());
cvs.addEventListener('pointerdown', e => {
  camGoal.active = false;
  dragMode = (e.button === 2 || e.shiftKey) ? 'pan' : 'orbit';
  downX = e.clientX; downY = e.clientY; moved = false;
  cvs.setPointerCapture(e.pointerId);
});
cvs.addEventListener('pointermove', e => {
  if (!dragMode) return;
  const dx = e.clientX - downX, dy = e.clientY - downY;
  if (Math.hypot(dx, dy) > 3) moved = true;
  if (dragMode === 'orbit') {
    camState.theta -= dx * 0.007;
    camState.phi = Math.max(-1.45, Math.min(1.50, camState.phi + dy * 0.007));
  } else {
    const sc = camState.dist * 0.0014;
    const right = new THREE.Vector3().crossVectors(camera.getWorldDirection(V()), camera.up).normalize();
    const up = camera.up.clone().normalize();
    camState.target.addScaledVector(right, -dx * sc).addScaledVector(up, dy * sc);
  }
  downX = e.clientX; downY = e.clientY;
});
cvs.addEventListener('pointerup', e => {
  if (!moved && dragMode === 'orbit') {
    const r = cvs.getBoundingClientRect();
    const ndc = new THREE.Vector2(((e.clientX - r.left)/r.width)*2 - 1, -((e.clientY - r.top)/r.height)*2 + 1);
    raycaster.setFromCamera(ndc, camera);
    const hits = raycaster.intersectObjects(scene.children, true).filter(h => h.object.visible && h.object.userData.pid);
    if (hits.length) {
      const info = PART_INFO[hits[0].object.userData.pid];
      if (info) {
        el('pick-info').innerHTML = `<div style="font-weight:700;color:#7de0ee">${info.name}</div><div class="mono" style="margin:3px 0;color:#ffd08a">${info.spec}</div><div>${info.note}</div>`;
      }
    }
  }
  dragMode = null;
});
cvs.addEventListener('wheel', e => {
  e.preventDefault();
  camGoal.active = false;
  camState.dist = Math.max(70, Math.min(1200, camState.dist * Math.exp(e.deltaY * 0.001)));
}, { passive: false });

function onResize() {
  const w = host.clientWidth || 960, h = host.clientHeight || 600;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h, false);
}
window.addEventListener('resize', onResize);

function animate() {
  requestAnimationFrame(animate);
  if (camGoal.active) {
    camState.theta += (camGoal.theta - camState.theta) * 0.16;
    camState.phi   += (camGoal.phi   - camState.phi)   * 0.16;
    camState.dist  += (camGoal.dist  - camState.dist)  * 0.16;
    camState.target.lerp(camGoal.target, 0.16);
    if (Math.abs(camGoal.theta - camState.theta) < 1e-3 && Math.abs(camGoal.dist - camState.dist) < 0.2) camGoal.active = false;
  }
  updateCamera();
  renderer.render(scene, camera);
}

(async function boot() {
  onResize();
  buildProceduralGeometry();

  const clips = [clipPlane];
  const gL = await decodeGzStl(PACKED_MESHES.L_V3p2.gz_b64);
  lMeshMat = new THREE.MeshStandardMaterial({ color: 0x4b83b5, roughness: 0.34, metalness: 0.62, side: THREE.DoubleSide, clippingPlanes: clips });
  lBracketGroup.add(tagPick(new THREE.Mesh(gL, lMeshMat), 'L_V3p2'));

  const gBody = await decodeGzStl(PACKED_MESHES.AM5N_BODY.gz_b64);
  const matBody = new THREE.MeshStandardMaterial({ color: 0xb83232, roughness: 0.36, metalness: 0.56, side: THREE.DoubleSide, clippingPlanes: clips });
  saddleBodyGroup.add(tagPick(new THREE.Mesh(gBody, matBody), 'AM5N_BODY'));

  const gJaws = await decodeGzStl(PACKED_MESHES.AM5N_JAWS.gz_b64);
  const matJaws = new THREE.MeshStandardMaterial({ color: 0xef6c4d, roughness: 0.32, metalness: 0.58, side: THREE.DoubleSide, clippingPlanes: clips });
  saddleMovGroup.add(tagPick(new THREE.Mesh(gJaws, matJaws), 'AM5N_JAWS'));

  const gKnobs = await decodeGzStl(PACKED_MESHES.AM5N_KNOBS.gz_b64);
  const matKnobs = new THREE.MeshStandardMaterial({ color: 0xd9483b, roughness: 0.38, metalness: 0.45 });
  saddleMovGroup.add(tagPick(new THREE.Mesh(gKnobs, matKnobs), 'AM5N_KNOBS'));

  const v7Mat = new THREE.MeshStandardMaterial({ color: 0x7c8f9e, roughness: 0.58, metalness: 0.12 });
  for (const item of PACKED_MESHES.V7_LIST) {
    const gv = await decodeGzStl(item.gz_b64);
    v7Group.add(tagPick(new THREE.Mesh(gv, v7Mat), 'V7_RIG'));
  }

  // Support URL query params for deterministic QA views (?view=iso|dovetail|stops|foot&slide=0&exp=0&ori=A)
  const qp = new URLSearchParams(window.location.search);
  if (qp.has('slide')) { state.slideMm = Number(qp.get('slide')); el('rng-slide').value = state.slideMm; }
  if (qp.has('jaw'))   { state.jawMm = Number(qp.get('jaw')); el('rng-jaw').value = state.jawMm; }
  if (qp.has('exp'))   { state.explode = Number(qp.get('exp')); el('rng-exp').value = state.explode; }
  if (qp.has('ori'))   { state.orient = qp.get('ori') === 'B' ? 'B' : 'A'; }
  if (qp.has('view') && PRESETS[qp.get('view')]) {
    const key = qp.get('view');
    const p = PRESETS[key];
    document.querySelectorAll('[data-cam]').forEach(b => b.classList.toggle('active', b.dataset.cam === key));
    camState.theta = p.theta; camState.phi = p.phi; camState.dist = p.dist;
    camState.target.copy(p.target);
    state.clip = !!p.clip;
  }
  applyState();
  updateCamera();
  renderer.render(scene, camera);
  window.__VIEWER_READY__ = true;
  requestAnimationFrame(animate);
})();
})();
</script>
</body>
</html>
"""


def main():
    ref_html = THREE_SOURCE.read_text(encoding="utf-8")
    scripts = re.findall(r"<script>([\s\S]*?)</script>", ref_html)
    three_js = scripts[0]
    assert "Three.js Authors" in three_js, "Expected bundled Three.js in v7-assembly.html"

    meshes = pack_meshes()
    packed_js = "const PACKED_MESHES = " + json.dumps(meshes, separators=(",", ":")) + ";"
    html = HTML_TEMPLATE.replace("/*__THREE_LIB__*/", three_js).replace("/*__PACKED_MESHES__*/", packed_js)
    VIEWER_HTML.write_text(html, encoding="utf-8")
    print(f"Wrote self-contained 3D Viewer: {VIEWER_HTML} ({VIEWER_HTML.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
