// Lab 6: 90-min thermal, 7-hr thermal state curve, TEC 15C overnight series, and pos_002 occlusion replay
(function () {
  "use strict";
  const D = window.MONOGRAPH_DATA && window.MONOGRAPH_DATA.ch6;
  if (!D) return;

  const tabBtns = document.querySelectorAll("#l6_tab_btns .seg-btn");
  const occCtrl = document.getElementById("l6_occ_ctrl");
  const frameSlider = document.getElementById("l6_frame");
  const frameV = document.getElementById("l6_frame_v");
  const gateBtn = document.getElementById("l6_gate_btn");
  const lTitle = document.getElementById("l6_left_title");
  const lTag = document.getElementById("l6_left_tag");
  const rTitle = document.getElementById("l6_right_title");
  const rTag = document.getElementById("l6_right_tag");
  const readout = document.getElementById("l6_readout");
  const foot = document.getElementById("l6_foot");
  const cLeft = document.getElementById("l6_left_canvas");
  const cRight = document.getElementById("l6_right_canvas");

  let activeTab = "th90";
  let gateOn = true;

  function renderTh90() {
    lTitle.textContent = "1. 12/03 冷开机前 90 分钟四路估计器相对漂移 (mpx)";
    lTag.textContent = "117.16 m 固定 B1 · 29 槽";
    rTitle.textContent = "2. 冷机漂移随空间频段分裂：低频漂幅远大于高频";
    rTag.textContent = "前 45 min 剧烈滑移";

    const s = D.thermal_90min;
    const pad = { l: 50, r: 16, t: 22, b: 36 };
    const { ctx: c1, w: w1, h: h1, p } = window.MonographUI.prepCanvas(cLeft, 255);
    const allY = s.flatMap((r) => [r.d_bp_mpx, r.d_jf_mpx, r.d_ecc_mpx, r.d_esf_mpx]);
    const yMin = Math.floor(Math.min(...allY) - 4);
    const yMax = Math.ceil(Math.max(...allY) + 4);
    const ax1 = window.MonographUI.drawAxes(c1, pad, w1, h1, p, {
      xMin: 0, xMax: 92, yMin, yMax,
      nx: 6, ny: 5,
      xTicks: [0, 15, 30, 45, 60, 75, 90].map((v) => ({ v, label: v + "m" })),
      yTicks: [yMin, (yMin + yMax) / 2, yMax].map((v) => ({ v, label: v.toFixed(0) })),
      xLabel: "冷开机时长 (min)",
      yLabel: "相对 t=0 漂移 ΔD (mpx)",
    });

    const plotS = (key, col) => {
      c1.strokeStyle = col; c1.lineWidth = 2.2;
      c1.beginPath();
      s.forEach((r, i) => {
        const px = ax1.xMap(r.t_min), py = ax1.yMap(r[key]);
        if (i === 0) c1.moveTo(px, py); else c1.lineTo(px, py);
      });
      c1.stroke();
    };
    plotS("d_esf_mpx", p.red);
    plotS("d_ecc_mpx", p.amber);
    plotS("d_jf_mpx", p.purple);
    plotS("d_bp_mpx", p.blue);

    c1.font = '10.5px -apple-system, "PingFang SC", sans-serif';
    c1.textAlign = "left";
    c1.fillStyle = p.blue; c1.fillText("━ FFT-BP 45v (高频)", pad.l + 8, pad.t + 14);
    c1.fillStyle = p.purple; c1.fillText("━ JF49", pad.l + 135, pad.t + 14);
    c1.fillStyle = p.amber; c1.fillText("━ 2D-ECC", pad.l + 8, pad.t + 29);
    c1.fillStyle = p.red; c1.fillText("━ Fixed-ESF (低频)", pad.l + 86, pad.t + 29);

    // Right: end-to-end 90min range comparison bar chart
    const { ctx: c2, w: w2, h: h2 } = window.MonographUI.prepCanvas(cRight, 255);
    const spanOf = (k) => {
      const arr = s.map((r) => r[k]);
      return Math.max(...arr) - Math.min(...arr);
    };
    const items = [
      { lbl: "FFT-BP 45v", v: spanOf("d_bp_mpx"), col: p.blue },
      { lbl: "JF49", v: spanOf("d_jf_mpx"), col: p.purple },
      { lbl: "2D-ECC", v: spanOf("d_ecc_mpx"), col: p.amber },
      { lbl: "Fixed-ESF", v: spanOf("d_esf_mpx"), col: p.red },
    ];
    const yM2 = Math.ceil(Math.max(...items.map((x) => x.v)) * 1.18);
    const ax2 = window.MonographUI.drawAxes(c2, pad, w2, h2, p, {
      xMin: 0, xMax: 4, yMin: 0, yMax: yM2,
      nx: 4, ny: 4,
      yTicks: [0, Math.round(yM2 / 3), Math.round((2 * yM2) / 3), yM2].map((v) => ({ v, label: String(v) })),
      yLabel: "90 min 总峰峰值 (mpx)",
    });
    const bw = ax2.pw / 4;
    items.forEach((it, i) => {
      const cx = pad.l + (i + 0.5) * bw;
      const yv = ax2.yMap(it.v);
      c2.fillStyle = it.col;
      c2.fillRect(cx - bw * 0.26, yv, bw * 0.52, ax2.yMap(0) - yv);
      c2.fillStyle = p.ink;
      c2.font = '10.5px "JetBrains Mono", Consolas, monospace';
      c2.textAlign = "center";
      c2.fillText(it.v.toFixed(1) + " mpx", cx, yv - 5);
      c2.fillStyle = p.muted;
      c2.fillText(it.lbl, cx, pad.t + ax2.ph + 15);
    });

    readout.innerHTML =
      `<span>90 min 峰峰值：FFT-BP <strong>${items[0].v.toFixed(1)}</strong> / JF49 <strong>${items[1].v.toFixed(1)}</strong> / ECC <strong>${items[2].v.toFixed(1)}</strong> / ESF <strong>${items[3].v.toFixed(1)} mpx</strong></span>` +
      `<span>关键发现：不同频段估计器对冷热漂移敏感度显著不同，不能一套固定温补系数通吃</span>`;
    foot.textContent = "冷机前 45 分钟是剧烈漂移窗口：高频加权的 FFT-BP 45v 漂幅最小，而偏重低频与边缘形状的 Fixed-ESF 与 ECC 漂幅明显更大。";
  }

  function renderTh7h() {
    lTitle.textContent = "1. 12/03 跨 7h：背景微像宽度 tr53_sx (118 节点)";
    lTag.textContent = "最长间隔 ~135.5 min";
    rTitle.textContent = "2. 暖机后 (0.7–7.0h) 微像宽度 vs T_sen";
    rTag.textContent = `r=+${D.state_curve_7hr_r} (+${D.state_curve_slope_mpx_per_C} 毫RAWpx/°C)`;

    const pts = D.timeline_7hr;
    const pad = { l: 50, r: 16, t: 22, b: 36 };
    const { ctx: c1, w: w1, h: h1, p } = window.MonographUI.prepCanvas(cLeft, 255);
    const ax1 = window.MonographUI.drawAxes(c1, pad, w1, h1, p, {
      xMin: 0, xMax: 7.2, yMin: 2.25, yMax: 2.34,
      nx: 7, ny: 4,
      xTicks: [0, 1, 2, 3, 4, 5, 6, 7].map((v) => ({ v, label: v + "h" })),
      yTicks: [2.26, 2.28, 2.30, 2.32, 2.34].map((v) => ({ v, label: v.toFixed(2) })),
      xLabel: "累计时长 (hr)",
      yLabel: "微像宽度 tr53_sx (px)",
    });

    pts.forEach((pt) => {
      const col = pt.t_hr < 0.7 ? p.amber : p.blue;
      c1.fillStyle = col;
      c1.beginPath(); c1.arc(ax1.xMap(pt.t_hr), ax1.yMap(pt.tr53_sx), 2.8, 0, Math.PI * 2); c1.fill();
    });
    c1.font = '10.5px -apple-system, "PingFang SC", sans-serif';
    c1.textAlign = "left";
    c1.fillStyle = p.amber; c1.fillText("● 0–0.7h 冷启动偏离段", pad.l + 8, pad.t + 14);
    c1.fillStyle = p.blue; c1.fillText("● 0.7–7.0h 可逆热态跟踪段", pad.l + 8, pad.t + 29);

    // Right: scatter tr53_sx vs T_sen
    const { ctx: c2, w: w2, h: h2 } = window.MonographUI.prepCanvas(cRight, 255);
    const ax2 = window.MonographUI.drawAxes(c2, pad, w2, h2, p, {
      xMin: -0.1, xMax: 2.5, yMin: 2.25, yMax: 2.34,
      nx: 5, ny: 4,
      xTicks: [0, 0.5, 1.0, 1.5, 2.0, 2.5].map((v) => ({ v, label: v.toFixed(1) })),
      yTicks: [2.26, 2.28, 2.30, 2.32, 2.34].map((v) => ({ v, label: v.toFixed(2) })),
      xLabel: "传感器温显 T_sen (°C)",
      yLabel: "微像宽度 tr53_sx (px)",
    });

    pts.forEach((pt) => {
      if (pt.T_sen === null) return;
      const warm = pt.t_hr >= 0.7;
      c2.fillStyle = warm ? p.green : p.amber;
      c2.beginPath(); c2.arc(ax2.xMap(pt.T_sen), ax2.yMap(pt.tr53_sx), warm ? 3.2 : 2.6, 0, Math.PI * 2); c2.fill();
    });
    // Linear trend line on warm points (1.5 -> 2.3 C)
    const warmPts = pts.filter((pt) => pt.t_hr >= 0.7 && pt.T_sen !== null && pt.T_sen >= 1.4);
    if (warmPts.length > 2) {
      const mx = warmPts.reduce((a, b) => a + b.T_sen, 0) / warmPts.length;
      const my = warmPts.reduce((a, b) => a + b.tr53_sx, 0) / warmPts.length;
      const num = warmPts.reduce((a, b) => a + (b.T_sen - mx) * (b.tr53_sx - my), 0);
      const den = warmPts.reduce((a, b) => a + (b.T_sen - mx) ** 2, 0);
      const sl = num / den;
      c2.strokeStyle = p.red; c2.lineWidth = 2;
      c2.beginPath();
      c2.moveTo(ax2.xMap(1.3), ax2.yMap(my + sl * (1.3 - mx)));
      c2.lineTo(ax2.xMap(2.4), ax2.yMap(my + sl * (2.4 - mx)));
      c2.stroke();
    }
    c2.font = '10.5px -apple-system, "PingFang SC", sans-serif';
    c2.textAlign = "left";
    c2.fillStyle = p.amber; c2.fillText("● 橙点: 前 12 min 滞留 0°C 但微像已变宽", pad.l + 8, pad.t + 14);
    c2.fillStyle = p.green; c2.fillText("● 绿点: 暖机后跨 5.3h 同温点精确重合", pad.l + 8, pad.t + 29);

    readout.innerHTML =
      `<span>暖机后线性拟合（N=98）：<strong>r = +${D.state_curve_7hr_r}</strong>，斜率 <strong>+${D.state_curve_slope_mpx_per_C} 毫 RAW px/°C</strong>，残差 <strong>0.61 毫 RAW px</strong></span>` +
      `<span>前 12 min 滞留 0 °C 时微像宽度已升至约 <strong>2.288 raw px</strong>，至 45 min 升至 <strong>2.331 raw px</strong></span>`;
    foot.textContent = "此处斜率单位为微像宽度的毫 RAW 像素/°C（非视差 mpx）；跨 7 小时共 118 个分段节点（最长间隔 135.5 min），相隔 5.3 小时同为 2.1 °C 读数 2.3308 vs 2.3308 raw px。";
  }

  function renderOv89() {
    const s8 = D.overnight_1208;
    const bpVals8 = s8.map((r) => r.far_bp_rel_mpx);
    const ptp19Bins = Math.max(...bpVals8) - Math.min(...bpVals8);

    lTitle.textContent = "1. 12/08 过夜 (TEC 15.0 °C · 全 19 半小时桶)";
    lTag.textContent = `19 桶峰谷 ${ptp19Bins.toFixed(2)} mpx`;
    rTitle.textContent = "2. 12/09 过夜 (01:05–11:04 · 超±80 贴边标注)";
    rTag.textContent = "暗窗 5.7–6.9 / 较长窗 16.21 mpx";

    const pad = { l: 54, r: 14, t: 22, b: 36 };
    const { ctx: c1, w: w1, h: h1, p } = window.MonographUI.prepCanvas(cLeft, 255);
    const ax1 = window.MonographUI.drawAxes(c1, pad, w1, h1, p, {
      xMin: 0, xMax: 9.5, yMin: -8, yMax: 5,
      nx: 5, ny: 5,
      xTicks: [0, 2, 4, 6, 8].map((v) => ({ v, label: v + "h" })),
      yTicks: [-8, -4, 0, 4].map((v) => ({ v, label: (v > 0 ? "+" : "") + v })),
      xLabel: "过夜时长 (00:16 起, hr)",
      yLabel: "相对首半小时 ΔD (mpx)",
    });

    const plot8 = (k, col, dash) => {
      c1.strokeStyle = col; c1.lineWidth = 2.2; c1.setLineDash(dash || []);
      c1.beginPath();
      s8.forEach((r, i) => {
        const px = ax1.xMap(r.t_hr), py = ax1.yMap(r[k]);
        if (i === 0) c1.moveTo(px, py); else c1.lineTo(px, py);
      });
      c1.stroke(); c1.setLineDash([]);
    };
    plot8("far_bp_rel_mpx", p.blue);
    plot8("far_jf_rel_mpx", p.red);
    plot8("near_rel_mpx", p.green, [4, 3]);
    window.MonographUI.drawLegendBox(c1, pad.l + 6, pad.t + 4, [
      { text: `━━ 远靶 FFT-BP (图示 19 桶 ${ptp19Bins.toFixed(2)}；n≥10 桶 5.48 mpx)`, color: p.blue },
      { text: "━━ 远靶 JF49", color: p.red },
      { text: "--- 近靶 (同步幅值约 0.28×)", color: p.green },
    ], p, false);

    // Right: 12/09 ALL 121 raw bursts (no silent clipping!) + highlight 02:00-06:50 dark window
    const { ctx: c2, w: w2, h: h2 } = window.MonographUI.prepCanvas(cRight, 255);
    const s9 = D.overnight_1209;
    const finiteVals = s9.flatMap((r) => [r.dc_rel_mpx, r.tr_rel_mpx]).filter((v) => v !== null && Number.isFinite(v));
    const maxAbs = Math.min(80, Math.max(20, Math.ceil(Math.max(...finiteVals.map((v) => Math.abs(v))) / 5) * 5));
    const clampedDc = s9.filter((r) => r.dc_rel_mpx !== null && Math.abs(r.dc_rel_mpx) > maxAbs).length;
    const clampedTr = s9.filter((r) => r.tr_rel_mpx !== null && Math.abs(r.tr_rel_mpx) > maxAbs).length;
    const nullDc = s9.filter((r) => r.dc_rel_mpx === null).length;

    const ax2 = window.MonographUI.drawAxes(c2, pad, w2, h2, p, {
      xMin: 0, xMax: 10.1, yMin: -maxAbs, yMax: maxAbs,
      nx: 5, ny: 4,
      xTicks: [0, 2, 4, 6, 8, 10].map((v) => ({ v, label: v + "h" })),
      yTicks: [-maxAbs, -maxAbs / 2, 0, maxAbs / 2, maxAbs].map((v) => ({ v, label: (v > 0 ? "+" : "") + Math.round(v) })),
      xLabel: "过夜时长 (01:05 起, hr)",
      yLabel: "未平滑 ΔD (mpx)",
    });

    // Shade dark analysis window 02:00-06:50 (0.92h - 5.75h)
    c2.fillStyle = p.blueSoft;
    c2.fillRect(ax2.xMap(0.92), pad.t, ax2.xMap(5.75) - ax2.xMap(0.92), ax2.ph);

    const plot9 = (k, col) => {
      c2.strokeStyle = col; c2.lineWidth = 1.4;
      c2.beginPath();
      let started = false;
      s9.forEach((r) => {
        if (r[k] === null) { started = false; return; }
        const vClamp = Math.max(-maxAbs, Math.min(maxAbs, r[k]));
        const px = ax2.xMap(r.t_hr), py = ax2.yMap(vClamp);
        if (!started) { c2.moveTo(px, py); started = true; } else c2.lineTo(px, py);
      });
      c2.stroke();
    };
    plot9("tr_rel_mpx", p.amber);
    plot9("dc_rel_mpx", p.blue);

    window.MonographUI.drawLegendBox(c2, pad.l + 6, pad.t + 4, [
      { text: "━━ DoorCross   ━━ TransomT (浅蓝=02:00–06:50暗窗)", color: p.ink },
      { text: `全量 121 组未静默丢弃（缺值 ${nullDc}，超±${maxAbs}贴边 DC:${clampedDc}/TR:${clampedTr}）`, color: p.muted },
    ], p, false);

    const t4 = D.track4_summary;
    readout.innerHTML =
      `<span>静态水平项 k_u·Δx：<strong>${t4.static_ku_dx_pct_bound}</strong></span>` +
      `<span>选定暗窗 30m 低频 D~(dx,dy)：<strong>R² = ${t4.lowfreq_r2_range[0]}–${t4.lowfreq_r2_range[1]}</strong>（高频 ≤ <strong>${t4.highfreq_r2_max}</strong>；削顶未分离）</span>` +
      `<span>日间午后超 1 m：<strong>${t4.afternoon_exceed_1m.exceed}/${t4.afternoon_exceed_1m.total}</strong>（含 _undone 近似反演，事后插值 0.594→0.333 m）</span>`;
    foot.textContent = "说明：两晚缺少同夜 TEC 开关 A/B 对照，直接结论为“锁温 15.0 °C 后仍残留明显慢漂”；浅蓝为 02:00–06:50 暗窗（5.7–6.9 mpx），DoorCross 较长保留窗平滑后为 16.21 mpx。";
  }

  function renderOcc() {
    const oc = D.pos002_occlusion;
    const fIdx = parseInt(frameSlider.value, 10) || 0;
    frameV.textContent = `帧 #${fIdx}`;
    // Compute gated clean set dynamically from real cc and MAE arrays (matches archived 9 clean frames [5,6,13..19])
    const gatedIndices = [];
    for (let i = 0; i < oc.n_frames; i++) {
      if (oc.cc_pf[i] >= 0.96 && oc.mae_pf[i] <= 45.0) gatedIndices.push(i);
    }
    const isClean = gatedIndices.includes(fIdx);

    lTitle.textContent = "1. pos_002 20 帧模板相关 cc（红=11 帧遮挡）";
    lTag.textContent = isClean ? `帧 #${fIdx}: 清洁` : `帧 #${fIdx}: 受污`;
    rTitle.textContent = "2. 逐帧 ECC 视差与门控回放对比 (mpx)";
    rTag.textContent = `邻站 pos_003 参考 ${oc.pos003_ref_ecc_mpx}`;

    const pad = { l: 56, r: 14, t: 20, b: 36 };
    const { ctx: c1, w: w1, h: h1, p } = window.MonographUI.prepCanvas(cLeft, 255);
    const ax1 = window.MonographUI.drawAxes(c1, pad, w1, h1, p, {
      xMin: -0.5, xMax: 19.5, yMin: -0.3, yMax: 1.32,
      nx: 5, ny: 5,
      xTicks: [0, 5, 10, 15, 19].map((v) => ({ v, label: "#" + v })),
      yTicks: [-0.2, 0.2, 0.6, 1.0].map((v) => ({ v, label: v.toFixed(1) })),
      xLabel: "采集帧序号 (共 20 帧 / 12.25 s)",
      yLabel: "模板相关 cc",
    });

    c1.strokeStyle = p.green; c1.setLineDash([4, 3]);
    c1.beginPath(); c1.moveTo(pad.l, ax1.yMap(0.96)); c1.lineTo(pad.l + ax1.pw, ax1.yMap(0.96)); c1.stroke();
    c1.setLineDash([]);

    const bw = ax1.pw / 20;
    oc.cc_pf.forEach((cc, i) => {
      const clean = gatedIndices.includes(i);
      const cx = ax1.xMap(i);
      const y0 = ax1.yMap(0), yv = ax1.yMap(cc);
      c1.fillStyle = i === fIdx ? p.purple : (clean ? p.green : p.red);
      c1.fillRect(cx - bw * 0.34, Math.min(y0, yv), bw * 0.68, Math.max(2, Math.abs(yv - y0)));
    });
    window.MonographUI.drawLegendBox(c1, pad.l + 6, pad.t + 4, [
      { text: `■ 绿: 动态筛选 ${gatedIndices.length} 帧清洁 (cc≥0.96 & MAE≤45)   ■ 红: 11 帧受污`, color: p.ink },
    ], p, false);

    // Right: per-frame ECC disparity & gated vs ungated comparison (both arithmetic mean and archived 9-frame mean-image)
    const { ctx: c2, w: w2, h: h2 } = window.MonographUI.prepCanvas(cRight, 255);
    const ax2 = window.MonographUI.drawAxes(c2, pad, w2, h2, p, {
      xMin: -0.5, xMax: 19.5, yMin: -395, yMax: 230,
      nx: 5, ny: 5,
      xTicks: [0, 5, 10, 15, 19].map((v) => ({ v, label: "#" + v })),
      yTicks: [-350, -200, -50, 100].map((v) => ({ v, label: String(v) })),
      xLabel: "采集帧序号",
      yLabel: "单帧 ECC (mpx)",
    });

    // Reference pos_003 line
    c2.strokeStyle = p.blue; c2.lineWidth = 1.6; c2.setLineDash([5, 4]);
    c2.beginPath(); c2.moveTo(pad.l, ax2.yMap(oc.pos003_ref_ecc_mpx)); c2.lineTo(pad.l + ax2.pw, ax2.yMap(oc.pos003_ref_ecc_mpx)); c2.stroke();
    c2.setLineDash([]);

    const cleanPfMean = gatedIndices.reduce((a, i) => a + oc.ecc_pf_mpx[i], 0) / gatedIndices.length;
    const meanImgVal = oc.clean9_mean_img_ecc_mpx; // archived 9-frame mean-image solve (-347.66 mpx)
    const activeEst = gateOn ? meanImgVal : oc.old_meta_ecc_mpx;
    c2.strokeStyle = gateOn ? p.green : p.red; c2.lineWidth = 2.4;
    c2.beginPath(); c2.moveTo(pad.l, ax2.yMap(activeEst)); c2.lineTo(pad.l + ax2.pw, ax2.yMap(activeEst)); c2.stroke();

    oc.ecc_pf_mpx.forEach((val, i) => {
      const clean = gatedIndices.includes(i);
      const dropped = gateOn && !clean;
      c2.fillStyle = i === fIdx ? p.purple : (dropped ? p.border : (clean ? p.green : p.red));
      c2.beginPath(); c2.arc(ax2.xMap(i), ax2.yMap(val), i === fIdx ? 5.5 : 3.6, 0, Math.PI * 2); c2.fill();
    });

    window.MonographUI.drawLegendBox(c2, pad.l + 6, pad.t + 4, [
      { text: `--- 邻站 pos_003 参考 (${oc.pos003_ref_ecc_mpx} mpx)`, color: p.blue },
      {
        text: gateOn
          ? `━━ 净9帧合图重解 ${meanImgVal.toFixed(1)} (差 +${(meanImgVal - oc.pos003_ref_ecc_mpx).toFixed(1)}) · 逐帧均值 ${cleanPfMean.toFixed(1)} (+${(cleanPfMean - oc.pos003_ref_ecc_mpx).toFixed(1)})`
          : `━━ 旧版逐帧聚合 ${oc.old_meta_ecc_mpx} (差 +${(oc.old_meta_ecc_mpx - oc.pos003_ref_ecc_mpx).toFixed(1)} mpx)`,
        color: gateOn ? p.green : p.red,
      },
    ], p, false);

    readout.innerHTML =
      `<span>当前帧 #${fIdx}：cc = <strong>${oc.cc_pf[fIdx].toFixed(4)}</strong>，MAE = <strong>${oc.mae_pf[fIdx].toFixed(1)} ADU</strong>，单帧 ECC = <strong>${oc.ecc_pf_mpx[fIdx].toFixed(1)} mpx</strong></span>` +
      `<span>三口径对 pos_003 读数差：旧版逐帧聚合 <strong>+52.8</strong> · 19 帧原始均图 <strong>+6.3</strong> · 净 9 帧合图重解 <strong>+1.4 mpx</strong>（逐帧均值 <strong>+2.4 mpx</strong>）</span>`;
    foot.textContent = "演示按实测 cc≥0.96 与 MAE≤45 动态筛出净 9 帧；完整的生产双阶段模板升级与 ncc<0.70 显式降级逻辑已在 b1_9x9_core.py 及 197 项 pytest 回归中独立验证。";
  }

  function render() {
    occCtrl.style.display = activeTab === "occ" ? "inline-flex" : "none";
    if (activeTab === "th90") renderTh90();
    else if (activeTab === "th7h") renderTh7h();
    else if (activeTab === "ov89") renderOv89();
    else renderOcc();
  }

  tabBtns.forEach((b) => b.addEventListener("click", () => {
    tabBtns.forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    activeTab = b.dataset.tab;
    render();
  }));
  frameSlider.addEventListener("input", render);
  gateBtn.addEventListener("click", () => {
    gateOn = !gateOn;
    gateBtn.classList.toggle("active", gateOn);
    gateBtn.textContent = gateOn ? "已开启双门控 (保留9/20)" : "已关闭门控 (旧版聚合)";
    render();
  });

  window.MonographUI.onRedraw(render);
  render();
})();
