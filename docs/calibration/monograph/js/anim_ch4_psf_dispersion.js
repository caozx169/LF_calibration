// Lab 4: Dual-scale wide-tail 4D-PSF, real S2A dispersion curve, 41-station ripple animation, and 48-view ring collapse
(function () {
  "use strict";
  const D = window.MONOGRAPH_DATA && window.MONOGRAPH_DATA.ch4;
  if (!D) return;

  const tabBtns = document.querySelectorAll("#l4_tab_btns .seg-btn");
  const dispCtrl = document.getElementById("l4_disp_ctrl");
  const ripCtrl = document.getElementById("l4_rip_ctrl");
  const sigSlider = document.getElementById("l4_sigma");
  const sigV = document.getElementById("l4_sigma_v");
  const sigPresets = document.querySelectorAll("#l4_disp_ctrl [data-sig]");
  const zSlider = document.getElementById("l4_z_idx");
  const zVal = document.getElementById("l4_z_val");
  const playBtn = document.getElementById("l4_play");
  const lTitle = document.getElementById("l4_left_title");
  const lTag = document.getElementById("l4_left_tag");
  const rTitle = document.getElementById("l4_right_title");
  const rTag = document.getElementById("l4_right_tag");
  const readout = document.getElementById("l4_readout");
  const foot = document.getElementById("l4_foot");
  const cLeft = document.getElementById("l4_left_canvas");
  const cRight = document.getElementById("l4_right_canvas");

  let activeTab = "dispersion";
  let timer = null;

  const F = D.dispersion_100m.f_cyc_per_vpx;
  const D49 = D.dispersion_100m.D_app_49_mpx;
  const D45 = D.dispersion_100m.D_app_45_mpx;

  function erfApprox(x) {
    const s = x < 0 ? -1 : 1;
    const ax = Math.abs(x);
    const t = 1.0 / (1.0 + 0.3275911 * ax);
    const y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-ax * ax);
    return s * y;
  }

  function computeDispModel(sig) {
    let sumWjf = 0, sumFjf = 0, sumDjf = 0;
    let sumWbp = 0, sumFbp = 0, sumDbp = 0;
    const wJF = [], wBP = [];
    for (let i = 0; i < F.length; i++) {
      const f = F[i];
      const env = Math.exp(-4 * Math.PI * Math.PI * sig * sig * f * f);
      const wj = (f >= 0.025 && f <= 0.285) ? (1.0 / f) * env : 0;
      const wb = (f >= 0.04 && f <= 0.345) ? f * env : 0;
      wJF.push(wj); wBP.push(wb);
      sumWjf += wj; sumFjf += wj * f; sumDjf += wj * D49[i];
      sumWbp += wb; sumFbp += wb * f; sumDbp += wb * D45[i];
    }
    return { wJF, wBP, fJF: sumFjf / sumWjf, dJF: sumDjf / sumWjf, fBP: sumFbp / sumWbp, dBP: sumDbp / sumWbp };
  }

  const refDisp = computeDispModel(0.35);

  function renderDispersion() {
    const sig = parseFloat(sigSlider.value);
    sigV.textContent = sig.toFixed(2) + " vpx";
    lTitle.textContent = "1. 空域教学示意：核心（高频）+ 宽尾（低频）";
    lTag.textContent = `S2A 拟合权重 23.6% + 7.2%`;
    rTitle.textContent = "2. 模型 OTF 轴向切片 D_app(f) − D0 (fy=0)";
    rTag.textContent = `D0 = ${D.dispersion_100m.D0_px} vpx (名义 100 m)`;

    // Left: Spatial core + tail edge response at u=+3
    const { ctx: c1, w: w1, h: h1, p } = window.MonographUI.prepCanvas(cLeft, 265);
    const pad = { l: 44, r: 16, t: 22, b: 36 };
    const xMin = -5.5, xMax = 5.5;
    const ax1 = window.MonographUI.drawAxes(c1, pad, w1, h1, p, {
      xMin, xMax, yMin: -0.05, yMax: 1.12,
      nx: 6, ny: 4,
      xTicks: [-4, -2, 0, 2, 4].map((v) => ({ v, label: (v > 0 ? "+" : "") + v })),
      yTicks: [0, 0.5, 1.0].map((v) => ({ v, label: v.toFixed(1) })),
      xLabel: "相对真实几何边缘位移 x (vpx)",
      yLabel: "归一化边沿亮度",
    });

    const sigCore = Math.sqrt(sig * sig + 0.16 * 0.16);
    const sigTail = Math.sqrt(sig * sig + 1.95 * 1.95);
    const tailShift = 1.65; // pulled back toward zero disparity
    const coreW = 0.692, tailW = 0.308;

    const plotEdge = (fn, color, width, dash) => {
      c1.strokeStyle = color; c1.lineWidth = width; c1.setLineDash(dash || []);
      c1.beginPath();
      for (let i = 0; i <= 160; i++) {
        const x = xMin + ((xMax - xMin) * i) / 160;
        const y = fn(x);
        const px = ax1.xMap(x), py = ax1.yMap(y);
        if (i === 0) c1.moveTo(px, py); else c1.lineTo(px, py);
      }
      c1.stroke(); c1.setLineDash([]);
    };

    // Ideal core edge at x=0
    plotEdge((x) => 0.5 * (1 + erfApprox(x / (Math.SQRT2 * sigCore))), p.green, 1.8, [5, 4]);
    // Wide tail edge pulled right
    plotEdge((x) => 0.5 * (1 + erfApprox((x - tailShift) / (Math.SQRT2 * sigTail))), p.amber, 1.6, [3, 3]);
    // Observed combined edge
    let xHalf = 0;
    let bestD = 9;
    plotEdge((x) => {
      const y = coreW * 0.5 * (1 + erfApprox(x / (Math.SQRT2 * sigCore))) +
                tailW * 0.5 * (1 + erfApprox((x - tailShift) / (Math.SQRT2 * sigTail)));
      if (Math.abs(y - 0.5) < bestD) { bestD = Math.abs(y - 0.5); xHalf = x; }
      return y;
    }, p.blue, 2.7, []);

    // Mark half-height shift
    c1.strokeStyle = p.red;
    c1.lineWidth = 1.6;
    c1.beginPath(); c1.moveTo(ax1.xMap(xHalf), ax1.yMap(0)); c1.lineTo(ax1.xMap(xHalf), ax1.yMap(0.5)); c1.stroke();
    c1.fillStyle = p.red;
    c1.beginPath(); c1.arc(ax1.xMap(xHalf), ax1.yMap(0.5), 4.2, 0, Math.PI * 2); c1.fill();

    c1.font = '11px -apple-system, "PingFang SC", sans-serif';
    c1.textAlign = "left";
    c1.fillStyle = p.green; c1.fillText("--- 核心 69.2%（守在真视差 D0）", pad.l + 6, pad.t + 14);
    c1.fillStyle = p.amber; c1.fillText("··· 宽尾 30.8%（被拽向零视差）", pad.l + 6, pad.t + 29);
    c1.fillStyle = p.blue; c1.fillText("━━ 合成观测边（越糊越受宽尾拉偏）", pad.l + 6, pad.t + 44);

    // Right: Exact S2A dispersion curves + weight clouds
    const { ctx: c2, w: w2, h: h2 } = window.MonographUI.prepCanvas(cRight, 265);
    const pad2 = { l: 50, r: 16, t: 22, b: 36 };
    const ax2 = window.MonographUI.drawAxes(c2, pad2, w2, h2, p, {
      xMin: 0, xMax: 0.36, yMin: -25, yMax: 120,
      nx: 6, ny: 5,
      xTicks: [0, 0.06, 0.12, 0.18, 0.24, 0.30, 0.36].map((v) => ({ v, label: v.toFixed(2) })),
      yTicks: [-20, 0, 40, 80, 120].map((v) => ({ v, label: (v > 0 ? "+" : "") + v })),
      xLabel: "空间频率 f (cyc/vpx)",
      yLabel: "表观视差偏差 D_app − D0 (mpx)",
    });

    const m = computeDispModel(sig);
    // Zero horizontal line = JMLE49 flat target
    c2.strokeStyle = p.green;
    c2.lineWidth = 1.8;
    c2.setLineDash([5, 4]);
    c2.beginPath(); c2.moveTo(ax2.xMap(0), ax2.yMap(0)); c2.lineTo(ax2.xMap(0.36), ax2.yMap(0)); c2.stroke();
    c2.setLineDash([]);

    // Fill JF49 & BP45 energy weighting clouds at bottom
    const maxWjf = Math.max(...m.wJF) || 1;
    const maxWbp = Math.max(...m.wBP) || 1;
    c2.fillStyle = p.redSoft;
    c2.beginPath(); c2.moveTo(ax2.xMap(F[0]), ax2.yMap(-25));
    for (let i = 0; i < F.length; i++) c2.lineTo(ax2.xMap(F[i]), ax2.yMap(-25 + 48 * (m.wJF[i] / maxWjf)));
    c2.lineTo(ax2.xMap(F[F.length - 1]), ax2.yMap(-25)); c2.closePath(); c2.fill();

    c2.fillStyle = p.blueSoft;
    c2.beginPath(); c2.moveTo(ax2.xMap(F[0]), ax2.yMap(-25));
    for (let i = 0; i < F.length; i++) c2.lineTo(ax2.xMap(F[i]), ax2.yMap(-25 + 48 * (m.wBP[i] / maxWbp)));
    c2.lineTo(ax2.xMap(F[F.length - 1]), ax2.yMap(-25)); c2.closePath(); c2.fill();

    // Draw exact D49 and D45 curves
    const drawLine = (arr, color, wLine) => {
      c2.strokeStyle = color; c2.lineWidth = wLine;
      c2.beginPath();
      for (let i = 0; i < F.length; i++) {
        const px = ax2.xMap(F[i]), py = ax2.yMap(arr[i]);
        if (i === 0) c2.moveTo(px, py); else c2.lineTo(px, py);
      }
      c2.stroke();
    };
    drawLine(D49, p.red, 2.5);
    drawLine(D45, p.blue, 2.5);

    // Centroid dots
    c2.fillStyle = p.red;
    c2.beginPath(); c2.arc(ax2.xMap(m.fJF), ax2.yMap(m.dJF), 5.5, 0, Math.PI * 2); c2.fill();
    c2.fillStyle = p.blue;
    c2.beginPath(); c2.arc(ax2.xMap(m.fBP), ax2.yMap(m.dBP), 5.5, 0, Math.PI * 2); c2.fill();

    c2.font = '11px -apple-system, "PingFang SC", sans-serif';
    c2.textAlign = "right";
    c2.fillStyle = p.red; c2.fillText("红线: 49v 色散 (JF49 平权)", w2 - 22, pad2.t + 16);
    c2.fillStyle = p.blue; c2.fillText("蓝线: 45v 色散 (BP45 梯度权)", w2 - 22, pad2.t + 31);
    c2.fillStyle = p.green; c2.fillText("绿虚线: 理想无色散参照 (JMLE 目标)", w2 - 22, pad2.t + 46);

    const driftJF = m.dJF - refDisp.dJF;
    const driftBP = m.dBP - refDisp.dBP;
    readout.innerHTML =
      `<span>1D 加权近似（相对 σ=0.35）：JF49 <strong>${(driftJF >= 0 ? "+" : "") + driftJF.toFixed(1)}</strong> / BP45 <strong>${(driftBP >= 0 ? "+" : "") + driftBP.toFixed(1)} mpx</strong></span>` +
      `<span>Track 2 完整 2D 合成求解（0.35→0.80）：BP45 <strong>+8.81</strong> / JF49 <strong>+14.52</strong> / JMLE49 <strong>+0.07 mpx</strong></span>`;
    foot.textContent = "右图曲线来自冻结 S2A OTF 在 D0=-0.325 vpx、fy=0 的轴向非 DC 频点单频匹配；滑块即时读数为 1D 谱加权教学近似，括号旁同步给出完整 2D 合成求解值。";
  }

  function renderRipple() {
    const R = D.ripple_96_106m;
    const idx = parseInt(zSlider.value, 10) || 0;
    zVal.textContent = `${R.z[idx].toFixed(2)} m (h=${R.h_roi[idx]})`;
    lTitle.textContent = "1. FFT 窗口 h 跳变与有效频率重心 <f>";
    lTag.textContent = `r = ${R.corr_fmean}`;
    rTitle.textContent = "2. 96–106 m 去趋势残差锯齿对比";
    rTag.textContent = `JF49 峰峰值 ${R.ptp_summary.jf49.nonlin_ptp_mpx} mpx`;

    const pad = { l: 60, r: 14, t: 20, b: 36 };
    // Left: h_roi step + fmean_jf49
    const { ctx: c1, w: w1, h: h1, p } = window.MonographUI.prepCanvas(cLeft, 265);
    const ax1 = window.MonographUI.drawAxes(c1, pad, w1, h1, p, {
      xMin: 96, xMax: 106, yMin: 0.115, yMax: 0.1235,
      nx: 5, ny: 4,
      xTicks: [96, 98, 100, 102, 104, 106].map((v) => ({ v, label: v + "m" })),
      yTicks: [0.116, 0.118, 0.120, 0.122].map((v) => ({ v, label: v.toFixed(3) })),
      xLabel: "靶标距离 Z (m)",
      yLabel: "频率重心 <f>",
    });

    // Vertical lines where h_roi jumps
    for (let i = 1; i < R.h_roi.length; i++) {
      if (R.h_roi[i] !== R.h_roi[i - 1]) {
        const xm = ax1.xMap((R.z[i] + R.z[i - 1]) / 2);
        c1.strokeStyle = p.amberSoft;
        c1.lineWidth = 1.6;
        c1.beginPath(); c1.moveTo(xm, pad.t); c1.lineTo(xm, pad.t + ax1.ph); c1.stroke();
        c1.fillStyle = p.amber;
        c1.font = '9.5px "JetBrains Mono", Consolas, monospace';
        c1.textAlign = "center";
        c1.fillText("h" + R.h_roi[i], xm + 8, pad.t + 12);
      }
    }

    c1.strokeStyle = p.purple;
    c1.lineWidth = 2.4;
    c1.beginPath();
    R.z.forEach((zv, i) => {
      const px = ax1.xMap(zv), py = ax1.yMap(R.fmean_jf49[i]);
      if (i === 0) c1.moveTo(px, py); else c1.lineTo(px, py);
    });
    c1.stroke();

    // Current cursor
    c1.strokeStyle = p.red;
    c1.lineWidth = 1.6;
    c1.beginPath(); c1.moveTo(ax1.xMap(R.z[idx]), pad.t); c1.lineTo(ax1.xMap(R.z[idx]), pad.t + ax1.ph); c1.stroke();
    c1.fillStyle = p.red;
    c1.beginPath(); c1.arc(ax1.xMap(R.z[idx]), ax1.yMap(R.fmean_jf49[idx]), 5, 0, Math.PI * 2); c1.fill();

    // Right: Detrended ripple curves
    const { ctx: c2, w: w2, h: h2 } = window.MonographUI.prepCanvas(cRight, 265);
    const pad2r = { l: 54, r: 14, t: 20, b: 36 };
    const ax2 = window.MonographUI.drawAxes(c2, pad2r, w2, h2, p, {
      xMin: 96, xMax: 106, yMin: -0.95, yMax: 1.38,
      nx: 5, ny: 5,
      xTicks: [96, 98, 100, 102, 104, 106].map((v) => ({ v, label: v + "m" })),
      yTicks: [-0.8, -0.4, 0, 0.4, 0.8, 1.2].map((v) => ({ v, label: (v > 0 ? "+" : "") + v.toFixed(1) })),
      xLabel: "靶标距离 Z (m)",
      yLabel: "去 1/Z 趋势残差 (mpx)",
    });

    const plotR = (arr, color, wL, dash) => {
      c2.strokeStyle = color; c2.lineWidth = wL; c2.setLineDash(dash || []);
      c2.beginPath();
      R.z.forEach((zv, i) => {
        const px = ax2.xMap(zv), py = ax2.yMap(arr[i]);
        if (i === 0) c2.moveTo(px, py); else c2.lineTo(px, py);
      });
      c2.stroke(); c2.setLineDash([]);
    };

    plotR(R.jf49_pad128_det, p.amber, 1.5, [4, 3]);
    plotR(R.jf49_det, p.red, 2.5, []);
    plotR(R.jf49_pad128_tap_all_det, p.blue, 1.9, []);
    plotR(R.jm49_det, p.green, 2.6, []);

    c2.strokeStyle = p.muted;
    c2.lineWidth = 1.2;
    c2.beginPath(); c2.moveTo(ax2.xMap(R.z[idx]), pad2r.t); c2.lineTo(ax2.xMap(R.z[idx]), pad2r.t + ax2.ph); c2.stroke();
    c2.fillStyle = p.red;
    c2.beginPath(); c2.arc(ax2.xMap(R.z[idx]), ax2.yMap(R.jf49_det[idx]), 4.5, 0, Math.PI * 2); c2.fill();
    c2.fillStyle = p.green;
    c2.beginPath(); c2.arc(ax2.xMap(R.z[idx]), ax2.yMap(R.jm49_det[idx]), 4.5, 0, Math.PI * 2); c2.fill();

    window.MonographUI.drawLegendBox(c2, pad2r.l + 6, pad2r.t + 5, [
      { text: "━━ 现役 JF49 (1.31 mpx)", color: p.red },
      { text: "--- 仅补零 pad128 (1.58 mpx 反恶化)", color: p.amber },
      { text: "━━ pad128+窗+全频点 (0.35 mpx)", color: p.blue },
      { text: "━━ JMLE49_S2A (0.042 mpx 近似直线)", color: p.green },
    ], p, false);

    readout.innerHTML =
      `<span>Z = <strong>${R.z[idx].toFixed(2)} m</strong> (ROI h = <strong>${R.h_roi[idx]} px</strong>)</span>` +
      `<span>&lt;f&gt;_jf49 = <strong>${R.fmean_jf49[idx].toFixed(5)}</strong></span>` +
      `<span>JF49 残差：<strong>${(R.jf49_det[idx] >= 0 ? "+" : "") + R.jf49_det[idx].toFixed(2)} mpx</strong></span>` +
      `<span>JMLE49 残差：<strong>${(R.jm49_det[idx] >= 0 ? "+" : "") + R.jm49_det[idx].toFixed(3)} mpx</strong></span>`;
    foot.textContent = "每当距离变化触发对称奇数 ROI 边长 h 跳小 2 px（103→101→99→97→95），入选离散频点集合与重心 <f> 随之阶跃（4 次跳变两升两降），踩在色散陡坡上形成 1.314 mpx 锯齿（与 12/08 far54 实拍相关性 r = +0.757 / demo_e2e +0.880）。";
  }

  function renderRings() {
    lTitle.textContent = "1. 12/03 实拍 48 视角逐环有效斜率 A (px·m)";
    lTag.textContent = "r²=16 轴向四视角 20.99/37.62=0.558×";
    rTitle.textContent = "2. 9×9 瞳面 49 视角热图（按 r²=1 归一）";
    rTag.textContent = "内圈分解基准 0.5713±0.0352";

    const rings = D.ring_slopes_1203;
    const pad = { l: 50, r: 16, t: 22, b: 36 };
    const { ctx: c1, w: w1, h: h1, p } = window.MonographUI.prepCanvas(cLeft, 265);
    const ax1 = window.MonographUI.drawAxes(c1, pad, w1, h1, p, {
      xMin: 0, xMax: rings.length, yMin: 15, yMax: 42,
      nx: rings.length, ny: 5,
      yTicks: [15, 20, 25, 30, 35, 40].map((v) => ({ v, label: String(v) })),
      xLabel: "瞳面环半径平方 r² = u² + v²",
      yLabel: "拟合斜率 A (px·m)",
    });

    const bw = ax1.pw / rings.length;
    rings.forEach((rg, i) => {
      const cx = pad.l + (i + 0.5) * bw;
      const y0 = ax1.yMap(15);
      const yAll = ax1.yMap(rg.A_all);
      const isOuter = rg.r2 === 16;
      c1.fillStyle = isOuter ? p.red : (rg.r2 >= 9 ? p.amber : p.blue);
      c1.fillRect(cx - bw * 0.28, yAll, bw * 0.56, y0 - yAll);
      c1.fillStyle = p.ink;
      c1.font = '10px "JetBrains Mono", Consolas, monospace';
      c1.textAlign = "center";
      c1.fillText(rg.A_all.toFixed(1), cx, yAll - 5);
      c1.fillStyle = isOuter ? p.red : p.muted;
      c1.fillText(String(rg.r2), cx, pad.t + ax1.ph + 14);
    });

    // Right: 9x9 pupil grid colored by ring slope ratio
    const { ctx: c2, w: w2, h: h2 } = window.MonographUI.prepCanvas(cRight, 265);
    c2.fillStyle = p.bg; c2.fillRect(0, 0, w2, h2);
    const byR2 = Object.fromEntries(rings.map((r) => [r.r2, r.A_all / rings[0].A_all]));
    const cell = Math.min((w2 - 120) / 9, (h2 - 44) / 9);
    const ox = (w2 - 9 * cell) / 2 - 22;
    const oy = (h2 - 9 * cell) / 2 + 4;

    for (let u = -4; u <= 4; u++) {
      for (let v = -4; v <= 4; v++) {
        const r2 = u * u + v * v;
        const x = ox + (u + 4) * cell;
        const y = oy + (v + 4) * cell;
        if (r2 > 16) {
          c2.fillStyle = p.grid;
          c2.fillRect(x + 1.5, y + 1.5, cell - 3, cell - 3);
          continue;
        }
        let col = p.green;
        let lbl = "0";
        if (r2 === 0) { col = p.muted; lbl = "C"; }
        else if (r2 === 16) { col = p.red; lbl = "0.56"; }
        else if (r2 >= 9) { col = p.amber; lbl = byR2[r2].toFixed(2); }
        else { col = p.blue; lbl = byR2[r2].toFixed(2); }
        c2.fillStyle = col;
        c2.fillRect(x + 1.5, y + 1.5, cell - 3, cell - 3);
        c2.fillStyle = "#fff";
        c2.font = '9px "JetBrains Mono", Consolas, monospace';
        c2.textAlign = "center";
        c2.textBaseline = "middle";
        c2.fillText(lbl, x + cell / 2, y + cell / 2);
      }
    }

    const lx = ox + 9 * cell + 14;
    c2.textAlign = "left"; c2.textBaseline = "top";
    c2.font = '11px -apple-system, "PingFang SC", sans-serif';
    c2.fillStyle = p.blue; c2.fillText("■ r²≤8: 0.96–1.00×", lx, oy + 12);
    c2.fillStyle = p.amber; c2.fillText("■ r²=9..13: ~0.92×", lx, oy + 34);
    c2.fillStyle = p.red; c2.fillText("■ r²=16: 0.56–0.57×", lx, oy + 56);
    c2.fillStyle = p.muted; c2.fillText("□ r²>16: 49v 外未用", lx, oy + 78);

    readout.innerHTML =
      `<span>内圈 r²=1 斜率：<strong>${rings[0].A_all} px·m</strong></span>` +
      `<span>外环 r²=13 斜率：<strong>${rings[7].A_all} px·m</strong></span>` +
      `<span>轴向四视角 r²=16 斜率：<strong>${rings[8].A_all} px·m</strong>（比 r²=1 为 0.558×；48 视角内圈基准为 0.5713±0.0352）</span>` +
      `<span>48 视角分解降残差：<strong>0.1592 → 0.0217 px</strong>（98.14%）</span>`;
    foot.textContent = "在针孔模型下强行并入轴向四视角 r²=16 会拉大宽距残差；而在 JMLE49_S2A 中按冻结 OTF 联合拟合后，这四个视角相位匹配、加入不恶化。";
  }

  function render() {
    dispCtrl.style.display = activeTab === "dispersion" ? "inline-flex" : "none";
    ripCtrl.style.display = activeTab === "ripple" ? "inline-flex" : "none";
    if (activeTab !== "ripple" && timer) {
      clearInterval(timer); timer = null; playBtn.textContent = "播放扫描"; playBtn.classList.remove("active");
    }
    if (activeTab === "dispersion") renderDispersion();
    else if (activeTab === "ripple") renderRipple();
    else renderRings();
  }

  tabBtns.forEach((b) => b.addEventListener("click", () => {
    tabBtns.forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    activeTab = b.dataset.tab;
    render();
  }));
  sigSlider.addEventListener("input", render);
  sigPresets.forEach((b) => b.addEventListener("click", () => {
    sigSlider.value = b.dataset.sig;
    render();
  }));
  zSlider.addEventListener("input", render);
  playBtn.addEventListener("click", () => {
    if (timer) {
      clearInterval(timer); timer = null;
      playBtn.textContent = "播放扫描"; playBtn.classList.remove("active");
    } else {
      playBtn.textContent = "暂停"; playBtn.classList.add("active");
      timer = setInterval(() => {
        let next = (parseInt(zSlider.value, 10) + 1) % 41;
        zSlider.value = String(next);
        render();
      }, 220);
    }
  });

  window.MonographUI.onRedraw(render);
  render();
})();
