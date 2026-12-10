// Lab 3: RAW Moire fake dark band (9.0085 px), ER-17 dark bias, and Track 3 1-vpx Nyquist aliasing
(function () {
  "use strict";
  const D = window.MONOGRAPH_DATA && window.MONOGRAPH_DATA.ch3;
  if (!D) return;

  const tabBtns = document.querySelectorAll("#l3_tab_btns .seg-btn");
  const moireCtrl = document.getElementById("l3_moire_ctrl");
  const nyqCtrl = document.getElementById("l3_nyq_ctrl");
  const modeBtn = document.getElementById("l3_mode_btn");
  const nyqSel = document.getElementById("l3_nyq_sel");
  const lTitle = document.getElementById("l3_left_title");
  const lTag = document.getElementById("l3_left_tag");
  const rTitle = document.getElementById("l3_right_title");
  const rTag = document.getElementById("l3_right_tag");
  const readout = document.getElementById("l3_readout");
  const foot = document.getElementById("l3_foot");
  const cLeft = document.getElementById("l3_left_canvas");
  const cRight = document.getElementById("l3_right_canvas");

  let activeTab = "moire";
  let useIntStride = true;

  D.nyquist_cases.forEach((c, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = c.label;
    if (c.key === "sharp_0deg_sub50") opt.selected = true;
    nyqSel.appendChild(opt);
  });

  function renderMoire() {
    lTitle.textContent = "1. 跨全幅 1038 颗微透镜的采样相位漂移";
    lTag.textContent = useIntStride ? "arr[4::9] 步长 9.0000" : "浮点格点 9.0085 px";
    rTitle.textContent = "2. 均匀白场采样剖面（归档 1.48× 案例示意）";
    rTag.textContent = useIntStride ? "归档案例 1.48× 假暗带" : "浮点重采样 (1.00×)";

    const { ctx: c1, w: w1, h: h1, p } = window.MonographUI.prepCanvas(cLeft, 245);
    const pad = { l: 48, r: 16, t: 20, b: 36 };
    const nCells = D.moire_trap.n_cells_horiz; // 1038
    const pitch = D.moire_trap.true_pitch_px;  // 9.0085

    const ax1 = window.MonographUI.drawAxes(c1, pad, w1, h1, p, {
      xMin: 0, xMax: nCells, yMin: -4.8, yMax: 4.8,
      nx: 5, ny: 4,
      xTicks: [0, 250, 500, 750, 1000].map((v) => ({ v, label: String(v) })),
      yTicks: [-4.5, -2.25, 0, 2.25, 4.5].map((v) => ({ v, label: v.toFixed(1) })),
      xLabel: "横向微透镜编号 (0 → 1038)",
      yLabel: "相对微像中心偏移 (raw px)",
    });

    // Chrome boundary danger bands near ±4.5 px
    c1.fillStyle = p.redSoft;
    c1.fillRect(pad.l, ax1.yMap(4.8), ax1.pw, ax1.yMap(3.6) - ax1.yMap(4.8));
    c1.fillRect(pad.l, ax1.yMap(-3.6), ax1.pw, ax1.yMap(-4.8) - ax1.yMap(-3.6));

    c1.strokeStyle = useIntStride ? p.red : p.green;
    c1.lineWidth = 2.4;
    c1.beginPath();
    for (let i = 0; i <= 200; i++) {
      const k = (nCells * i) / 200;
      let offset = 0;
      if (useIntStride) {
        const rawDrift = k * (pitch - 9.0); // 0 -> 8.82 px
        // wrap into [-pitch/2, +pitch/2]
        offset = ((rawDrift + pitch / 2) % pitch) - pitch / 2;
      }
      const px = ax1.xMap(k), py = ax1.yMap(offset);
      if (i === 0 || (useIntStride && Math.abs(offset - (((((nCells * (i - 1)) / 200) * (pitch - 9.0) + pitch / 2) % pitch) - pitch / 2)) > 4)) {
        c1.moveTo(px, py);
      } else {
        c1.lineTo(px, py);
      }
    }
    c1.stroke();

    c1.fillStyle = p.red;
    c1.font = '10.5px -apple-system, "PingFang SC", sans-serif';
    c1.fillText("红区：黑铬缝隙边缘 (|Δ| > 3.6 px)", pad.l + 8, ax1.yMap(4.15));

    // Right: resulting intensity profile on perfectly flat white field
    const { ctx: c2, w: w2, h: h2 } = window.MonographUI.prepCanvas(cRight, 245);
    const ax2 = window.MonographUI.drawAxes(c2, pad, w2, h2, p, {
      xMin: 0, xMax: nCells, yMin: 0.55, yMax: 1.12,
      nx: 5, ny: 4,
      xTicks: [0, 250, 500, 750, 1000].map((v) => ({ v, label: String(v) })),
      yTicks: [0.6, 0.75, 0.9, 1.05].map((v) => ({ v, label: v.toFixed(2) })),
      xLabel: "横向微透镜编号",
      yLabel: "归一化采样亮度",
    });

    // True RAW block mean (always 1.00)
    c2.strokeStyle = p.muted;
    c2.setLineDash([4, 4]);
    c2.beginPath(); c2.moveTo(ax2.xMap(0), ax2.yMap(1.0)); c2.lineTo(ax2.xMap(nCells), ax2.yMap(1.0)); c2.stroke();
    c2.setLineDash([]);

    // Sampled profile (microimage intensity falls near ±4.5 px to 1/1.48 ≈ 0.676)
    c2.strokeStyle = useIntStride ? p.red : p.green;
    c2.lineWidth = 2.6;
    c2.beginPath();
    for (let i = 0; i <= 200; i++) {
      const k = (nCells * i) / 200;
      let val = 1.0;
      if (useIntStride) {
        const rawDrift = k * (pitch - 9.0);
        const off = ((rawDrift + pitch / 2) % pitch) - pitch / 2;
        const frac = Math.abs(off) / (pitch / 2); // 0 at center, 1 at chrome seam
        val = 1.0 - (1.0 - 1.0 / 1.48) * Math.pow(frac, 2.2);
      }
      const px = ax2.xMap(k), py = ax2.yMap(val);
      if (i === 0) c2.moveTo(px, py); else c2.lineTo(px, py);
    }
    c2.stroke();

    if (useIntStride) {
      const kMid = (pitch / 2) / (pitch - 9.0); // ~530
      c2.fillStyle = p.red;
      c2.font = '11px -apple-system, "PingFang SC", sans-serif';
      c2.textAlign = "center";
      c2.fillText("第 ~530 颗踩进黑铬缝 → 伪暗带 (1/1.48)", ax2.xMap(kMid), ax2.yMap(0.64));
    } else {
      c2.fillStyle = p.green;
      c2.font = '11px -apple-system, "PingFang SC", sans-serif';
      c2.textAlign = "center";
      c2.fillText("精确浮点格点始终锁在微像中心 → 暗带彻底消失", ax2.xMap(520), ax2.yMap(0.92));
    }

    readout.innerHTML =
      `<span>9×9 实测周期：<strong>9.0085 raw px</strong></span>` +
      `<span>整数步进 9 px 全幅累计漂移：<strong>${D.moire_trap.full_frame_drift_px} px</strong>（近一整颗微透镜）</span>` +
      `<span>当前剖面明暗比（归档案例示意）：<strong>${useIntStride ? "1.48×（采样伪影）" : "1.00×（均匀白场）"}</strong></span>`;
    foot.textContent = "右图亮度谷深按已归档 1.48× 案例构造教学示意：凡见子视角暗带或遮挡，应先核查格点无关的 RAW 粗块均值与浮点格点重采样，排除整数切片错相伪影。";
  }

  function renderDark() {
    lTitle.textContent = "1. 9×9 六焦步四角/中心比：未减暗 vs 减暗实测";
    lTag.textContent = "ER-17 · 实测暗场 94.99 ADU";
    rTitle.textContent = "2. 六焦步最大角偏 (pp) 与两套拟合宽度对照 (px)";
    rTag.textContent = "同配方 A/B: 2.72→2.68 / 2.95→2.64";

    const c9 = D.dark_bias_er17.c9;
    const c13 = D.dark_bias_er17.c13;
    const pad = { l: 50, r: 16, t: 22, b: 36 };

    const { ctx: c1, w: w1, h: h1, p } = window.MonographUI.prepCanvas(cLeft, 245);
    const steps = c9.focus_steps;
    const ax1 = window.MonographUI.drawAxes(c1, pad, w1, h1, p, {
      xMin: 0, xMax: 5, yMin: 0.10, yMax: 0.36,
      nx: 5, ny: 5,
      xTicks: steps.map((s, i) => ({ v: i, label: String(s) })),
      yTicks: [0.12, 0.18, 0.24, 0.30, 0.36].map((v) => ({ v, label: (v * 100).toFixed(0) + "%" })),
      xLabel: "9×9 调焦步位 (近焦 → 远焦)",
      yLabel: "四角 / 中心亮度比",
    });

    const drawCurve = (arr, color, dash) => {
      c1.strokeStyle = color;
      c1.lineWidth = 2.4;
      c1.setLineDash(dash || []);
      c1.beginPath();
      arr.forEach((v, i) => {
        const px = ax1.xMap(i), py = ax1.yMap(v);
        if (i === 0) c1.moveTo(px, py); else c1.lineTo(px, py);
      });
      c1.stroke();
      c1.setLineDash([]);
      arr.forEach((v, i) => {
        c1.fillStyle = color;
        c1.beginPath(); c1.arc(ax1.xMap(i), ax1.yMap(v), 3.6, 0, Math.PI * 2); c1.fill();
      });
    };

    drawCurve(c9.corner_4mean_raw_no_sub, p.red, []);
    drawCurve(c9.corner_4mean_bl80, p.amber, [5, 3]);
    drawCurve(c9.corner_4mean_dark1201_tile, p.green, []);

    c1.font = '11px -apple-system, "PingFang SC", sans-serif';
    c1.fillStyle = p.red; c1.fillText("● 未减暗原始 ADU（偏高 +4.16 pp）", pad.l + 8, pad.t + 16);
    c1.fillStyle = p.green; c1.fillText("● 扣实测暗场 94.99 ADU（真值）", pad.l + 8, pad.t + 32);

    // Right: comparison bar chart of ER-17 max corner bias & controlled vs legacy sigma
    const { ctx: c2, w: w2, h: h2 } = window.MonographUI.prepCanvas(cRight, 245);
    const items = [
      { label: "13×13 最大角偏 (pp)", v: c13.max_stop_corner_bias_raw_minus_proxy_pp, color: p.amber },
      { label: "9×9 最大角偏 (pp)", v: c9.max_stop_corner_bias_raw_minus_dark1201_pp, color: p.red },
      { label: "旧引擎未减暗 (px)", v: D.dark_bias_er17.raw_1tail_sigma_legacy_px, color: p.red },
      { label: "减暗同配方 (px)", v: D.dark_bias_er17.dark_1tail_sigma_px, color: p.green },
    ];
    const ax2 = window.MonographUI.drawAxes(c2, pad, w2, h2, p, {
      xMin: 0, xMax: 4, yMin: 0, yMax: 8.5,
      nx: 4, ny: 4,
      yTicks: [0, 2, 4, 6, 8].map((v) => ({ v, label: String(v) })),
      yLabel: "数值 (pp 或 raw px)",
    });
    const bw = ax2.pw / 4;
    items.forEach((it, i) => {
      const cx = pad.l + (i + 0.5) * bw;
      const yv = ax2.yMap(it.v);
      const y0 = ax2.yMap(0);
      c2.fillStyle = it.color;
      c2.fillRect(cx - bw * 0.28, yv, bw * 0.56, y0 - yv);
      c2.fillStyle = p.ink;
      c2.font = '11px "JetBrains Mono", Consolas, monospace';
      c2.textAlign = "center";
      c2.fillText(it.v.toFixed(2), cx, yv - 6);
      c2.fillStyle = p.muted;
      c2.font = '10px -apple-system, "PingFang SC", sans-serif';
      const parts = it.label.split(" ");
      c2.fillText(parts.slice(0, 2).join(" "), cx, pad.t + ax2.ph + 14);
      c2.fillText(parts.slice(2).join(" "), cx, pad.t + ax2.ph + 27);
    });

    readout.innerHTML =
      `<span>9×9 六焦步最大角/心比偏差：<strong>+${c9.max_stop_corner_bias_raw_minus_dark1201_pp} pp</strong>（13×13：<strong>+${c13.max_stop_corner_bias_raw_minus_proxy_pp} pp</strong>）</span>` +
      `<span>纯同配方减暗 A/B：<strong>2.72→2.68</strong> 与 <strong>2.95→2.64 raw px</strong>（历史两套引擎 7.57→${D.dark_bias_er17.dark_1tail_sigma_px} px 还含边界与路径差异）</span>`;
    foot.textContent = "未扣约 95 ADU 暗场会系统性抬高远焦四角/中心比（最大 +4.16 pp，ER-17），而早期 7.57→2.54 px 降幅叠加了减暗与拟合边界/引擎变更，因此缓存须显式写入 dark_subtracted 状态。";
  }

  function renderNyquist() {
    const idx = parseInt(nyqSel.value, 10) || 0;
    const item = D.nyquist_cases[idx];
    const redLabel = item.reduction_pct === null ? "降幅不适用（基线≈0）" : `绝对误差降幅 ${item.reduction_pct}%`;
    lTitle.textContent = "1. 各亚像素相位 / 倾角下：混叠误差 vs 理想基带 (mpx)";
    lTag.textContent = "合成 D = -0.05 px (os=8)";
    rTitle.textContent = `2. 当前工况频壳误差分解：${item.label}`;
    rTag.textContent = redLabel;

    const pad = { l: 56, r: 14, t: 22, b: 42 };
    const { ctx: c1, w: w1, h: h1, p } = window.MonographUI.prepCanvas(cLeft, 245);
    const cases = D.nyquist_cases;
    const ax1 = window.MonographUI.drawAxes(c1, pad, w1, h1, p, {
      xMin: 0, xMax: cases.length, yMin: -10, yMax: 20,
      nx: cases.length, ny: 6,
      yTicks: [-10, -5, 0, 5, 10, 15, 20].map((v) => ({ v, label: String(v) })),
      yLabel: "视差绝对偏差 (mpx)",
    });

    c1.strokeStyle = p.border;
    c1.beginPath(); c1.moveTo(pad.l, ax1.yMap(0)); c1.lineTo(pad.l + ax1.pw, ax1.yMap(0)); c1.stroke();

    const bw = ax1.pw / cases.length;
    const shortLabels = ["0° φ00", "0° φ25", "0° φ31", "0° φ50", "5° φ31", "15° φ31", "带限"];
    cases.forEach((c, i) => {
      const cx = pad.l + (i + 0.5) * bw;
      const y0 = ax1.yMap(0);
      const yAli = ax1.yMap(c.aliased_mpx);
      const sel = i === idx;
      c1.fillStyle = sel ? p.red : p.amber;
      c1.fillRect(cx - bw * 0.28, Math.min(y0, yAli), bw * 0.56, Math.max(2, Math.abs(yAli - y0)));

      // Baseband tiny green tick
      const yBb = ax1.yMap(c.baseband_mpx);
      c1.fillStyle = p.green;
      c1.fillRect(cx - bw * 0.34, yBb - 2, bw * 0.68, 4);

      c1.fillStyle = sel ? p.red : p.muted;
      c1.font = '10px "JetBrains Mono", Consolas, monospace';
      c1.textAlign = "center";
      c1.fillText(shortLabels[i], cx, pad.t + ax1.ph + 14);
      if (sel) {
        c1.fillStyle = p.ink;
        c1.fillText((c.aliased_mpx >= 0 ? "+" : "") + c.aliased_mpx.toFixed(1), cx, yAli + (c.aliased_mpx >= 0 ? -6 : 12));
      }
    });

    // Right: shell-by-shell contribution for selected case
    const { ctx: c2, w: w2, h: h2 } = window.MonographUI.prepCanvas(cRight, 245);
    const shells = item.shells;
    const maxAbs = Math.max(1.0, ...shells.map((s) => Math.abs(s.bias_aliased_mpx))) * 1.2;
    const ax2 = window.MonographUI.drawAxes(c2, pad, w2, h2, p, {
      xMin: 0, xMax: shells.length, yMin: -maxAbs, yMax: maxAbs,
      nx: shells.length, ny: 4,
      yTicks: [-maxAbs * 0.8, 0, maxAbs * 0.8].map((v) => ({ v, label: v.toFixed(1) })),
      xLabel: "空间频率环带 (cyc/vpx)",
      yLabel: "各频壳偏差贡献 (mpx)",
    });
    c2.strokeStyle = p.border;
    c2.beginPath(); c2.moveTo(pad.l, ax2.yMap(0)); c2.lineTo(pad.l + ax2.pw, ax2.yMap(0)); c2.stroke();

    const sw = ax2.pw / shells.length;
    shells.forEach((s, i) => {
      const cx = pad.l + (i + 0.5) * sw;
      const y0 = ax2.yMap(0);
      const yv = ax2.yMap(s.bias_aliased_mpx);
      c2.fillStyle = p.purple;
      c2.fillRect(cx - sw * 0.28, Math.min(y0, yv), sw * 0.56, Math.max(2, Math.abs(yv - y0)));
      c2.fillStyle = p.ink;
      c2.font = '10px "JetBrains Mono", Consolas, monospace';
      c2.textAlign = "center";
      c2.fillText((s.bias_aliased_mpx >= 0 ? "+" : "") + s.bias_aliased_mpx.toFixed(2), cx, yv + (s.bias_aliased_mpx >= 0 ? -5 : 11));
      c2.fillStyle = p.muted;
      c2.fillText(s.band.replace("[0.", "").replace(",0.", "–").replace(")", ""), cx, pad.t + ax2.ph + 14);
    });

    readout.innerHTML =
      `<span>当前工况 1-vpx 混叠偏差：<strong>${(item.aliased_mpx >= 0 ? "+" : "") + item.aliased_mpx.toFixed(3)} mpx</strong></span>` +
      `<span>理想砖墙基带偏差：<strong>${(item.baseband_mpx >= 0 ? "+" : "") + item.baseband_mpx.toFixed(3)} mpx</strong></span>` +
      `<span>${item.reduction_pct === null ? "绝对误差降幅：<strong>不适用（带限基线接近 0）</strong>" : `绝对误差降幅：<strong>${item.reduction_pct}%</strong>`}</span>` +
      `<span>实拍 8/8 析因信号插值份额：FFT-BP <strong>99.88%</strong> / ECC Shapley <strong>85.68%</strong></span>`;
    foot.textContent = "绿色横杠几乎贴在 0 线上：理想基带滤除超过 0.5 cyc/vpx 的高频后，四相位误差下降 98.6%–99.9%；右侧可见大部分混叠偏置集中在 [0.22, 0.36) 高频壳层。";
  }

  function render() {
    moireCtrl.style.display = activeTab === "moire" ? "inline-flex" : "none";
    nyqCtrl.style.display = activeTab === "nyquist" ? "inline-flex" : "none";
    if (activeTab === "moire") renderMoire();
    else if (activeTab === "dark") renderDark();
    else renderNyquist();
  }

  tabBtns.forEach((b) => b.addEventListener("click", () => {
    tabBtns.forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    activeTab = b.dataset.tab;
    render();
  }));
  modeBtn.addEventListener("click", () => {
    useIntStride = !useIntStride;
    modeBtn.classList.toggle("active", useIntStride);
    modeBtn.textContent = useIntStride ? "整数步进 arr[4::9]（有假暗带）" : "浮点格点 9.0085 px（无假暗带）";
    render();
  });
  nyqSel.addEventListener("change", render);

  window.MonographUI.onRedraw(render);
  render();
})();
