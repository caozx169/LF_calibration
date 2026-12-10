// Lab 5: Five estimator families comparison (Track 1 / Track 3 / 12/03 cross-day / black-box NN)
(function () {
  "use strict";
  const D = window.MONOGRAPH_DATA && window.MONOGRAPH_DATA.ch5;
  const D4 = window.MONOGRAPH_DATA && window.MONOGRAPH_DATA.ch4;
  if (!D) return;

  const btns = document.querySelectorAll("#l5_metric_btns .seg-btn");
  const lTitle = document.getElementById("l5_left_title");
  const lTag = document.getElementById("l5_left_tag");
  const rTitle = document.getElementById("l5_right_title");
  const rTag = document.getElementById("l5_right_tag");
  const readout = document.getElementById("l5_readout");
  const foot = document.getElementById("l5_foot");
  const cLeft = document.getElementById("l5_left_canvas");
  const cRight = document.getElementById("l5_right_canvas");

  let mode = "track1";

  function shortName(k) {
    if (k.startsWith("blend_")) return "blend";
    if (k.startsWith("D_fft_bp")) return "BP45";
    if (k.startsWith("D_jf49")) return "JF49";
    if (k.startsWith("D_jf45")) return "JF45";
    if (k.startsWith("D_esf")) return "ESF";
    if (k === "JMLE49_S2A (lin)") return "JMLE(2p)";
    if (k === "JMLE49_S2A (pwlin)") return "JMLE(4p)";
    return k;
  }

  function renderTrack1() {
    lTitle.textContent = "1. 同协议（demo_30m Z²）三组测试 MAE (m)";
    lTag.textContent = "24st LODO · e2e(20) · 2100(13)";
    rTitle.textContent = "2. 远距 demo_2100 最坏点 MAX 误差 (m) 与参数量";
    rTag.textContent = "2 参数物理模型 vs 8 参数折线";

    const models = D.identical_protocol_models;
    const pad = { l: 48, r: 16, t: 24, b: 42 };
    const { ctx: c1, w: w1, h: h1, p } = window.MonographUI.prepCanvas(cLeft, 265);
    const ax1 = window.MonographUI.drawAxes(c1, pad, w1, h1, p, {
      xMin: 0, xMax: models.length, yMin: 0, yMax: 1.0,
      nx: models.length, ny: 5,
      yTicks: [0, 0.2, 0.4, 0.6, 0.8, 1.0].map((v) => ({ v, label: v.toFixed(1) })),
      yLabel: "MAE (m)",
    });

    const bw = ax1.pw / models.length;
    models.forEach((m, i) => {
      const x0 = pad.l + i * bw;
      const gW = bw * 0.23;
      const vals = [
        { v: m.lodo24_mae_m, col: p.blue },
        { v: m.e2e_mae_m, col: p.amber },
        { v: m.d2100_mae_m, col: m.key.startsWith("JMLE") ? p.green : p.purple },
      ];
      vals.forEach((it, j) => {
        const bx = x0 + bw * 0.14 + j * (gW + 2);
        const yv = ax1.yMap(Math.min(1.0, it.v));
        c1.fillStyle = it.col;
        c1.fillRect(bx, yv, gW, ax1.yMap(0) - yv);
      });
      c1.fillStyle = m.key === "JMLE49_S2A (lin)" ? p.green : p.muted;
      c1.font = '9.5px "JetBrains Mono", Consolas, monospace';
      c1.textAlign = "center";
      c1.fillText(shortName(m.key), x0 + bw / 2, pad.t + ax1.ph + 14);
    });

    c1.font = '10.5px -apple-system, "PingFang SC", sans-serif';
    c1.textAlign = "left";
    c1.fillStyle = p.blue; c1.fillText("■ 24st LODO", pad.l + 6, pad.t + 14);
    c1.fillStyle = p.amber; c1.fillText("■ demo_e2e", pad.l + 86, pad.t + 14);
    c1.fillStyle = p.purple; c1.fillText("■ demo_2100 (绿=JMLE)", pad.l + 162, pad.t + 14);

    // Right: MAX on demo_2100 + e2e
    const { ctx: c2, w: w2, h: h2 } = window.MonographUI.prepCanvas(cRight, 265);
    const ax2 = window.MonographUI.drawAxes(c2, pad, w2, h2, p, {
      xMin: 0, xMax: models.length, yMin: 0, yMax: 2.85,
      nx: models.length, ny: 5,
      yTicks: [0, 0.5, 1.0, 1.5, 2.0, 2.5].map((v) => ({ v, label: v.toFixed(1) })),
      yLabel: "最坏单站误差 MAX (m)",
    });

    // 1.0 m reference dashed line
    c2.strokeStyle = p.red;
    c2.setLineDash([4, 4]);
    c2.beginPath(); c2.moveTo(pad.l, ax2.yMap(1.0)); c2.lineTo(pad.l + ax2.pw, ax2.yMap(1.0)); c2.stroke();
    c2.setLineDash([]);

    models.forEach((m, i) => {
      const cx = pad.l + (i + 0.5) * bw;
      const isJm = m.key.startsWith("JMLE");
      const yMax21 = ax2.yMap(Math.min(2.5, m.d2100_max_m));
      const yMaxE2 = ax2.yMap(Math.min(2.5, m.e2e_max_m));
      c2.fillStyle = isJm ? p.green : p.blue;
      c2.fillRect(cx - bw * 0.28, yMax21, bw * 0.26, ax2.yMap(0) - yMax21);
      c2.fillStyle = isJm ? p.teal : p.amber;
      c2.fillRect(cx + bw * 0.02, yMaxE2, bw * 0.26, ax2.yMap(0) - yMaxE2);

      c2.fillStyle = p.ink;
      c2.font = '9.5px "JetBrains Mono", Consolas, monospace';
      c2.textAlign = "center";
      c2.fillText(m.d2100_max_m.toFixed(2), cx - bw * 0.14, yMax21 - 4);
      c2.fillStyle = isJm ? p.green : p.muted;
      c2.fillText(shortName(m.key), cx, pad.t + ax2.ph + 14);
    });

    c2.font = '10.5px -apple-system, "PingFang SC", sans-serif';
    c2.textAlign = "left";
    c2.fillStyle = p.blue; c2.fillText("■ 左柱: demo_2100 MAX", pad.l + 6, pad.t + 14);
    c2.fillStyle = p.amber; c2.fillText("■ 右柱: demo_e2e MAX", pad.l + 150, pad.t + 14);

    readout.innerHTML =
      `<span>8p <code>blend(pwlin)</code>：LODO <strong>0.186 m</strong> · e2e <strong>0.260 m</strong> · 2100 MAX <strong>1.642 m</strong></span>` +
      `<span>2p <code>JMLE49_S2A(lin)</code>：LODO <strong>0.244 m</strong> · e2e <strong>0.281 m</strong> · 2100 MAX <strong>1.473 m</strong></span>` +
      `<span>原生 RAW <code>RawSp_os2</code>（Z⁴ 协议，借 h1201 / 不借）：LODO <strong>${D.rawsp_os2.borrowed_h1201.lodo24_mae_m} / ${D.rawsp_os2.unborrowed_no_h1201.lodo24_mae_m} m</strong></span>`;
    foot.textContent = "口径说明：主表采用同日带锚会话留出（demo_30m Z² 训练）；8p 分段线性在标定内段略占几厘米，2p 物理直线在 demo_2100 MAX 与低自由度外推上更稳。";
  }

  function renderExtrap() {
    lTitle.textContent = "1. 近距 27.82 m (APD2 候选) 样本外外推误差 (m)";
    lTag.textContent = "越接近 0 越抗外推弯曲";
    rTitle.textContent = "2. 目标边缘变糊（σ: 0.35→0.80 vpx）视差漂移 (mpx)";
    rTag.textContent = "百米 10 mpx ≈ 2.65 m";

    const models = D.identical_protocol_models;
    const pad = { l: 50, r: 16, t: 22, b: 42 };
    const { ctx: c1, w: w1, h: h1, p } = window.MonographUI.prepCanvas(cLeft, 265);
    const ax1 = window.MonographUI.drawAxes(c1, pad, w1, h1, p, {
      xMin: 0, xMax: models.length, yMin: -1.5, yMax: 0.5,
      nx: models.length, ny: 4,
      yTicks: [-1.5, -1.0, -0.5, 0, 0.5].map((v) => ({ v, label: (v > 0 ? "+" : "") + v.toFixed(1) })),
      yLabel: "外推误差 (m)",
    });

    c1.strokeStyle = p.border;
    c1.beginPath(); c1.moveTo(pad.l, ax1.yMap(0)); c1.lineTo(pad.l + ax1.pw, ax1.yMap(0)); c1.stroke();

    const bw = ax1.pw / models.length;
    models.forEach((m, i) => {
      const cx = pad.l + (i + 0.5) * bw;
      const v = m.extrap_27p82_m;
      const y0 = ax1.yMap(0);
      const yv = ax1.yMap(Math.max(-1.48, Math.min(0.48, v)));
      const isGood = Math.abs(v) < 0.25;
      c1.fillStyle = isGood ? p.green : (Math.abs(v) > 0.8 ? p.red : p.amber);
      c1.fillRect(cx - bw * 0.28, Math.min(y0, yv), bw * 0.56, Math.max(3, Math.abs(yv - y0)));
      c1.fillStyle = p.ink;
      c1.font = '9.5px "JetBrains Mono", Consolas, monospace';
      c1.textAlign = "center";
      c1.fillText((v >= 0 ? "+" : "") + v.toFixed(2), cx, v < 0 ? yv + 12 : yv - 5);
      c1.fillStyle = p.muted;
      c1.fillText(shortName(m.key), cx, pad.t + ax1.ph + 14);
    });

    // Right: Edge blur sensitivity + black-box NN normalization sensitivity
    const { ctx: c2, w: w2, h: h2 } = window.MonographUI.prepCanvas(cRight, 265);
    const pert = D4.perturbations_100m.edge_blur_035_to_080_mpx;
    const bars = [
      { name: "D_jf49 (针孔49v)", v: pert.JF49, col: p.red },
      { name: "D_fft_bp_45v (针孔45v)", v: pert.BP45, col: p.amber },
      { name: "JMLE49_S2A (物理MLE)", v: pert.JMLE49, col: p.green },
    ];
    const ax2 = window.MonographUI.drawAxes(c2, pad, w2, h2, p, {
      xMin: 0, xMax: 3, yMin: 0, yMax: 17,
      nx: 3, ny: 4,
      yTicks: [0, 4, 8, 12, 16].map((v) => ({ v, label: "+" + v })),
      yLabel: "边缘模糊视差漂移 (mpx)",
    });
    const bw2 = ax2.pw / 3;
    bars.forEach((b, i) => {
      const cx = pad.l + (i + 0.5) * bw2;
      const yv = ax2.yMap(b.v);
      c2.fillStyle = b.col;
      c2.fillRect(cx - bw2 * 0.26, yv, bw2 * 0.52, Math.max(3, ax2.yMap(0) - yv));
      c2.fillStyle = p.ink;
      c2.font = '11px "JetBrains Mono", Consolas, monospace';
      c2.textAlign = "center";
      c2.fillText("+" + b.v.toFixed(2) + " mpx", cx, yv - 6);
      c2.fillStyle = p.muted;
      c2.font = '10.5px -apple-system, "PingFang SC", sans-serif';
      c2.fillText(b.name, cx, pad.t + ax2.ph + 16);
    });

    readout.innerHTML =
      `<span>27.82 m 外推：<code>BP45(pwlin)</code> <strong>-1.325 m</strong> / <code>blend</code> <strong>-0.988 m</strong> / <code>JMLE49(lin)</code> <strong>-0.101 m</strong></span>` +
      `<span>模糊压力测试（σ: 0.35→0.80）：<code>JMLE49</code> 仅漂 <strong>+0.07 mpx</strong>（针孔 <strong>+8.81 / +14.52 mpx</strong>）</span>` +
      `<span>黑箱网络 <code>V6</code> 输入归一化示例（0820）：原浮点 <strong>25.75 mm</strong> → 共同 p99.9 <strong>4.63 mm</strong></span>`;
    foot.textContent = "外推与模糊压力测试最能拉开“经验贴合”和“物理模型”的差距：分段折线离开标定区间就会按近段斜率跑偏，而物理前向模型把 S 形弯曲和色散提前建模掉了。";
  }

  function renderCrossDay() {
    lTitle.textContent = "1. 冻结 12/01 模型 → 12/03 分组首站锚定纯线性 RMSE (m)";
    lTag.textContent = "cal14 · t1(19) · fin17";
    rTitle.textContent = "2. 同夜热漂移零锚迁移 (cal14 → fin17) 与全晚单锚二次";
    rTag.textContent = "1.6 °C → 2.2 °C 抗热漂对比";

    const rows = D.cross_day_1201_to_1203;
    const pad = { l: 48, r: 16, t: 24, b: 42 };
    const { ctx: c1, w: w1, h: h1, p } = window.MonographUI.prepCanvas(cLeft, 265);
    const ax1 = window.MonographUI.drawAxes(c1, pad, w1, h1, p, {
      xMin: 0, xMax: rows.length, yMin: 0, yMax: 2.5,
      nx: rows.length, ny: 5,
      yTicks: [0, 0.5, 1.0, 1.5, 2.0, 2.5].map((v) => ({ v, label: v.toFixed(1) })),
      yLabel: "纯线性 RMSE (m)",
    });

    const bw = ax1.pw / rows.length;
    rows.forEach((r, i) => {
      const x0 = pad.l + i * bw;
      const gW = bw * 0.24;
      [
        { v: r.cal14_lin_m, col: p.blue },
        { v: r.t1_lin_m, col: p.amber },
        { v: r.fin17_lin_m, col: p.green },
      ].forEach((it, j) => {
        const bx = x0 + bw * 0.12 + j * (gW + 2);
        const yv = ax1.yMap(Math.min(2.5, it.v));
        c1.fillStyle = it.col;
        c1.fillRect(bx, yv, gW, ax1.yMap(0) - yv);
      });
      c1.fillStyle = p.muted;
      c1.font = '9.5px "JetBrains Mono", Consolas, monospace';
      c1.textAlign = "center";
      c1.fillText(r.name.replace("D_", "").replace("_fixed", ""), x0 + bw / 2, pad.t + ax1.ph + 14);
    });
    c1.font = '10.5px -apple-system, "PingFang SC", sans-serif';
    c1.textAlign = "left";
    c1.fillStyle = p.blue; c1.fillText("■ cal14", pad.l + 6, pad.t + 14);
    c1.fillStyle = p.amber; c1.fillText("■ t1(19)", pad.l + 68, pad.t + 14);
    c1.fillStyle = p.green; c1.fillText("■ fin17", pad.l + 132, pad.t + 14);

    // Right: same-night no-anchor vs all88 quad single-anchor
    const { ctx: c2, w: w2, h: h2 } = window.MonographUI.prepCanvas(cRight, 265);
    const ax2 = window.MonographUI.drawAxes(c2, pad, w2, h2, p, {
      xMin: 0, xMax: rows.length, yMin: 0, yMax: 2.0,
      nx: rows.length, ny: 4,
      yTicks: [0, 0.5, 1.0, 1.5, 2.0].map((v) => ({ v, label: v.toFixed(1) })),
      yLabel: "跨时段 RMSE (m)",
    });

    rows.forEach((r, i) => {
      const cx = pad.l + (i + 0.5) * bw;
      const y1 = ax2.yMap(r.same_night_no_anchor_m);
      const y2 = ax2.yMap(r.all88_quad_m);
      c2.fillStyle = p.purple;
      c2.fillRect(cx - bw * 0.28, y1, bw * 0.25, ax2.yMap(0) - y1);
      c2.fillStyle = p.teal;
      c2.fillRect(cx + bw * 0.03, y2, bw * 0.25, ax2.yMap(0) - y2);
      c2.fillStyle = p.ink;
      c2.font = '9.5px "JetBrains Mono", Consolas, monospace';
      c2.textAlign = "center";
      c2.fillText(r.same_night_no_anchor_m.toFixed(2), cx - bw * 0.15, y1 - 4);
      c2.fillStyle = p.muted;
      c2.fillText(r.name.replace("D_", "").replace("_fixed", ""), cx, pad.t + ax2.ph + 14);
    });
    c2.font = '10.5px -apple-system, "PingFang SC", sans-serif';
    c2.textAlign = "left";
    c2.fillStyle = p.purple; c2.fillText("■ 同夜零锚 cal14→fin17", pad.l + 6, pad.t + 14);
    c2.fillStyle = p.teal; c2.fillText("■ 全晚 88 站单锚二次", pad.l + 156, pad.t + 14);

    readout.innerHTML =
      `<span>高频带通优势：<code>D_fft_bp_45v</code> 线性 <strong>0.56 / 0.57 / 0.27 m</strong>，同夜零锚仅 <strong>0.59 m</strong></span>` +
      `<span>低频热敏代价：<code>D_2d_ecc</code> 同夜零锚 <strong>1.38 m</strong>，<code>D_esf_fixed</code> <strong>1.48 m</strong></span>` +
      `<span>零平场抗扰：<code>FFT-BP 45v</code> 仅偏 <strong>0.301 mpx</strong>（ECC 2.29 / ESF 3.28 mpx）</span>`;
    foot.textContent = "在不使用 OTF 反解的针孔估计器里，D_fft_bp_45v 通过去掉 r²=16 外圈与采用高频梯度加权，换来了跨日线性度、抗热漂和抗零平场退化的显著优势。";
  }

  function render() {
    if (mode === "track1") renderTrack1();
    else if (mode === "extrap") renderExtrap();
    else renderCrossDay();
  }

  btns.forEach((b) => b.addEventListener("click", () => {
    btns.forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    mode = b.dataset.mode;
    render();
  }));

  window.MonographUI.onRedraw(render);
  render();
})();
