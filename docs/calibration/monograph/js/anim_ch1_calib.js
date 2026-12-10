// Lab 1: Calibration scale degeneracy (E14/E16) & cross-family field benefit (E12/E25/E30)
(function () {
  "use strict";
  const D = window.MONOGRAPH_DATA && window.MONOGRAPH_DATA.ch1;
  if (!D) return;

  const dfEl = document.getElementById("l1_df");
  const dsEl = document.getElementById("l1_ds");
  const dzEl = document.getElementById("l1_dz");
  const dfV = document.getElementById("l1_df_v");
  const dsV = document.getElementById("l1_ds_v");
  const dzV = document.getElementById("l1_dz_v");
  const resetBtn = document.getElementById("l1_reset");
  const fieldBtn = document.getElementById("l1_toggle_field");
  const slopeBadge = document.getElementById("l1_slope_badge");
  const readout = document.getElementById("l1_readout");
  const cLeft = document.getElementById("l1_degen_canvas");
  const cRight = document.getElementById("l1_batch_canvas");

  let fieldOn = true;

  function fmtPct(v) {
    return (v >= 0 ? "+" : "") + v.toFixed(1) + "%";
  }

  function drawLeft() {
    const { ctx, w, h, p } = window.MonographUI.prepCanvas(cLeft, 245);
    const df = parseFloat(dfEl.value); // %
    const ds = parseFloat(dsEl.value); // %
    const dz = parseFloat(dzEl.value); // %
    dfV.textContent = fmtPct(df);
    dsV.textContent = fmtPct(ds);
    dzV.textContent = fmtPct(dz);

    // E16 incremental sensitivity: d(slope of PnP - SL) ≈ +9.9 Δf% + 9.9 Δs% - 9.8 ΔzSL% (mm/m)
    const slopeMmPerM = 9.9 * df + 9.9 * ds - 9.8 * dz; // mm per m
    slopeBadge.textContent = `近似净斜率: ${(slopeMmPerM >= 0 ? "+" : "") + slopeMmPerM.toFixed(1)} mm/m`;

    const pad = { l: 50, r: 16, t: 20, b: 36 };
    const ax = window.MonographUI.drawAxes(ctx, pad, w, h, p, {
      xMin: 0.8, xMax: 2.6, yMin: -45, yMax: 45,
      nx: 6, ny: 6,
      xTicks: [1.0, 1.4, 1.8, 2.2, 2.6].map((v) => ({ v, label: v.toFixed(1) })),
      yTicks: [-40, -20, 0, 20, 40].map((v) => ({ v, label: String(v) })),
      xLabel: "标定距离 Z (m)",
      yLabel: "PnP − SL (mm)",
    });

    // Zero line
    ctx.strokeStyle = p.border;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(ax.xMap(0.8), ax.yMap(0));
    ctx.lineTo(ax.xMap(2.6), ax.yMap(0));
    ctx.stroke();
    ctx.setLineDash([]);

    // Reference E14/E16 measured -10.4 mm/m trend band
    ctx.strokeStyle = p.muted;
    ctx.lineWidth = 1.4;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(ax.xMap(0.8), ax.yMap(-10.4 * (0.8 - 1.5)));
    ctx.lineTo(ax.xMap(2.6), ax.yMap(-10.4 * (2.6 - 1.5)));
    ctx.stroke();
    ctx.setLineDash([]);

    // Current net trend line centered at 1.5 m
    ctx.strokeStyle = p.blue;
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    const y1 = Math.max(-44, Math.min(44, slopeMmPerM * (0.8 - 1.5)));
    const y2 = Math.max(-44, Math.min(44, slopeMmPerM * (2.6 - 1.5)));
    ctx.moveTo(ax.xMap(0.8), ax.yMap(y1));
    ctx.lineTo(ax.xMap(2.6), ax.yMap(y2));
    ctx.stroke();

    // Simulated board scatter points (with or without field residual)
    const zs = [0.95, 1.12, 1.28, 1.42, 1.55, 1.68, 1.84, 2.02, 2.20, 2.42];
    const fieldRes = [6.2, -5.1, 4.4, -3.9, 5.5, -4.6, 3.8, -5.8, 4.9, -4.2];
    const scatterScale = fieldOn ? 0.25 : 1.0;
    for (let i = 0; i < zs.length; i++) {
      const zv = zs[i];
      const yv = slopeMmPerM * (zv - 1.5) + fieldRes[i] * scatterScale;
      if (yv < -44 || yv > 44) continue;
      ctx.fillStyle = fieldOn ? p.green : p.amber;
      ctx.beginPath();
      ctx.arc(ax.xMap(zv), ax.yMap(yv), 4.2, 0, Math.PI * 2);
      ctx.fill();
    }

    // Legend
    ctx.fillStyle = p.muted;
    ctx.font = '11px -apple-system, "PingFang SC", sans-serif';
    ctx.textAlign = "left";
    ctx.fillText("虚线: 1222 实测 -10.4 mm/m", pad.l + 8, pad.t + 14);
    ctx.fillStyle = fieldOn ? p.green : p.amber;
    ctx.fillText(fieldOn ? "绿点: 开启 field（降板内残差，不消斜率）" : "橙点: 未开 field（板内起伏叠加趋势）", pad.l + 8, pad.t + 30);

    return { df, ds, dz, slopeMmPerM };
  }

  function drawRight() {
    const { ctx, w, h, p } = window.MonographUI.prepCanvas(cRight, 245);
    const pad = { l: 46, r: 14, t: 24, b: 44 };
    const batches = D.historical_batches.filter((b) => !b.conflict && b.lk13_raw_mm !== null);
    // Display 8 representative real batches (including 0524/0319 anomaly diagnostics)
    const showIds = ["20241013", "20241111", "20250820", "20251031", "20251222", "20260526_2", "20260524", "20260319"];
    const items = showIds.map((id) => batches.find((b) => b.dataset === id)).filter(Boolean);

    const yMax = 68;
    const ax = window.MonographUI.drawAxes(ctx, pad, w, h, p, {
      xMin: 0, xMax: items.length, yMin: 0, yMax,
      nx: items.length, ny: 4,
      yTicks: [0, 20, 40, 60].map((v) => ({ v, label: String(v) })),
      yLabel: "留出 MAE (mm)",
    });

    const bw = ax.pw / items.length;
    items.forEach((b, i) => {
      const cx = pad.l + (i + 0.5) * bw;
      const isAnom = b.dataset === "20260524" || b.dataset === "20260319";
      const val = fieldOn ? b.lk13_field_mm : b.lk13_raw_mm;
      const rawVal = b.lk13_raw_mm;

      // Ghost raw bar when field is on
      if (fieldOn) {
        const yRaw = ax.yMap(Math.min(yMax, rawVal));
        const y0 = ax.yMap(0);
        ctx.fillStyle = p.border;
        ctx.fillRect(cx - bw * 0.30, yRaw, bw * 0.60, y0 - yRaw);
      }

      // Main bar
      const yVal = ax.yMap(Math.min(yMax, val));
      const y0 = ax.yMap(0);
      ctx.fillStyle = isAnom ? p.red : (fieldOn ? p.green : p.blue);
      ctx.fillRect(cx - bw * 0.28, yVal, bw * 0.56, y0 - yVal);

      // Value text
      ctx.fillStyle = p.ink;
      ctx.font = '10px "JetBrains Mono", Consolas, monospace';
      ctx.textAlign = "center";
      ctx.fillText(val.toFixed(1), cx, Math.max(pad.t + 10, yVal - 4));

      // Short label
      const shortLbl = b.dataset.replace(/^202[456]/, "");
      ctx.fillStyle = isAnom ? p.red : p.muted;
      ctx.fillText(shortLbl, cx, pad.t + ax.ph + 14);
      if (isAnom) {
        ctx.font = '9.5px -apple-system, "PingFang SC", sans-serif';
        ctx.fillText("异常", cx, pad.t + ax.ph + 27);
      }
    });

    ctx.fillStyle = p.muted;
    ctx.font = '11px -apple-system, "PingFang SC", sans-serif';
    ctx.textAlign = "left";
    ctx.fillText(fieldOn ? "灰框=裸测，绿柱=加 field 后（红柱为旧小面阵异常）" : "蓝柱=未加 field 裸测 MAE（点击上方按钮对比 field 收益）", pad.l + 4, pad.t - 8);
  }

  function render() {
    const st = drawLeft();
    drawRight();
    const ratioCancel = Math.abs(st.slopeMmPerM) < 0.15 && (Math.abs(st.df) > 0.05 || Math.abs(st.ds) > 0.05 || Math.abs(st.dz) > 0.05);
    readout.innerHTML =
      `<span>E16 一阶近似斜率：<strong>${(st.slopeMmPerM >= 0 ? "+" : "") + st.slopeMmPerM.toFixed(1)} mm/m</strong>（9.9Δf% + 9.9Δs% − 9.8Δz<sub>SL</sub>%，对照实测 −10.4）</span>` +
      `<span>20251222 三步：<strong>12.54 → 7.25 → 5.75 mm</strong>（裸测→输出域→图像域）</span>` +
      `<span>尺度冲突组：1025 交叉 <strong>531 mm</strong> / 1126 交叉 <strong>2144 mm</strong></span>` +
      (ratioCancel ? `<span style="color:var(--red);">三项扰动恰好互抵近零，单靠内部一致无法察觉</span>` : "");
  }

  [dfEl, dsEl, dzEl].forEach((el) => el.addEventListener("input", render));
  resetBtn.addEventListener("click", () => {
    dfEl.value = "-1.0"; dsEl.value = "0.0"; dzEl.value = "0.0";
    render();
  });
  fieldBtn.addEventListener("click", () => {
    fieldOn = !fieldOn;
    fieldBtn.classList.toggle("active", fieldOn);
    fieldBtn.textContent = fieldOn ? "已开启 field 校正" : "已关闭 field（裸测）";
    render();
  });

  window.MonographUI.onRedraw(render);
  render();
})();
