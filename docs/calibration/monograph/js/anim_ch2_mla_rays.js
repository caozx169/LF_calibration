// Lab 2: Unchromed MLA ray path & reverse-moving outer-view LSF (ER-01 / ER-02 / M15 / M17)
(function () {
  "use strict";
  const D = window.MONOGRAPH_DATA && window.MONOGRAPH_DATA.ch2;
  if (!D) return;

  const camBtns = document.querySelectorAll("#l2_cam_btns .seg-btn");
  const defSlider = document.getElementById("l2_defocus");
  const viewSlider = document.getElementById("l2_view");
  const defV = document.getElementById("l2_defocus_v");
  const viewV = document.getElementById("l2_view_v");
  const geomTag = document.getElementById("l2_geom_tag");
  const lsfTag = document.getElementById("l2_lsf_tag");
  const readout = document.getElementById("l2_readout");
  const cRay = document.getElementById("l2_ray_canvas");
  const cLsf = document.getElementById("l2_lsf_canvas");

  let cam = "mla13";

  const CAM_SPECS = {
    chromed: {
      name: "已镀铬 9×9",
      geom: "28.8 μm · 镀黑铬掩膜 (t_gap = 0)",
      gapLeak: 0.0,
      rimFrac: 0.0,
      label: "黑铬挡住透镜间隙，仅保留会聚主光",
    },
    mla13: {
      name: "未镀铬 13×13",
      geom: "41.6 μm 周期 / 39.6 μm 圆口径 (未镀铬间隙)",
      gapLeak: 0.42,
      rimFrac: 0.16,
      label: "圆口径间隙透光，未偏折直打边缘像素",
    },
    mer3: {
      name: "未镀铬 MER3 7×7",
      geom: "19.18 μm 方形满布 / f=26.85 μm (圆丘外弱焦度)",
      gapLeak: 0.54,
      rimFrac: 0.28,
      label: "圆丘外谷底与四角焦度不足，穿透光来自光瞳另一侧",
    },
  };

  function drawRays(defocus, uView) {
    const { ctx, w, h, p } = window.MonographUI.prepCanvas(cRay, 260);
    const spec = CAM_SPECS[cam];
    geomTag.textContent = spec.geom;

    ctx.fillStyle = p.bg;
    ctx.fillRect(0, 0, w, h);

    const xPupil = 42;
    const xMla = w * 0.56;
    const xCmos = w - 42;
    const cy = h * 0.52;
    const mlaHalfH = 74;
    const activeHalfH = cam === "chromed" ? mlaHalfH * 0.78 : (cam === "mla13" ? mlaHalfH * 0.74 : mlaHalfH * 0.62);

    // Optical axis
    ctx.strokeStyle = p.grid;
    ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(20, cy); ctx.lineTo(w - 20, cy); ctx.stroke();
    ctx.setLineDash([]);

    // Main pupil plane
    ctx.strokeStyle = p.muted;
    ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(xPupil, cy - 88); ctx.lineTo(xPupil, cy + 88); ctx.stroke();

    // MLA cell bounds
    ctx.strokeStyle = p.border;
    ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(xMla, cy - mlaHalfH - 12); ctx.lineTo(xMla, cy + mlaHalfH + 12); ctx.stroke();

    // Draw chrome mask or transparent edge zone
    if (cam === "chromed") {
      ctx.fillStyle = p.ink;
      ctx.fillRect(xMla - 5, cy - mlaHalfH - 10, 10, mlaHalfH + 10 - activeHalfH);
      ctx.fillRect(xMla - 5, cy + activeHalfH, 10, mlaHalfH + 10 - activeHalfH);
    } else {
      // Unchromed translucent gap/rim zone
      ctx.fillStyle = p.amberSoft;
      ctx.fillRect(xMla - 5, cy - mlaHalfH - 6, 10, mlaHalfH + 6 - activeHalfH);
      ctx.fillRect(xMla - 5, cy + activeHalfH, 10, mlaHalfH + 6 - activeHalfH);
    }

    // Microlens dome
    ctx.strokeStyle = p.blue;
    ctx.fillStyle = p.blueSoft;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.ellipse(xMla, cy, 11, activeHalfH, 0, -Math.PI / 2, Math.PI / 2);
    ctx.lineTo(xMla, cy - activeHalfH);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    // CMOS pixel array (7 sub-pixels)
    const nSub = 7;
    const pxH = (mlaHalfH * 2) / nSub;
    for (let i = 0; i < nSub; i++) {
      const idx = i - 3; // -3..+3
      const yTop = cy - mlaHalfH + i * pxH;
      ctx.fillStyle = idx === uView ? p.blueSoft : p.surface;
      ctx.strokeStyle = idx === uView ? p.blue : p.border;
      ctx.lineWidth = idx === uView ? 2 : 1;
      ctx.fillRect(xCmos - 7, yTop + 1, 14, pxH - 2);
      ctx.strokeRect(xCmos - 7, yTop + 1, 14, pxH - 2);
    }

    // Target pixel y center
    const yPx = cy + uView * pxH;

    // 1. Converged chief bundle (from matching pupil side -> lens -> target pixel)
    const yPupilMain = cy - uView * 22 + defocus * 12;
    ctx.strokeStyle = p.green;
    ctx.lineWidth = 2.1;
    for (const dy of [-18, 0, 18]) {
      const yHit = Math.max(cy - activeHalfH + 6, Math.min(cy + activeHalfH - 6, cy + dy));
      ctx.beginPath();
      ctx.moveTo(xPupil, yPupilMain);
      ctx.lineTo(xMla, yHit);
      ctx.lineTo(xCmos - 7, yPx);
      ctx.stroke();
    }

    // 2. Unconverged straight-through edge/gap rays: strictly collinear AND simultaneously inside
    //    (a) unchromed gap [activeHalfH+2, mlaHalfH-2] and (b) drawn main pupil [cy-86, cy+86].
    const outerFactor = Math.max(0, (Math.abs(uView) - 1) / 2);
    const hasLeak = spec.gapLeak > 0 && Math.abs(uView) >= 1;
    if (hasLeak) {
      const edgeSide = uView >= 0 ? 1 : -1;
      const xC = xCmos - 7;
      const ratioBack = (xPupil - xMla) / (xMla - xC); // negative
      const kScale = 1 + ratioBack; // d(yPupil)/d(yEdge) < 0

      // Interval 1: strictly inside unchromed edge/gap on the same side as uView
      const gLo = edgeSide > 0 ? cy + activeHalfH + 2 : cy - mlaHalfH + 2;
      const gHi = edgeSide > 0 ? cy + mlaHalfH - 2 : cy - activeHalfH - 2;

      // Interval 2: collinear projection onto pupil plane stays inside [cy-86, cy+86]
      // yPupil = kScale * yEdge - ratioBack * yPx  =>  yEdge = (yPupil + ratioBack * yPx) / kScale
      const eAtTop = (cy - 86 + ratioBack * yPx) / kScale;
      const eAtBot = (cy + 86 + ratioBack * yPx) / kScale;
      const pLo = Math.min(eAtTop, eAtBot);
      const pHi = Math.max(eAtTop, eAtBot);

      const fLo = Math.max(gLo, pLo);
      const fHi = Math.min(gHi, pHi);

      if (fHi >= fLo + 0.5) {
        const ySamples = fHi - fLo >= 4
          ? [fLo + 0.5, (fLo + fHi) / 2, fHi - 0.5]
          : [(fLo + fHi) / 2];
        const yMid = (fLo + fHi) / 2;
        const yPupilMid = yMid + (yMid - yPx) * ratioBack;

        ctx.strokeStyle = p.amber;
        ctx.lineWidth = 1.6 + outerFactor * 1.4;
        ctx.setLineDash([5, 3]);
        for (const ye of ySamples) {
          const yp = ye + (ye - yPx) * ratioBack;
          ctx.beginPath();
          ctx.moveTo(xPupil, yp);
          ctx.lineTo(xMla, ye);
          ctx.lineTo(xC, yPx);
          ctx.stroke();
        }
        ctx.setLineDash([]);

        ctx.fillStyle = p.amber;
        ctx.beginPath();
        ctx.arc(xPupil, yPupilMid, 5, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Highlight main pupil patch
    ctx.fillStyle = p.green;
    ctx.beginPath();
    ctx.arc(xPupil, yPupilMain, 5.5, 0, Math.PI * 2);
    ctx.fill();

    // Labels
    ctx.fillStyle = p.muted;
    ctx.font = '11px -apple-system, "PingFang SC", sans-serif';
    ctx.textAlign = "center";
    ctx.fillText("主镜头出瞳", xPupil, 18);
    ctx.fillText("单颗微透镜", xMla, 18);
    ctx.fillText("CMOS 子像素", xCmos - 6, 18);

    ctx.textAlign = "left";
    ctx.fillStyle = p.green;
    ctx.fillText("● 正常会聚光（同侧光瞳）", 12, h - 22);
    if (cam === "chromed") {
      ctx.fillStyle = p.muted;
      ctx.fillText("■ 黑铬遮挡间隙（无穿透光）", 12, h - 8);
    } else {
      ctx.fillStyle = p.amber;
      ctx.fillText("◌ 未会聚穿透光（来自光瞳另一侧）", 12, h - 8);
    }
  }

  function drawLsf(defocus, uView) {
    const { ctx, w, h, p } = window.MonographUI.prepCanvas(cLsf, 260);
    const spec = CAM_SPECS[cam];
    const pad = { l: 46, r: 16, t: 22, b: 36 };
    const xMin = -5.5, xMax = 5.5;
    const ax = window.MonographUI.drawAxes(ctx, pad, w, h, p, {
      xMin, xMax, yMin: 0, yMax: 1.15,
      nx: 6, ny: 4,
      xTicks: [-4, -2, 0, 2, 4].map((v) => ({ v, label: (v > 0 ? "+" : "") + v })),
      yTicks: [0, 0.5, 1.0].map((v) => ({ v, label: v.toFixed(1) })),
      xLabel: "视角线扩散位移 x (vpx)",
      yLabel: "归一化 LSF",
    });

    // Main peak shifts with +defocus * uView; reverse unconverged component comes from opposite pupil side
    const shiftMain = defocus * uView * 0.95;
    const outerW = Math.pow(Math.abs(uView) / 3.0, 1.6);
    const wRev = spec.gapLeak * (0.18 + 0.82 * outerW);
    const wMain = 1.0 - wRev;
    // Opposite-side shift
    const shiftRev = -defocus * (uView === 0 ? 0 : Math.sign(uView) * (1.8 + 0.5 * Math.abs(uView))) * 0.85;
    const sigMain = 0.48 + Math.abs(defocus) * 0.16;
    const sigRev = 0.82 + Math.abs(defocus) * 0.28;

    const xs = [], yMain = [], yRev = [], yTot = [];
    let maxY = 1e-6, sumX = 0, sumW = 0;
    for (let i = 0; i <= 180; i++) {
      const x = xMin + ((xMax - xMin) * i) / 180;
      const g1 = wMain * Math.exp(-0.5 * Math.pow((x - shiftMain) / sigMain, 2)) / (sigMain * 2.5066);
      const g2 = wRev * Math.exp(-0.5 * Math.pow((x - shiftRev) / sigRev, 2)) / (sigRev * 2.5066);
      const tot = g1 + g2;
      xs.push(x); yMain.push(g1); yRev.push(g2); yTot.push(tot);
      if (tot > maxY) maxY = tot;
      sumX += x * tot;
      sumW += tot;
    }
    const centroid = sumX / sumW;

    // Zero vertical line
    ctx.strokeStyle = p.border;
    ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(ax.xMap(0), pad.t); ctx.lineTo(ax.xMap(0), pad.t + ax.ph); ctx.stroke();
    ctx.setLineDash([]);

    // Fill reverse component
    if (wRev > 0.01) {
      ctx.fillStyle = p.amberSoft;
      ctx.beginPath();
      ctx.moveTo(ax.xMap(xs[0]), ax.yMap(0));
      for (let i = 0; i < xs.length; i++) ctx.lineTo(ax.xMap(xs[i]), ax.yMap(yRev[i] / maxY));
      ctx.lineTo(ax.xMap(xs[xs.length - 1]), ax.yMap(0));
      ctx.closePath();
      ctx.fill();

      ctx.strokeStyle = p.amber;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      for (let i = 0; i < xs.length; i++) {
        const px = ax.xMap(xs[i]), py = ax.yMap(yRev[i] / maxY);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Main component dashed green
    ctx.strokeStyle = p.green;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    for (let i = 0; i < xs.length; i++) {
      const px = ax.xMap(xs[i]), py = ax.yMap(yMain[i] / maxY);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.setLineDash([]);

    // Total LSF solid blue
    ctx.strokeStyle = p.blue;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    for (let i = 0; i < xs.length; i++) {
      const px = ax.xMap(xs[i]), py = ax.yMap(yTot[i] / maxY);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.stroke();

    // Centroid marker
    const cx = ax.xMap(Math.max(xMin, Math.min(xMax, centroid)));
    ctx.strokeStyle = p.red;
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(cx, pad.t + 6); ctx.lineTo(cx, pad.t + ax.ph); ctx.stroke();

    ctx.fillStyle = p.red;
    ctx.font = '11px "JetBrains Mono", Consolas, monospace';
    ctx.textAlign = cx > w * 0.65 ? "right" : "left";
    ctx.fillText(`质心 ${(centroid >= 0 ? "+" : "") + centroid.toFixed(2)}`, cx + (cx > w * 0.65 ? -5 : 5), pad.t + 16);

    const effRatio = Math.abs(shiftMain) > 0.05 ? centroid / shiftMain : 1.0;
    lsfTag.textContent = `机理示意 · 质心比 κ ≈ ${effRatio.toFixed(2)}`;
    return { shiftMain, shiftRev, centroid, wRev, effRatio };
  }

  function render() {
    const defocus = parseFloat(defSlider.value);
    const uView = parseInt(viewSlider.value, 10);
    defV.textContent = (defocus >= 0 ? "+" : "") + defocus.toFixed(2) + " px";
    viewV.textContent = "u = " + (uView > 0 ? "+" : "") + uView;
    drawRays(defocus, uView);
    const res = drawLsf(defocus, uView);

    const n10 = D.mer3_baselines.n10;
    const m13 = D.mla13_lsf_near16p5_x;
    readout.innerHTML =
      `<span>示意主峰：<strong>${(res.shiftMain >= 0 ? "+" : "") + res.shiftMain.toFixed(2)} vpx</strong> · 反向副峰：<strong>${res.wRev > 0.01 ? ((res.shiftRev >= 0 ? "+" : "") + res.shiftRev.toFixed(2) + " vpx") : "无"}</strong></span>` +
      `<span>M15 全开实测每步基线：±1 <strong>${n10.pm1_h_mm}</strong> / ±2 <strong>${n10.pm2_h_mm}</strong> / ±3 <strong>${n10.pm3_h_mm} mm</strong>（名义 ${D.mer3_nominal_step_mm} mm；M17 F2/F2.8 实测 ±3 反号）</span>` +
      `<span>13×13 16.5 m 一阶矩：k=+3 <strong>${m13["3"]}</strong> → k=+6 折返至 <strong>${m13["6"]}</strong></span>`;
  }

  camBtns.forEach((b) => b.addEventListener("click", () => {
    camBtns.forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    cam = b.dataset.cam;
    render();
  }));
  defSlider.addEventListener("input", render);
  viewSlider.addEventListener("input", render);

  window.MonographUI.onRedraw(render);
  render();
})();
