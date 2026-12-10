// Shared shell utilities: theme, scroll-spy TOC, canvas HiDPI helpers, and theme-aware palette.
(function () {
  "use strict";

  const root = document.documentElement;
  const savedTheme = (() => {
    try { return localStorage.getItem("lf_monograph_theme"); } catch (e) { return null; }
  })();
  if (savedTheme === "dark" || savedTheme === "light") {
    root.setAttribute("data-theme", savedTheme);
  }

  window.MonographUI = {
    getPalette() {
      const dark = root.getAttribute("data-theme") === "dark";
      return {
        dark,
        bg: dark ? "#121720" : "#fcfbf8",
        surface: dark ? "#171c25" : "#ffffff",
        ink: dark ? "#e8edf5" : "#1a1d24",
        muted: dark ? "#93a0b6" : "#5e6778",
        border: dark ? "#2a3342" : "#dfd9cc",
        grid: dark ? "rgba(232,237,245,0.085)" : "rgba(26,29,36,0.08)",
        blue: dark ? "#63a4ff" : "#1d5ca8",
        blueSoft: dark ? "rgba(99,164,255,0.22)" : "rgba(29,92,168,0.16)",
        red: dark ? "#f06d6d" : "#c03535",
        redSoft: dark ? "rgba(240,109,109,0.22)" : "rgba(192,53,53,0.16)",
        amber: dark ? "#f29a4b" : "#bf541b",
        amberSoft: dark ? "rgba(242,154,75,0.22)" : "rgba(191,84,27,0.16)",
        green: dark ? "#45c792" : "#167953",
        greenSoft: dark ? "rgba(69,199,146,0.22)" : "rgba(22,121,83,0.16)",
        purple: dark ? "#b892ff" : "#6b46c1",
        purpleSoft: dark ? "rgba(184,146,255,0.22)" : "rgba(107,70,193,0.16)",
        teal: dark ? "#38bdf8" : "#0e7490",
      };
    },

    prepCanvas(canvas, cssHeight) {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const rect = canvas.getBoundingClientRect();
      const w = Math.max(240, Math.round(rect.width || canvas.clientWidth || 400));
      const h = cssHeight || Math.max(160, Math.round(rect.height || 240));
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
      }
      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      return { ctx, w, h, p: this.getPalette() };
    },

    drawAxes(ctx, pad, w, h, p, opts) {
      const pw = w - pad.l - pad.r;
      const ph = h - pad.t - pad.b;
      ctx.save();
      ctx.fillStyle = p.bg;
      ctx.fillRect(0, 0, w, h);

      ctx.strokeStyle = p.grid;
      ctx.lineWidth = 1;
      const nx = (opts && opts.nx) || 5;
      const ny = (opts && opts.ny) || 4;
      for (let i = 0; i <= nx; i++) {
        const x = pad.l + (pw * i) / nx;
        ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, pad.t + ph); ctx.stroke();
      }
      for (let j = 0; j <= ny; j++) {
        const y = pad.t + (ph * j) / ny;
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke();
      }

      ctx.strokeStyle = p.border;
      ctx.lineWidth = 1.2;
      ctx.strokeRect(pad.l, pad.t, pw, ph);

      ctx.fillStyle = p.muted;
      ctx.font = '11px "JetBrains Mono", Consolas, monospace';
      if (opts && opts.xTicks) {
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        for (const t of opts.xTicks) {
          const x = pad.l + ((t.v - opts.xMin) / (opts.xMax - opts.xMin)) * pw;
          ctx.fillText(t.label, x, pad.t + ph + 5);
        }
      }
      if (opts && opts.yTicks) {
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        for (const t of opts.yTicks) {
          const y = pad.t + ph - ((t.v - opts.yMin) / (opts.yMax - opts.yMin)) * ph;
          ctx.fillText(t.label, pad.l - 6, y);
        }
      }
      if (opts && opts.xLabel) {
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";
        ctx.font = '11px -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif';
        ctx.fillText(opts.xLabel, pad.l + pw / 2, h - 3);
      }
      if (opts && opts.yLabel) {
        ctx.save();
        ctx.translate(8, pad.t + ph / 2);
        ctx.rotate(-Math.PI / 2);
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        ctx.font = '10.5px -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif';
        ctx.fillText(opts.yLabel, 0, 0);
        ctx.restore();
      }
      ctx.restore();
      return {
        pw, ph,
        xMap: (v) => pad.l + ((v - opts.xMin) / (opts.xMax - opts.xMin)) * pw,
        yMap: (v) => pad.t + ph - ((v - opts.yMin) / (opts.yMax - opts.yMin)) * ph,
      };
    },

    drawLegendBox(ctx, x, y, items, p, alignRight) {
      ctx.save();
      ctx.font = '10.5px -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif';
      const lineH = 15;
      const padX = 7;
      const padY = 5;
      const maxW = Math.max(...items.map((it) => ctx.measureText(it.text).width)) + padX * 2;
      const boxH = items.length * lineH + padY * 2 - 2;
      const bx = alignRight ? x - maxW : x;
      ctx.fillStyle = p.dark ? "rgba(23,28,37,0.88)" : "rgba(255,255,255,0.90)";
      ctx.strokeStyle = p.border;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(bx, y, maxW, boxH, 5);
      ctx.fill();
      ctx.stroke();
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      items.forEach((it, i) => {
        ctx.fillStyle = it.color;
        ctx.fillText(it.text, bx + padX, y + padY + i * lineH);
      });
      ctx.restore();
    },

    _listeners: [],
    onRedraw(fn) {
      this._listeners.push(fn);
    },
    triggerRedraw() {
      for (const fn of this._listeners) {
        try { fn(); } catch (err) { console.error(err); }
      }
    },
  };

  document.addEventListener("DOMContentLoaded", () => {
    const themeBtns = [document.getElementById("themeToggle"), document.getElementById("mobileThemeToggle")];
    const updateThemeLabel = () => {
      const dark = root.getAttribute("data-theme") === "dark";
      themeBtns.forEach((b) => {
        if (b) b.textContent = dark ? "日间纸面" : "暗夜模式";
      });
    };
    updateThemeLabel();

    themeBtns.forEach((b) => {
      if (!b) return;
      b.addEventListener("click", () => {
        const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
        root.setAttribute("data-theme", next);
        try { localStorage.setItem("lf_monograph_theme", next); } catch (e) {}
        updateThemeLabel();
        window.MonographUI.triggerRedraw();
      });
    });

    const toggleEvidenceBtn = document.getElementById("toggleAllEvidence");
    let evidenceExpanded = false;
    if (toggleEvidenceBtn) {
      toggleEvidenceBtn.addEventListener("click", () => {
        evidenceExpanded = !evidenceExpanded;
        document.querySelectorAll("details.evidence-card").forEach((d) => {
          d.open = evidenceExpanded;
        });
        toggleEvidenceBtn.textContent = evidenceExpanded ? "收起证据卡" : "展开证据卡";
      });
    }

    const printBtn = document.getElementById("printBtn");
    if (printBtn) {
      printBtn.addEventListener("click", () => window.print());
    }

    // Mobile drawer
    const sidebar = document.getElementById("sidebar");
    const menuBtn = document.getElementById("mobileMenuBtn");
    if (menuBtn && sidebar) {
      menuBtn.addEventListener("click", () => sidebar.classList.toggle("open"));
      sidebar.querySelectorAll(".toc a").forEach((a) => {
        a.addEventListener("click", () => sidebar.classList.remove("open"));
      });
    }

    // Reading progress + scroll spy
    const progressEl = document.getElementById("read-progress");
    const sections = Array.from(document.querySelectorAll("section.chapter"));
    const tocLinks = Array.from(document.querySelectorAll(".toc a"));
    const linkById = new Map(tocLinks.map((a) => [a.getAttribute("href").slice(1), a]));

    const onScroll = () => {
      const docH = document.documentElement.scrollHeight - window.innerHeight;
      const pct = docH > 0 ? Math.min(100, Math.max(0, (window.scrollY / docH) * 100)) : 0;
      if (progressEl) progressEl.style.width = pct.toFixed(1) + "%";

      let activeId = sections[0] ? sections[0].id : "";
      for (const sec of sections) {
        if (sec.getBoundingClientRect().top <= 130) activeId = sec.id;
      }
      tocLinks.forEach((a) => a.classList.remove("active"));
      const cur = linkById.get(activeId);
      if (cur) cur.classList.add("active");
    };

    window.addEventListener("scroll", onScroll, { passive: true });
    let resizeTimer = null;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => window.MonographUI.triggerRedraw(), 120);
    });
    onScroll();
  });
})();
