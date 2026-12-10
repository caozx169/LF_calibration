// Appendix: Interactive ER-01..ER-17 errata explorer & field symptom diagnostic tree
(function () {
  "use strict";
  const ERRATA = window.MONOGRAPH_DATA && window.MONOGRAPH_DATA.errata;
  if (!ERRATA) return;

  const diagBtns = document.querySelectorAll("#diag_btns .seg-btn");
  const diagOut = document.getElementById("diag_output");
  const catBtns = document.querySelectorAll("#errata_cat_btns .seg-btn");
  const searchEl = document.getElementById("errata_search");
  const countEl = document.getElementById("errata_count");
  const listEl = document.getElementById("errata_list");

  const DIAG_MAP = {
    band: {
      title: "白场或子视角图出现弧形暗带、条纹或疑似遮挡",
      steps: [
        "第一步：绕开微透镜解码，直接对原生 RAW 做与格点无关的粗块均值（如 64×64 block mean）。如果粗块均值平稳，可排除该空间尺度的大面积遮挡。",
        "第二步：检查是否用了整数步进抽样（如 arr[4::9,4::9]）。9×9 真实格距为 9.0085 px，整数步进跨全幅漂移 8.8 px 踩进黑铬缝，曾在均匀白场上伪造 1.48× 弧形暗带。",
        "第三步：核对缓存是否扣除了正确黑电平（BL=80 或实测瓦片暗场 95 ADU，ER-17）。",
      ],
      jump: "#ch3",
      jumpLabel: "跳至第 3 章（RAW 采样与前端陷阱）",
    },
    outer: {
      title: "外圈视角有效基线骤降，甚至离焦时出现反向移动",
      steps: [
        "第一步：先查机身镀铬状态（hardware.yaml）。13×13 与 MER3 7×7 均未镀铬，未会聚的边缘穿透光来自光瞳另一侧、离焦时与主像反向移动（ER-01/02），绝不是零视差底光。",
        "第二步：如果是已镀铬 9×9，检查最外轴向四视角（r²=16）：在针孔模型下这四个视角斜率骤降到 0.56–0.57×，应使用 45 视角带通（D_fft_bp_45v）或按冻结 S2A OTF 联合拟合的 JMLE49_S2A。",
        "第三步：用离焦斜边的一阶 LSF 位移验证，不要只看白场零阶亮度。",
      ],
      jump: "#ch2",
      jumpLabel: "跳至第 2 / 4 章（未镀铬反向光与 r²=16 塌缩）",
    },
    ripple: {
      title: "靶标微动 25 cm，传统频域估计器走出规则周期锯齿",
      steps: [
        "第一步：检查 ROI 尺寸 h 是否随靶标检测半径逐格跳变（例如 96–106 m 处 h = 103 → 95 px），以及是否截断了前 top-K 离散频点。",
        "第二步：切忌“只补零 pad128”（在 S2A 色散陡坡上仅补零反而把锯齿从 1.31 mpx 放大到 1.58 mpx）。",
        "第三步：在保留 49 视角下同时做补零 + 余弦窗 + 全频点可将合成锯齿压至 0.355 mpx（再剔除轴向四视角 r²=16 可作低成本 45v 止损）；治本路线是用物理前向模型 JMLE49_S2A 联合拟合共享 D（0.042 mpx）。",
      ],
      jump: "#ch4",
      jumpLabel: "跳至第 4 章（色散滑梯与 41 站锯齿实验室）",
    },
    drift: {
      title: "静置一段时间后，百米视差与测距读数缓慢漂移",
      steps: [
        "第一步：先查是否处于冷开机前 45 分钟（未锁温时微像宽度和视差剧烈爬坡；温显前 12 min 会滞留 0 °C）。",
        "第二步：若 TEC 已锁温 15.0 °C 仍有 5–7 mpx 慢漂，检查静止参考地标的中心图微移 (dx, dy) 与照明饱和计数，不要盲目套用固定斜率温补（高频路线会被严重过补），也不要自动扣除背景视差。",
        "第三步：移动推车或换机位后，必须重新做参考锚定，并注意检查垂直视场偏移（当前核心尚未启用 k_v 修正路径）。",
      ],
      jump: "#ch6",
      jumpLabel: "跳至第 6 章（长走廊热漂与指向边界）",
    },
    scale: {
      title: "棋盘内部重投影与单参考留出误差很小，但跨参考差出几十厘米甚至两米",
      steps: [
        "第一步：先核对名义棋盘格距与像素坐标基（0-based vs 1-based、图像翻转方向、角步长定义，E33），A/C 曲线会自动吸收错误尺度，让单参考对角误差看起来极小（如 1025/1126 对角 5–12 mm，交叉却差 531–2144 mm）。",
        "第二步：如果 PnP 与 SL 存在约 10 mm/m 的整板线性趋势分歧，牢记焦距/板尺/SL-z 三者 1% 扰动一阶等价（E16），不要靠调高畸变阶数或加减 field 试图消除整板趋势。",
        "第三步：如果是黑箱深度网络（如 V6）误差突然暴涨数倍，先查输入灰度归一化策略（E30）。",
      ],
      jump: "#ch1",
      jumpLabel: "跳至第 1 章（参考链简并与标定解耦）",
    },
  };

  function renderDiag(sym) {
    const info = DIAG_MAP[sym] || DIAG_MAP.band;
    diagOut.innerHTML =
      `<div style="font-weight:700;margin-bottom:6px;color:var(--ink);">${info.title}</div>` +
      `<ol style="margin:0 0 8px;padding-left:20px;">${info.steps.map((s) => `<li>${s}</li>`).join("")}</ol>` +
      `<a href="${info.jump}" style="font-weight:600;font-size:13px;">→ ${info.jumpLabel}</a>`;
  }

  diagBtns.forEach((b) => b.addEventListener("click", () => {
    diagBtns.forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    renderDiag(b.dataset.sym);
  }));
  renderDiag("band");

  let activeCat = "ALL";
  const CH_LABEL = { ch0: "第 0 章", ch1: "第 1 章", ch2: "第 2 章", ch3: "第 3 章", ch4: "第 4 章", ch5: "第 5 章", ch6: "第 6 章" };

  function escHtml(s) {
    return String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function renderErrata() {
    const q = (searchEl.value || "").trim().toLowerCase();
    const filtered = ERRATA.filter((e) => {
      if (activeCat !== "ALL" && e.category !== activeCat) return false;
      if (!q) return true;
      const hay = `${e.id} ${e.title} ${e.category} ${e.retired_claim} ${e.why_wrong} ${e.current_view}`.toLowerCase();
      return hay.includes(q);
    });

    countEl.textContent = `当前显示 ${filtered.length} / ${ERRATA.length} 条已退役教训（源自 docs/calibration/errata.md）`;
    listEl.innerHTML = filtered.map((e) => {
      const curText = e.current_view && e.current_view.trim().length > 0
        ? e.current_view
        : "详见仓库 docs/calibration/errata.md 对应条目。";
      return `
        <article class="errata-item">
          <div class="errata-head">
            <span class="errata-id">${escHtml(e.id)}</span>
            <span class="badge badge-blue">${escHtml(e.category)}</span>
            <a class="badge badge-amber" href="#${escHtml(e.chapter)}">关联：${escHtml(CH_LABEL[e.chapter] || e.chapter)}</a>
            <span class="errata-title">${escHtml(e.title)}</span>
          </div>
          <div style="font-size:13px;color:var(--ink-secondary);margin-bottom:6px;">
            <strong>已退役旧说法（${escHtml(e.id)}）：</strong>${escHtml(e.retired_claim)}
          </div>
          <div class="errata-grid">
            <div class="errata-col">
              <span class="col-tag" style="color:var(--red);">错在哪</span>
              ${escHtml(e.why_wrong || "见原错题本详细审计记录。")}
            </div>
            <div class="errata-col">
              <span class="col-tag" style="color:var(--green);">现行口径</span>
              ${escHtml(curText)}
            </div>
          </div>
        </article>
      `;
    }).join("");
  }

  catBtns.forEach((b) => b.addEventListener("click", () => {
    catBtns.forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    activeCat = b.dataset.cat;
    renderErrata();
  }));
  searchEl.addEventListener("input", renderErrata);
  renderErrata();
})();
