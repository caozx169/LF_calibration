/* Shared lightweight browser polling and JSON helpers for LF viewers. */
(function (global) {
  "use strict";

  async function getJson(url) {
    const resp = await fetch(url, { cache: "no-store" });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      const msg = data && data.error ? data.error : `HTTP ${resp.status}`;
      throw new Error(msg);
    }
    return data;
  }

  async function postJson(url, payload) {
    const resp = await fetch(url, {
      method: "POST",
      cache: "no-store",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload === undefined ? {} : payload),
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok && data && typeof data.ok === "undefined") {
      data.ok = false;
      data.error = data.error || `HTTP ${resp.status}`;
    }
    return { status: resp.status, data };
  }

  function createStatusPoller(opts) {
    const url = opts.url || "/api/status";
    const intervalMs = typeof opts.intervalMs === "number" ? opts.intervalMs : 1000;
    const onData = typeof opts.onData === "function" ? opts.onData : function () {};
    const onError = typeof opts.onError === "function" ? opts.onError : function () {};
    let inFlight = false;
    let timer = null;

    async function trigger() {
      if (inFlight) return;
      inFlight = true;
      try {
        const data = await getJson(url);
        onData(data);
      } catch (err) {
        onError(err);
      } finally {
        inFlight = false;
      }
    }

    function start() {
      if (timer !== null) return;
      trigger();
      timer = global.setInterval(trigger, intervalMs);
    }

    function stop() {
      if (timer !== null) {
        global.clearInterval(timer);
        timer = null;
      }
    }

    return { start, stop, trigger };
  }

  function blurActive() {
    if (global.document && global.document.activeElement && typeof global.document.activeElement.blur === "function") {
      global.document.activeElement.blur();
    }
  }

  global.LFViewerCommon = {
    getJson,
    postJson,
    createStatusPoller,
    blurActive,
  };
})(window);
