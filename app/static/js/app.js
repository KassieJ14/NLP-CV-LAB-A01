/* NLP · CV Lab - single-page app (no build step, no framework). */
(() => {
  "use strict";
  const S = window.SITE;
  const Q = S.questions;
  const app = document.getElementById("app");

  // ------------------------------------------------------------------ helpers
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const pad = (n) => String(n).padStart(2, "0");
  const el = (html) => { const t = document.createElement("template"); t.innerHTML = html.trim(); return t.content.firstElementChild; };
  const pct = (p, d = 0) => (p * 100).toFixed(d) + "%";
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const catOf = (n) => S.categories.find((c) => c.qs.includes(n));
  const fileBase = (n) => `Q${pad(n)}`;
  const files = (n) => ({
    nb: `/files/notebooks/${fileBase(n)}_${Q[n].slug}.ipynb`,
    alg: `/files/algorithms/${fileBase(n)}_Algorithm_Sheet.pdf`,
    rep: `/files/reports/${fileBase(n)}_Report.pdf`,
  });

  const P = {
    home: "M3 10.5 12 3l9 7.5V20a1 1 0 0 1-1 1h-5v-6h-6v6H4a1 1 0 0 1-1-1z",
    list: "M8 6h13M8 12h13M8 18h13M3.5 6h.01M3.5 12h.01M3.5 18h.01",
    info: "M12 22a10 10 0 1 0 0-20 10 10 0 0 0 0 20zM12 16v-4M12 8h.01",
    book: "M4 19.5A2.5 2.5 0 0 1 6.5 17H20V3H6.5A2.5 2.5 0 0 0 4 5.5zM4 19.5A2.5 2.5 0 0 0 6.5 22H20v-5",
    chat: "M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z",
    eye: "M1 12s4-8 11-8 11 8 11 8-4 8-11 8S1 12 1 12zM12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6z",
    wand: "M15 4V2M15 16v-2M8 9h2M20 9h2M17.8 11.8 19 13M17.8 6.2 19 5M12.2 6.2 11 5M3 21l9-9",
    doc: "M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8zM14 2v6h6M8 13h8M8 17h5",
    film: "M3 3h18v18H3zM7 3v18M17 3v18M3 8h4M3 16h4M17 8h4M17 16h4M3 12h18",
    arrow: "M5 12h14M13 6l6 6-6 6",
    chev: "M9 6l6 6-6 6",
    menu: "M4 6h16M4 12h16M4 18h16",
    upload: "M12 16V4M6 10l6-6 6 6M4 20h16",
    ext: "M14 3h7v7M10 14 21 3M19 14v5a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2h5",
    nb: "M4 4h12l4 4v12H4zM8 10h8M8 14h8M8 18h5",
    play: "M6 4l14 8-14 8z",
    cpu: "M9 3v2M15 3v2M9 19v2M15 19v2M3 9h2M3 15h2M19 9h2M19 15h2M6 6h12v12H6zM10 10h4v4h-4z",
  };
  const icon = (n, s = 18) => `<svg width="${s}" height="${s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${P[n]}"/></svg>`;
  const sparkle = (s = 18, cls = "") => `<svg class="sparkle ${cls}" width="${s}" height="${s}" viewBox="0 0 24 24" aria-hidden="true"><path fill="currentColor" d="M12 1.5c.7 6.6 3.9 9.8 10.5 10.5-6.6.7-9.8 3.9-10.5 10.5-.7-6.6-3.9-9.8-10.5-10.5C8.1 11.3 11.3 8.1 12 1.5z"/></svg>`;
  const heart = (s = 40) => `<svg width="${s}" height="${s}" viewBox="0 0 24 24" aria-hidden="true"><path fill="currentColor" d="M12 21s-7.6-4.6-9.7-9.4C.8 8.2 3 4.4 6.6 4.4c2.1 0 3.6 1.2 4.4 2.6.8-1.4 2.3-2.6 4.4-2.6 3.6 0 5.8 3.8 4.3 7.2C19.6 16.4 12 21 12 21z"/></svg>`;

  async function api(path, opts = {}) {
    const r = await fetch(path, opts);
    let body = {};
    try { body = await r.json(); } catch (_) { /* not json */ }
    return { ok: r.ok, status: r.status, body };
  }

  // ------------------------------------------------------------------ status
  let STATUS = null;
  const statusListeners = new Set();
  async function refreshStatus() {
    const r = await api("/api/status").catch(() => null);
    STATUS = r && r.ok ? r.body : null;
    paintStatus();
    paintDownloads();
    noticeFinished();
    statusListeners.forEach((f) => { try { f(STATUS); } catch (_) { /* ignore */ } });
    return STATUS;
  }
  function paintStatus() {
    const box = document.getElementById("side-status");
    if (!box) return;
    if (!STATUS) {
      box.innerHTML = `<div class="row"><span class="live off"></span>Server not reachable</div><div class="models">Is start.py still running?</div>`;
      return;
    }
    const dev = STATUS.mock ? "mock mode" : STATUS.device === "cuda" ? "GPU (CUDA)" : "CPU";
    const n = STATUS.loaded.length;
    box.innerHTML = `<div class="row"><span class="live"></span>Running on ${dev}</div>
      <div class="models">${n ? `${n} model${n > 1 ? "s" : ""} awake: ${STATUS.loaded.map((m) => esc(m.label)).join(", ")}` : "No models loaded yet. They wake up the first time you run a question."}</div>`;
    document.getElementById("mock-ribbon")?.remove();
    if (STATUS.mock) document.body.append(el(`<div class="mock-ribbon" id="mock-ribbon">${sparkle(12)} MOCK MODE: placeholder answers</div>`));
  }

  // ------------------------------------------------------------------ loader overlay
  const TIPS = ["fluffing the attention heads", "brushing the embeddings", "warming up the GPU-ish bits", "counting sparkles", "untangling the tokens", "polishing the weights", "only slow the first time, promise", "sipping a tiny model latte"];
  let loaderEl = null, tipTimer = null;
  function showLoader(o) {
    if (!loaderEl) {
      loaderEl = el(`<div class="overlay" role="dialog" aria-modal="true" aria-live="polite">
        <div class="loader-card">
          <div class="loader-orbit"><div class="ring"></div><div class="heart">${heart(40)}</div>
            <span class="s1 twinkle">${sparkle(18)}</span><span class="s2 twinkle">${sparkle(14)}</span></div>
          <div class="loader-title"></div>
          <div class="loader-stage"></div>
          <div class="progress"><div></div></div>
          <div class="loader-pct"></div>
          <div class="loader-detail"></div>
          <div class="loader-tip"></div>
          <div class="loader-extra"></div>
        </div></div>`);
      document.body.append(loaderEl);
      let i = Math.floor(Math.random() * TIPS.length);
      const tip = () => { loaderEl && (loaderEl.querySelector(".loader-tip").textContent = TIPS[i++ % TIPS.length] + " ✧"); };
      tip(); tipTimer = setInterval(tip, 3200);
    }
    updateLoader(o);
  }
  function updateLoader(o) {
    if (!loaderEl) return;
    if (o.title != null) loaderEl.querySelector(".loader-title").textContent = o.title;
    if (o.stage != null) loaderEl.querySelector(".loader-stage").textContent = o.stage;
    if (o.detail != null) loaderEl.querySelector(".loader-detail").textContent = o.detail;
    if (o.progress != null) {
      loaderEl.querySelector(".progress > div").style.width = pct(Math.max(0.02, o.progress), 1);
      loaderEl.querySelector(".loader-pct").textContent = pct(o.progress);
    }
    if (o.extra != null) {
      const x = loaderEl.querySelector(".loader-extra");
      if (typeof o.extra === "string") x.innerHTML = o.extra; else { x.innerHTML = ""; x.append(o.extra); }
    }
  }
  function hideLoader() { clearInterval(tipTimer); loaderEl?.remove(); loaderEl = null; }

  async function ensureReady(n) {
    await refreshStatus();
    const qs = STATUS?.questions?.[n];
    if (!qs || qs.ready) return true;
    const names = qs.needs.filter((m) => !m.loaded).map((m) => m.label).join(" + ");
    let cancelled = false;
    const leave = (go) => () => { cancelled = true; hideLoader(); go?.(); };
    const btns = el(`<div style="display:flex;flex-direction:column;gap:8px;align-items:center">
        <div style="display:flex;gap:10px;flex-wrap:wrap;justify-content:center">
          <button class="btn btn-ghost btn-sm" type="button" data-back>&larr; Go back</button>
          <button class="btn btn-ghost btn-sm" type="button" data-cancel>Cancel</button></div>
        <p class="muted" style="font-size:12.5px;margin:0">The download keeps going in the background, so it'll be quicker when you come back.</p></div>`);
    btns.querySelector("[data-cancel]").addEventListener("click", leave());
    btns.querySelector("[data-back]").addEventListener("click", leave(() => { history.length > 1 ? history.back() : (location.hash = "#/contents"); }));
    showLoader({ title: `Waking up ${names}`, stage: "Starting", detail: "", progress: 0, extra: btns });
    const stop = () => { const e = new Error("cancelled"); e.cancelled = true; return e; };
    let job = (await api(`/api/prepare/${n}`, { method: "POST" })).body;
    if (cancelled) throw stop();
    while (job && job.state === "running") {
      if (cancelled || !loaderEl) throw stop();
      updateLoader({ stage: job.stage, detail: job.detail || "", progress: job.progress });
      await sleep(600);
      job = (await api(`/api/prepare/${n}`)).body;
    }
    if (cancelled) throw stop();
    hideLoader();
    await refreshStatus();
    if (!job || job.state !== "done") throw new Error(job?.error || "Loading the model failed.");
    return true;
  }


  // ------------------------------------------------------------------ background downloads
  // Models can be fetched to disk while the visitor browses. The server runs one
  // download at a time; the page polls /api/status faster while any are active.
  const fmtMB = (mb) => (mb >= 1000 ? (mb / 1000).toFixed(1) + " GB" : Math.round(mb) + " MB");
  const DL = () => (STATUS?.downloads || []);
  const dlRemote = () => DL().filter((d) => !d.local);
  const dlActive = () => DL().filter((d) => d.state === "queued" || d.state === "downloading");
  const dlMissing = () => dlRemote().filter((d) => !d.cached && d.state !== "queued" && d.state !== "downloading");
  const qTag = (n) => `Q${pad(n)}`;

  // keeps a live element in sync with STATUS until it leaves the page
  const pageBound = new Set();     // listeners owned by the current page, dropped on navigation
  function live(box, paint) {
    statusListeners.add(paint); pageBound.add(paint); paint(STATUS);
    return box;
  }

  async function queueDownloads(keys) {
    if (!keys.length) return;
    const r = await api("/api/downloads", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ keys }) });
    if (STATUS && r.ok) STATUS.downloads = r.body.downloads;
    trayOpen = true;
    paintDownloads();
    statusListeners.forEach((f) => { try { f(STATUS); } catch (_) { /* ignore */ } });
    pollSoon();
  }
  async function cancelDownload(key) {
    const r = await api("/api/downloads", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ cancel: key }) });
    if (STATUS && r.ok) STATUS.downloads = r.body.downloads;
    paintDownloads();
    statusListeners.forEach((f) => { try { f(STATUS); } catch (_) { /* ignore */ } });
  }

  const dlState = (d) => {
    if (d.local) return d.cached ? `<span class="chip mint dl-chip">trained</span>` : `<span class="chip amber dl-chip">train on Q06</span>`;
    if (d.state === "done") return `<span class="chip mint dl-chip">${sparkle(11)} downloaded</span>`;
    if (d.state === "downloading") return `<span class="dl-pct mono">${pct(d.progress)}</span>`;
    if (d.state === "queued") return `<span class="chip dl-chip">queued</span>`;
    if (d.state === "error") return `<span class="chip dl-chip dl-bad" title="${esc(d.error || "")}">failed</span>`;
    return "";
  };
  const dlBar = (d) => d.state === "downloading" || d.state === "queued"
    ? `<div class="progress dl-progress"><div style="width:${pct(Math.max(0.02, d.state === "queued" ? 0 : d.progress), 1)}"></div></div>` : "";

  // ---------- the chooser window
  let dlModal = null;
  function openDownloads() {
    if (dlModal) return;
    const picked = new Set(dlMissing().map((d) => d.key));
    dlModal = el(`<div class="overlay" role="dialog" aria-modal="true" aria-labelledby="dl-title">
      <div class="dl-card">
        <div class="dl-head"><div><span class="kicker" style="font-size:22px">${sparkle(15)} grab them while you browse</span>
          <h2 id="dl-title">Download models in the background</h2></div>
          <button class="dl-x" type="button" aria-label="Close" data-close>&times;</button></div>
        <p class="muted" style="font-size:14px">Tick the ones you want and keep looking around. They download one after another to your disk (not into memory), and you'll get a little pop-up as each one finishes. Progress shows in the sidebar and the tray at the bottom right.</p>
        <div class="dl-list" data-list></div>
        <div class="dl-foot"><label class="dl-all"><input type="checkbox" data-all> Select everything not downloaded yet</label>
          <span class="muted" data-sum></span>
          <button class="btn btn-pink" type="button" data-go>Download selected</button></div>
      </div></div>`);
    const list = dlModal.querySelector("[data-list]"), go = dlModal.querySelector("[data-go]"), sum = dlModal.querySelector("[data-sum]"), all = dlModal.querySelector("[data-all]");
    const close = () => { statusListeners.delete(paint); document.removeEventListener("keydown", onKey); dlModal?.remove(); dlModal = null; };
    const onKey = (e) => { if (e.key === "Escape") close(); };
    const paint = () => {
      const rows = DL();
      rows.forEach((d) => { if (d.cached || d.state === "queued" || d.state === "downloading") picked.delete(d.key); });
      list.innerHTML = rows.map((d) => {
        const can = !d.local && !d.cached && d.state !== "queued" && d.state !== "downloading";
        return `<label class="dl-row ${can ? "" : "off"}">
          <input type="checkbox" data-key="${d.key}" ${picked.has(d.key) ? "checked" : ""} ${can ? "" : "disabled"}>
          <span class="dl-main"><span class="dl-name">${esc(d.label)}</span>
            <span class="dl-sub">${d.local ? "my own model, trained on the Q06 page" : fmtMB(d.mb)} · used by ${d.qs.map((n) => `<a href="#/q/${n}" data-close>${qTag(n)} ${esc(Q[n].title)}</a>`).join(", ")}</span>
            ${dlBar(d)}${d.state === "error" ? `<span class="dl-sub dl-bad">${esc(d.error || "Download failed")}. Tick it to try again.</span>` : ""}</span>
          <span class="dl-state">${dlState(d)}${d.state === "queued" ? `<button class="dl-cancel" type="button" data-cancel="${d.key}">remove</button>` : ""}</span></label>`;
      }).join("");
      const missing = dlMissing();
      const mb = missing.filter((d) => picked.has(d.key)).reduce((a, d) => a + d.mb, 0);
      sum.textContent = picked.size ? `${picked.size} selected · about ${fmtMB(mb)}` : missing.length ? "nothing selected" : "everything is downloaded or on its way";
      go.disabled = !picked.size;
      all.checked = missing.length > 0 && missing.every((d) => picked.has(d.key));
      all.disabled = !missing.length;
    };
    list.addEventListener("change", (e) => { const k = e.target.dataset.key; if (!k) return; e.target.checked ? picked.add(k) : picked.delete(k); paint(); });
    list.addEventListener("click", (e) => { const c = e.target.closest("[data-cancel]"); if (c) { e.preventDefault(); cancelDownload(c.dataset.cancel); } });
    all.addEventListener("change", () => { dlMissing().forEach((d) => (all.checked ? picked.add(d.key) : picked.delete(d.key))); paint(); });
    go.addEventListener("click", async () => { const keys = [...picked]; picked.clear(); go.disabled = true; await queueDownloads(keys); paint(); });
    dlModal.addEventListener("click", (e) => { if (e.target === dlModal || e.target.closest("[data-close]")) close(); });
    document.addEventListener("keydown", onKey);
    document.body.append(dlModal);
    statusListeners.add(paint); paint();
    go.focus();
  }

  // ---------- big recommendation card (home + contents)
  function dlCallout() {
    const box = el(`<section class="dl-callout"></section>`);
    return live(box, () => {
      if (!STATUS) { box.hidden = true; return; }
      box.hidden = false;
      const remote = dlRemote(), missing = dlMissing(), active = dlActive();
      const doneN = remote.filter((d) => d.cached).length;
      const mb = missing.reduce((a, d) => a + d.mb, 0);
      if (!missing.length && !active.length) {
        box.className = "dl-callout done";
        box.innerHTML = `<div class="dl-callout-text"><span class="chip mint">${sparkle(12)} all set</span><span>All ${remote.length} models are downloaded, so every interactive question starts in seconds.</span></div>`;
        return;
      }
      box.className = "dl-callout";
      const act = active.length ? `<div class="dl-callout-live">${active.map((d) => `<div class="dl-mini"><span>${esc(d.label)}</span><span class="mono">${d.state === "queued" ? "queued" : pct(d.progress)}</span>${dlBar(d)}</div>`).join("")}</div>` : "";
      box.innerHTML = `
        <div class="dl-callout-icon">${heart(34)}</div>
        <div class="dl-callout-body">
          <span class="kicker" style="font-size:24px">${sparkle(16)} psst, a little tip</span>
          <h2>Download the models while you look around</h2>
          <p>The interactive questions use ${remote.length} pretrained models. The first time you run one it has to download, which can take a few minutes. Start them now in the background and they'll be ready by the time you get there. ${doneN ? `<b>${doneN} of ${remote.length}</b> already downloaded.` : ""}</p>
          ${act}
          <div class="actions">${missing.length ? `<button class="btn btn-pink" type="button" data-all>${icon("upload", 16)} Download all ${missing.length} (${fmtMB(mb)})</button>` : ""}
            <button class="btn btn-ghost" type="button" data-pick>Choose which ones</button></div>
          <span class="muted" style="font-size:12.5px">Saved to your disk only; each model loads into memory when you open its question.</span>
        </div>`;
      box.querySelector("[data-all]")?.addEventListener("click", () => queueDownloads(missing.map((d) => d.key)));
      box.querySelector("[data-pick]").addEventListener("click", openDownloads);
    });
  }

  // ---------- sidebar block + floating tray
  let trayOpen = false;
  function paintDownloads() {
    const side = document.getElementById("side-dl");
    const active = dlActive(), missing = dlMissing(), remote = dlRemote();
    const failed = remote.filter((d) => d.state === "error");
    if (side) {
      if (!STATUS) side.innerHTML = "";
      else if (active.length) {
        side.innerHTML = `<div class="side-dl-head"><span>${icon("upload", 14)} Downloading ${active.length}</span><button type="button" data-open>manage</button></div>
          ${active.map((d) => `<div class="dl-mini"><span>${esc(d.label)}</span><span class="mono">${d.state === "queued" ? "queued" : pct(d.progress)}</span>${dlBar(d)}</div>`).join("")}`;
      } else if (missing.length) {
        side.innerHTML = `<button class="side-dl-btn" type="button" data-open>${icon("upload", 15)}<span><b>Download models</b><br><span class="muted">${remote.length - missing.length} of ${remote.length} ready · do it in the background</span></span></button>`;
      } else {
        side.innerHTML = `<div class="side-dl-done">${sparkle(12)} All ${remote.length} models downloaded</div>`;
      }
      if (failed.length && !active.length) side.insertAdjacentHTML("beforeend", `<div class="dl-sub dl-bad" style="margin-top:6px">${failed.length} download${failed.length > 1 ? "s" : ""} failed. Open manage to retry.</div>`);
      side.querySelectorAll("[data-open]").forEach((b) => b.addEventListener("click", openDownloads));
    }

    let tray = document.getElementById("dl-tray");
    if (!active.length) { tray?.remove(); return; }
    if (!tray) { tray = el(`<div class="dl-tray" id="dl-tray" aria-live="polite"></div>`); document.body.append(tray); }
    const cur = active.find((d) => d.state === "downloading");
    const overall = active.reduce((a, d) => a + (d.state === "downloading" ? d.progress : 0) * d.mb, 0) / active.reduce((a, d) => a + d.mb, 0);
    tray.classList.toggle("open", trayOpen);
    tray.innerHTML = `<button class="dl-tray-pill" type="button" aria-expanded="${trayOpen}"><span class="spin-ring"></span>
        <span>Downloading ${active.length} model${active.length > 1 ? "s" : ""}${cur ? ` · ${esc(cur.label)} ${pct(cur.progress)}` : ""}</span>
        <span class="chev">${icon("chev", 14)}</span></button>
      ${trayOpen ? `<div class="dl-tray-body">${active.map((d) => `<div class="dl-mini"><span>${esc(d.label)}</span><span class="mono">${d.state === "queued" ? "queued" : pct(d.progress)}</span>${dlBar(d)}</div>`).join("")}
        <div class="dl-tray-foot"><span class="muted">${pct(overall)} of ${fmtMB(active.reduce((a, d) => a + d.mb, 0))}</span><button class="btn btn-ghost btn-sm" type="button" data-open>Manage downloads</button></div></div>` : ""}`;
    tray.querySelector(".dl-tray-pill").addEventListener("click", () => { trayOpen = !trayOpen; paintDownloads(); });
    tray.querySelector("[data-open]")?.addEventListener("click", openDownloads);
  }

  // ---------- "finished!" pop-ups
  let prevDl = null;
  function noticeFinished() {
    const now = {};
    DL().forEach((d) => { now[d.key] = d.state; });
    if (prevDl) {
      DL().forEach((d) => {
        if (d.state === "done" && (prevDl[d.key] === "downloading" || prevDl[d.key] === "queued")) toastDone(d);
        if (d.state === "error" && prevDl[d.key] === "downloading") toast(`<b>${esc(d.label)}</b> didn't download.<div class="dl-sub dl-bad">${esc(d.error || "")}</div>`, [["Retry", () => queueDownloads([d.key])]]);
      });
    }
    prevDl = now;
  }
  function toastDone(d) {
    const here = +(location.hash.match(/^#\/q\/(\d+)/) || [])[1];
    const cachedKeys = new Set(DL().filter((x) => x.cached).map((x) => x.key));
    const qs = d.qs.map((n) => {
      const need = STATUS?.questions?.[n]?.needs || [];
      const waiting = need.filter((m) => !cachedKeys.has(m.key) && m.key !== d.key);
      return { n, waiting };
    });
    const ready = qs.filter((q) => !q.waiting.length);
    const notes = qs.filter((q) => q.waiting.length).map((q) => `${qTag(q.n)} still needs ${q.waiting.map((m) => esc(m.label)).join(" + ")}.`);
    const btns = ready.filter((q) => q.n !== here).map((q) => [`Go to ${qTag(q.n)} · ${Q[q.n].title}`, () => { location.hash = `#/q/${q.n}`; }]);
    const hereNote = ready.some((q) => q.n === here) ? "That's the question you're on, so it's ready to run." : "";
    toast(`<b>${esc(d.label)}</b> has finished downloading!
      <div class="muted" style="font-size:13px;margin-top:2px">${[ready.length ? `Ready to try: ${ready.map((q) => qTag(q.n)).join(", ")}.` : "", hereNote, ...notes].filter(Boolean).join(" ")}</div>`, btns);
  }
  function toast(html, buttons = []) {
    let stack = document.getElementById("toasts");
    if (!stack) { stack = el(`<div class="toasts" id="toasts" aria-live="polite"></div>`); document.body.append(stack); }
    const t = el(`<div class="toast" role="status"><span class="toast-ic">${heart(20)}</span><div class="toast-body"><div>${html}</div><div class="toast-btns"></div></div><button class="dl-x" type="button" aria-label="Dismiss">&times;</button></div>`);
    const bx = t.querySelector(".toast-btns");
    const close = () => { t.classList.add("bye"); setTimeout(() => t.remove(), 250); };
    buttons.forEach(([label, fn], i) => { const b = el(`<button class="btn ${i ? "btn-ghost" : "btn-pink"} btn-sm" type="button">${esc(label)}</button>`); b.addEventListener("click", () => { fn(); close(); }); bx.append(b); });
    if (!buttons.length) bx.remove();
    t.querySelector(".dl-x").addEventListener("click", close);
    stack.append(t);
    if (!buttons.length) setTimeout(close, 9000);
  }

  // poll quickly while anything is downloading, slowly otherwise
  let pollTimer = null;
  function pollSoon() { clearTimeout(pollTimer); pollTimer = setTimeout(pollLoop, 900); }
  async function pollLoop() {
    await refreshStatus();
    clearTimeout(pollTimer);
    pollTimer = setTimeout(pollLoop, dlActive().length ? 1000 : 5000);
  }

  // ------------------------------------------------------------------ shell
  function buildShell() {
    const nav = [["", "Home", "home"], ["contents", "Contents", "list"], ["about", "About Assignment 01", "info"], ["models", "Models & references", "book"]];
    const cats = S.categories.map((c) => `
      <div class="cat" data-cat="${c.id}">
        <button class="cat-btn" aria-expanded="false">${icon(c.icon, 17)}<span>${esc(c.name)}</span><span class="count">${c.qs.length}</span><span class="chev">${icon("chev", 14)}</span></button>
        <div class="cat-list">${c.qs.map((n) => `<a class="q-link" href="#/q/${n}" data-q="${n}"><span class="qn">Q${pad(n)}</span>${esc(Q[n].title)}<span class="dot ${Q[n].kind}" title="${Q[n].kind}"></span></a>`).join("")}</div>
      </div>`).join("");
    document.body.insertAdjacentHTML("afterbegin", `
      <div class="topbar"><a class="brand" href="#/"><span class="brand-mark">${sparkle(20)}</span><span class="brand-name">nlp · cv lab</span></a>
        <button class="menu-btn" id="menu-btn" aria-label="Open menu">${icon("menu", 20)}</button></div>`);
    const side = document.getElementById("sidebar");
    side.innerHTML = `
      <a class="brand" href="#/"><span class="brand-mark">${sparkle(22)}</span>
        <span><span class="brand-name">nlp · cv lab</span><br><span class="brand-sub">Assignment 01 · 15 questions</span></span></a>
      <nav class="nav" aria-label="Main">${nav.map(([h, l, i]) => `<a class="nav-link" href="#/${h}" data-route="${h}">${icon(i, 18)}${l}</a>`).join("")}</nav>
      <div><p class="nav-label">categories</p>${cats}</div>
      <div class="side-dl" id="side-dl"></div>
      <div class="side-status" id="side-status"></div>`;
    side.querySelectorAll(".cat-btn").forEach((b) => b.addEventListener("click", () => {
      const open = b.getAttribute("aria-expanded") !== "true";
      b.setAttribute("aria-expanded", open); b.nextElementSibling.classList.toggle("open", open);
    }));
    document.getElementById("menu-btn").addEventListener("click", () => side.classList.toggle("open"));
    side.addEventListener("click", (e) => { if (e.target.closest("a")) side.classList.remove("open"); });
  }
  function markNav(route, n) {
    document.querySelectorAll(".nav-link").forEach((a) => a.classList.toggle("on", a.dataset.route === route && !n));
    document.querySelectorAll(".q-link").forEach((a) => a.classList.toggle("on", +a.dataset.q === n));
    if (n) {
      const c = catOf(n);
      const box = document.querySelector(`.cat[data-cat="${c.id}"]`);
      box.querySelector(".cat-btn").setAttribute("aria-expanded", "true");
      box.querySelector(".cat-list").classList.add("open");
    }
  }
  const footer = () => `<footer class="footer"><span><span class="script">made with love</span> &nbsp;by ${esc(S.student.name)}</span><span>NLP &amp; Computer Vision Lab · ${esc(S.student.course)}</span></footer>`;

  // ------------------------------------------------------------------ pages
  function pageHome() {
    const cards = S.categories.map((c) => `
      <a class="cat-card" href="#/q/${c.qs[0]}">
        <div style="display:flex;align-items:center;gap:14px"><span class="cat-icon">${icon(c.icon, 22)}</span>
          <div><h3>${esc(c.name)}</h3><div class="tag">${esc(c.tagline)}</div></div></div>
        <ul>${c.qs.map((n) => `<li><span class="qn">Q${pad(n)}</span>${esc(Q[n].title)}${Q[n].kind === "showcase" ? ` <span class="muted" style="font-size:12px">· showcase</span>` : ""}</li>`).join("")}</ul>
      </a>`).join("");
    return `<div class="page">
      <section class="hero">
        <svg class="deco twinkle" style="right:60px;top:40px" width="34" height="34" viewBox="0 0 24 24"><path fill="#FFA3D2" d="M12 1.5c.7 6.6 3.9 9.8 10.5 10.5-6.6.7-9.8 3.9-10.5 10.5-.7-6.6-3.9-9.8-10.5-10.5C8.1 11.3 11.3 8.1 12 1.5z"/></svg>
        <svg class="deco twinkle" style="right:140px;top:110px;animation-delay:.8s" width="18" height="18" viewBox="0 0 24 24"><path fill="#C9A2FF" d="M12 1.5c.7 6.6 3.9 9.8 10.5 10.5-6.6.7-9.8 3.9-10.5 10.5-.7-6.6-3.9-9.8-10.5-10.5C8.1 11.3 11.3 8.1 12 1.5z"/></svg>
        <svg class="deco twinkle" style="right:90px;top:170px;animation-delay:1.6s" width="12" height="12" viewBox="0 0 24 24"><path fill="#FFD6EC" d="M12 1.5c.7 6.6 3.9 9.8 10.5 10.5-6.6.7-9.8 3.9-10.5 10.5-.7-6.6-3.9-9.8-10.5-10.5C8.1 11.3 11.3 8.1 12 1.5z"/></svg>
        <span class="hello">hello &amp; welcome to</span>
        <h1><span class="grad-text">NLP &amp; Computer Vision</span><br>Laboratory Assignment 01</h1>
        <p class="lead">Fifteen tasks, from captioning photos to counting cars, built with PyTorch and Hugging Face. Pick a question, try a built-in example, then upload your own image or text and watch the model work, live on this machine.</p>
        <div class="actions"><a class="btn btn-pink" href="#/contents">Explore the questions ${icon("arrow", 17)}</a><a class="btn btn-ghost" href="#/about">About Assignment 01</a></div>
        <span class="hero-ribbon">xoxo, ${esc(S.student.name)}</span>
      </section>
      <div data-dl-callout></div>
      <section style="display:flex;flex-direction:column;gap:18px">
        <div class="section-head"><span class="kicker">${sparkle(16)} five little worlds</span><h2>Browse by category</h2></div>
        <div class="cat-grid">${cards}</div>
      </section>
      <section style="display:flex;flex-direction:column;gap:14px">
        <div class="section-head"><span class="kicker">${sparkle(16)} not sure where to start?</span></div>
        <div class="quick">
          <a href="#/q/1"><span class="em">caption</span>a photo of your pet</a>
          <a href="#/q/11"><span class="em">ask</span>a picture a question</a>
          <a href="#/q/5"><span class="em">fix</span>a messy sentence</a>
          <a href="#/q/15"><span class="em">read</span>the mood of a post</a>
        </div>
      </section>
      ${footer()}</div>`;
  }

  function pageContents() {
    const blocks = S.categories.map((c) => `
      <section class="toc-cat">
        <div class="toc-cat-head"><h2 style="font-size:24px">${esc(c.name)}</h2><span class="tag">${esc(c.tagline)}</span></div>
        ${c.qs.map((n) => { const q = Q[n]; return `
          <a class="toc-row" href="#/q/${n}">
            <span class="toc-num">${pad(n)}</span>
            <div><h3>${esc(q.title)}</h3><p>${esc(q.full)}</p><div class="model">${esc(q.model)}</div></div>
            <div class="toc-right">${kindChip(q.kind)}<span style="color:var(--pink2)">${icon("arrow", 18)}</span></div>
          </a>`; }).join("")}
      </section>`).join("");
    return `<div class="page">
      <header class="q-head"><span class="kicker">${sparkle(16)} table of contents</span><h1>All fifteen questions</h1>
        <p class="lead">Interactive pages run the model on your input. Showcase pages replay the results of my Colab runs, for the tasks that are too heavy to run live or are best shown with a fixed example.</p>
        <div class="chips">${kindChip("interactive")} <span class="muted" style="align-self:center;font-size:13px">try it yourself</span> &nbsp; ${kindChip("showcase")} <span class="muted" style="align-self:center;font-size:13px">results from my run</span></div></header>
      <div data-dl-callout></div>
      ${blocks}${footer()}</div>`;
  }
  const kindChip = (k) => k === "interactive" ? `<span class="chip pink">${heart(12)} Interactive</span>` : `<span class="chip lilac">${sparkle(12, "lilac")} Showcase</span>`;

  function pageAbout() {
    const st = S.student;
    const inter = Object.keys(Q).filter((n) => Q[n].kind === "interactive").map(Number);
    const show = Object.keys(Q).filter((n) => Q[n].kind === "showcase").map(Number);
    return `<div class="page">
      <header class="q-head"><div class="crumbs"><a href="#/">Home</a>${icon("chev", 12)}<span>About</span></div>
        <span class="kicker">${sparkle(16)} the what &amp; the why</span><h1>About Assignment 01</h1>
        <p class="lead">Fifteen tasks across natural language processing and computer vision, each delivered as an algorithm, working code and a short report, with this site as the demo.</p></header>
      <section class="deliv">
        <a class="card" href="#/contents"><span class="n">15</span><span class="muted">Colab notebooks</span></a>
        <a class="card" href="/files/algorithms/ALL_Algorithm_Sheets_Q1-Q15.pdf" target="_blank"><span class="n">15</span><span class="muted">algorithm sheets</span></a>
        <a class="card" href="/files/reports/ALL_Reports_Q1-Q15.pdf" target="_blank"><span class="n">15</span><span class="muted">reports</span></a>
        <div class="card"><span class="n">1</span><span class="muted">demo website (hi!)</span></div>
      </section>
      <div class="two-col">
        <div class="wide">
          <div class="prose"><h2>What was asked</h2><p>For each of the fifteen questions I had to submit three things: the algorithm as numbered steps with a flowchart, the code that implements it, and a report explaining what I did and what I found. The brief suggested PyTorch and Hugging Face. A working demo was optional; this site is mine.</p></div>
          <div class="prose"><h2>How I approached it</h2><p>I built every task in PyTorch with Hugging Face Transformers, plus OpenCV, MediaPipe, EasyOCR and Ultralytics where the task called for them. Where a strong pretrained model existed I used it directly; for emotion classification (Q6) I fine-tuned DistilBERT myself. Every notebook was developed and run on Google Colab, and this site wraps the same code so it runs locally.</p></div>
          <div class="prose"><h2>Interactive and showcase pages</h2><p><b style="color:var(--pink2)">${inter.length} questions are interactive</b> (${inter.map((n) => `Q${n}`).join(", ")}): each page starts with a built-in example, and you can upload your own file or type your own text and run the model on it. Models download the first time they are used, behind a loading screen, and are cached after that.</p>
            <p><b style="color:var(--lilac)">${show.length} are showcases</b> (${show.map((n) => `Q${n}`).join(", ")}). The two video tasks process hundreds of frames and are too slow to run live on a laptop; table extraction, signboard translation and eye landmarks need extra libraries (EasyOCR, MediaPipe) and are clearest with a fixed example. Their pages show the outputs of my Colab runs.</p></div>
          <div class="prose"><h2>What is in the repository</h2>
            <ul class="list-rows">
              <li><code>start.py</code>sets everything up and opens this site</li>
              <li><code>app/</code>the web server, model code and this website</li>
              <li><code>notebooks/</code>the fifteen Colab notebooks, with their outputs</li>
              <li><code>algorithms/</code>one-page algorithm sheet per question (steps + flowchart)</li>
              <li><code>reports/</code>one report per question</li>
              <li><code>models/</code>created on first use; holds the Q6 model you train here</li>
            </ul></div>
        </div>
        <aside class="narrow">
          <div class="card soft facts">
            <div class="fact"><div class="k">student</div><div class="v">${esc(st.name)}</div></div>
            <div class="fact"><div class="k">roll no.</div><div class="v">${esc(st.reg)}</div></div>
            <div class="fact"><div class="k">course</div><div class="v">${esc(st.course)}</div></div>
            <div class="fact"><div class="k">submitted</div><div class="v">${esc(st.date)}</div></div>
            <div class="fact"><div class="k">repository</div><div class="v" style="word-break:break-all">${st.repo.startsWith("http") ? `<a href="${esc(st.repo)}" target="_blank" rel="noopener">${esc(st.repo)}</a>` : esc(st.repo)}</div></div>
          </div>
        </aside>
      </div>${footer()}</div>`;
  }

  function pageModels() {
    const rows = S.models.map(([n, task, id, lib]) => `<tr><td class="q"><a href="#/q/${n}">Q${pad(n)}</a></td><td>${esc(task)}</td><td class="id">${esc(id)}</td><td>${esc(lib)}</td></tr>`).join("");
    const refs = Object.entries(Q).map(([n, q]) => { const host = new URL(q.ref[1]).hostname.replace(/^www\./, ""); return `
      <a class="ref" href="${esc(q.ref[1])}" target="_blank" rel="noopener"><span class="qn">Q${pad(n)}</span><span><span class="t">${esc(q.ref[0])}</span><br><span class="d">${esc(host)} ${icon("ext", 11)}</span></span></a>`; }).join("");
    const ds = S.datasets.map(([d, u]) => `<li><code>${esc(d)}</code>${esc(u)}</li>`).join("");
    return `<div class="page">
      <header class="q-head"><div class="crumbs"><a href="#/">Home</a>${icon("chev", 12)}<span>Models &amp; references</span></div>
        <span class="kicker">${sparkle(16)} credit where it's due</span><h1>Models &amp; references</h1>
        <p class="lead">Every pretrained model I used, the guide each notebook was adapted from, and the datasets behind the numbers in my reports.</p></header>
      <section style="display:flex;flex-direction:column;gap:14px"><h2>Models</h2>
        <div class="table-wrap"><table class="tbl"><thead><tr><th>question</th><th>task</th><th>model</th><th>library</th></tr></thead><tbody>${rows}</tbody></table></div></section>
      <section style="display:flex;flex-direction:column;gap:14px"><h2>References</h2><div class="ref-list">${refs}</div></section>
      <section style="display:flex;flex-direction:column;gap:6px"><h2>Datasets</h2><ul class="list-rows">${ds}</ul></section>
      ${footer()}</div>`;
  }

  // ------------------------------------------------------------------ question page
  function qHeader(n) {
    const q = Q[n], c = catOf(n), f = files(n);
    return `<header class="q-head">
      <div class="crumbs"><a href="#/contents">Contents</a>${icon("chev", 12)}<span>${esc(c.name)}</span>${icon("chev", 12)}<span>Q${pad(n)}</span></div>
      <span class="kicker">${sparkle(16)} question ${pad(n)}</span>
      <h1>${esc(q.title)}</h1>
      <div class="full">${esc(q.full)}</div>
      <p class="lead">${esc(q.blurb)}</p>
      <div class="chips">${kindChip(q.kind)}<span class="chip">${icon("cpu", 13)} ${esc(q.model)}</span></div>
      <div class="files">
        <a href="${f.nb}">${icon("nb", 15)} Notebook (.ipynb)</a>
        <a href="${f.alg}" target="_blank">${icon("doc", 15)} Algorithm sheet</a>
        <a href="${f.rep}" target="_blank">${icon("book", 15)} Report</a>
      </div></header>`;
  }
  function qInfo(n) {
    const q = Q[n];
    const nb = q.notebook ? `<div class="card soft" style="display:flex;flex-direction:column;gap:14px"><div class="panel-title" style="font-size:23px">from my notebook</div>
      <div class="nb-list">${q.notebook.map(([k, v]) => `<div class="row"><span class="k">${esc(k)}</span><span class="v">${esc(v)}</span></div>`).join("")}</div></div>` : "";
    return `<section class="info-grid${q.notebook ? "" : " single"}">
      <div class="card" style="display:flex;flex-direction:column;gap:16px"><div class="panel-title" style="font-size:23px">how it works</div>
        <ol class="steps">${q.steps.map((s) => `<li><span>${esc(s)}</span></li>`).join("")}</ol>
        <div class="ref-line">${sparkle(13)} Adapted from <a href="${esc(q.ref[1])}" target="_blank" rel="noopener">${esc(q.ref[0])} ${icon("ext", 12)}</a></div></div>
      ${nb}</section>`;
  }

  // ---------- generic input widgets
  const EXAMPLE_IMAGES = {
    beach_dog: "Beach & dog", cats_couch: "Cats on a couch", coffee: "Coffee cup", cat_portrait: "Cat portrait",
    shirt_blue: "Blue shirt", shirt_floral: "Floral shirt",
  };
  function imagePicker(form, names) {
    const box = el(`<div class="field"><span class="lbl">Image</span>
      <div class="preview empty">Pick an example or upload your own photo</div>
      <div class="thumbs">${names.map((n) => `<button type="button" class="thumb" data-ex="${n}" title="${esc(EXAMPLE_IMAGES[n])}"><img src="/static/examples/${n}.jpg" alt="${esc(EXAMPLE_IMAGES[n])}"></button>`).join("")}
        <label class="thumb upload" tabindex="0">${icon("upload", 20)}<span>Upload<br>or drop</span><input type="file" accept="image/*" hidden></label></div>
      <span class="hint">JPG or PNG, up to 15 MB. Nothing leaves your computer.</span></div>`);
    const prev = box.querySelector(".preview");
    const up = box.querySelector(".upload");
    const input = up.querySelector("input");
    const show = (src, tag) => { prev.classList.remove("empty"); prev.innerHTML = `<img src="${src}" alt="Selected image"><span class="tag chip ${tag === "your upload" ? "pink" : ""}">${esc(tag)}</span>`; };
    const select = (name) => {
      box.querySelectorAll(".thumb").forEach((t) => t.classList.toggle("on", t.dataset.ex === name));
      form.image = { kind: "example", name };
      show(`/static/examples/${name}.jpg`, `example · ${EXAMPLE_IMAGES[name]}`);
      form.onImage?.(form.image);
    };
    const useFile = (file) => {
      if (!file || !file.type.startsWith("image/")) return;
      box.querySelectorAll(".thumb").forEach((t) => t.classList.remove("on"));
      up.classList.add("on");
      form.image = { kind: "file", file };
      show(URL.createObjectURL(file), "your upload");
      form.onImage?.(form.image);
    };
    box.querySelectorAll("[data-ex]").forEach((b) => b.addEventListener("click", () => { up.classList.remove("on"); select(b.dataset.ex); }));
    input.addEventListener("change", () => useFile(input.files[0]));
    up.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
    ["dragenter", "dragover"].forEach((ev) => box.addEventListener(ev, (e) => { e.preventDefault(); up.classList.add("drag"); }));
    ["dragleave", "drop"].forEach((ev) => box.addEventListener(ev, (e) => { e.preventDefault(); up.classList.remove("drag"); }));
    box.addEventListener("drop", (e) => useFile(e.dataTransfer.files[0]));
    form.selectImage = select;
    return box;
  }
  function textField(form, o) {
    const tag = o.rows ? "textarea" : "input";
    const box = el(`<div class="field"><label for="f-${o.name}">${esc(o.label)}</label>
      <${tag} id="f-${o.name}" class="input" ${o.rows ? `rows="${o.rows}"` : `type="text"`} placeholder="${esc(o.placeholder || "")}" spellcheck="false"></${tag}>
      ${o.hint ? `<span class="hint">${esc(o.hint)}</span>` : ""}</div>`);
    const inp = box.querySelector(tag);
    inp.value = form.vals[o.name] ?? "";
    inp.addEventListener("input", () => { form.vals[o.name] = inp.value; });
    if (o.rows == null) inp.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); form.run(); } });
    form.setters[o.name] = (v) => { inp.value = v; form.vals[o.name] = v; };
    return box;
  }
  function chipsField(form, label, items) {
    const box = el(`<div class="field"><span class="lbl">${esc(label)}</span><div class="examples"></div></div>`);
    const wrap = box.querySelector(".examples");
    items.forEach((it) => {
      const b = el(`<button type="button" class="ex-chip">${esc(it.label)}</button>`);
      b.addEventListener("click", () => {
        wrap.querySelectorAll(".ex-chip").forEach((x) => x.classList.remove("on")); b.classList.add("on");
        Object.entries(it.set).forEach(([k, v]) => k === "image" ? form.selectImage?.(v) : form.setters[k]?.(v));
        if (it.run) form.run();
      });
      wrap.append(b);
    });
    return box;
  }
  function segField(form, o) {
    const box = el(`<div class="field"><span class="lbl">${esc(o.label)}</span><div class="seg" role="radiogroup">${o.options.map(([v, l]) => `<button type="button" role="radio" data-v="${v}">${esc(l)}</button>`).join("")}</div>${o.hint ? `<span class="hint">${esc(o.hint)}</span>` : ""}</div>`);
    const set = (v) => { form.vals[o.name] = v; box.querySelectorAll("button").forEach((b) => { b.classList.toggle("on", b.dataset.v === v); b.setAttribute("aria-checked", b.dataset.v === v); }); form.refresh(); };
    box.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => set(b.dataset.v)));
    form.vals[o.name] = form.vals[o.name] ?? o.value;
    setTimeout(() => set(form.vals[o.name]));
    return box;
  }
  function rangeField(form, o) {
    const box = el(`<div class="field"><label for="f-${o.name}">${esc(o.label)}</label><div class="range-row"><input id="f-${o.name}" type="range" min="${o.min}" max="${o.max}" step="${o.step || 1}"><output></output></div>${o.hint ? `<span class="hint">${esc(o.hint)}</span>` : ""}</div>`);
    const r = box.querySelector("input"), out = box.querySelector("output");
    const paint = () => { out.textContent = o.fmt ? o.fmt(+r.value) : r.value; r.style.setProperty("--fill", ((r.value - o.min) / (o.max - o.min)) * 100 + "%"); };
    r.value = form.vals[o.name] ?? o.value; form.vals[o.name] = r.value; paint();
    r.addEventListener("input", () => { form.vals[o.name] = r.value; paint(); o.onInput?.(+r.value); });
    if (o.enableWhen) form.conds.push(() => box.classList.toggle("disabled", !o.enableWhen(form.vals)));
    return box;
  }

  // ---------- interactive spec per question
  const AMAZON = "The Amazon rainforest, also known as Amazonia, covers most of the Amazon basin of South America. This basin encompasses 7,000,000 square kilometres, of which 5,500,000 square kilometres are covered by the rainforest. The region includes territory belonging to nine nations, and Brazil contains about 60% of the rainforest.";
  const HF = "Hugging Face is a company that builds tools for machine learning. Its open-source Transformers library provides thousands of pretrained models for natural language processing, computer vision and audio tasks. The library supports PyTorch, TensorFlow and JAX, and lets developers download a model and run inference in only a few lines of code. Beyond the library, the company runs the Hub, a platform where researchers and companies share models, datasets and demo applications. Over the last few years the Hub has grown to host millions of models, and the company has become a central meeting point for the open machine learning community.";
  const BEES = "Honeybees are among the most important pollinators on the planet. A single colony can contain tens of thousands of workers, all daughters of one queen, and together they visit millions of flowers in a season. As they gather nectar and pollen, the bees carry pollen grains from one blossom to the next, allowing plants to produce fruit and seeds. Farmers depend on this service: crops such as almonds, apples, blueberries and cucumbers yield far less without it. In recent decades, however, beekeepers in many countries have reported unusually high colony losses. Researchers point to a combination of causes, including parasitic mites, viral diseases, pesticide exposure and a loss of wildflower habitat. Because no single factor explains the decline, scientists argue that the solution must also be broad: planting diverse flowers, reducing harmful chemicals, and monitoring hives more closely so that problems are caught early.";

  const SPECS = {
    1: {
      build(f) { return [imagePicker(f, ["beach_dog", "cats_couch", "coffee", "cat_portrait"]),
        textField(f, { name: "prompt", label: "Start the caption for it (optional)", placeholder: "e.g. a photography of" }),
        chipsField(f, "Prompt ideas", [{ label: "no prompt", set: { prompt: "" } }, { label: "a photography of", set: { prompt: "a photography of" } }, { label: "a painting of", set: { prompt: "a painting of" } }]),
        segField(f, { name: "decoding", label: "Decoding", options: [["beam", "Beam search (k=5)"], ["greedy", "Greedy"]], value: "beam" })]; },
      init(f) { f.selectImage("beach_dog"); },
      render(r) { return `<div class="quote-card"><div class="result-big">${esc(cap(r.caption))}</div></div>
        ${r.alternatives?.length ? `<div class="field"><span class="lbl">Other beams</span><ul class="alt-list">${r.alternatives.map((a, i) => `<li><span class="n">#${i + 2}</span>${esc(cap(a))}</li>`).join("")}</ul></div>` : ""}`; },
    },
    2: {
      build(f) { return [textField(f, { name: "text", label: "English (one sentence per line)", rows: 5, placeholder: "Type English here…" }),
        chipsField(f, "Examples", [{ label: "Notebook sentences", set: { text: "Good morning, how are you today?\nThe weather is beautiful and we are going to the beach.\nMachine translation has improved a lot with neural networks.\nWhere is the nearest train station?" }, run: true },
          { label: "A little note", set: { text: "Thank you so much for the flowers.\nI will see you at the café tomorrow at noon." }, run: true }]),
        rangeField(f, { name: "beams", label: "Beam width", min: 1, max: 8, value: 4 })]; },
      init(f) { f.setters.text("Good morning, how are you today?\nThe weather is beautiful and we are going to the beach.\nMachine translation has improved a lot with neural networks.\nWhere is the nearest train station?"); },
      render(r) { return `<div class="pairs">${r.pairs.map((p) => `<div class="pair"><div class="en">${esc(p.en)}</div><div class="fr">${esc(p.fr)}</div></div>`).join("")}</div>`; },
    },
    3: {
      build(f) { return [textField(f, { name: "text", label: "Article", rows: 10, placeholder: "Paste a news article or any long text…" }),
        chipsField(f, "Examples", [{ label: "Hugging Face (from my notebook)", set: { text: HF } }, { label: "Honeybees", set: { text: BEES } }]),
        segField(f, { name: "length", label: "Summary length", options: [["short", "Short"], ["medium", "Medium"], ["long", "Long"]], value: "medium" })]; },
      init(f) { f.setters.text(HF); },
      render(r) { return `<div class="quote-card"><div style="font-size:17px;line-height:1.6;color:var(--tx)">${esc(r.summary)}</div></div>
        <div class="kv"><div><div class="k">words in</div><div class="v">${r.words_in}</div></div><div><div class="k">words out</div><div class="v">${r.words_out}</div></div>
        <div><div class="k">compression</div><div class="v">${Math.round((1 - r.words_out / r.words_in) * 100)}%</div></div>${r.chunks > 1 ? `<div><div class="k">chunks</div><div class="v">${r.chunks}</div></div>` : ""}</div>`; },
    },
    4: {
      build(f) { return [textField(f, { name: "context", label: "Passage", rows: 7, placeholder: "Paste a paragraph…" }),
        textField(f, { name: "question", label: "Question", placeholder: "Ask something the passage answers" }),
        chipsField(f, "Try", [
          { label: "How many nations…?", set: { context: AMAZON, question: "How many nations include territory of the Amazon rainforest?" }, run: true },
          { label: "How large is the basin?", set: { context: AMAZON, question: "How large is the Amazon basin?" }, run: true },
          { label: "Another name?", set: { context: AMAZON, question: "What is another name for the Amazon rainforest?" }, run: true },
          { label: "Which frameworks? (HF text)", set: { context: HF, question: "Which frameworks does the library support?" }, run: true }])]; },
      init(f) { f.setters.context(AMAZON); f.setters.question("How many nations include territory of the Amazon rainforest?"); },
      render(r, f) {
        const ctx = f.sent.context || "";
        const hl = r.start >= 0 ? esc(ctx.slice(0, r.start)) + `<mark>${esc(ctx.slice(r.start, r.end))}</mark>` + esc(ctx.slice(r.end)) : esc(ctx);
        return `<div class="quote-card"><div class="muted" style="font-size:13px">${esc(f.sent.question)}</div><div class="result-big" style="margin-top:4px">${esc(r.answer || "(no answer found)")}</div></div>
          <div class="bars">${bar("confidence", r.score, true)}</div>
          <div class="field"><span class="lbl">Where it is in the passage</span><div class="passage">${hl}</div></div>
          ${r.windows > 1 ? `<div class="meta">The passage was split into ${r.windows} overlapping windows.</div>` : ""}`;
      },
    },
    5: {
      build(f) { return [textField(f, { name: "text", label: "Your text", rows: 5, placeholder: "Type a sentence with a few mistakes…" }),
        chipsField(f, "Examples", [
          { label: "She don't knows nothing…", set: { text: "She don't knows nothing about what's happening in the office." }, run: true },
          { label: "This sentences, has bads…", set: { text: "This sentences, has bads grammar and spelling!" }, run: true },
          { label: "Two short ones", set: { text: "He are moving here. Cat drinked milk" }, run: true }])]; },
      init(f) { f.setters.text("She don't knows nothing about what's happening in the office."); },
      render(r) {
        const head = r.errors ? `<span class="chip pink">${r.errors} edit${r.errors > 1 ? "s" : ""} found</span>` : `<span class="chip mint">${sparkle(12)} looks correct</span>`;
        return `<div class="chips">${head}</div>${r.sentences.map((s) => `<div class="sent">
          <div class="diff">${s.tokens.map((t) => t.t === "eq" ? esc(t.text) : `<span class="${t.t}">${esc(t.text)}</span>`).join(" ")}</div>
          ${s.edits.length ? `<div class="edit-list">${s.edits.map((e) => `<span class="chip">${esc(e.type)}: ${e.original ? `“${esc(e.original)}”` : ""}${e.original && e.suggestion ? " → " : ""}${e.suggestion ? `“${esc(e.suggestion)}”` : ""}</span>`).join("")}</div>` : ""}
          <div class="meta">corrected: ${esc(s.corrected)}</div></div>`).join("")}`;
      },
    },
    6: {
      build(f) { return [textField(f, { name: "text", label: "Your sentence", rows: 3, placeholder: "How are you feeling?" }),
        chipsField(f, "Examples", [
          { label: "so happy today", set: { text: "I am so happy today!" }, run: true },
          { label: "can't stop crying", set: { text: "I can't stop crying, everything is falling apart." }, run: true },
          { label: "noise in the dark", set: { text: "That noise in the dark scared me to death." }, run: true },
          { label: "how dare you", set: { text: "How dare you lie to me again!" }, run: true },
          { label: "I adore you", set: { text: "I adore spending time with you." }, run: true }])]; },
      init(f) { f.setters.text("I am so happy today!"); },
      render(r) {
        const m = r.metrics || {};
        return `<div class="verdict"><span style="color:var(--pink2)">${heart(30)}</span><div><div class="muted" style="font-size:13px">feels like</div><div class="big" style="color:var(--blush)">${esc(r.top)}</div></div></div>
          <div class="bars">${r.probs.map((p, i) => bar(p.label, p.p, i === 0)).join("")}</div>
          ${m.accuracy ? `<div class="meta">This model (trained here, ${esc(m.mode)} mode): test accuracy ${m.accuracy}, macro-F1 ${m.macro_f1}</div>` : ""}`;
      },
    },
    7: {
      build(f) { return [imagePicker(f, ["coffee", "cats_couch", "beach_dog", "cat_portrait"]),
        segField(f, { name: "noise_mode", label: "Noise", options: [["add", "Add Gaussian noise first"], ["none", "My image is already noisy"]], value: "add", hint: "Adding noise to a clean image lets me score the result with PSNR and SSIM." }),
        rangeField(f, { name: "sigma", label: "Noise strength σ", min: 5, max: 60, value: 25, enableWhen: (v) => v.noise_mode === "add" }),
        rangeField(f, { name: "d", label: "Neighbourhood diameter d", min: 3, max: 15, step: 2, value: 9 }),
        rangeField(f, { name: "sigma_color", label: "σ colour (how different a colour may be)", min: 10, max: 200, value: 75 }),
        rangeField(f, { name: "sigma_space", label: "σ space (how far a neighbour may be)", min: 10, max: 200, value: 75 }),
        rangeField(f, { name: "passes", label: "Passes", min: 1, max: 3, value: 1 })]; },
      init(f) { f.selectImage("coffee"); },
      render(r) {
        const best = r.noise_added ? r.metrics.reduce((a, b) => (b.psnr > a.psnr ? b : a)) : null;
        return `<div class="compare" data-compare><img src="${r.images.bilateral}" alt="Bilateral result"><div class="top"><img src="${r.images.noisy}" alt="Noisy input"></div><div class="handle"></div><span class="lab l">${r.noise_added ? "noisy" : "original"}</span><span class="lab r">bilateral</span></div>
          <div class="hint muted" style="font-size:12.5px">Drag across the picture to compare.</div>
          <div class="mini-grid">${[["clean", r.noise_added ? "clean" : "original"], ["gaussian", "Gaussian"], ["median", "median"], ["bilateral", "bilateral"]].map(([k, l]) => `<figure><img src="${r.images[k]}" alt="${l}"><figcaption>${l}</figcaption></figure>`).join("")}</div>
          ${r.noise_added ? `<table class="metric-tbl"><thead><tr><th>filter</th><th style="text-align:right">PSNR</th><th style="text-align:right">SSIM</th></tr></thead><tbody>${r.metrics.map((m) => `<tr class="${m === best ? "best" : ""}"><td>${esc(m.name)}</td><td class="num">${m.psnr} dB</td><td class="num">${m.ssim}</td></tr>`).join("")}</tbody></table>` : `<div class="meta">No clean reference, so no PSNR/SSIM; judge by eye.</div>`}`;
      },
      after(root) { setupCompare(root.querySelector("[data-compare]")); },
    },
    11: {
      build(f) { return [imagePicker(f, ["beach_dog", "cats_couch", "coffee", "cat_portrait"]),
        textField(f, { name: "question", label: "Your question", placeholder: "e.g. what color is the couch?" }),
        chipsField(f, "Try", [
          { label: "what is the woman doing?", set: { image: "beach_dog", question: "what is the woman doing?" }, run: true },
          { label: "what color is the dog?", set: { image: "beach_dog", question: "what color is the dog?" }, run: true },
          { label: "how many cats are there?", set: { image: "cats_couch", question: "how many cats are there?" }, run: true },
          { label: "what color is the couch?", set: { image: "cats_couch", question: "what color is the couch?" }, run: true },
          { label: "what is in the cup?", set: { image: "coffee", question: "what is in the cup?" }, run: true }])]; },
      init(f) { f.selectImage("beach_dog"); f.setters.question("what is the woman doing?"); f.history = []; f.onImage = () => { f.history = []; }; },
      render(r, f) {
        f.history = [...(f.history || []), r].slice(-6);
        return `<div class="chat">${f.history.map((h) => `<div class="bubble q">${esc(h.question)}</div><div class="bubble a">${esc(h.answer)}</div>`).join("")}</div>
          <div class="meta">Ask another question about the same image; picking a new image starts a new chat.</div>`;
      },
    },
    14: {
      build(f) { return [imagePicker(f, ["shirt_blue", "shirt_floral", "coffee"])]; },
      init(f) { f.selectImage("shirt_blue"); },
      render(r) {
        return `<div class="verdict"><span style="color:var(--pink2)">${sparkle(28)}</span><div><div class="muted" style="font-size:13px">I think this is a</div><div class="big" style="color:var(--blush)">${esc(r.color[0].label)} ${esc(r.category[0].label)}</div></div></div>
          <div class="quote-card" style="font-size:15.5px;color:var(--tx)">${esc(r.description)}</div>
          <div class="field"><span class="lbl">Category (CLIP, 18 options)</span><div class="bars">${r.category.map((c, i) => bar(c.label, c.p, i === 0)).join("")}</div></div>
          <div class="field"><span class="lbl">Colour (CLIP, 12 options)</span><div class="bars">${r.color.map((c, i) => bar(c.label, c.p, i === 0, true)).join("")}</div></div>
          <div class="meta">BLIP prompted caption: “${esc(r.prompted)}”</div>`;
      },
    },
    15: {
      build(f) { return [imagePicker(f, ["beach_dog", "cats_couch", "coffee"]),
        textField(f, { name: "text", label: "The post's caption", rows: 3, placeholder: "What did they write with the photo?" }),
        chipsField(f, "Examples from my notebook", [
          { label: "wonderful day at the beach", set: { image: "beach_dog", text: "What a wonderful day at the beach with my best friend!" }, run: true },
          { label: "cats destroyed the couch", set: { image: "cats_couch", text: "Ugh, my cats destroyed the couch again. Absolutely furious." }, run: true },
          { label: "just sharing my couch", set: { image: "cats_couch", text: "Just sharing a photo of my couch." }, run: true }])]; },
      init(f) { f.selectImage("cats_couch"); f.setters.text("Ugh, my cats destroyed the couch again. Absolutely furious."); f.w = 0.6; },
      render(r, f) {
        const L = r.labels;
        const fused = (w) => { const p = L.map((_, i) => w * r.text[i] + (1 - w) * r.image[i]); const s = p.reduce((a, b) => a + b, 0); return p.map((x) => x / s); };
        f.paintFusion = (root) => {
          const p = fused(f.w); const top = p.indexOf(Math.max(...p));
          root.querySelector("[data-verdict]").innerHTML = `<span style="color:var(--pink2)">${heart(30)}</span><div><div class="muted" style="font-size:13px">overall the post feels</div><div class="big ${L[top]}">${L[top]}</div></div>`;
          root.querySelector("[data-fused]").innerHTML = L.map((l, i) => bar(l, p[i], i === top)).join("");
          root.querySelector("[data-w]").textContent = `text ${Math.round(f.w * 100)}% · image ${Math.round((1 - f.w) * 100)}%`;
        };
        return `<div class="verdict" data-verdict></div>
          <div class="field"><span class="lbl">Fusion weight: <span data-w class="mono" style="color:var(--pink2)"></span></span>
            <div class="range-row"><input type="range" min="0" max="1" step="0.05" value="${f.w}" data-wslider></div><span class="hint">Slide left to trust the photo more, right to trust the caption more.</span></div>
          <div class="field"><span class="lbl">Fused</span><div class="bars" data-fused></div></div>
          <div class="playground" style="gap:14px"><div class="field"><span class="lbl">Caption only (RoBERTa)</span><div class="bars">${L.map((l, i) => bar(l, r.text[i], false)).join("")}</div></div>
          <div class="field"><span class="lbl">Photo only (CLIP)</span><div class="bars">${L.map((l, i) => bar(l, r.image[i], false, true)).join("")}</div></div></div>`;
      },
      after(root, f) {
        const s = root.querySelector("[data-wslider]");
        const paint = () => { s.style.setProperty("--fill", f.w * 100 + "%"); f.paintFusion(root); };
        s.addEventListener("input", () => { f.w = +s.value; paint(); }); paint();
      },
    },
  };
  const cap = (s) => s ? s.charAt(0).toUpperCase() + s.slice(1) : s;
  const bar = (name, p, top, alt) => `<div class="bar-row ${top ? "top" : ""} ${alt ? "alt" : ""}"><span class="name">${esc(name)}</span><span class="track"><span class="fill" style="display:block;width:${(p * 100).toFixed(1)}%"></span></span><span class="pct">${pct(p, 1)}</span></div>`;

  function setupCompare(box) {
    if (!box) return;
    const top = box.querySelector(".top"), handle = box.querySelector(".handle");
    const set = (x) => { const r = box.getBoundingClientRect(); const f = Math.min(1, Math.max(0, (x - r.left) / r.width)); top.style.clipPath = `inset(0 ${(1 - f) * 100}% 0 0)`; handle.style.left = f * 100 + "%"; };
    const r0 = box.getBoundingClientRect(); set(r0.left + r0.width / 2);
    let drag = false;
    box.addEventListener("pointerdown", (e) => { drag = true; box.setPointerCapture(e.pointerId); set(e.clientX); });
    box.addEventListener("pointermove", (e) => { if (drag) set(e.clientX); });
    box.addEventListener("pointerup", () => { drag = false; });
  }

  function modelBanner(n) {
    const box = el(`<div class="model-banner"></div>`);
    const paint = (st) => {
      if (!box.isConnected && box.dataset.mounted) { statusListeners.delete(paint); return; }
      const q = st?.questions?.[n];
      if (!q) { box.innerHTML = `<span>Checking the server…</span>`; return; }
      if (!q.needs.length) { box.className = "model-banner ready"; box.innerHTML = `<span>${sparkle(14)} <b>No model to download.</b> This one is pure OpenCV and runs instantly.</span>`; return; }
      if (q.ready) { box.className = "model-banner ready"; box.innerHTML = `<span><span class="chip mint" style="height:24px">ready</span> &nbsp;<b>${q.needs.map((m) => esc(m.label)).join(" + ")}</b> is loaded and waiting.</span>`; }
      else if (q.need_training) { box.className = "model-banner"; box.innerHTML = `<span><span class="chip amber" style="height:24px">needs training</span> &nbsp;Train the model below first; it takes a few minutes on a laptop.</span>`; }
      else {
        const names = q.needs.map((m) => esc(m.label)).join(" + ");
        const going = q.needs.map((m) => DL().find((d) => d.key === m.key)).filter((d) => d && (d.state === "queued" || d.state === "downloading"));
        const missing = q.needs.filter((m) => !m.cached && !m.loaded);
        const missMb = missing.reduce((a, m) => a + m.mb, 0);
        box.className = "model-banner";
        if (going.length) {
          const p = going.reduce((a, d) => a + (d.state === "downloading" ? d.progress : 0) * d.mb, 0) / going.reduce((a, d) => a + d.mb, 0);
          box.innerHTML = `<span style="flex:1;min-width:240px"><b>${names}</b> is downloading in the background (${pct(p)}). Keep browsing if you like; you'll get a pop-up when it's done.<span class="progress dl-progress" style="display:block;margin-top:8px"><span style="display:block;height:100%;width:${pct(Math.max(0.02, p), 1)}"></span></span></span><button class="btn btn-ghost btn-sm" type="button" data-load>Wait here and load it</button>`;
        } else if (!missing.length) {
          box.innerHTML = `<span><span class="chip mint" style="height:24px">downloaded</span> &nbsp;<b>${names}</b> is on disk and loads into memory in a few seconds when you run.</span><button class="btn btn-ghost btn-sm" type="button" data-load>Load it now</button>`;
        } else {
          box.innerHTML = `<span><b>${missing.map((m) => esc(m.label)).join(" + ")}</b> will download the first time you run (about ${fmtMB(missMb)}), then it's cached.${missing.length < q.needs.length ? ` The rest is already downloaded.` : ""}</span><span style="display:flex;gap:8px;flex-wrap:wrap"><button class="btn btn-ghost btn-sm" type="button" data-bg>${icon("upload", 14)} Download in the background</button><button class="btn btn-ghost btn-sm" type="button" data-load>Load it now</button></span>`;
          box.querySelector("[data-bg]").addEventListener("click", () => queueDownloads(missing.map((m) => m.key)));
        }
        box.querySelector("[data-load]").addEventListener("click", () => ensureReady(n).catch((e) => alertErr(e))); }
      box.dataset.mounted = "1";
    };
    statusListeners.add(paint); paint(STATUS);
    return box;
  }
  function alertErr(e) { if (e?.cancelled) return; const box = document.querySelector("[data-output]"); if (box) box.innerHTML = `<div class="err">${esc(e.message || e)}</div>`; }

  function interactive(n, root) {
    const spec = SPECS[n];
    const f = { vals: {}, setters: {}, conds: [], image: null, sent: {} };
    f.refresh = () => f.conds.forEach((c) => c());
    const left = el(`<div class="panel"><div class="panel-title">${heart(22)} input <small>${n === 7 ? "runs instantly" : "first run loads the model"}</small></div><div data-fields style="display:flex;flex-direction:column;gap:18px"></div>
      <div class="run-row"><button class="btn btn-pink" type="button" data-run>${icon("play", 15)} Run the model</button><span class="muted" data-time></span></div></div>`);
    const right = el(`<div class="panel"><div class="panel-title">${sparkle(20)} output</div><div data-output style="display:flex;flex-direction:column;gap:16px">
      <div class="out-empty"><span class="script">waiting for you</span>Choose an example or add your own, then press <b style="color:var(--pink2)">Run the model</b>.</div></div></div>`);
    const fields = left.querySelector("[data-fields]");
    spec.build(f).forEach((x) => fields.append(x));
    const btn = left.querySelector("[data-run]"), out = right.querySelector("[data-output]"), tm = left.querySelector("[data-time]");
    let busy = false;
    f.run = async () => {
      if (busy) return;
      busy = true; btn.disabled = true; const label = btn.innerHTML; btn.innerHTML = `<span class="spin"></span> Thinking…`;
      try {
        await ensureReady(n);
        const fd = new FormData();
        Object.entries(f.vals).forEach(([k, v]) => fd.append(k, v));
        if (f.image?.kind === "example") fd.append("example", f.image.name);
        if (f.image?.kind === "file") fd.append("image", f.image.file);
        f.sent = { ...f.vals };
        let r = await api(`/api/run/${n}`, { method: "POST", body: fd });
        if (r.status === 409 && r.body.need_prepare) { await ensureReady(n); r = await api(`/api/run/${n}`, { method: "POST", body: fd }); }
        if (!r.ok) throw new Error(r.body.error || `Request failed (${r.status})`);
        out.innerHTML = spec.render(r.body, f);
        spec.after?.(out, f);
        tm.textContent = r.body.mock ? "mock answer" : `took ${r.body.seconds}s`;
      } catch (e) { alertErr(e); }
      finally { busy = false; btn.disabled = false; btn.innerHTML = label; refreshStatus(); }
    };
    btn.addEventListener("click", f.run);
    spec.init?.(f); f.refresh();
    root.append(modelBanner(n));
    const pg = el(`<section class="playground"></section>`); pg.append(left, right); root.append(pg);
    return f;
  }

  // ---------- Q6 training
  function q6Training(root) {
    const box = el(`<section class="card soft" style="display:flex;flex-direction:column;gap:16px" data-train></section>`);
    root.append(box);
    let polling = false;
    const paint = (t) => {
      if (!box.isConnected) return;
      if (t.state === "running") {
        box.innerHTML = `<div class="panel-title">${heart(22)} training in progress</div>
          <div class="loader-stage" style="text-align:left">${esc(t.stage)}${t.total ? ` · step ${t.step} of ${t.total}` : ""}</div>
          <div class="progress"><div style="width:${pct(Math.max(0.02, t.progress), 1)}"></div></div>
          <div class="meta"><span>${pct(t.progress)}</span>${t.loss != null ? `<span>loss ${t.loss}</span>` : ""}${t.eta != null ? `<span>about ${fmtTime(t.eta)} left</span>` : ""}<span>${esc(t.mode)} mode</span></div>
          ${spark(t.losses)}`;
      } else if (t.state === "error") {
        box.innerHTML = `<div class="err">Training failed: ${esc(t.error)}</div>`; box.append(trainOpts());
      } else if (t.state === "done") {
        const m = t.metrics || {};
        box.innerHTML = `<div class="panel-title">${sparkle(20)} trained!</div><div class="kv"><div><div class="k">test accuracy</div><div class="v">${m.accuracy}</div><div class="s">${m.test_size} test sentences</div></div><div><div class="k">macro-F1</div><div class="v">${m.macro_f1}</div><div class="s">${m.train_size} training sentences, ${m.epochs} epoch${m.epochs > 1 ? "s" : ""}</div></div><div><div class="k">time</div><div class="v">${fmtTime(m.seconds)}</div></div></div><p class="muted" style="font-size:13.5px">Saved to <code class="mono">models/q6_emotion</code>, so next time it's ready straight away.</p>`;
      } else {
        box.innerHTML = `<div class="panel-title">${heart(22)} train me first</div>
          <p style="color:var(--tx2)">This is the model I fine-tuned myself, and its weights (about 270 MB) are too big for GitHub, so it is trained here on first use. Pick how long you want to wait:</p>`;
        box.append(trainOpts());
        box.append(el(`<p class="muted" style="font-size:13px">Already trained it in Colab? Copy the <code class="mono">emotion-distilbert-final</code> folder into <code class="mono">models/q6_emotion</code> and refresh.</p>`));
      }
    };
    const trainOpts = () => {
      const w = el(`<div class="train-opts">
        <button class="train-opt" data-mode="quick" type="button"><span class="time">a few minutes</span><span class="t">Quick train</span><span class="d">2,000 sentences, 1 epoch. Good enough to play with on a laptop CPU.</span></button>
        <button class="train-opt" data-mode="full" type="button"><span class="time">GPU recommended</span><span class="t">Full train</span><span class="d">All 16,000 sentences, 3 epochs: exactly my notebook recipe (~4 min on a Colab T4, much longer on CPU).</span></button></div>`);
      w.querySelectorAll("[data-mode]").forEach((b) => b.addEventListener("click", () => start(b.dataset.mode)));
      return w;
    };
    const poll = async () => {
      if (polling) return; polling = true;
      try {
        let t = (await api("/api/q6/train")).body;
        while (t.state === "running") {
          paint(t);
          if (loaderEl) updateLoader({ stage: t.stage + (t.total ? ` · step ${t.step}/${t.total}` : ""), progress: t.progress, detail: [t.loss != null ? `loss ${t.loss}` : "", t.eta != null ? `about ${fmtTime(t.eta)} left` : ""].filter(Boolean).join(" · ") });
          await sleep(1000);
          t = (await api("/api/q6/train")).body;
        }
        hideLoader(); paint(t); await refreshStatus();
        if (t.state === "done") { document.querySelector("[data-run]")?.click(); }
      } finally { polling = false; }
    };
    const start = async (mode) => {
      const hide = el(`<button class="btn btn-ghost btn-sm" type="button">Keep browsing while it trains</button>`);
      hide.addEventListener("click", hideLoader);
      showLoader({ title: "Training my emotion model", stage: "Starting", detail: "", progress: 0, extra: hide });
      await api("/api/q6/train", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ mode }) });
      poll();
    };
    api("/api/q6/train").then((r) => {
      const t = r.body;
      if (t.state === "running") { paint(t); poll(); }
      else if (STATUS?.questions?.[6]?.need_training) paint({ state: t.state === "error" ? "error" : "idle", error: t.error });
      else if (t.state === "done") paint(t);
      else box.remove();
    });
  }
  const fmtTime = (s) => (s == null ? "" : s < 60 ? `${Math.round(s)}s` : `${Math.floor(s / 60)}m ${String(Math.round(s % 60)).padStart(2, "0")}s`);
  function spark(arr) {
    if (!arr || arr.length < 2) return "";
    const max = Math.max(...arr), min = Math.min(...arr), w = 600, h = 70;
    const pts = arr.map((v, i) => `${(i / (arr.length - 1)) * w},${h - 6 - ((v - min) / (max - min || 1)) * (h - 12)}`).join(" ");
    return `<svg class="loss-spark" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none"><polyline points="${pts}" fill="none" stroke="#FF5FA8" stroke-width="3" stroke-linejoin="round" vector-effect="non-scaling-stroke"/></svg><div class="meta">training loss</div>`;
  }

  // ---------- showcases
  const note = (txt) => `<div class="showcase-note">${sparkle(18, "lilac")}<span>${txt}</span></div>`;
  const SHOWCASES = {
    8: () => `${note("Showcase: these are the recorded results from my Colab run. The notebook uses MediaPipe's face landmarker model file, so it is shown here rather than run live.")}
      <section style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px;align-items:start" class="q12-grid">
        <figure style="margin:0"><div class="media light"><img src="/static/showcase/q08_haar.png" alt="Astronaut photo with the face outlined in blue and both eyes outlined in green"></div><figcaption class="fig-cap">Haar cascades: one face box (blue), then two eye boxes (green) searched only inside it.</figcaption></figure>
        <figure style="margin:0"><div class="media light"><img src="/static/showcase/q08_landmarks.png" alt="Astronaut photo with the MediaPipe face mesh drawn over the face"></div><figcaption class="fig-cap">MediaPipe Face Landmarker: all 478 points, with eyes (green), irises (magenta), lips (red) and nose tip (yellow) highlighted.</figcaption></figure>
      </section>
      <section class="playground">
        <div class="panel"><div class="panel-title">${heart(22)} eye aspect ratio</div>
          <svg viewBox="0 0 420 220" role="img" aria-label="Diagram of the six eye landmarks used for the eye aspect ratio">
            <path d="M40 112 C120 28 300 28 380 112 C300 192 120 192 40 112Z" fill="rgba(255,95,168,.08)" stroke="#FFA3D2" stroke-width="3"/>
            <circle cx="210" cy="112" r="38" fill="rgba(201,162,255,.25)" stroke="#C9A2FF" stroke-width="2"/><circle cx="210" cy="112" r="15" fill="#2C1846"/>
            <line x1="150" y1="58" x2="150" y2="166" stroke="#FFD6EC" stroke-width="2" stroke-dasharray="6 5"/>
            <line x1="270" y1="58" x2="270" y2="166" stroke="#FFD6EC" stroke-width="2" stroke-dasharray="6 5"/>
            <line x1="40" y1="112" x2="380" y2="112" stroke="#C9A2FF" stroke-width="2" stroke-dasharray="6 5"/>
            ${[[40, 112, "p1", -26, 5], [150, 58, "p2", -8, -12], [270, 58, "p3", -8, -12], [380, 112, "p4", 10, 5], [270, 166, "p5", -8, 26], [150, 166, "p6", -8, 26]].map(([x, y, t, dx, dy]) => `<circle cx="${x}" cy="${y}" r="7" fill="#FF5FA8" stroke="#13071E" stroke-width="2"/><text x="${x + dx}" y="${y + dy}" fill="#FDF0FF" font-family="JetBrains Mono, monospace" font-size="14" font-weight="600">${t}</text>`).join("")}
          </svg>
          <div class="quote-card mono" style="font-size:14px;text-align:center">EAR = (|p2 − p6| + |p3 − p5|) / (2 · |p1 − p4|)</div>
          <p class="muted" style="font-size:13.5px">Open eyes sit around 0.25 to 0.35; a blink drops the ratio below about 0.2. Indices: right eye 33, 160, 158, 133, 153, 144; left eye 362, 385, 387, 263, 373, 380.</p></div>
        <div class="panel"><div class="panel-title">${sparkle(20)} what my run found</div>
          <div class="kv" style="grid-template-columns:repeat(2,minmax(0,1fr))"><div><div class="k">Haar cascade</div><div class="v">1 face · 2 eyes</div><div class="s">eyes searched only inside the face box</div></div>
            <div><div class="k">MediaPipe</div><div class="v">478 landmarks</div><div class="s">468 face mesh + 10 iris points</div></div>
            <div><div class="k">EAR right / left</div><div class="v">0.312 / 0.312</div><div class="s">average 0.312</div></div>
            <div><div class="k">verdict</div><div class="v" style="color:var(--mint)">eyes open</div><div class="s">above the 0.2 threshold</div></div></div>
          <div class="field"><span class="lbl">Eye boxes (x0, y0, x1, y1), padded by 8 px</span>
            <ul class="alt-list"><li><span class="n">R</span><span class="mono">(187, 89, 221, 112)</span></li><li><span class="n">L</span><span class="mono">(228, 92, 263, 114)</span></li></ul></div>
          <p class="muted" style="font-size:13.5px">The notebook also includes a blink counter for video: it tracks EAR frame by frame and counts a blink each time it dips below the threshold and recovers.</p></div>
      </section>`,
    9: () => {
      const tl = [0.68, 0.57, 0.66, 0.75, 0.74, 0.75, 0.55, 0.61, 0.46];
      const top5 = [["eating spaghetti", 0.792], ["walking the dog", 0.001], ["front raises", 0.001], ["pull ups", 0.001], ["squat", 0.001]];
      return `${note("Showcase: VideoMAE reads hundreds of frames per clip, which is slow on a laptop CPU, so these are the recorded results from my Colab run on the 10-second sample clip (300 frames at 30 fps).")}
        <figure style="margin:0"><div class="frame-grid">${Array.from({ length: 16 }, (_, k) => { const t = Math.floor(k * 299 / 15) / 30; return `<div class="frame"><img src="/static/showcase/q09/f${String(k + 1).padStart(2, "0")}.jpg" alt="Frame ${k + 1} of 16, at ${t.toFixed(1)} seconds" loading="lazy"><span class="frame-t mono">${k + 1} · ${t.toFixed(1)}s</span></div>`; }).join("")}</div><figcaption class="fig-cap">The 16 evenly spaced frames VideoMAE sees for the whole clip, with the time each one is taken from.</figcaption></figure>
        <section class="playground">
          <div class="panel"><div class="panel-title">${heart(22)} whole clip, top 5</div><div class="bars">${top5.map(([l, p], i) => bar(l, p, i === 0)).join("")}</div>
            <p class="muted" style="font-size:13.5px">Out of 400 Kinetics actions, the model puts 79% on the right one, and nothing else gets more than 0.1%.</p></div>
          <div class="panel"><div class="panel-title">${sparkle(20)} second by second</div>
            <div class="timeline">${tl.map((p, i) => `<div class="col"><div class="b" style="height:${p * 100}%"><span>${p.toFixed(2)}</span></div><span class="t">${i}s</span></div>`).join("")}</div>
            <p class="muted" style="font-size:13.5px">Sliding a 2-second window in 1-second steps: every window says <b style="color:var(--blush)">eating spaghetti</b>. Confidence dips at 6s and 8s, where the clip shows less of the fork-to-mouth motion.</p></div>
        </section>`;
    },
    10: () => `${note("Showcase: YOLOv8 + ByteTrack on 538 frames of 4K video takes minutes even on a GPU, so here is the annotated output of my Colab run (downscaled to 1280 px).")}
      <figure style="margin:0"><div class="media"><video src="/static/showcase/q10_traffic_counted.mp4" poster="/static/showcase/q10_poster.jpg" controls muted loop playsinline preload="metadata"></video></div>
        <figcaption class="fig-cap">Boxes and track IDs from YOLOv8n + ByteTrack; vehicles are counted when their centre crosses the line at 55% of the frame height.</figcaption></figure>
      <section class="kv">
        <div><div class="k">crossed going down</div><div class="v">6</div><div class="s">4 cars · 2 trucks</div></div>
        <div><div class="k">crossed going up</div><div class="v">3</div><div class="s">3 cars</div></div>
        <div><div class="k">unique vehicles tracked</div><div class="v">28</div><div class="s">over the whole clip</div></div>
        <div><div class="k">video</div><div class="v">3840×2160</div><div class="s">25 fps · 538 frames · 21.5 s</div></div>
      </section>
      <div class="card soft"><div class="panel-title" style="font-size:22px">${sparkle(18)} what I noticed</div>
        <p style="color:var(--tx2);margin-top:8px">Per class, the tracker reported 17 cars, 18 trucks and 4 buses, which adds up to more than the 28 unique IDs. That's because the detector sometimes flips a vehicle's class between frames (a big van looks like a car one moment and a truck the next), so one ID is listed under two classes. The crossing counts don't have this problem, because each ID can only be counted once per direction.</p></div>`,
    12: () => {
      const head = ["Dataset", "Input Modality", "# Tables", "Cell Topology", "Cell Content", "Cell Location", "Row & Column Location", "Canonical Structure"];
      const rows = [["TableBank", "Image", "145K"], ["SciTSR [3]", "PDF*", "1SK!"], ["PubTabNet [22, .23]", "Image", "510Kt!"], ["FinTabNet", "PDF*", "113K"], ["PubTables-IM (ours)!", "PDF*", "948K"]];
      // ✓ marks in the original table (columns 3–7); OCR returned these cells empty
      const ticks = [[1, 0, 0, 0, 0], [1, 1, 0, 0, 0], [1, 1, 1, 0, 0], [1, 1, 1, 0, 0], [1, 1, 1, 1, 1]];
      return `${note("Showcase: this needs two Table Transformer models plus EasyOCR, so here is the run from my notebook on a page from the PubTables-1M paper.")}
        <section style="display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.5fr);gap:20px;align-items:start" class="q12-grid">
          <figure style="margin:0"><div class="media light"><img src="/static/showcase/q12_detection.png" alt="Page with the detected table outlined"></div><figcaption class="fig-cap">Step 1: the detection model finds 1 table (score 1.00) at (202, 211, 1120, 385).</figcaption></figure>
          <figure style="margin:0"><div class="media light"><img src="/static/showcase/q12_structure.png" alt="Cropped table with rows and columns outlined"></div><figcaption class="fig-cap">Step 2: the structure model finds 6 rows and 8 columns in the cropped table.</figcaption></figure>
        </section>
        <section style="display:flex;flex-direction:column;gap:10px"><h2 style="font-size:22px">Step 3: the extracted CSV</h2>
          <div class="table-wrap"><table class="tbl csv"><thead><tr>${head.map((x) => `<th>${esc(x)}</th>`).join("")}</tr></thead><tbody>${rows.map((r, ri) => `<tr>${head.map((_, i) => { if (i >= 3 && ticks[ri][i - 3]) return `<td><span class="missed-tick" title="✓ in the original table, missed by OCR">✓</span></td>`; const v = r[i] || ""; const bad = v.endsWith("!"); return `<td class="${bad ? "err-cell" : ""}">${esc(bad ? v.slice(0, -1) : v)}</td>`; }).join("")}</tr>`).join("")}</tbody></table></div>
          <p class="muted" style="font-size:13.5px">Highlighted cells are OCR slips: <b>1SK</b> should be 15K, <b>510Kt</b> is 510K plus a footnote dagger, and <b>PubTables-IM</b> is PubTables-1M. Faint dashed <span class="missed-tick">✓</span> marks are ticks in the original table that OCR returned as empty cells, because EasyOCR reads letters and digits, not ✓ symbols. The grid itself (6 × 8) is exactly right.</p></section>`;
    },
    13: () => `${note("Showcase: this needs EasyOCR's detection and recognition models, so here is my notebook run on a French sign I drew in code.")}
      <figure style="margin:0"><div class="media"><img src="/static/showcase/q13_before_after.png" alt="French sign on the left and the translated sign on the right"></div><figcaption class="fig-cap">Left: the sign I generated. Right: the same sign with each detected line replaced by its English translation.</figcaption></figure>
      <div class="table-wrap"><table class="tbl"><thead><tr><th>OCR confidence</th><th>text read</th><th>translation</th></tr></thead><tbody>
        <tr><td class="mono">0.66</td><td>SORTIE DE SECOURS</td><td>EMERGENCY SURVEY</td></tr>
        <tr><td class="mono">0.47</td><td>Entr<b style="color:var(--amber)">k</b>e interdite</td><td>Prohibited entry</td></tr></tbody></table></div>
      <div class="card soft"><div class="panel-title" style="font-size:22px">${sparkle(18)} what went wrong (honestly)</div>
        <p style="color:var(--tx2);margin-top:8px">The second line exposed a bug in my own test image: the font I drew the sign with had no glyph for <i>é</i>, so the sign shows a blank box in its place. EasyOCR read that box as <b>k</b> (confidence 0.47), and the translator, working from the non-word <i>Entrke</i>, still produced <i>Prohibited entry</i>, close to the idiomatic <i>no entry</i>. The first line is an MT slip: <i>sortie de secours</i> means emergency exit, but the model wrote <i>emergency survey</i>.</p></div>`,
  };

  function pageQuestion(n) {
    const q = Q[n];
    if (!q) return pageNotFound();
    const root = el(`<div class="page"></div>`);
    root.insertAdjacentHTML("beforeend", qHeader(n));
    if (q.kind === "interactive") {
      const holder = el(`<div style="display:flex;flex-direction:column;gap:16px"></div>`);
      root.append(holder);
      if (n === 6) q6Training(holder);
      interactive(n, holder);
    } else {
      root.insertAdjacentHTML("beforeend", `<div style="display:flex;flex-direction:column;gap:22px">${SHOWCASES[n]()}</div>`);
    }
    root.insertAdjacentHTML("beforeend", qInfo(n));
    const nav = el(`<nav style="display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap"></nav>`);
    if (Q[n - 1]) nav.append(el(`<a class="btn btn-ghost" href="#/q/${n - 1}">← Q${pad(n - 1)} ${esc(Q[n - 1].title)}</a>`)); else nav.append(el(`<span></span>`));
    if (Q[n + 1]) nav.append(el(`<a class="btn btn-ghost" href="#/q/${n + 1}">Q${pad(n + 1)} ${esc(Q[n + 1].title)} →</a>`));
    root.append(nav);
    root.insertAdjacentHTML("beforeend", footer());
    return root;
  }
  const pageNotFound = () => `<div class="page"><div class="out-empty" style="min-height:50vh"><span class="script" style="font-size:40px">oops</span>That page doesn't exist. <a href="#/">Back home</a></div></div>`;

  // ------------------------------------------------------------------ router
  function route() {
    const h = location.hash.replace(/^#\/?/, "");
    const m = h.match(/^q\/(\d+)/);
    hideLoader();
    let page;
    if (m) { const n = +m[1]; page = pageQuestion(n); markNav("q", n); document.title = Q[n] ? `Q${n} · ${Q[n].title} · NLP & CV Lab` : "NLP & CV Lab"; }
    else {
      const r = ["contents", "about", "models"].includes(h) ? h : "";
      page = { "": pageHome, contents: pageContents, about: pageAbout, models: pageModels }[r]();
      markNav(r, 0);
      document.title = { "": "NLP & CV Lab", contents: "Contents · NLP & CV Lab", about: "About · NLP & CV Lab", models: "Models & references · NLP & CV Lab" }[r];
    }
    pageBound.forEach((f) => statusListeners.delete(f)); pageBound.clear();
    app.innerHTML = "";
    if (typeof page === "string") app.innerHTML = page; else app.append(page);
    app.querySelectorAll("[data-dl-callout]").forEach((p) => p.replaceWith(dlCallout()));
    window.scrollTo(0, 0);
  }

  buildShell();
  window.addEventListener("hashchange", route);
  refreshStatus().then(() => { route(); pollTimer = setTimeout(pollLoop, dlActive().length ? 1000 : 5000); });
})();
