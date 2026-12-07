// "About the reviews" on a game's page: who wrote them, how long they are, how
// long people had played, and when they were written. Data from data.js
// (`about`, written by export-site from review_stats). game.html calls
// aboutHtml(game) and this file adds the hover labels.
(function () {
  const esc = s => String(s).replace(/[&<>"']/g, c =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  const num = n => n.toLocaleString("en");
  const pc = x => x >= 0.1 || x === 0 ? `${Math.round(100 * x)}%` : `${(100 * x).toFixed(1)}%`;
  const hrs = h => h === null || h === undefined ? "–" : h >= 10 ? `${Math.round(h)} h` : `${h} h`;
  const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const monthName = key => { const [y, m] = key.split("-"); return `${MONTHS[m - 1]} ${y}`; };

  const tile = (v, k, s) => `<div class="tile-stat"><div class="v">${v}</div><div class="k">${k}</div>${s ? `<div class="s">${s}</div>` : ""}</div>`;

  // One bar per bucket; the tallest bar fills the chart.
  function bars(items, value, tip, gap) {
    const max = Math.max(...items.map(value), 1e-9);
    return `<div class="bars" style="gap:${gap}px">${items.map(it =>
      `<span class="b" tabindex="0" data-tip="${esc(tip(it))}" aria-label="${esc(tip(it))}"><i style="height:${(100 * value(it) / max).toFixed(1)}%"></i></span>`).join("")}</div>`;
  }

  function monthsChart(months) {
    if (months.length < 2) return "";
    const gap = months.length > 60 ? 1 : 2;
    const busiest = months.reduce((a, b) => (b.reviews > a.reviews ? b : a));
    const tip = m => `${monthName(m.month)}: ${num(m.reviews)} reviews` +
      (m.recommended === null ? "" : `, ${pc(m.recommended)} recommend it`);
    // A year label under each January (and the first month), spaced out.
    const step = months.length > 72 ? 2 : 1;
    let shown = 0;
    const labels = months.map((m, i) => {
      if (i !== 0 && !m.month.endsWith("-01")) return "";
      if (i !== 0 && shown++ % step) return "";
      if (i !== 0 && i < 6) return "";
      if (i === 0) return `<span style="left:0;transform:none">${monthName(m.month)}</span>`;
      return `<span style="left:${((i + 0.5) / months.length * 100).toFixed(2)}%">${m.month.slice(0, 4)}</span>`;
    }).join("");
    return `<div class="chart wide">
      <h3>Reviews over time</h3>
      <p class="chart-sub">English reviews written each month. Hover a bar for its month.</p>
      ${bars(months, m => m.reviews, tip, gap)}
      <div class="time-axis" aria-hidden="true">${labels}</div>
      <p class="fact">The busiest month was <b>${monthName(busiest.month)}</b>, with <b>${num(busiest.reviews)}</b> reviews.</p>
    </div>`;
  }

  function wordsChart(w) {
    return `<div class="chart">
      <h3>How long reviews are</h3>
      <p class="chart-sub">Words per review. Half are ${w.median} words or shorter; the average is ${Math.round(w.mean)}.</p>
      ${bars(w.buckets, b => b.share, b => `${b.label} words: ${pc(b.share)} of reviews`, 2)}
      <div class="axis">${w.buckets.map(b => `<span>${b.label}<small>${pc(b.share)}</small></span>`).join("")}</div>
    </div>`;
  }

  function hoursChart(h) {
    const tip = b => `${b.label}: ${pc(b.share)} of reviews` +
      (b.recommended === null ? "" : `, ${pc(b.recommended)} recommend it`);
    const split = h.median_recommending !== null && h.median_not_recommending !== null
      ? `<p class="fact">Players who recommend it had played <b>${hrs(h.median_recommending)}</b> (median); those who don't, <b>${hrs(h.median_not_recommending)}</b>.</p>`
      : "";
    return `<div class="chart">
      <h3>Hours played when reviewing</h3>
      <p class="chart-sub">Half had played ${hrs(h.median_at_review)} or less. The % under each group: how many of them recommend it.</p>
      ${bars(h.buckets, b => b.share, tip, 2)}
      <div class="axis">${h.buckets.map(b => `<span>${b.label}<small>${b.recommended === null ? "–" : pc(b.recommended)}</small></span>`).join("")}</div>
      ${split}
    </div>`;
  }

  window.aboutHtml = function (g) {
    const a = g.about;
    if (!a) return "";
    const tiles = [
      tile(num(a.reviews), "English reviews", "with real text"),
      tile(`${a.words.median}`, "words per review (median)", `half have ${a.words.median} or fewer; the average, ${Math.round(a.words.mean)}, is pulled up by a few long ones`),
      tile(hrs(a.hours.median_at_review), "played when reviewing (median)", `and ${hrs(a.hours.median_now)} in total by our last download`),
      tile(pc(a.bought_on_steam), "bought it on Steam", "the rest used a key or got it free"),
      tile(pc(a.refunded), "refunded it", "and still left a review"),
      a.recent && a.recent.reviews >= 50
        ? tile(pc(a.recent.recommended), "recommend it lately", `last ${Math.round(a.recent.days / 30)} months, ${num(a.recent.reviews)} reviews; ${pc(g.recommended)} of all time`)
        : tile("–", "recommend it lately", "too few reviews in the last 3 months"),
    ];
    if (a.early_access > 0) tiles.push(tile(pc(a.early_access), "written in early access", ""));
    return `<section class="about">
      <h2 class="section-title">About the reviews</h2>
      <p class="section-sub">Who wrote them and how: the same ${num(a.reviews)} reviews the aspects come from.</p>
      <div class="tiles">${tiles.join("")}</div>
      <div class="charts">${monthsChart(a.months)}${wordsChart(a.words)}${hoursChart(a.hours)}</div>
    </section>`;
  };

  // One floating label for every bar, on hover or keyboard focus.
  const tipEl = document.createElement("div");
  tipEl.className = "tip";
  document.addEventListener("DOMContentLoaded", () => document.body.appendChild(tipEl));
  const show = (el, x, y) => {
    tipEl.textContent = el.dataset.tip;
    tipEl.style.display = "block";
    const w = tipEl.offsetWidth;
    tipEl.style.left = `${Math.min(Math.max(8, x - w / 2), innerWidth - w - 8)}px`;
    tipEl.style.top = `${y - tipEl.offsetHeight - 12}px`;
  };
  document.addEventListener("mousemove", e => {
    const el = e.target.closest && e.target.closest("[data-tip]");
    if (el) show(el, e.clientX, e.clientY); else tipEl.style.display = "none";
  });
  document.addEventListener("focusin", e => {
    const el = e.target.closest && e.target.closest("[data-tip]");
    if (!el) { tipEl.style.display = "none"; return; }
    const r = el.getBoundingClientRect();
    show(el, r.left + r.width / 2, r.top);
  });
})();
