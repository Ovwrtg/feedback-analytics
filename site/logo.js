// Prismatic's logo (D23, version A): a triangle cut into eight slices, one per
// big aspect in its colour, in rainbow order, next to "prismatic" in lower case.
// Fills every <a class="logo">. Try variants with ?logo=line or ?logo=word.
(function () {
  const RAINBOW = ["#c0392b", "#d35400", "#d4a017", "#27ae60", "#16a085", "#3a7bd5", "#8e44ad", "#c2417f"];
  const xs = [6, 17, 28, 39, 50, 61, 72, 83, 94];
  const slices = RAINBOW.map((c, i) =>
    `<polygon points="50,6 ${xs[i]},94 ${xs[i + 1]},94" fill="${c}"></polygon>`).join("");
  const mark = `<svg class="mark" viewBox="0 0 100 100" aria-hidden="true">${slices}</svg>`;
  const line = `<span class="line" aria-hidden="true">${RAINBOW.map(c => `<i style="background:${c}"></i>`).join("")}</span>`;
  const variant = new URLSearchParams(location.search).get("logo") || "mark";
  const word = `<span class="word">prismatic</span>`;
  const html = {
    mark: `<span class="lockup">${mark}${word}</span>`,
    line: `<span class="stack"><span class="lockup">${mark}${word}</span>${line}</span>`,
    word: `<span class="stack">${word}${line}</span>`,
  }[variant] || "";
  document.querySelectorAll("a.logo").forEach(a => {
    a.innerHTML = html;
    a.setAttribute("aria-label", "Prismatic, home");
    if (variant !== "mark") a.href = `index.html?logo=${variant}`;
  });
})();
