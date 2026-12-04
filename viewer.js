// Step-through viewer for the EgoLifeQA case shown in the paper figure (content abridged as in the paper).
(function () {
  const IMG = (window.TV_IMG || "assets/frames/");
  const steps = [
    {
      title: "Turn 1", scope: "7 days", rows: ["day"],
      path: "<b>7 days</b> of memory",
      code: '<span class="c"># which records mention "blueberry"?</span>\nfor k in ["asr", "caption_30s", ...]:\n    hits = [r for r in <span class="k-ctx">context</span>[k] if "blueberry" in r["text"]]',
      out: "asr: 2 of 37804 · caption_30s: 2 of 4025",
      side: "hits",
    },
    {
      title: "Turns 2–3", scope: "100 s", rows: ["day", "m10", "m3", "s30"],
      path: "7 days → <b>DAY 5, 16:00–16:10</b> → three 30 s captions",
      code: '<span class="c"># print the 30 s captions around the hit</span>\nfor r in <span class="k-ctx">context</span>["caption_30s"]:\n    if 403660 &lt;= r["t0"] &lt;= 403760: print(r)',
      out: "403682.0 403710.0 … I’m at the blueberry area …",
      side: "caps",
    },
    {
      title: "Turn 4", scope: "55 s", rows: ["day", "m10", "m3", "s30", "fr"],
      path: "three 30 s captions → <b>one <code>see</code> call on three frame windows</b>",
      code: '<span class="c"># who took the box? see three windows</span>\nres = <span class="k-see">see</span>([(403685, 403700, q1), (403700, 403720, q2),\n           (403720, 403740, q3)])',
      out: "W1 … no blueberry · W2 … is C. Lucia · W3 … a durian",
      side: "frames",
    },
    {
      title: "Turn 5", scope: "recheck", rows: ["day", "m10", "m3", "s30", "fr"],
      path: "W2 → <b>recheck</b>",
      code: '<span class="k-see">see</span>([(403690, 403725, question)])   <span class="c"># recheck</span>',
      out: null,
      side: "frames",
    },
    {
      title: "Turn 6", scope: "answer", rows: ["day", "m10", "m3", "s30", "fr"],
      path: "<b>answer</b>",
      code: '<span class="k-ans">answer</span>["content"] = "C"',
      out: null,
      side: "answer",
    },
  ];

  function cells(list, cls) { return list.map(([t, c]) => `<i class="${c || ""}">${t}</i>`).join(""); }

  function render(root) {
    root.innerHTML = `
      <div class="tv-top">
        <div class="tv-q"><b>Question</b><span class="tv-qt">at DAY5 18:40</span><br>Who bought the blueberries?
          <span class="tv-opts">&nbsp;A. Tasha &nbsp;B. Me &nbsp;C. Lucia &nbsp;D. Alice</span></div>
        <div class="tv-ctrl">
          <button data-d="-1" aria-label="Previous turn">◀</button>
          <input type="range" min="0" max="${steps.length - 1}" value="0" aria-label="Turn">
          <button data-d="1" aria-label="Next turn">▶</button>
          <span class="tv-step"></span>
        </div>
      </div>
      <div class="tv-tl">
        <div class="tv-row" data-r="day"><span>1 h</span><div class="tv-cells">${cells([["DAY 1"],["DAY 2"],["DAY 3"],["DAY 4"],["DAY 5"],["DAY 6","dim"],["DAY 7","dim"]])}<div class="tv-qmark" style="left:${(4.62/7*100).toFixed(1)}%"></div></div></div>
        <div class="tv-row" data-r="m10"><span>10 min</span><div class="tv-cells">${cells(["16:00","16:10","16:20","16:30","16:40","16:50"].map(t=>[t]))}</div></div>
        <div class="tv-row" data-r="m3"><span>3 min</span><div class="tv-cells">${cells(["16:00","16:03","16:06","16:09"].map(t=>[t]))}</div></div>
        <div class="tv-row" data-r="s30"><span>30 s</span><div class="tv-cells">${cells(Array.from({length:11},(_,i)=>["", i>=4&&i<=6?"hit":""]))}</div></div>
        <div class="tv-row" data-r="fr"><span>frames</span><div class="tv-cells">${cells([["W1","w"],["W2","w on"],["W3","w"],["not viewed","nv"]])}</div></div>
        <div class="tv-path"></div>
      </div>
      <div class="tv-body">
        <div class="tv-code">
          <div class="tv-title"><span class="tv-st"></span><em class="tv-sc"></em></div>
          <pre class="code"></pre>
          <pre class="out"></pre>
        </div>
        <div class="tv-side"></div>
      </div>`;
    const range = root.querySelector("input");
    const prev = root.querySelector('[data-d="-1"]');
    const next = root.querySelector('[data-d="1"]');
    let i = 0;
    function side(kind, s) {
      if (kind === "hits") return `<div class="tv-title"><span>Python REPL</span><em>memory: 7.1 M chars</em></div>
        <div class="tv-legend"><b style="background:var(--v-ctx)">context</b><b style="background:var(--v-see)">ask</b><b style="background:var(--v-see)">see</b><b style="background:var(--v-ans)">answer</b></div>
        <p class="tv-note">The Root writes code; it reads only the printed output, not the 7.1 M-character memory.</p>`;
      if (kind === "caps") return `<div class="tv-title"><span>30 s captions</span></div><div class="tv-caps">
        <article><code>caption_30s</code> 16:08:02<br>… I’m at the blueberry area and see blueberries for 9.9 yuan. Lucia says, “One of them,” …</article>
        <article><code>caption_30s</code> 16:08:30<br>I pick up a box of blueberries … I watch her take a box of blueberries.</article></div>`;
      if (kind === "frames") return `<div class="tv-title"><span>Submodel</span><em>Qwen3-VL-8B · frozen</em></div><div class="tv-frames">
        ${[["W1","16:08:05","no blueberries"],["W2","16:08:20","Lucia takes a box"],["W3","16:08:40","only a durian"]].map(([w,t,c])=>
          `<figure class="${w==="W2"?"on":""}"><div class="tv-wl">${w} ${t}</div><img src="${IMG}${w}a.png" alt="${w} frame"><img src="${IMG}${w}b.png" alt="${w} frame"><figcaption>${c}</figcaption></figure>`).join("")}</div>
        ${s.out ? "" : '<p class="tv-note">Output omitted, as in the paper figure.</p>'}`;
      return `<div class="tv-title"><span>Answer</span></div><div class="tv-answer">C <span>✓</span></div>
        <p class="tv-note">Root input in the last turn: 10.8 K tokens.</p>`;
    }
    function go(n) {
      i = Math.max(0, Math.min(steps.length - 1, n));
      const s = steps[i];
      range.value = i; prev.disabled = i === 0; next.disabled = i === steps.length - 1;
      root.querySelector(".tv-step").textContent = `${i + 1} / ${steps.length}`;
      root.querySelectorAll(".tv-row").forEach(r => r.classList.toggle("off", !s.rows.includes(r.dataset.r)));
      root.querySelector(".tv-path").innerHTML = s.path;
      root.querySelector(".tv-st").textContent = s.title;
      root.querySelector(".tv-sc").textContent = s.scope;
      root.querySelector("pre.code").innerHTML = s.code;
      const o = root.querySelector("pre.out");
      o.style.display = s.out ? "" : "none"; o.textContent = s.out || "";
      root.querySelector(".tv-side").innerHTML = side(s.side, s);
    }
    prev.onclick = () => go(i - 1);
    next.onclick = () => go(i + 1);
    range.oninput = () => go(+range.value);
    root.tabIndex = 0;
    root.addEventListener("keydown", e => { if (e.key === "ArrowLeft") go(i - 1); if (e.key === "ArrowRight") go(i + 1); });
    const start = +(root.dataset.start || 0);
    go(start);
  }
  document.querySelectorAll(".tv").forEach(render);
})();
