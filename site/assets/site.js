/* Hone · The Cave Expedition, Part 2. Vanilla JS, no dependencies.
   Text lives in index.html; this file only reads it back and draws.
   Sections: settings, scroll, reveal, hero, constellation, lens, loop. */
(function () {
  "use strict";
  var d = document, root = d.documentElement, NS = "http://www.w3.org/2000/svg";
  var $ = function (s, el) { return (el || d).querySelector(s); };
  var $$ = function (s, el) { return Array.prototype.slice.call((el || d).querySelectorAll(s)); };
  function el(tag, attrs, parent) {
    var n = d.createElementNS(NS, tag);
    for (var k in attrs) if (Object.prototype.hasOwnProperty.call(attrs, k)) n.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(n);
    return n;
  }
  function store(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* private mode */ } }
  function motionOn() { return root.getAttribute("data-motion") !== "off"; }
  var HUES = ["var(--t1)", "var(--t2)", "var(--t3)", "var(--t4)", "var(--t5)", "var(--t6)", "var(--t7)"];

  /* ---------- settings ---------- */
  var themeBtn = $("#theme-tog"), motionBtn = $("#motion-tog");
  function isDark() {
    var t = root.getAttribute("data-theme");
    if (t) return t === "dark";
    return !!(window.matchMedia && matchMedia("(prefers-color-scheme: dark)").matches);
  }
  function paintToggles() {
    var dark = isDark();
    themeBtn.textContent = dark ? "Parchment" : "Obsidian";
    themeBtn.setAttribute("aria-label", dark ? "Switch to the parchment (light) theme" : "Switch to the obsidian (dark) theme");
    var on = motionOn();
    motionBtn.setAttribute("aria-pressed", on ? "true" : "false");
    motionBtn.textContent = on ? "Motion on" : "Motion off";
  }
  themeBtn.addEventListener("click", function () {
    var next = isDark() ? "light" : "dark";
    root.setAttribute("data-theme", next); store("hone-theme", next); paintToggles();
  });
  motionBtn.addEventListener("click", function () {
    var next = motionOn() ? "off" : "on";
    root.setAttribute("data-motion", next); store("hone-motion", next); paintToggles();
    if (next === "off") { stopLoop(); $$(".rv").forEach(function (n) { n.classList.add("in"); }); }
  });
  paintToggles();

  /* ---------- scroll progress + section spy ---------- */
  var bar = $(".progress"), navLinks = $$(".nav a"), ticking = false;
  var sections = navLinks.map(function (a) { return d.getElementById(a.getAttribute("href").slice(1)); });
  function onScroll() {
    ticking = false;
    var h = d.documentElement.scrollHeight - innerHeight;
    bar.style.transform = "scaleX(" + (h > 0 ? Math.min(1, scrollY / h) : 0) + ")";
    var cur = -1;
    sections.forEach(function (s, i) { if (s && s.getBoundingClientRect().top < innerHeight * 0.35) cur = i; });
    navLinks.forEach(function (a, i) { if (i === cur) a.setAttribute("aria-current", "true"); else a.removeAttribute("aria-current"); });
  }
  addEventListener("scroll", function () { if (!ticking) { ticking = true; requestAnimationFrame(onScroll); } }, { passive: true });
  onScroll();

  /* ---------- reveal ---------- */
  var rvs = $$(".rv");
  if ("IntersectionObserver" in window && motionOn()) {
    var io = new IntersectionObserver(function (es) {
      es.forEach(function (e) { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } });
    }, { rootMargin: "0px 0px -8% 0px", threshold: 0.06 });
    rvs.forEach(function (n) { io.observe(n); });
  } else rvs.forEach(function (n) { n.classList.add("in"); });

  /* ---------- hero: seven wandering threads, one prism, seven ordered rays ---------- */
  (function hero() {
    var gin = $("#hero-in"), gout = $("#hero-out");
    if (!gin) return;
    var A = [280, 120], L = [188, 345], R = [372, 345];
    function onFace(P, Q, s) { return [P[0] + (Q[0] - P[0]) * s, P[1] + (Q[1] - P[1]) * s]; }
    for (var i = 0; i < 7; i++) {
      var entry = onFace(A, L, 0.47 + i * 0.012), exit = onFace(A, R, 0.22 + i * 0.1);
      var y0 = 40 + i * 70, amp = 26 + (i % 3) * 14, fr = 1.2 + ((i * 37) % 7) / 4, ph = i * 1.7;
      var pts = [];
      for (var k = 0; k <= 48; k++) {
        var t = k / 48, x = entry[0] * t;
        var wander = y0 + amp * Math.sin(fr * t * Math.PI * 2 + ph) * (1 - t) + 10 * Math.sin(t * 13 + i) * (1 - t);
        var w = Math.pow(t, 2.1), y = wander * (1 - w) + entry[1] * w;
        pts.push((k ? "L" : "M") + x.toFixed(1) + " " + y.toFixed(1));
      }
      el("path", { d: pts.join(" "), "class": "ray ray-in", style: "stroke:" + HUES[i] + ";animation-delay:" + (-i * 0.4) + "s" }, gin);
      el("path", { d: "M" + entry[0].toFixed(1) + " " + entry[1].toFixed(1) + " L" + exit[0].toFixed(1) + " " + exit[1].toFixed(1), "class": "ray", style: "stroke:" + HUES[i] + ";stroke-width:1;opacity:.5" }, gout);
      var ty = 120 + i * 46;
      el("path", { d: "M" + exit[0].toFixed(1) + " " + exit[1].toFixed(1) + " C" + (exit[0] + 60) + " " + exit[1].toFixed(1) + " " + 470 + " " + ty + " 556 " + ty, "class": "ray ray-out", style: "stroke:" + HUES[i] }, gout);
      el("circle", { cx: 556, cy: ty, r: 3.5, style: "fill:" + HUES[i] }, gout);
    }
  })();

  /* ---------- constellation ---------- */
  var PILLARS = [
    { name: "Structure", desc: "State what is already known before learning anything: symmetries, curvature, boundaries.", y0: 60, y1: 196 },
    { name: "Economy", desc: "Spend only where it pays: short exact procedures, effort reserved for surprise, bytes that stay local.", y0: 216, y1: 352 },
    { name: "Evidence", desc: "Every claim answerable to a certificate, a matched null or a surviving adversary. Every route ends here.", y0: 372, y1: 508 }
  ];
  var SPOT_PILLAR = [0, 1, 0, 0, 1, 1, 2];
  var threads = $$(".thread[data-i]").map(function (a) {
    return { i: +a.dataset.i, short: a.dataset.short, title: $("h3", a).textContent, inv: $(".inv", a).textContent };
  });
  var spots = $$(".card").map(function (c) {
    var link = $(".future a", c);
    var label = link ? link.textContent.split("·")[0].trim() : "";
    return { i: +c.dataset.i, short: c.dataset.short, title: $(".past h3", c).textContent, sees: $(".future p", c).textContent, h: label, href: link ? link.href : "#" };
  });
  var svg = $("#const-svg"), chipsBox = $("#const-chips"), detail = $("#const-detail");
  var sel = null; /* {kind:"thread"|"pillar", i} */
  if (svg && threads.length === 7 && spots.length === 7) {
    var ROW = function (i) { return 80 + i * 66; };
    var PA = [350, 150], PL = [282, 410], PR = [418, 410];
    var face = function (P, Q, s) { return [P[0] + (Q[0] - P[0]) * s, P[1] + (Q[1] - P[1]) * s]; };
    var gRoutes = el("g", {}, svg), gNodes = el("g", {}, svg);
    [["Threads", 96], ["The question", 350], ["Blind spots", 625], ["Hone", 827]].forEach(function (c) {
      el("text", { x: c[1], y: 34, "text-anchor": "middle", "class": "col" }, svg).textContent = c[0];
    });
    var routes = [];
    for (var i = 0; i < 7; i++) {
      var y = ROW(i), pin = face(PA, PL, 0.5 + i * 0.022), pout = face(PA, PR, 0.24 + i * 0.1);
      var p = PILLARS[SPOT_PILLAR[i]], members = SPOT_PILLAR.filter(function (v, j) { return v === SPOT_PILLAR[i] && j <= i; }).length;
      var count = SPOT_PILLAR.filter(function (v) { return v === SPOT_PILLAR[i]; }).length;
      var py = SPOT_PILLAR[i] === 2 ? 482 : p.y0 + (p.y1 - p.y0) * members / (count + 1);
      var dpath = "M176 " + y +
        " C250 " + y + " " + (pin[0] - 60) + " " + pin[1] + " " + pin[0] + " " + pin[1] +
        " L" + pout[0] + " " + pout[1] +
        " C" + (pout[0] + 70) + " " + pout[1] + " 470 " + y + " 540 " + y +
        " M710 " + y + " C740 " + y + " 740 " + py + " 770 " + py;
      var r = el("path", { d: dpath, "class": "route", style: "stroke:" + HUES[i], "data-i": i }, gRoutes);
      routes.push(r);
      if (SPOT_PILLAR[i] !== 2) {
        var ey = 388 + i * 11;
        routes.push(el("path", { d: "M710 " + y + " C745 " + y + " 735 " + ey + " 770 " + ey, "class": "route sec", style: "stroke:" + HUES[i], "data-i": i, "data-p": 2 }, gRoutes));
      }
    }
    el("polygon", { points: PA.join(",") + " " + PR.join(",") + " " + PL.join(","), "class": "prism" }, gNodes);
    el("text", { x: 350, y: 440, "text-anchor": "middle", "class": "prism-lbl" }, gNodes).textContent = "looking back from 2040";

    function pill(x, y, w, label, i, kind, aria) {
      var g = el("g", { "class": "node", tabindex: 0, role: "button", "data-i": i, "data-kind": kind, "aria-label": aria }, gNodes);
      el("rect", { x: x, y: y - 15, width: w, height: 30, rx: 15, style: "fill:var(--bg-2);stroke:" + HUES[i] + ";stroke-width:1.4" }, g);
      el("circle", { cx: x + 15, cy: y, r: 4.5, style: "fill:" + HUES[i] }, g);
      el("text", { x: x + 28, y: y + 4.5, "class": "lbl" }, g).textContent = label;
      return g;
    }
    threads.forEach(function (t) { pill(16, ROW(t.i), 160, t.short, t.i, "thread", "Thread " + (t.i + 1) + ": " + t.title); });
    spots.forEach(function (s) { pill(540, ROW(s.i), 170, s.short, s.i, "spot", "Blind spot " + (s.i + 1) + ": " + s.title); });
    PILLARS.forEach(function (p, k) {
      var g = el("g", { "class": "node pillar", tabindex: 0, role: "button", "data-p": k, "aria-label": "Hone commitment: " + p.name }, gNodes);
      el("rect", { x: 770, y: p.y0, width: 114, height: p.y1 - p.y0, rx: 6 }, g);
      el("text", { x: 827, y: (p.y0 + p.y1) / 2 + 5, "text-anchor": "middle" }, g).textContent = p.name;
    });

    threads.forEach(function (t) {
      var b = d.createElement("button");
      b.type = "button"; b.className = "chip"; b.style.setProperty("--c", HUES[t.i]);
      b.setAttribute("aria-pressed", "false"); b.dataset.i = t.i;
      b.innerHTML = "<i></i>";
      b.appendChild(d.createTextNode(t.short));
      b.addEventListener("click", function () { choose(sel && sel.kind === "thread" && sel.i === t.i ? null : { kind: "thread", i: t.i }); });
      chipsBox.appendChild(b);
    });

    var esc = function (s) { return String(s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); };
    var routeOn = function (r, s) {
      if (!s) return false;
      if (s.kind === "thread") return +r.dataset.i === s.i;
      return r.dataset.p !== undefined ? +r.dataset.p === s.i : SPOT_PILLAR[+r.dataset.i] === s.i;
    };
    var choose = function (next) {
      sel = next;
      svg.classList.toggle("has-sel", !!sel);
      routes.forEach(function (r) { r.classList.toggle("on", routeOn(r, sel)); });
      $$(".node", svg).forEach(function (n) {
        var on = false;
        if (sel && sel.kind === "thread") on = n.dataset.p !== undefined ? (+n.dataset.p === SPOT_PILLAR[sel.i] || +n.dataset.p === 2) : +n.dataset.i === sel.i;
        if (sel && sel.kind === "pillar") on = n.dataset.p !== undefined ? +n.dataset.p === sel.i : (SPOT_PILLAR[+n.dataset.i] === sel.i || sel.i === 2);
        n.classList.toggle("on", on);
      });
      $$(".chip", chipsBox).forEach(function (c) { c.setAttribute("aria-pressed", sel && sel.kind === "thread" && +c.dataset.i === sel.i ? "true" : "false"); });
      if (!sel) { detail.innerHTML = '<p class="empty">Pick a thread above, or a node in the graph, to trace it. Arrow keys move between threads once one is selected; Escape clears.</p>'; return; }
      if (sel.kind === "thread") {
        var t = threads[sel.i], s = spots[sel.i], p = PILLARS[SPOT_PILLAR[sel.i]];
        detail.innerHTML =
          '<div><div class="step" style="color:' + HUES[sel.i] + '">Thread 0' + (sel.i + 1) + '</div><p class="val big">' + esc(t.title) + '</p></div>' +
          '<div><div class="step">Residue</div><p class="val"><em>' + esc(t.inv) + '</em></p></div>' +
          '<div class="arrow">↓ through the question</div>' +
          '<div><div class="step">Blind spot ' + (sel.i + 1) + '</div><p class="val big">' + esc(s.title) + '</p></div>' +
          '<div><div class="step">2040 sees</div><p class="val">' + esc(s.sees) + '</p></div>' +
          '<div><div class="step">Hone commitment</div><p class="val"><strong>' + esc(p.name) + '.</strong> ' + esc(p.desc) + '</p></div>' +
          '<a href="' + esc(s.href) + '">' + esc(s.h) + ' in the preregistration →</a>';
      } else {
        var P = PILLARS[sel.i], list = spots.filter(function (s) { return sel.i === 2 || SPOT_PILLAR[s.i] === sel.i; });
        detail.innerHTML =
          '<div><div class="step">Hone commitment</div><p class="val big">' + esc(P.name) + '</p></div>' +
          '<p class="val">' + esc(P.desc) + '</p>' +
          '<div><div class="step">Fed by</div>' + list.map(function (s) {
            return '<p class="val" style="margin-top:6px"><span style="color:' + HUES[s.i] + '">●</span> ' + esc(s.title) + '</p>';
          }).join("") + '</div>';
      }
    };
    $$(".node", svg).forEach(function (n) {
      var act = function () {
        if (n.dataset.p !== undefined) { var k = +n.dataset.p; choose(sel && sel.kind === "pillar" && sel.i === k ? null : { kind: "pillar", i: k }); }
        else { var i = +n.dataset.i; choose(sel && sel.kind === "thread" && sel.i === i ? null : { kind: "thread", i: i }); }
      };
      n.addEventListener("click", act);
      n.addEventListener("keydown", function (e) { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); act(); } });
      n.addEventListener("mouseenter", function () {
        if (sel || !matchMedia("(hover: hover)").matches) return;
        var s = n.dataset.p !== undefined ? { kind: "pillar", i: +n.dataset.p } : { kind: "thread", i: +n.dataset.i };
        svg.classList.add("has-sel");
        routes.forEach(function (r) { r.classList.toggle("on", routeOn(r, s)); });
      });
      n.addEventListener("mouseleave", function () { if (!sel) { svg.classList.remove("has-sel"); routes.forEach(function (r) { r.classList.remove("on"); }); } });
    });
    $("#const").addEventListener("keydown", function (e) {
      if (e.key === "Escape" && sel) { choose(null); return; }
      if (!sel || sel.kind !== "thread") return;
      var dir = (e.key === "ArrowDown" || e.key === "ArrowRight") ? 1 : (e.key === "ArrowUp" || e.key === "ArrowLeft") ? -1 : 0;
      if (dir) { e.preventDefault(); choose({ kind: "thread", i: (sel.i + dir + 7) % 7 }); }
    });
  }

  /* ---------- lens explorer ---------- */
  var lensEl = $("#lens"), cards = $$(".card"), bPast = $("#lens-past"), bFut = $("#lens-future");
  var flipTimers = [];
  function clearFlipTimers() {
    flipTimers.forEach(function (id) { clearTimeout(id); });
    flipTimers = [];
  }
  function syncCard(c) {
    var f = c.classList.contains("flipped");
    var showing = $(f ? ".future" : ".past", c), hidden = $(f ? ".past" : ".future", c);
    var focusedInHidden = !!(d.activeElement && hidden.contains(d.activeElement));
    showing.removeAttribute("aria-hidden");
    $$("a,button", showing).forEach(function (n) { n.removeAttribute("tabindex"); });
    if (focusedInHidden) {
      var target = $(".flip", showing) || $("a,button", showing);
      if (target) target.focus({ preventScroll: true });
    }
    $$("a,button", hidden).forEach(function (n) { n.setAttribute("tabindex", "-1"); });
    hidden.setAttribute("aria-hidden", "true");
  }
  function syncSeg() {
    var n = cards.filter(function (c) { return c.classList.contains("flipped"); }).length;
    bPast.setAttribute("aria-pressed", n === 0 ? "true" : "false");
    bFut.setAttribute("aria-pressed", n === cards.length ? "true" : "false");
  }
  function setAll(fut) {
    clearFlipTimers();
    cards.forEach(function (c, k) {
      var go = function () { c.classList.toggle("flipped", fut); syncCard(c); };
      var hasFocus = !!(d.activeElement && c.contains(d.activeElement));
      if (motionOn() && !hasFocus) flipTimers.push(setTimeout(go, k * 70));
      else go();
    });
    bPast.setAttribute("aria-pressed", fut ? "false" : "true");
    bFut.setAttribute("aria-pressed", fut ? "true" : "false");
  }
  cards.forEach(function (c) {
    syncCard(c);
    $$(".flip", c).forEach(function (b) {
      b.addEventListener("click", function (e) {
        e.stopPropagation();
        clearFlipTimers();
        c.classList.toggle("flipped"); syncCard(c); syncSeg();
      });
    });
  });
  if (bPast) { bPast.addEventListener("click", function () { setAll(false); }); bFut.addEventListener("click", function () { setAll(true); }); }
  if (lensEl) {
    lensEl.addEventListener("keydown", function (e) {
      if ((e.key === "f" || e.key === "F") && !e.metaKey && !e.ctrlKey && !e.altKey) {
        var active = d.activeElement;
        if (!active || /input|textarea|select/i.test(active.tagName) || active.isContentEditable) return;
        if (!active.closest || !active.closest("#lens-past, #lens-future, .card")) return;
        e.preventDefault();
        setAll(bFut.getAttribute("aria-pressed") !== "true");
      }
    });
  }

  /* ---------- meta-pattern loop: Part 1 against Part 2 ---------- */
  var STAGES = [
    { name: "Excavate",
      p1: "Raw session transcripts across spectral bounds, lattice elasticity, gravity, open quantum systems, eight-dimensional packing and fractals, mapped into eleven portals and nine seams between live repositories.",
      p2: "Seven threads: symmetry and quotients, the House of Wisdom's craft, curvature, constraint against surface, iteration, memory movement and proof, each chased for its own sake.",
      re: "Both began without a target. In each, the threads that later mattered were followed for their own sake first." },
    { name: "Distil",
      p1: "The same step seen in eight places: remove a block of variables and work with what remains.",
      p2: "Seven residues, one per thread, each a sentence that stays true once the field's vocabulary is gone.",
      re: "Both reduced their material to bare operators, and in both the reduction exposed resemblances that then had to be tested rather than trusted." },
    { name: "Invert",
      p1: "Procedural rather than temporal. A first pass that graded drafts as finished closed with nothing; the second asked of each broken draft what the strongest sound claim nearby would be.",
      p2: "Temporal and explicit: from a future of compact refinement machines on everyone's own devices, what will look obviously wrong about today?",
      re: "Part 1 inverted the procedure, Part 2 inverted time. In each, the inversion supplied a criterion the material could not supply for itself." },
    { name: "Pre-register",
      p1: "A nine-gate protocol and a permanent ledger with failed audits kept, then an outside check that cut the eight-way claim down to one exact congruence.",
      p2: "The seven blind spots motivated Layer 1's registered hypotheses (H1 to H7) with matched nulls and machine-checked algebraic identities for 21 of the 23 hypotheses, written down before results. Then the same Why? turned recursively on our own fresh assumptions across Layers 2 to 5 (H8 to H23), stopping at Layer 6 where further peeling collides with four cited physical and mathematical walls.",
      re: "Part 1 was checked after its synthesis and corrected in public. Part 2 moved the check to before the first result, and pointed part of it at itself." }
  ];
  var loopSvg = $("#loop-svg"), tabs = $("#stage-tabs"), cur = 0, timer = null, playBtn = $("#loop-play");
  if (loopSvg && tabs) {
    var C = 120, RAD = 82, pos = [[C, C - RAD], [C + RAD, C], [C, C + RAD], [C - RAD, C]];
    el("circle", { cx: C, cy: C, r: RAD, "class": "ln" }, loopSvg);
    var arcs = [];
    for (var a = 0; a < 4; a++) {
      var P0 = pos[(a + 3) % 4], P1 = pos[a];
      arcs.push(el("path", { d: "M" + P0[0] + " " + P0[1] + " A" + RAD + " " + RAD + " 0 0 1 " + P1[0] + " " + P1[1], "class": "arc" }, loopSvg));
    }
    var defs = el("defs", {}, loopSvg), mk = el("marker", { id: "ah", viewBox: "0 0 10 10", refX: 5, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto-start-reverse" }, defs);
    el("path", { d: "M0 0 L10 5 L0 10 z", style: "fill:var(--line-2)" }, mk);
    [[45], [135], [225], [315]].forEach(function (deg) {
      var r = deg[0] * Math.PI / 180, x = C + RAD * Math.sin(r), y = C - RAD * Math.cos(r);
      var tx = Math.cos(r), ty = Math.sin(r);
      el("path", { d: "M" + (x - tx * 2).toFixed(1) + " " + (y - ty * 2).toFixed(1) + " L" + (x + tx * 2).toFixed(1) + " " + (y + ty * 2).toFixed(1), stroke: "none", fill: "none", "marker-end": "url(#ah)" }, loopSvg);
    });
    el("text", { x: C, y: C - 4, "class": "ctr" }, loopSvg).textContent = "the loop,";
    el("text", { x: C, y: C + 14, "class": "ctr" }, loopSvg).textContent = "twice";
    var stNodes = pos.map(function (p, k) {
      var g = el("g", { "class": "st", "data-k": k }, loopSvg);
      el("circle", { cx: p[0], cy: p[1], r: 22 }, g);
      el("text", { x: p[0], y: p[1] }, g).textContent = String(k + 1);
      g.addEventListener("click", function () { stopLoop(); show(k, true); });
      return g;
    });
    var tabBtns = STAGES.map(function (s, k) {
      var b = d.createElement("button");
      b.type = "button"; b.setAttribute("role", "tab"); b.id = "stab-" + k;
      b.innerHTML = "<span>0" + (k + 1) + "</span>" + s.name;
      b.addEventListener("click", function () { stopLoop(); show(k, true); });
      b.addEventListener("keydown", function (e) {
        var dir = (e.key === "ArrowDown" || e.key === "ArrowRight") ? 1 : (e.key === "ArrowUp" || e.key === "ArrowLeft") ? -1 : 0;
        if (dir) { e.preventDefault(); stopLoop(); show((k + dir + 4) % 4, true); tabBtns[cur].focus(); }
      });
      tabs.appendChild(b);
      return b;
    });
    var t1 = $("#cmp-title-1"), t2 = $("#cmp-title-2"), p1 = $("#cmp-p1"), p2 = $("#cmp-p2"), re = $("#cmp-recur");
    var show = function (k) {
      cur = k;
      tabBtns.forEach(function (b, j) { b.setAttribute("aria-selected", j === k ? "true" : "false"); b.tabIndex = j === k ? 0 : -1; });
      stNodes.forEach(function (g, j) { g.classList.toggle("on", j === k); });
      arcs.forEach(function (a, j) { a.classList.toggle("on", j === k); });
      var s = STAGES[k];
      t1.textContent = t2.textContent = (k + 1) + " · " + s.name;
      p1.textContent = s.p1; p2.textContent = s.p2;
      re.innerHTML = "<b>Recurrence</b>"; re.appendChild(d.createTextNode(s.re));
    };
    show(0);
    playBtn.addEventListener("click", function () {
      if (timer) { stopLoop(); return; }
      playBtn.textContent = "Pause";
      show((cur + 1) % 4);
      timer = setInterval(function () { show((cur + 1) % 4); }, 3400);
    });
  }
  function stopLoop() { if (timer) { clearInterval(timer); timer = null; } if (playBtn) playBtn.textContent = "Play the loop"; }

  /* ---------- why? cascade: expand or collapse the open strata ---------- */
  var strataBtn = $("#strata-toggle");
  if (strataBtn) {
    var layers = $$("#strata .layer:not(.sealed)");
    var paintStrata = function () {
      var allOpen = layers.every(function (l) { return l.open; });
      strataBtn.textContent = allOpen ? "Collapse all" : "Expand all";
    };
    strataBtn.addEventListener("click", function () {
      var open = !layers.every(function (l) { return l.open; });
      layers.forEach(function (l) { l.open = open; });
      paintStrata();
    });
    layers.forEach(function (l) { l.addEventListener("toggle", paintStrata); });
    paintStrata();
  }
})();
