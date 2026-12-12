/* Hone site · interaction layer. No dependencies, no build step. */
(() => {
  "use strict";

  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const dpr = () => Math.min(window.devicePixelRatio || 1, 2);

  /* Run fn once when el scrolls into view. */
  function onVisible(el, fn, threshold = 0.25) {
    if (!el) return;
    if (!("IntersectionObserver" in window)) return fn();
    const io = new IntersectionObserver((entries) => {
      entries.forEach((e) => { if (e.isIntersecting) { io.disconnect(); fn(); } });
    }, { threshold });
    io.observe(el);
  }

  /* ════════════════════════════════════════════════════════════
     DATA
     ════════════════════════════════════════════════════════════ */
  const LEAN = "https://github.com/Moissanite-Labs/hone/blob/main/lean/HoneCore/";
  const MODULES = [
    { file: "GaugeInvariance.lean", n: 14, h: "H2", ns: "Gauge" },
    { file: "ContractiveRefinement.lean", n: 11, h: "H3 · H5", ns: "Refinement" },
    { file: "WishartPullback.lean", n: 9, h: "H7", ns: "Wishart" },
    { file: "SphericalQuantization.lean", n: 9, h: "H2 · H6", ns: "Quantization" },
    { file: "Layer2Operators.lean", n: 25, h: "H8 – H14", ns: "Layer2" },
    { file: "BedrockHorizon.lean", n: 35, h: "H15 – H23 · Layer-6 stop", ns: "Bedrock" },
  ];

  // Condensed from docs/PREREGISTRATION.md §3 and Addendum A.5.
  const H = [
    { id: 1, L: 1, name: "Decoupled addressable memory",
      plain: "Stop memorising phone books in the reasoning engine. Keep facts in a lookup table on the side, fetched only when needed, so the part that thinks stays small enough to live in cache.",
      predict: "Moving static facts into sparse memory 𝓜 cuts active core parameters ≥ 2× at matched reasoning accuracy and recall.",
      nul: "Dense-memory null: the same byte budget spent on wider dense MLPs with no sparse addressing.",
      kill: "Loses > 2.0 pp on held-out reasoning or > 3.0 pp on long-tail recall vs the iso-byte dense null.",
      pass: "≥ 2× smaller active core, reasoning within −0.5 pp, ≥ +3 pp recall per byte (p_Holm < 0.05).",
      lean: [] },
    { id: 2, L: 1, name: "Canonical sphere gauge & 0-bpw RoPE key-bias",
      plain: "A weight vector's length is mostly wasted information: only its direction matters for cosine similarity. Pin every length to 1 and low-bit quantisation stops wasting bits on it. Then pull the constant key bias out so it is stored once, not once per token.",
      predict: "Fixing radial gauge on S^(d−1) and splitting R_t(b_k) out of the KV cache eliminates sub-3-bit quantisation collapse.",
      nul: "Un-gauged Euclidean quantisation null: identical bit-width with no norm-fixing or key-bias split.",
      kill: "2.1–2.6 bpw perplexity degrades > 15% over FP16, or fails to beat the un-gauged null by ≥ 20% relative.",
      pass: "2-bit / ternary perplexity within 8% of FP16 and ≥ 25% better than the un-gauged null.",
      lean: ["GaugeInvariance.lean", "SphericalQuantization.lean"] },
    { id: 3, L: 1, name: "Adaptive-depth contractive refinement",
      plain: "Easy questions should take less thinking than hard ones. Apply one shrinking operator over and over, and stop when the answer stops moving. Contraction guarantees it settles; Banach's bound tells you how close you are.",
      predict: "Weight-tied contractive iteration with residual halting beats iso-FLOP fixed-depth networks on loss and algorithmic accuracy per byte.",
      nul: "Fixed-depth loop null: the same weight-tied operator run for a fixed mean step count with no adaptive halting.",
      kill: "Residual non-monotone on > 5% of tokens, or saves < 15% mean FLOPs at matched accuracy.",
      pass: "≥ 20% FLOP reduction at matched accuracy, and halting depth correlates with true difficulty (r ≥ 0.5).",
      lean: ["ContractiveRefinement.lean"] },
    { id: 4, L: 1, name: "Continuous latent refinement buffer",
      plain: "Don't write down a word until you've finished thinking. Let the state settle in continuous space first, then round it to tokens once, instead of committing to a symbol at every step.",
      predict: "K continuous latent steps before emitting tokens beat discrete chain-of-thought at matched FLOPs on multi-step tasks.",
      nul: "Single-step codec null: K = 1 latent step with extra codec width to match FLOPs.",
      kill: "K > 1 fails to beat the single-step null by ≥ +2.0 pp on held-out multi-step benchmarks.",
      pass: "≥ +4 pp over the single-step null and ≥ 25% fewer emitted tokens than discrete CoT.",
      lean: [] },
    { id: 5, L: 1, name: "Failure-boundary MDL objective",
      plain: "Spend more of the learning signal where the model is about to fail, less where it is already right, while keeping the average weight exactly 1 so nothing else in training shifts.",
      predict: "Unit-mean reweighting w = 1 + p − p̄ improves hard-boundary accuracy and cuts commission errors without hurting perplexity.",
      nul: "Flat-CE null (w ≡ 1) and a scrambled-weight null (same weights, randomly permuted).",
      kill: "General perplexity regresses > 1.5%, or hard-boundary gain < +1.5 pp over both nulls.",
      pass: "≥ +3 pp accuracy and ≥ 3 pp commission-error drop over both nulls at ≤ 0.5% PPL cost.",
      lean: ["ContractiveRefinement.lean"] },
    { id: 6, L: 1, name: "Ternary / spherical-Voronoi SRAM arithmetic",
      plain: "If every weight is −1, 0, or +1, multiplication disappears: you just add some inputs and subtract others. Pack them tight, do it with table lookups in the fastest cache, and the CPU stops waiting.",
      predict: "Multiplier-free C11 AVX2/NEON kernels reach ≥ 2.5× CPU tok/s and ≥ 2× lower J/tok vs FP16/INT8 at iso-accuracy.",
      nul: "Naive unpacked ternary null: scalar float multiply with {−1, 0, +1} weights.",
      kill: "< 1.8× wall-clock over INT8, or > 10⁻⁴ divergence from the exact-integer oracle.",
      pass: "Bit-exact oracle agreement, ≥ 2.5× tok/s over INT8, ≥ 2× J/tok reduction on hardware power counters.",
      lean: ["SphericalQuantization.lean"] },
    { id: 7, L: 1, name: "Wishart-pullback orthogonal micro-plasticity",
      plain: "To teach a model something new without breaking what it knows, only nudge it in directions the old skills don't care about. Find those directions from curvature, with a small ridge so the maths never degenerates.",
      predict: "Projecting updates under g_a = JᵀJ + aI enables new-skill adaptation with < 1% forgetting on retained domains.",
      nul: "Un-damped a = 0 null and a random-orthogonal-subspace null of matched rank.",
      kill: "Retains < 95% of base accuracy, or fails to beat both nulls on the target-vs-retention frontier.",
      pass: "≥ 98% retained accuracy with ≥ 90% of unconstrained target gain, beating both nulls.",
      lean: ["WishartPullback.lean"] },

    { id: 8, L: 2, name: "Woodbury fast-weight compilation",
      plain: "Instead of re-reading a long document on every turn, fold it once into a small low-rank correction to the operator. Reading cost stops growing with length, and removing the document restores the base model exactly.",
      predict: "Closed-form rank-r ΔT_doc keeps long-context retrieval at O(1) per-token cost vs O(T) KV streaming, with exact unload.",
      nul: "Naive KV-eviction null: the same byte budget using LRU / heavy-hitter eviction.",
      kill: "Retrieval drops > 5 pp vs matched-byte eviction, or post-unload divergence > 10⁻⁶ in FP32.",
      pass: "≥ +5 pp recall over the eviction null at ≥ 3× lower memory traffic for T ≥ 8192, exactly reversible.",
      lean: ["Layer2Operators.lean"] },
    { id: 9, L: 2, name: "Multigrid coarse-to-fine refinement",
      plain: "Sketch the whole answer roughly, then sharpen detail, the way you'd solve a big puzzle by fixing the corners first. Global constraints propagate in one sweep instead of token by token.",
      predict: "V-cycle refinement cuts global constraint errors and scales O(N) vs O(N²) left-to-right decoding.",
      nul: "Single-scale parallel refinement null: same non-autoregressive step count with no coarse grid.",
      kill: "Fails to beat the single-scale null by ≥ +3 pp, or fails sub-quadratic wall-clock scaling.",
      pass: "≥ +5 pp on global-invariant tasks with measured O(N^(1+δ)), δ < 0.25.",
      lean: ["Layer2Operators.lean"] },
    { id: 10, L: 2, name: "Data-gauge quotient training",
      plain: "x + y and y + x are the same thing. Show the model one canonical version of each equivalence class so a small model doesn't burn capacity memorising surface variations.",
      predict: "Training on canonical representatives Q(x) improves sample efficiency and out-of-distribution structural generalisation.",
      nul: "Data-augmentation null: the same compute spent on random equivalence-preserving augmentations.",
      kill: "Needs > 0.85× the tokens to reach baseline, or loses > 1 pp on raw inputs after wrap-around Q(·).",
      pass: "≥ 25% fewer tokens to target and ≥ +3 pp OOD invariance vs both raw and augmentation nulls.",
      lean: ["Layer2Operators.lean"] },
    { id: 11, L: 2, name: "Fast structured orthogonal operators",
      plain: "A dense d×d matrix has d² numbers. A butterfly or Cayley factorisation reaches the same rotations with about d·log d, and is exactly orthogonal by construction, so it never stretches anything.",
      predict: "O(d log d) butterfly/Cayley/Householder blocks keep accuracy while cutting active weights and bandwidth ≥ 4× (Scale-1).",
      nul: "Unstructured pruned / low-rank null at exactly the same active parameter count.",
      kill: "> 2.5% PPL loss vs iso-FLOP dense core, or underperforms the iso-parameter low-rank null.",
      pass: "Within 1.5% PPL of dense, ≥ 5% better than low-rank null, ≥ 4× less weight DRAM traffic.",
      lean: ["Layer2Operators.lean"] },
    { id: 12, L: 2, name: "Delta-sparse event-driven refinement",
      plain: "In later iterations most of the state has already settled. Only recompute the coordinates that actually moved; settled ones cost nothing.",
      predict: "Propagating only |Δxᵢ| > ε cuts later-iteration MACs ≥ 50% with negligible accuracy loss.",
      nul: "Random coordinate-masking null at identical per-step sparsity.",
      kill: "≥ 50% sparsity costs > 1.0 pp, or fails to beat random masking by ≥ +2.5 pp.",
      pass: "≥ 55% MAC reduction for k ≥ 2 with ≤ 0.3 pp delta and ≥ +3 pp over random masking.",
      lean: ["Layer2Operators.lean"] },
    { id: 13, L: 2, name: "Neuro-algebraic proximal splitting",
      plain: "Alternate between a learned guess and an exact correction: 'now make it type-check.' Because the correction never pushes points apart, the loop still converges.",
      predict: "In-loop projections x_{k+1} = Π_𝒞(T_θ(x_k)) give strict constraint satisfaction and beat post-hoc tool retries.",
      nul: "Post-hoc rejection / tool-retry null with an identical verifier budget applied only after decoding.",
      kill: "Oscillation on > 3% of tasks, or fails to beat the post-hoc null at matched verifier calls.",
      pass: "100% hard-constraint satisfaction on certified suites and ≥ +5 pp pass@1 over the null.",
      lean: ["Layer2Operators.lean"] },
    { id: 14, L: 2, name: "O(1)-memory implicit adjoints & proof-carrying patches",
      plain: "At a fixed point you can get gradients without storing every step, so training memory stops growing with depth. Skills ship as tiny orthogonal patches that carry their own checkable witness.",
      predict: "Implicit adjoints match unrolled BPTT at O(1) depth memory; 4+ orthogonal patches compose with < 1% interference.",
      nul: "Truncated 1-step BPTT null (training) and an uncertified naive patch-sum null (composition).",
      kill: "Trails full BPTT by > 2% PPL at K ≥ 8, or 4 composed patches degrade any retained skill > 2 pp.",
      pass: "Within 0.5% of BPTT at ≥ 4× lower activation memory; ≤ 0.5 pp cross-skill interference.",
      lean: ["Layer2Operators.lean"] },

    { id: 15, L: 3, name: "Dynamic-rank mixed-curvature fibre bundles",
      plain: "Trees fit naturally in hyperbolic space, cycles on spheres, dynamics in symplectic space. Instead of one flat space for everything, allocate dimensions to each geometry as the input demands.",
      predict: "On-demand rank across ℍᵏ × Sᵐ × 𝒮_symp × 𝒟 beats fixed single-curvature cores at matched active rank.",
      nul: "Static equal-split fibre null: fixed rank allocation across all inputs.",
      kill: "> 10% latency overhead, or fails to beat sphere and static-split nulls by ≥ +2.5 pp.",
      pass: "≥ +4 pp on mixed-geometry benchmarks at ≤ 0.75× mean active rank.",
      lean: ["BedrockHorizon.lean"] },
    { id: 16, L: 3, name: "Set-valued multi-modal refinement",
      plain: "When there are several plausible answers, carry all of them and shrink the set, rather than forcing a single guess too early. The set's volume becomes an honest measure of uncertainty.",
      predict: "An m-branch feasible set with negative-curvature splitting cuts silent hallucination and calibrates uncertainty.",
      nul: "Independent multi-seed ensemble null at matched m× compute, no coupling or mode-splitting.",
      kill: "Fails to beat the ensemble on selective-prediction AUROC / ECE, or costs > 1.5× its FLOPs.",
      pass: "≥ +5 pp selective accuracy at 95% coverage with monotone volume contraction on ≥ 95% of trajectories.",
      lean: ["BedrockHorizon.lean"] },
    { id: 17, L: 3, name: "Runtime Pareto-front conditioning",
      plain: "One model, a dial for 'how hard should I try?' Feed in the current price of compute, bits, and risk, and it moves smoothly along the accuracy-vs-energy curve instead of shipping five separate models.",
      predict: "One checkpoint conditioned on (β_compute, β_bits, β_risk) matches dedicated per-budget models with monotone response.",
      nul: "Post-hoc thresholding null: one unconditioned checkpoint sweeping only the halting τ.",
      kill: "Non-monotone resource inversion on > 5% of price pairs, or trails dedicated checkpoints > 1.5 pp hypervolume.",
      pass: "≥ +3% hypervolume over the null, within 0.5 pp of dedicated models at 1/5 storage.",
      lean: ["BedrockHorizon.lean"] },
    { id: 18, L: 3, name: "Closed-loop active experimental refinement",
      plain: "When unsure, run the test that best splits the remaining hypotheses in half. Twenty well-chosen yes/no questions can find one item in a million.",
      predict: "Information-gain probes shrink ambiguity in O(log 1/ε) queries vs passive inference on under-specified debugging.",
      nul: "Random-probe null: the same number of verifier calls chosen uniformly from legal probes.",
      kill: "Needs > 0.75× as many probes as random, or fails sub-linear probe scaling.",
      pass: "≥ 2.5× fewer queries than random to reach 95% resolution, fitting O(log 1/ε).",
      lean: ["BedrockHorizon.lean"] },
    { id: 19, L: 3, name: "Thermodynamics-native analog / digital split",
      plain: "Rotations are gentle and forgiving, so run them on cheap noisy analog or photonic hardware. Keep crisp digital logic only for the exact constraint step, where noise isn't allowed.",
      predict: "Unitary T_θ under realistic 4–6 bit analog noise with digital Π_𝒞 keeps accuracy and cuts mixing energy ≥ 5×.",
      nul: "All-analog unprojected null: analog T_θ with no crisp digital projection.",
      kill: "5-bit analog noise costs > 2 pp even with digital Π_𝒞, or DAC/ADC overhead erases > 70% of the energy gain.",
      pass: "Within 1 pp of all-digital at ≤ 5-bit ENOB, ≥ +10 pp constraint satisfaction over the null, net ≥ 5× energy.",
      lean: ["BedrockHorizon.lean"] },

    { id: 20, L: 4, name: "Stall-triggered reflexive basis discovery",
      plain: "If the loop stops making progress, the problem may simply be posed in an awkward coordinate system. Try a small, bounded set of rotations or relabellings, then resume.",
      predict: "Bounded Levin search over basis folds φ, triggered when contraction stalls, recovers convergence on rotated/permuted OOD problems.",
      nul: "Random-restart null: the same extra compute spent on random Gaussian restarts.",
      kill: "Unsticks < 30% of stalled OOD instances, or fails to beat random restarts at matched compute.",
      pass: "Unsticks ≥ 50% within budget B, ≥ +8 pp over restarts, zero regression on non-stalled inputs.",
      lean: ["BedrockHorizon.lean"] },
    { id: 21, L: 4, name: "Decision-quotient / Blackwell-sufficient compression",
      plain: "Keep only what could change the decision. If two inputs lead to the same best action, there's no reason to tell them apart, so throw that difference away at the door.",
      predict: "Filtering inputs to decision-sufficient statistics S(X) cuts input bandwidth and FLOPs ≥ 3× with zero decision loss.",
      nul: "Reconstruction-autoencoder null at matched bit-rate, trained for reconstruction instead of decisions.",
      kill: "Decision accuracy drops > 1 pp vs raw input, or fails to beat the reconstruction null by ≥ +3 pp.",
      pass: "≥ 3× lower sensory bit-rate at ≤ 0.3 pp risk delta, ≥ +5 pp over the reconstruction null.",
      lean: ["BedrockHorizon.lean"] },
    { id: 22, L: 4, name: "Dyadic co-evolving concept codebooks",
      plain: "Let the vocabulary grow with your codebase: add a new macro only when the bits it saves exceed the bits it costs to define, and always be able to expand it back exactly.",
      predict: "MDL-gated codebook induction (C_dict < m·Δ_bits) cuts token length and latency ≥ 25% on evolving repos, losslessly.",
      nul: "Frequency-only merge null: top-frequency n-gram merges with no MDL gate or roundtrip check.",
      kill: "A single lossless-roundtrip failure (zero tolerance), or < 15% sequence-length cut.",
      pass: "100% exact roundtrip, ≥ 25% length and latency drop, ≥ +2 pp over the frequency-only null.",
      lean: ["BedrockHorizon.lean"] },

    { id: 23, L: 5, name: "Landauer-optimal reversible refinement",
      plain: "Physics only charges you for forgetting. Reversible mixing forgets nothing, so it can in principle cost zero energy. Measure efficiency in joules per bit of uncertainty actually collapsed.",
      predict: "Separating reversible mixing (0 erased bits) from dissipative collapse cuts J / bit-collapsed ≥ 2× (simulated) and ≥ 10× (projected).",
      nul: "Uncontrolled irreversible damping null: matched accuracy using dissipative contractions at every step.",
      kill: "Reversible architecture costs > 1.5 pp accuracy, or cuts erased bits per solved task < 3×.",
      pass: "≥ 5× fewer erased bits per solved task and ≥ 2× lower energy per collapsed bit.",
      lean: ["BedrockHorizon.lean"] },
  ];
  const LAYER_NAMES = { 1: "Layer 1 · Structural shift", 2: "Layer 2 · Asymptotic ceiling", 3: "Layer 3 · Horizon", 4: "Layer 4 · Reflexive", 5: "Layer 5 · Physical bedrock" };

  /* ════════════════════════════════════════════════════════════
     HERO · particles contracting onto a fixed point
     ════════════════════════════════════════════════════════════ */
  function hero() {
    const cv = $("#hero-canvas");
    if (!cv) return;
    const ctx = cv.getContext("2d");
    let W = 0, H_ = 0, cx = 0, cy = 0, R = 0, running = true, t = 0, last = 0;
    const P = [];
    const flashes = [];
    const N = window.innerWidth < 700 ? 70 : 150;

    function size() {
      const r = dpr();
      W = cv.clientWidth; H_ = cv.clientHeight;
      cv.width = Math.round(W * r); cv.height = Math.round(H_ * r);
      ctx.setTransform(r, 0, 0, r, 0, 0);
      const narrow = W < 900;
      cx = narrow ? W * 0.5 : W * 0.7;
      cy = narrow ? H_ * 0.2 : H_ * 0.48;
      R = Math.min(W, H_) * (narrow ? 0.36 : 0.34);
    }
    function spawn(p, far = true) {
      const a = Math.random() * Math.PI * 2;
      const d = far ? R * (1.1 + Math.random() * 1.6) : R * (0.2 + Math.random() * 2.4);
      p.x = cx + Math.cos(a) * d; p.y = cy + Math.sin(a) * d * 0.8;
      p.lam = 0.25 + Math.random() * 0.55;              // contraction rate
      p.om = (Math.random() < 0.5 ? -1 : 1) * (0.5 + Math.random() * 1.1); // rotation
      p.hue = Math.random() < 0.78 ? 0 : 1;
      p.px = p.x; p.py = p.y;
    }
    for (let i = 0; i < N; i++) { const p = {}; spawn(p, false); P.push(p); }

    function sphere(time) {
      ctx.save();
      ctx.translate(cx, cy);
      ctx.lineWidth = 1;
      // longitude ellipses (rotating)
      for (let i = 0; i < 7; i++) {
        const ph = time * 0.15 + (i / 7) * Math.PI;
        const rx = Math.abs(Math.cos(ph)) * R;
        ctx.strokeStyle = `rgba(94,242,255,${0.05 + 0.06 * Math.abs(Math.sin(ph))})`;
        ctx.beginPath(); ctx.ellipse(0, 0, Math.max(rx, 0.5), R, 0, 0, Math.PI * 2); ctx.stroke();
      }
      // latitudes
      for (let j = -3; j <= 3; j++) {
        const y = (j / 4) * R, rr = Math.sqrt(Math.max(R * R - y * y, 0));
        ctx.strokeStyle = "rgba(155,123,255,0.07)";
        ctx.beginPath(); ctx.ellipse(0, y, rr, rr * 0.18, 0, 0, Math.PI * 2); ctx.stroke();
      }
      // Banach balls
      for (let k = 1; k <= 4; k++) {
        const rr = R * Math.pow(0.55, k) * (1 + 0.04 * Math.sin(time * 2 + k));
        ctx.strokeStyle = `rgba(94,242,255,${0.1 + k * 0.05})`;
        ctx.setLineDash([2, 6]);
        ctx.beginPath(); ctx.arc(0, 0, rr, 0, Math.PI * 2); ctx.stroke();
      }
      ctx.setLineDash([]);
      // core
      const g = ctx.createRadialGradient(0, 0, 0, 0, 0, 26);
      g.addColorStop(0, "rgba(94,242,255,0.9)"); g.addColorStop(0.3, "rgba(94,242,255,0.25)"); g.addColorStop(1, "rgba(94,242,255,0)");
      ctx.fillStyle = g; ctx.beginPath(); ctx.arc(0, 0, 26, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#e9fdff"; ctx.beginPath(); ctx.arc(0, 0, 2.6, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "rgba(165,177,200,0.7)"; ctx.font = "12px JetBrains Mono, monospace";
      if (W >= 900) ctx.fillText("x*", 10, -10);
      ctx.restore();
    }

    function frame(now) {
      if (!running) return;
      const dt = Math.min((now - last) / 1000 || 0.016, 0.05); last = now; t += dt;
      // fade previous frame (keeps transparency for the page grid)
      ctx.globalCompositeOperation = "destination-out";
      ctx.fillStyle = "rgba(0,0,0,0.16)";
      ctx.fillRect(0, 0, W, H_);
      ctx.globalCompositeOperation = "source-over";

      // erase sphere area fully each frame so wireframe doesn't smear
      ctx.save(); ctx.globalCompositeOperation = "destination-out";
      ctx.beginPath(); ctx.arc(cx, cy, R + 2, 0, Math.PI * 2); ctx.fillStyle = "rgba(0,0,0,0.35)"; ctx.fill(); ctx.restore();
      sphere(t);

      ctx.lineCap = "round";
      for (const p of P) {
        const vx = p.x - cx, vy = p.y - cy;
        const s = Math.exp(-p.lam * dt), a = p.om * dt, c = Math.cos(a), sn = Math.sin(a);
        p.px = p.x; p.py = p.y;
        p.x = cx + s * (c * vx - sn * vy);
        p.y = cy + s * (sn * vx + c * vy);
        const d = Math.hypot(p.x - cx, p.y - cy);
        const near = Math.max(0, 1 - d / (R * 1.6));
        ctx.strokeStyle = p.hue ? `rgba(155,123,255,${0.25 + near * 0.6})` : `rgba(94,242,255,${0.2 + near * 0.7})`;
        ctx.lineWidth = 1 + near * 1.2;
        ctx.beginPath(); ctx.moveTo(p.px, p.py); ctx.lineTo(p.x, p.y); ctx.stroke();
        if (d < 5) { flashes.push({ x: p.x, y: p.y, r: 2, a: 0.9 }); spawn(p); }
      }
      for (let i = flashes.length - 1; i >= 0; i--) {
        const f = flashes[i];
        f.r += 60 * dt; f.a -= 1.4 * dt;
        if (f.a <= 0) { flashes.splice(i, 1); continue; }
        ctx.strokeStyle = `rgba(77,255,176,${f.a})`; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.arc(f.x, f.y, f.r, 0, Math.PI * 2); ctx.stroke();
      }
      requestAnimationFrame(frame);
    }

    size();
    window.addEventListener("resize", () => { size(); ctx.clearRect(0, 0, W, H_); });
    if (reduceMotion) {
      // single static frame
      sphere(0.6);
      return;
    }
    if ("IntersectionObserver" in window) {
      new IntersectionObserver(([e]) => {
        const vis = e.isIntersecting;
        if (vis && !running) { running = true; last = performance.now(); requestAnimationFrame(frame); }
        else if (!vis) running = false;
      }).observe(cv);
    }
    requestAnimationFrame((n) => { last = n; frame(n); });
  }

  /* ════════════════════════════════════════════════════════════
     COUNTERS · REVEAL · NAV
     ════════════════════════════════════════════════════════════ */
  function counters() {
    $$(".count").forEach((el) => {
      const to = +el.dataset.to;
      if (reduceMotion) { el.textContent = to; return; }
      const t0 = performance.now(), dur = 1400 + to * 6;
      const step = (n) => {
        const k = Math.min((n - t0) / dur, 1), e = 1 - Math.pow(1 - k, 3);
        el.textContent = Math.round(to * e);
        if (k < 1) requestAnimationFrame(step);
      };
      setTimeout(() => requestAnimationFrame(step), 350);
    });
  }

  function reveal() {
    const els = $$(".section-head, .split, .arch, .lab, .layer-tabs, .hyp-wrap, .bedrock, .walls .wall, .proofs-grid, .code-card, .repro, .timeline .tl, .principles .pr, .cta");
    els.forEach((el) => el.classList.add("reveal"));
    if (!("IntersectionObserver" in window) || reduceMotion) { els.forEach((el) => el.classList.add("is-in")); return; }
    const io = new IntersectionObserver((entries) => {
      entries.forEach((e) => {
        if (!e.isIntersecting) return;
        const sib = e.target.parentElement ? $$(":scope > .reveal", e.target.parentElement) : [];
        const i = Math.max(0, sib.indexOf(e.target));
        e.target.style.transitionDelay = `${Math.min(i, 5) * 70}ms`;
        e.target.classList.add("is-in");
        io.unobserve(e.target);
      });
    }, { threshold: 0.12, rootMargin: "0px 0px -40px 0px" });
    els.forEach((el) => io.observe(el));
  }

  function navSpy() {
    const links = $$(".nav-links a");
    const map = new Map(links.map((a) => [a.getAttribute("href").slice(1), a]));
    if (!("IntersectionObserver" in window)) return;
    const io = new IntersectionObserver((entries) => {
      entries.forEach((e) => {
        if (!e.isIntersecting) return;
        links.forEach((a) => a.classList.remove("is-active"));
        const a = map.get(e.target.id); if (a) a.classList.add("is-active");
      });
    }, { rootMargin: "-45% 0px -50% 0px" });
    map.forEach((_, id) => { const s = document.getElementById(id); if (s) io.observe(s); });
  }

  /* ════════════════════════════════════════════════════════════
     ARCHITECTURE tooltips
     ════════════════════════════════════════════════════════════ */
  function arch() {
    const tip = $("#arch-tip");
    const nodes = $$(".arch-svg .node");
    const show = (n) => {
      nodes.forEach((m) => m.classList.toggle("is-on", m === n));
      const raw = n.dataset.tip || "";
      const m = raw.match(/^((?:H\d+\s*·\s*)*H\d+)\s*·\s*(.*)$/);
      tip.innerHTML = m ? `<b>${m[1]}</b>${m[2]}` : raw;
    };
    nodes.forEach((n) => {
      n.setAttribute("tabindex", "0");
      n.setAttribute("role", "button");
      n.addEventListener("mouseenter", () => show(n));
      n.addEventListener("focus", () => show(n));
      n.addEventListener("click", () => show(n));
    });
  }

  /* ════════════════════════════════════════════════════════════
     CONTRACTION LAB
     x_{k+1} = x* + L · R(θ) · (x_k − x*)
     halt when ‖x_k − x_{k−1}‖ / ‖x_{k−1}‖ < τ
     ════════════════════════════════════════════════════════════ */
  function lab() {
    const iL = $("#i-L"), iT = $("#i-tau"), iTh = $("#i-th");
    const oL = $("#o-L"), oT = $("#o-tau"), oTh = $("#o-th");
    const cTraj = $("#lab-traj"), cRes = $("#lab-res");
    if (!cTraj) return;
    const xs = { x: 2.2, y: 1.0 };  // fixed point (away from origin so relative residual is meaningful)
    let x0 = null, anim = 0, shown = 0, seq = null;

    const reseed = () => {
      const a = Math.random() * Math.PI * 2;
      x0 = { x: xs.x + Math.cos(a) * 1.05, y: xs.y + Math.sin(a) * 1.05 };
    };
    reseed();

    const fill = (inp) => {
      const p = ((inp.value - inp.min) / (inp.max - inp.min)) * 100;
      inp.style.setProperty("--p", p + "%");
    };
    const fmtE = (v) => {
      if (!isFinite(v)) return "–";
      if (v === 0) return "0";
      const e = Math.floor(Math.log10(v)), m = v / Math.pow(10, e);
      return `${m.toFixed(2)}e${e}`;
    };

    function compute() {
      const L = +iL.value, tau = Math.pow(10, -iT.value), th = (+iTh.value * Math.PI) / 180;
      const c = Math.cos(th), s = Math.sin(th);
      const pts = [x0];
      const res = [];
      let K = -1;
      for (let k = 1; k <= 240; k++) {
        const p = pts[k - 1], vx = p.x - xs.x, vy = p.y - xs.y;
        const q = { x: xs.x + L * (c * vx - s * vy), y: xs.y + L * (s * vx + c * vy) };
        pts.push(q);
        const step = Math.hypot(q.x - p.x, q.y - p.y);
        const rel = step / (Math.hypot(p.x, p.y) + 1e-12);
        res.push({ step, rel });
        if (rel < tau) { K = k; break; }
      }
      if (K < 0) K = pts.length - 1;
      const last = res[K - 1];
      const err = Math.hypot(pts[K].x - xs.x, pts[K].y - xs.y);
      const bound = (L / (1 - L)) * last.step;
      return { L, tau, th, pts, res, K, err, bound, step: last.step };
    }

    function sizeCanvas(cv) {
      const r = dpr(), w = cv.clientWidth, h = cv.clientHeight;
      if (cv.width !== Math.round(w * r) || cv.height !== Math.round(h * r)) { cv.width = Math.round(w * r); cv.height = Math.round(h * r); }
      const ctx = cv.getContext("2d"); ctx.setTransform(r, 0, 0, r, 0, 0);
      return { ctx, w, h };
    }

    function drawTraj(S, n) {
      const { ctx, w, h } = sizeCanvas(cTraj);
      ctx.clearRect(0, 0, w, h);
      const sc = Math.min(w, h) / 2.4, ox = w / 2, oy = h / 2;
      const X = (p) => ox + (p.x - xs.x) * sc, Y = (p) => oy - (p.y - xs.y) * sc;
      // grid
      ctx.strokeStyle = "rgba(120,170,255,0.08)"; ctx.lineWidth = 1;
      for (let g = -1.2; g <= 1.21; g += 0.4) {
        ctx.beginPath(); ctx.moveTo(ox + g * sc, 0); ctx.lineTo(ox + g * sc, h); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(0, oy + g * sc); ctx.lineTo(w, oy + g * sc); ctx.stroke();
      }
      // Banach ball around the halt point: error certified to be inside this radius
      if (n >= S.K) {
        const pK = S.pts[S.K];
        ctx.fillStyle = "rgba(255,181,71,0.07)"; ctx.strokeStyle = "rgba(255,181,71,0.7)"; ctx.setLineDash([4, 4]);
        ctx.beginPath(); ctx.arc(X(pK), Y(pK), Math.max(S.bound * sc, 3), 0, Math.PI * 2); ctx.fill(); ctx.stroke(); ctx.setLineDash([]);
      }
      // path
      const m = Math.min(n, S.pts.length - 1);
      for (let k = 1; k <= m; k++) {
        const a = S.pts[k - 1], b = S.pts[k], f = k / (S.K + 1);
        ctx.strokeStyle = `rgba(${Math.round(94 + 61 * f)},${Math.round(242 - 119 * f)},255,${0.9 - f * 0.3})`;
        ctx.lineWidth = 1.6;
        ctx.beginPath(); ctx.moveTo(X(a), Y(a)); ctx.lineTo(X(b), Y(b)); ctx.stroke();
      }
      for (let k = 0; k <= m; k++) {
        const p = S.pts[k];
        ctx.fillStyle = k === 0 ? "#ffffff" : "rgba(94,242,255,0.9)";
        ctx.beginPath(); ctx.arc(X(p), Y(p), k === 0 ? 4 : 2.2, 0, Math.PI * 2); ctx.fill();
      }
      // fixed point
      ctx.strokeStyle = "#4dffb0"; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(ox - 7, oy); ctx.lineTo(ox + 7, oy); ctx.moveTo(ox, oy - 7); ctx.lineTo(ox, oy + 7); ctx.stroke();
      ctx.font = "12px JetBrains Mono, monospace"; ctx.fillStyle = "#4dffb0"; ctx.fillText("x*", ox + 9, oy - 9);
      ctx.fillStyle = "#ffffff"; ctx.fillText("x₀", X(S.pts[0]) + 8, Y(S.pts[0]) - 8);
      if (n >= S.K) { ctx.fillStyle = "#ffb547"; ctx.fillText(`halt · k=${S.K}`, 12, h - 14); }
    }

    function drawRes(S, n) {
      const { ctx, w, h } = sizeCanvas(cRes);
      ctx.clearRect(0, 0, w, h);
      const pad = { l: 44, r: 12, t: 14, b: 28 };
      const lo = -6, hi = 0.5;
      const kMax = Math.max(S.K + 2, 12);
      const X = (k) => pad.l + ((k - 1) / (kMax - 1)) * (w - pad.l - pad.r);
      const Y = (v) => pad.t + ((hi - Math.max(lo, Math.min(hi, Math.log10(v)))) / (hi - lo)) * (h - pad.t - pad.b);
      ctx.font = "11px JetBrains Mono, monospace";
      for (let e = 0; e >= lo; e--) {
        const y = Y(Math.pow(10, e));
        ctx.strokeStyle = "rgba(120,170,255,0.08)"; ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
        ctx.fillStyle = "rgba(108,122,153,0.9)"; ctx.fillText(`1e${e}`, 4, y + 4);
      }
      ctx.fillText("step k →", w - pad.r - 60, h - 8);
      // τ line
      const yt = Y(S.tau);
      ctx.strokeStyle = "#ffb547"; ctx.setLineDash([5, 5]); ctx.beginPath(); ctx.moveTo(pad.l, yt); ctx.lineTo(w - pad.r, yt); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = "#ffb547"; ctx.fillText("τ", pad.l + 4, yt - 6);
      // bars
      const m = Math.min(n, S.res.length);
      const bw = Math.max(2, ((w - pad.l - pad.r) / kMax) * 0.6);
      for (let k = 1; k <= m; k++) {
        const r = S.res[k - 1].rel, y = Y(r), base = h - pad.b;
        const halted = k === S.K;
        ctx.fillStyle = halted ? "#4dffb0" : `rgba(94,242,255,${0.35 + 0.5 * (k / (S.K + 1))})`;
        ctx.fillRect(X(k) - bw / 2, y, bw, base - y);
      }
      if (n >= S.K) {
        ctx.fillStyle = "#4dffb0"; ctx.textAlign = "right"; ctx.fillText(`halted · K = ${S.K}`, w - pad.r, pad.t + 4); ctx.textAlign = "left";
      }
    }

    function readout(S) {
      $("#r-K").textContent = S.K;
      $("#r-step").textContent = fmtE(S.step);
      $("#r-bound").textContent = fmtE(S.bound);
      $("#r-err").textContent = fmtE(S.err);
      const ok = S.err <= S.bound * (1 + 1e-9);
      const v = $("#r-verdict");
      const tight = S.bound > 0 ? S.err / S.bound : 1;
      v.textContent = ok ? `bound holds · ${(tight * 100).toFixed(0)}% tight` : "bound violated";
      v.style.color = ok ? "" : "var(--red)";
    }

    function update(animate = true) {
      oL.textContent = (+iL.value).toFixed(2);
      oT.textContent = `1e-${(+iT.value).toFixed(2).replace(/\.?0+$/, "")}`;
      oTh.textContent = `${iTh.value}°`;
      [iL, iT, iTh].forEach(fill);
      seq = compute();
      readout(seq);
      cancelAnimationFrame(anim);
      if (!animate || reduceMotion) { shown = seq.K; drawTraj(seq, shown); drawRes(seq, shown); return; }
      shown = 0;
      const per = Math.max(10, Math.min(60, 900 / seq.K));
      let t0 = performance.now();
      const tick = (now) => {
        if (now - t0 >= per) { shown++; t0 = now; }
        drawTraj(seq, shown); drawRes(seq, shown);
        if (shown < seq.K) anim = requestAnimationFrame(tick);
      };
      anim = requestAnimationFrame(tick);
    }

    let deb;
    const live = () => { clearTimeout(deb); update(false); deb = setTimeout(() => update(true), 260); };
    [iL, iT, iTh].forEach((i) => i.addEventListener("input", live));
    $("#lab-reseed").addEventListener("click", () => { reseed(); update(true); });
    window.addEventListener("resize", () => seq && (drawTraj(seq, shown), drawRes(seq, shown)));
    update(false);
    onVisible(cTraj, () => update(true), 0.4);
  }

  /* ════════════════════════════════════════════════════════════
     HYPOTHESES explorer
     ════════════════════════════════════════════════════════════ */
  function hypotheses() {
    const grid = $("#hyp-grid"), det = $("#hyp-detail");
    if (!grid) return;
    grid.innerHTML = H.map((h) => `
      <button class="hyp" type="button" data-id="${h.id}" data-layer="${h.L}" aria-pressed="false">
        <span class="hyp-id">H${h.id}<small>L${h.L}</small></span>
        <span class="hyp-name">${h.name}</span>
        <span class="hyp-bar"></span>
      </button>`).join("");

    const select = (id) => {
      const h = H.find((x) => x.id === id);
      $$(".hyp", grid).forEach((b) => { const on = +b.dataset.id === id; b.classList.toggle("is-on", on); b.setAttribute("aria-pressed", on); });
      const lean = h.lean.length
        ? h.lean.map((f) => `<a href="${LEAN}${f}" target="_blank" rel="noopener">${f}</a>`).join(" ")
        : `<span>No dedicated Lean module: this one is decided by experiment.</span>`;
      det.innerHTML = `
        <div class="hd-top"><span class="hd-id">H${h.id}</span><span class="tag">${LAYER_NAMES[h.L]}</span></div>
        <h3>${h.name}</h3>
        <p class="hd-plain">${h.plain}</p>
        <div class="hd-row"><h5>Prediction</h5><p>${h.predict}</p></div>
        <div class="hd-row"><h5>Null control</h5><p>${h.nul}</p></div>
        <div class="hd-row kill"><h5>Kill gate</h5><p>${h.kill}</p></div>
        <div class="hd-row pass"><h5>Promotion</h5><p>${h.pass}</p></div>
        <div class="hd-lean"><span class="mono">lean ›</span> ${lean}</div>`;
    };

    grid.addEventListener("click", (e) => {
      const b = e.target.closest(".hyp"); if (!b) return;
      select(+b.dataset.id);
      if (window.innerWidth <= 1080) det.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "nearest" });
    });

    $$(".layer-tabs .tab").forEach((tab) => tab.addEventListener("click", () => {
      $$(".layer-tabs .tab").forEach((t) => { t.classList.toggle("is-active", t === tab); t.setAttribute("aria-selected", t === tab); });
      const L = tab.dataset.layer;
      let first = null;
      $$(".hyp", grid).forEach((b) => {
        const show = L === "all" || b.dataset.layer === L;
        b.classList.toggle("is-hidden", !show);
        if (show && !first) first = +b.dataset.id;
      });
      if (first) select(first);
    }));

    select(3);
  }

  /* ════════════════════════════════════════════════════════════
     BEDROCK yield bars
     ════════════════════════════════════════════════════════════ */
  function bedrock() {
    const el = $("#yield");
    if (!el) return;
    const rows = [
      { n: 7, name: "Structural", v: "Build now", c: "var(--cyan)", vc: "tag-cyan" },
      { n: 7, name: "Asymptotic", v: "Build now", c: "#7fb5ff", vc: "tag-cyan" },
      { n: 5, name: "Horizon", v: "Horizon", c: "var(--violet)", vc: "tag-violet" },
      { n: 3, name: "Reflexive", v: "Horizon", c: "#d17bff", vc: "tag-violet" },
      { n: 1, name: "Physical", v: "Floor", c: "var(--amber)", vc: "tag-amber" },
      { n: 0, name: "Metaphysics", v: "Stop", c: "var(--red)", vc: "tag-red" },
    ];
    el.innerHTML = rows.map((r, i) => `
      <div class="ycol${r.n === 0 ? " zero" : ""}">
        <div class="ybar-wrap"><div class="ybar" style="--c:${r.c}" data-h="${(r.n / 7) * 100}"><b>${r.n}</b></div></div>
        <div class="ylab"><span class="mono">LAYER ${i + 1}</span><strong>${r.name}</strong><span class="verdict tag ${r.vc}">${r.v}</span></div>
      </div>`).join("");
    const go = () => $$(".ybar", el).forEach((b, i) => setTimeout(() => { b.style.height = `${Math.max(+b.dataset.h, 0.8)}%`; }, reduceMotion ? 0 : i * 140));
    onVisible(el, go, 0.3);
  }

  /* ════════════════════════════════════════════════════════════
     PROOFS · modules + streaming axiom audit
     ════════════════════════════════════════════════════════════ */
  function proofs() {
    const list = $("#mod-list");
    const names = window.HONE_THEOREMS || [];
    if (list) {
      list.innerHTML = MODULES.map((m) => `
        <li class="mod">
          <div class="mod-top"><a href="${LEAN}${m.file}" target="_blank" rel="noopener">${m.file}</a><span>${m.n}</span></div>
          <div class="mod-h">${m.h}</div>
          <div class="mod-bar"><i data-w="${(m.n / 35) * 100}"></i></div>
        </li>`).join("");
      onVisible(list, () => $$(".mod-bar i", list).forEach((b, i) => setTimeout(() => { b.style.width = b.dataset.w + "%"; }, reduceMotion ? 0 : i * 120)));
    }

    const term = $("#term"), cnt = $("#term-count"), prog = $("#term-progress");
    if (!term || !names.length) return;
    const total = names.length;
    const line = (n) => `\n<span class="t-name">'${n}'</span> <span class="t-ok">does not depend on any axioms</span>`;
    const done = () => {
      term.insertAdjacentHTML("beforeend", `\n\n<span class="t-pass">PASS:</span> ${total}/${total} HoneCore theorems verified with literally [] axioms.\n<span class="t-prompt">$</span> <span class="caret">▍</span>`);
      term.scrollTop = term.scrollHeight;
    };
    const run = () => {
      if (reduceMotion) {
        term.insertAdjacentHTML("beforeend", names.map(line).join(""));
        cnt.textContent = total; prog.style.width = "100%"; done(); return;
      }
      let i = 0;
      const tick = () => {
        const burst = i < 8 ? 1 : 2;
        for (let b = 0; b < burst && i < total; b++, i++) term.insertAdjacentHTML("beforeend", line(names[i]));
        term.scrollTop = term.scrollHeight;
        cnt.textContent = i; prog.style.width = `${(i / total) * 100}%`;
        if (i < total) setTimeout(tick, i < 8 ? 120 : 34); else done();
      };
      setTimeout(tick, 400);
    };
    onVisible(term, run, 0.35);
  }

  function copyButtons() {
    $$(".copy").forEach((b) => b.addEventListener("click", async () => {
      try { await navigator.clipboard.writeText(b.dataset.copy); b.textContent = "Copied ✓"; }
      catch { b.textContent = "Select & copy"; }
      setTimeout(() => (b.textContent = "Copy"), 1600);
    }));
  }

  hero();
  counters();
  reveal();
  navSpy();
  arch();
  lab();
  hypotheses();
  bedrock();
  proofs();
  copyButtons();
})();
