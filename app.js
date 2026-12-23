/* ==========================================================================
   Continuous Optimization for p-adic Models — Unified Interactive Site
   Shared top bar across Home and Walkthrough (Intro, Point & Disk,
   Regression, Quillian), with KaTeX math rendering and expanding 3-adic
   Berkovich trees.
   ========================================================================== */

(function () {
  'use strict';

  const TABS = ['home', 'intro', 'point', 'regression', 'quillian'];

  const WALKTHROUGH_STEPS = [
    { id: 'intro', title: 'Intro' },
    { id: 'point', title: 'Point & Disk', file: 'traces/point_disk.json' },
    { id: 'regression', title: 'Regression', file: 'traces/regression.json' },
    { id: 'quillian', title: 'Quillian', file: 'traces/quillian.json' },
  ];

  const POINT_PRESET_COPY = {
    salmon_tuna_stop: {
      label: '3-adic: salmon (14) → tuna (23), stop at vertex',
      meta: 'p = 3 · Gradient descent · step size 0.075',
      caption: 'Starts at $\\theta_0 = \\zeta_{14, 1/81}$, climbs through $r = 1/27$ to the branching vertex $r = 1/9$ (stopping at the vertex), pivots to digit $2$, and descends to $y = 23$.',
    },
    salmon_tuna_cross: {
      label: '3-adic: salmon (14) → tuna (23), cross vertex',
      meta: 'p = 3 · Gradient descent · step size 0.075',
      caption: 'Same endpoints, continuing past intermediate upward vertices when the upward slope remains steepest.',
    },
    salmon_plant_far: {
      label: '3-adic: salmon (14) → plant (1), via root',
      meta: 'p = 3 · Gradient descent · step size 0.15',
      caption: 'Because $14 \\equiv 2$ and $1 \\equiv 1 \\pmod{3}$, $\\theta$ must climb all the way to the root vertex $r = 1$ before descending into the $1$ branch.',
    },
    disk_target: {
      label: '3-adic disk target: radius 1/27',
      meta: 'p = 3 · Gradient descent · step size 0.075',
      caption: 'When the target itself is a disk $\\zeta_{23, 1/27}$, descent stops at radius $1/27$ rather than shrinking all the way to a leaf.',
    },
    p2_descent: {
      label: '2-adic: 5 → 13',
      meta: 'p = 2 · Gradient descent · step size 0.05',
      caption: 'In $\\mathbb{Q}_2$, $5 = \\dots 0101_2$ and $13 = \\dots 1101_2$ agree on three trailing bits, so their least common ancestor sits at $r = 1/8$.',
    },
    salmon_tuna_adam: {
      label: '3-adic: salmon (14) → tuna (23), Adam',
      meta: 'p = 3 · Adam · step size 0.03',
      caption: 'Adam maintains exponential averages of upward/downward slopes and per-vertex branch histories across the same $\\Gamma_3$ path.',
    },
  };

  const REGRESSION_RUN_COPY = {
    sgd_zero: {
      label: 'Gradient descent (from root)',
      caption: 'Starting at the root vertex ($r = 1$), grouped coordinate updates expand all three $3$-adic trees downward to recover $w = (19, 41, 73)$.',
      showEvictions: false,
    },
    momentum_zero: {
      label: 'Momentum (from root)',
      caption: 'Momentum averages shared upward/downward slopes along edges and per-vertex branch slopes at vertices.',
      showEvictions: false,
    },
    adam_paired_zero: {
      label: 'Adam (from root)',
      caption: 'Adam adapts step speeds per coordinate using up/down edge history and local per-vertex history.',
      showEvictions: false,
    },
    adverse_adam: {
      label: 'Adam (wrong-branch start)',
      caption: 'Each weight starts deep on the wrong $3^0$ branch ($r = 3^{-4}$), climbs back to the root $r = 1$, pivots into the target branch, and descends to $w = (19, 41, 73)$.',
      showEvictions: false,
    },
    adam_scalar_zero: {
      label: 'Adam (1-vertex history cache)',
      caption: 'Restricting each coordinate to remember only one vertex triggers cache evictions whenever optimization revisits earlier branches.',
      showEvictions: true,
    },
    quickstart_4row: {
      label: 'Dense 4-example mod-3 system (stalls)',
      caption: 'With only four rows all having at least two units modulo $3$, no single-coordinate branch move decreases the loss from the root.',
      showEvictions: false,
    },
  };

  const GLOSSARY = [
    {
      id: 'valuation',
      term: '$p$-adic valuation $v_p(x)$ and norm $|x|_p$',
      def: 'For a nonzero integer $x$, the valuation $v_p(x)$ is the highest power of prime $p$ dividing $x$, with $v_p(0) = +\\infty$. The $p$-adic norm is $$|x|_p = p^{-v_p(x)}, \\quad |0|_p = 0.$$ Distances satisfy the ultrametric inequality $|x - z|_p \\le \\max(|x - y|_p, |y - z|_p)$: two integers are close when they share trailing base-$p$ digits.',
    },
    {
      id: 'places',
      term: 'Base-$p$ digits and valuation places',
      def: 'A $p$-adic integer expands right to left as $\\sum_{i \\ge 0} a_i p^i$ with $a_i \\in \\{0, \\dots, p - 1\\}$. Place $p^0$ carries the largest $p$-adic weight ($|p^0|_p = 1 > |p^1|_p = 1/p$), opposite to Euclidean magnitude. Two numbers agree modulo $p^k$ when their distance is at most $p^{-k}$.',
    },
    {
      id: 'hull',
      term: 'Points $\\zeta_{x, r}$ and the $p$-adic hull $\\Gamma_p$',
      def: 'Each point $\\zeta_{x, r} \\in \\Gamma_p$ corresponds to a closed disk of center $x \\in \\mathbb{Q}_p$ and radius $r \\ge 0$, under the equivalence $$\\zeta_{x, r} = \\zeta_{x\', r\'} \\iff r = r\' \\text{ and } |x - x\'|_p \\le r.$$ Ordinary numbers in $\\mathbb{Q}_p$ sit at the leaves ($r = 0$), inner vertices lie at $r \\in p^{\\mathbb{Z}}$ with $p + 1$ incident edges, and open edges lie at $r \\notin p^{\\mathbb{Z}}$.',
    },
    {
      id: 'direct-loss',
      term: 'Arc distance and direct loss $\\ell_d$',
      def: 'Along $\\Gamma_p$, the geodesic between $\\zeta_{x, r}$ and $\\zeta_{y, s}$ rises to their least common ancestor at radius $R = \\max(|x - y|_p, r, s)$ and descends. For regression with output $\\zeta_{\\hat y, \\hat r}$ and exact target $y$, the direct loss is $$\\ell_d(\\zeta_{\\hat y, \\hat r}, y) = \\max(|\\hat y - y|_p, \\hat r) - \\tfrac{1}{2}\\hat r,$$ which equals half the tree distance and reduces to $|\\hat y - y|_p$ on $\\mathbb{Q}_p$.',
    },
    {
      id: 'descent',
      term: 'Directional derivatives and vertex clipping',
      def: 'At an open edge, $\\Gamma_p$ has two unit-speed directions (increasing or decreasing radius $r$); at an inner vertex, it has $p + 1$ directions (one upward, $p$ downward choosing the next base-$p$ digit). Because geodesics branch into $p$ continuations at every vertex, gradient steps clip at the first vertex reached.',
    },
    {
      id: 'groups',
      term: 'Coupled parameter groups',
      def: 'In multi-parameter models, output radii take maxima across parameter terms. Parameters that tie inside the same active maximum interact; partitioning parameters into coupled groups allows moving one selected coordinate per group simultaneously without enumerating $(p + 1)^d$ joint branches.',
    },
    {
      id: 'momentum',
      term: 'Momentum and Adam on $\\Gamma_p$',
      def: 'Tree Momentum and Adam average shared upward/downward slopes along edges together with local per-vertex branch histories, preserving equivariance under tree isometries.',
    },
    {
      id: 'classification',
      term: 'Valuation logits and binary classification',
      def: 'For multiclass classification, class output $\\zeta_{\\hat c_k, \\hat r_k}$ maps to the valuation logit $$z_k = -\\log_p \\max(|\\hat c_k|_p, \\hat r_k)$$ fed into a softmax. For binary classification on Quillian hierarchies, extracted weights in $\\mathbb{Q}_2$ predict positive when $|w^\\top x + b_r|_2 \\le 1$.',
    },
  ];

  const cache = new Map();
  let playTimer = null;

  const state = {
    tab: 'home',
    intro: { slide: 0 },
    point: { preset: 'salmon_tuna_stop', step: 0, view: 'tree' },
    regression: { run: 'sgd_zero', step: 0 },
    quillian: { head: 'HAS:gills', relationFilter: 'ALL' },
  };

  /* ---------- Utilities & KaTeX ---------- */

  function esc(s) {
    return String(s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function renderMath(el) {
    if (!el || typeof window.renderMathInElement !== 'function') return;
    window.renderMathInElement(el, {
      delimiters: [
        { left: '$$', right: '$$', display: true },
        { left: '$', right: '$', display: false },
      ],
      throwOnError: false,
    });
  }

  function fmtNum(v, digits) {
    if (v === null || v === undefined) return 'NaN';
    if (v === 'inf') return '+∞';
    if (v === '-inf') return '−∞';
    const n = Number(v);
    if (!Number.isFinite(n)) return String(v);
    if (n === 0) return '0';
    const d = digits === undefined ? 4 : digits;
    if (Math.abs(n) < 1e-4 && n !== 0) return n.toExponential(2);
    return Number(n.toFixed(d)).toString();
  }

  function fmtRadiusFrac(lr, p) {
    if (lr === '-inf') return '0';
    if (lr === 'inf') return '+∞';
    const n = Number(lr);
    if (Math.abs(n - Math.round(n)) < 1e-4) {
      const k = Math.round(n);
      if (k === 0) return '1';
      if (k > 0) return `${Math.pow(p, k)}`;
      return `1/${Math.pow(p, -k)}`;
    }
    return fmtNum(Math.pow(p, n), 4);
  }

  function fmtRadiusTex(lr, p) {
    if (lr === '-inf') return '0';
    if (lr === 'inf') return '+\\infty';
    const n = Number(lr);
    if (Math.abs(n - Math.round(n)) < 1e-4) {
      const k = Math.round(n);
      if (k === 0) return '1';
      if (k > 0) return `${p}^{${k}}`;
      return `${p}^{${k}}`;
    }
    return fmtNum(Math.pow(p, n), 4);
  }

  function termBtn(id, label) {
    return `<button class="term-link" type="button" data-glossary="${esc(id)}">${label}</button>`;
  }

  function stopPlayback() {
    if (playTimer !== null) {
      window.clearInterval(playTimer);
      playTimer = null;
    }
  }

  async function loadTrace(tabId) {
    const meta = WALKTHROUGH_STEPS.find((s) => s.id === tabId);
    if (!meta || !meta.file) throw new Error(`No trace file for tab: ${tabId}`);
    if (cache.has(tabId)) return cache.get(tabId);
    const resp = await fetch(meta.file);
    if (!resp.ok) throw new Error(`Failed to fetch ${meta.file} (HTTP ${resp.status})`);
    const data = await resp.json();
    cache.set(tabId, data);
    return data;
  }

  /* ---------- URL Hash Routing ---------- */

  function readHash() {
    const raw = window.location.hash.replace(/^#/, '');
    if (!raw) {
      state.tab = 'home';
      return;
    }

    let tab = null;
    let params = new URLSearchParams();

    if (raw.includes('?')) {
      const idx = raw.indexOf('?');
      tab = raw.slice(0, idx);
      params = new URLSearchParams(raw.slice(idx + 1));
    } else if (TABS.includes(raw)) {
      tab = raw;
    } else {
      params = new URLSearchParams(raw);
      tab = params.get('stage') || params.get('tab');
    }

    state.tab = TABS.includes(tab) ? tab : 'home';

    if (params.get('slide') !== null) {
      const sl = parseInt(params.get('slide'), 10);
      if (Number.isFinite(sl) && sl >= 1 && sl <= 3) state.intro.slide = sl - 1;
    }
    if (params.get('preset')) state.point.preset = params.get('preset');
    if (params.get('view') === 'leaves' || params.get('view') === 'tree') {
      state.point.view = params.get('view');
    }
    if (params.get('run')) state.regression.run = params.get('run');
    if (params.get('head')) state.quillian.head = params.get('head');
    if (params.get('step') !== null) {
      const sp = parseInt(params.get('step'), 10);
      if (Number.isFinite(sp) && sp >= 0) {
        if (state.tab === 'point') state.point.step = sp;
        if (state.tab === 'regression') state.regression.step = sp;
      }
    }
  }

  function writeHash() {
    if (state.tab === 'home') {
      if (window.location.hash) {
        window.history.replaceState(null, '', window.location.pathname + window.location.search);
      }
      return;
    }

    let nextHash = `#${state.tab}`;
    const p = new URLSearchParams();
    if (state.tab === 'intro') {
      if (state.intro.slide > 0) p.set('slide', String(state.intro.slide + 1));
    } else if (state.tab === 'point') {
      p.set('preset', state.point.preset);
      p.set('step', String(state.point.step));
      if (state.point.view === 'leaves') p.set('view', 'leaves');
    } else if (state.tab === 'regression') {
      p.set('run', state.regression.run);
      p.set('step', String(state.regression.step));
    } else if (state.tab === 'quillian') {
      p.set('head', state.quillian.head);
    }
    const qs = p.toString();
    if (qs) nextHash += `?${qs}`;

    if (window.location.hash !== nextHash) {
      window.history.replaceState(null, '', nextHash);
    }
  }

  /* ---------- Reusable Digit Matrix & Slope Bars ---------- */

  function renderDualDigits(p, ndigits, topLabel, topDigits, topLogR, botLabel, botDigits, botLogR, compact) {
    let shared = 0;
    for (let k = 0; k < ndigits; k++) {
      if (topDigits[k] === botDigits[k]) shared++;
      else break;
    }
    const topUncertFrom = topLogR === '-inf' ? ndigits + 1 : Math.ceil(-Number(topLogR));
    const botUncertFrom = botLogR === '-inf' ? ndigits + 1 : Math.ceil(-Number(botLogR));
    const cellW = compact ? 28 : 32;
    const cols = `auto repeat(${ndigits}, ${cellW}px)`;
    let html = `<div class="digit-matrix" style="grid-template-columns:${cols}" aria-label="Aligned base-${p} digits">`;
    html += `<div class="digit-row-label">Place</div>`;
    for (let k = ndigits - 1; k >= 0; k--) {
      html += `<div class="place-cell">${p}<sup>${k}</sup></div>`;
    }
    html += `<div class="digit-row-label">${topLabel}</div>`;
    for (let k = ndigits - 1; k >= 0; k--) {
      const cls = ['digit-cell'];
      if (k < shared) cls.push('is-shared');
      if (k >= topUncertFrom) cls.push('is-uncertain');
      const sz = compact ? 'style="width:28px;height:28px;font-size:0.84rem"' : '';
      html += `<div class="${cls.join(' ')}" ${sz} title="digit at ${p}^${k}">${topDigits[k]}</div>`;
    }
    html += `<div class="digit-row-label">${botLabel}</div>`;
    for (let k = ndigits - 1; k >= 0; k--) {
      const cls = ['digit-cell'];
      if (k < shared) cls.push('is-shared');
      if (k >= botUncertFrom) cls.push('is-uncertain');
      const sz = compact ? 'style="width:28px;height:28px;font-size:0.84rem"' : '';
      html += `<div class="${cls.join(' ')}" ${sz} title="digit at ${p}^${k}">${botDigits[k]}</div>`;
    }
    html += `</div>`;
    return html;
  }

  function renderSlopeBars(values, available, p, isVertex, chosenRay) {
    const finiteVals = values.map((v, i) => (available[i] && typeof v === 'number' ? Math.abs(v) : 0));
    const maxAbs = Math.max(0.5, ...finiteVals);
    let html = '<div class="slope-list">';
    for (let i = 0; i <= p; i++) {
      if (!isVertex && i > 0 && i < p) continue;
      const avail = available[i];
      const val = values[i];
      const label = i === p ? 'up (+r)' : isVertex ? `digit ${i}` : 'down (−r)';
      const isChosen = chosenRay === i;
      let barHtml = '';
      if (avail && typeof val === 'number' && val !== 0) {
        const pct = Math.min(48, (Math.abs(val) / maxAbs) * 48);
        if (val < 0) {
          barHtml = `<span class="slope-bar slope-bar-neg" style="right:50%;width:${pct.toFixed(1)}%"></span>`;
        } else {
          barHtml = `<span class="slope-bar slope-bar-pos" style="left:50%;width:${pct.toFixed(1)}%"></span>`;
        }
      }
      html += `
        <div class="slope-row ${isChosen ? 'is-chosen' : ''}">
          <span class="slope-name mono">${esc(label)}${isChosen ? ' ★' : ''}</span>
          <span class="slope-track"><span class="slope-zero"></span>${barHtml}</span>
          <span class="slope-num">${avail ? fmtNum(val, 4) : '—'}</span>
        </div>`;
    }
    html += '</div>';
    return html;
  }

  /* ---------- Explorer 1: Point & Disk ---------- */

  function buildPointTreeSvg(preset, stepIdx, viewMode) {
    const rec = preset.steps[stepIdx];
    const p = preset.p;
    const isFar = preset.id === 'salmon_plant_far';
    const isP2 = p === 2;
    const leavesOnly = viewMode === 'leaves';
    const W = 640;
    const H = 370;
    const topY = 46;
    const leafY = 308;

    const maxLR = isFar ? 0 : -1;
    const minLR = isFar ? -4 : -5;
    const yOfLR = (lr) => {
      if (lr === '-inf') return leafY;
      const clamped = Math.max(minLR, Math.min(maxLR, Number(lr)));
      const frac = (maxLR - clamped) / (maxLR - minLR);
      return topY + frac * (leafY - topY);
    };

    let edges = [];
    let leaves = [];
    let diskX = () => 320;
    let scopeSpan = () => [300, 340];

    if (isP2) {
      const xRoot = 340;
      const xSib1 = 150;
      const xMain2 = 400;
      const xSib2 = 260;
      const xJoin = 450;
      const x5 = 355;
      const x13 = 545;
      edges = [
        [xRoot, yOfLR(-1), xSib1, leafY, false],
        [xRoot, yOfLR(-1), xMain2, yOfLR(-2), true],
        [xMain2, yOfLR(-2), xSib2, leafY, false],
        [xMain2, yOfLR(-2), xJoin, yOfLR(-3), true],
        [xJoin, yOfLR(-3), x5, yOfLR(-4), true],
        [x5, yOfLR(-4), x5, leafY, true],
        [xJoin, yOfLR(-3), x13, yOfLR(-4), true],
        [x13, yOfLR(-4), x13, leafY, true],
      ];
      leaves = [
        { x: xSib1, label: '3', sub: '…0011₂', muted: true },
        { x: xSib2, label: '1', sub: '…0001₂', muted: true },
        { x: x5, label: '5 (start)', sub: '…0101₂', muted: false },
        { x: x13, label: '13 (target)', sub: '…1101₂', target: true },
      ];
      diskX = (c, lr) => {
        const n = lr === '-inf' ? -5 : Number(lr);
        if (n >= -1) return xRoot;
        if (n >= -2) return xRoot + (xMain2 - xRoot) * (-1 - n);
        if (n >= -3) return xMain2 + (xJoin - xMain2) * (-2 - n);
        const tx = ((c % 16) + 16) % 16 === 13 ? x13 : x5;
        if (n >= -4) return xJoin + (tx - xJoin) * (-3 - n);
        return tx;
      };
      scopeSpan = (c, lr) => {
        const n = lr === '-inf' ? -6 : Number(lr);
        if (n >= -1) return [xSib1 - 24, x13 + 24];
        if (n >= -2) return [xSib2 - 24, x13 + 24];
        if (n >= -3) return [x5 - 32, x13 + 32];
        const tx = ((c % 16) + 16) % 16 === 13 ? x13 : x5;
        const w = n >= -4 ? 26 : 12;
        return [tx - w, tx + w];
      };
    } else if (isFar) {
      const xRoot = 345;
      const x0 = 140;
      const x1 = 310;
      const x2 = 505;
      const x8 = 440;
      const x14 = 555;
      edges = [
        [xRoot, yOfLR(0), x0, leafY, false],
        [xRoot, yOfLR(0), x1, yOfLR(-1), true],
        [x1, yOfLR(-1), x1, leafY, true],
        [xRoot, yOfLR(0), x2, yOfLR(-1), true],
        [x2, yOfLR(-1), x8, leafY, false],
        [x2, yOfLR(-1), x14, yOfLR(-2), true],
        [x14, yOfLR(-2), x14, leafY, true],
      ];
      leaves = [
        { x: x0, label: '0', sub: 'living · …000₃', muted: true },
        { x: x1, label: '1 (plant)', sub: '…001₃', target: true },
        { x: x8, label: '8 (bird)', sub: '…022₃', muted: true },
        { x: x14, label: '14 (salmon)', sub: '…112₃', muted: false },
      ];
      diskX = (c, lr) => {
        const n = lr === '-inf' ? -4 : Number(lr);
        if (n >= 0) return xRoot;
        const d0 = ((c % 3) + 3) % 3;
        if (d0 === 1) return n >= -1 ? xRoot + (x1 - xRoot) * -n : x1;
        if (d0 === 0) return n >= -1 ? xRoot + (x0 - xRoot) * -n : x0;
        if (n >= -1) return xRoot + (x2 - xRoot) * -n;
        if (n >= -2) return x2 + (x14 - x2) * (-1 - n);
        return x14;
      };
      scopeSpan = (c, lr) => {
        const n = lr === '-inf' ? -5 : Number(lr);
        if (n >= 0) return [x0 - 22, x14 + 22];
        const d0 = ((c % 3) + 3) % 3;
        if (d0 === 1) return [x1 - (n >= -1 ? 36 : 18), x1 + (n >= -1 ? 36 : 18)];
        if (d0 === 0) return [x0 - 24, x0 + 24];
        if (n >= -1) return [x8 - 22, x14 + 22];
        return [x14 - 22, x14 + 22];
      };
    } else {
      const xRoot = 340;
      const xBird = 135;
      const xFishJoin = 395;
      const x5 = 250;
      const x14 = 395;
      const x23 = 540;
      edges = [
        [xRoot, yOfLR(-1), xBird, leafY, false],
        [xRoot, yOfLR(-1), xFishJoin, yOfLR(-2), true],
        [xFishJoin, yOfLR(-2), x5, yOfLR(-3), false],
        [x5, yOfLR(-3), x5, leafY, false],
        [xFishJoin, yOfLR(-2), x14, yOfLR(-3), true],
        [x14, yOfLR(-3), x14, leafY, true],
        [xFishJoin, yOfLR(-2), x23, yOfLR(-3), true],
        [x23, yOfLR(-3), x23, leafY, true],
      ];
      leaves = [
        { x: xBird, label: 'bird · 8', sub: '…022₃', muted: true },
        { x: x5, label: 'fish · 5', sub: '…012₃', muted: true },
        { x: x14, label: 'salmon · 14', sub: '…112₃', muted: false },
        { x: x23, label: 'tuna · 23', sub: '…212₃', target: preset.target.radius === 0 },
      ];
      diskX = (c, lr) => {
        const n = lr === '-inf' ? -5 : Number(lr);
        if (n >= -1) return xRoot;
        if (n >= -2) return xRoot + (xFishJoin - xRoot) * (-1 - n);
        const d2 = Math.floor((((c % 27) + 27) % 27) / 9);
        const tx = d2 === 2 ? x23 : d2 === 1 ? x14 : x5;
        if (n >= -3) return xFishJoin + (tx - xFishJoin) * (-2 - n);
        return tx;
      };
      scopeSpan = (c, lr) => {
        const n = lr === '-inf' ? -6 : Number(lr);
        if (n >= -1) return [xBird - 24, x23 + 24];
        if (n >= -2) return [x5 - 26, x23 + 26];
        const d2 = Math.floor((((c % 27) + 27) % 27) / 9);
        const tx = d2 === 2 ? x23 : d2 === 1 ? x14 : x5;
        const w = n >= -3 ? 30 : n >= -4 ? 18 : 10;
        return [tx - w, tx + w];
      };
    }

    const curX = diskX(rec.disk.center ?? 0, rec.disk.log_radius);
    const curY = yOfLR(rec.disk.log_radius);
    const [spL, spR] = scopeSpan(rec.disk.center ?? 0, rec.disk.log_radius);

    let svg = `<svg class="svg-stage" viewBox="0 0 ${W} ${H}" role="img" aria-label="Berkovich tree visualization">`;
    svg += `<rect x="0" y="0" width="${W}" height="${H}" fill="#ffffff" rx="8" />`;

    svg += `<line x1="68" y1="${leafY}" x2="68" y2="${topY - 14}" stroke="#80868b" stroke-width="1.3" />`;
    svg += `<polygon points="68,${topY - 20} 64,${topY - 11} 72,${topY - 11}" fill="#80868b" />`;
    svg += `<text x="68" y="${topY - 26}" text-anchor="middle" font-size="11" fill="#5f6368" font-family="Inter,sans-serif">radius r</text>`;

    for (let k = maxLR; k >= minLR + 1; k--) {
      const y = yOfLR(k);
      svg += `<line x1="64" y1="${y}" x2="${W - 18}" y2="${y}" stroke="${leavesOnly ? '#f4f5f7' : '#eef0f3'}" stroke-width="1" stroke-dasharray="3,4" />`;
      svg += `<text x="58" y="${y + 4}" text-anchor="end" font-size="10.5" fill="#5f6368" font-family="JetBrains Mono,monospace">${esc(fmtRadiusFrac(k, p))}</text>`;
    }
    svg += `<line x1="64" y1="${leafY}" x2="${W - 18}" y2="${leafY}" stroke="#dfe3e8" stroke-width="1" />`;
    svg += `<text x="58" y="${leafY + 4}" text-anchor="end" font-size="10.5" fill="#5f6368" font-family="JetBrains Mono,monospace">0</text>`;

    if (!leavesOnly) {
      svg += `<rect x="${spL}" y="${curY}" width="${spR - spL}" height="${leafY - curY}" fill="#e8f0fe" fill-opacity="0.38" />`;
      svg += `<line x1="${spL}" y1="${curY}" x2="${spL}" y2="${leafY}" stroke="#1a73e8" stroke-width="1.2" stroke-dasharray="3,3" />`;
      svg += `<line x1="${spR}" y1="${curY}" x2="${spR}" y2="${leafY}" stroke="#1a73e8" stroke-width="1.2" stroke-dasharray="3,3" />`;
      svg += `<line x1="${spL}" y1="${curY}" x2="${spR}" y2="${curY}" stroke="#1a73e8" stroke-width="1.5" stroke-opacity="0.7" />`;
    }

    const edgeOpacity = leavesOnly ? 0.1 : 1.0;
    svg += `<g opacity="${edgeOpacity}">`;
    for (const [x1, y1, x2, y2, active] of edges) {
      svg += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${active ? '#3c4043' : '#c4c9d0'}" stroke-width="${active ? 2 : 1.4}" />`;
    }
    for (const [x1, y1] of edges) {
      svg += `<circle cx="${x1}" cy="${y1}" r="4.5" fill="#ffffff" stroke="#5f6368" stroke-width="1.6" />`;
    }
    svg += `</g>`;

    if (!leavesOnly && stepIdx > 0) {
      const pts = preset.steps.slice(0, stepIdx + 1).map((s) => {
        const px = diskX(s.disk.center ?? 0, s.disk.log_radius);
        const py = yOfLR(s.disk.log_radius);
        return `${px.toFixed(1)},${py.toFixed(1)}`;
      });
      svg += `<polyline points="${pts.join(' ')}" fill="none" stroke="#1a73e8" stroke-width="3" stroke-opacity="0.32" stroke-linecap="round" stroke-linejoin="round" />`;
      for (let i = 0; i < stepIdx; i++) {
        const s = preset.steps[i];
        const px = diskX(s.disk.center ?? 0, s.disk.log_radius);
        const py = yOfLR(s.disk.log_radius);
        svg += `<circle cx="${px}" cy="${py}" r="3.2" fill="#1a73e8" fill-opacity="0.45" />`;
      }
    }

    if (preset.target.radius > 0) {
      const tx = diskX(preset.target.center, preset.target.log_radius);
      const ty = yOfLR(preset.target.log_radius);
      const [tsL, tsR] = scopeSpan(preset.target.center, preset.target.log_radius);
      if (!leavesOnly) {
        svg += `<line x1="${tsL}" y1="${ty}" x2="${tsR}" y2="${ty}" stroke="#c26401" stroke-width="2.5" stroke-dasharray="6,4" />`;
      }
      svg += `<circle cx="${tx}" cy="${ty}" r="9" fill="#ffffff" stroke="#c26401" stroke-width="3" />`;
      svg += `<circle cx="${tx}" cy="${ty}" r="3" fill="#c26401" />`;
      svg += `<text x="${tx + 14}" y="${ty + 4}" font-size="11.5" font-weight="600" fill="#c26401" font-family="Inter,sans-serif">target ζ(${preset.target.center}, ${esc(fmtRadiusFrac(preset.target.log_radius, p))})</text>`;
    }

    for (const lf of leaves) {
      if (lf.target) {
        svg += `<circle cx="${lf.x}" cy="${leafY}" r="8.5" fill="#ffffff" stroke="#c26401" stroke-width="2.8" />`;
        svg += `<circle cx="${lf.x}" cy="${leafY}" r="2.8" fill="#c26401" />`;
      } else {
        svg += `<circle cx="${lf.x}" cy="${leafY}" r="4.5" fill="${lf.muted ? '#80868b' : '#3c4043'}" />`;
      }
      svg += `<text x="${lf.x}" y="${leafY + 22}" text-anchor="middle" font-size="11.5" font-weight="${lf.target ? 600 : 500}" fill="${lf.target ? '#c26401' : lf.muted ? '#5f6368' : '#1f1f1f'}" font-family="Inter,sans-serif">${esc(lf.label)}</text>`;
      svg += `<text x="${lf.x}" y="${leafY + 37}" text-anchor="middle" font-size="10.2" fill="#5f6368" font-family="JetBrains Mono,monospace">${esc(lf.sub)}</text>`;
    }

    const drawY = leavesOnly ? leafY : curY;
    const drawX = leavesOnly ? diskX(rec.disk.center ?? 0, '-inf') : curX;

    if (!leavesOnly && rec.action && rec.action.events.moved[0]) {
      const nextRec = preset.steps[stepIdx + 1];
      if (nextRec) {
        const nx = diskX(nextRec.disk.center ?? 0, nextRec.disk.log_radius);
        const ny = yOfLR(nextRec.disk.log_radius);
        const dx = nx - drawX;
        const dy = ny - drawY;
        const dist = Math.hypot(dx, dy);
        if (dist > 6) {
          const len = Math.min(dist - 6, 36);
          const ax = drawX + (dx / dist) * len;
          const ay = drawY + (dy / dist) * len;
          svg += `<line x1="${drawX}" y1="${drawY}" x2="${ax}" y2="${ay}" stroke="#1a73e8" stroke-width="2.6" />`;
          const ux = dx / dist;
          const uy = dy / dist;
          svg += `<polygon points="${ax + ux * 5},${ay + uy * 5} ${ax - ux * 3 - uy * 4},${ay - uy * 3 + ux * 4} ${ax - ux * 3 + uy * 4},${ay - uy * 3 - ux * 4}" fill="#1a73e8" />`;
        }
      }
    }

    svg += `<circle cx="${drawX}" cy="${drawY}" r="8.5" fill="#1a73e8" stroke="#ffffff" stroke-width="2.6" />`;
    const pillX = drawX > 455 ? drawX - 118 : drawX + 13;
    const pillY = Math.max(24, drawY - 12);
    svg += `<rect x="${pillX}" y="${pillY}" width="104" height="22" rx="11" fill="#1a73e8" />`;
    svg += `<text x="${pillX + 52}" y="${pillY + 14.5}" text-anchor="middle" font-size="11" font-weight="600" fill="#ffffff" font-family="JetBrains Mono,monospace">θ: ${esc(rec.disk.center_str)}, ${esc(fmtRadiusFrac(rec.disk.log_radius, p))}</text>`;

    if (leavesOnly) {
      const startC = preset.steps[0].disk.center_str;
      svg += `<rect x="122" y="96" width="436" height="72" rx="10" fill="#fef3e6" stroke="#f3c18c" stroke-width="1.2" />`;
      svg += `<text x="340" y="124" text-anchor="middle" font-size="13" font-weight="600" fill="#c26401" font-family="Inter,sans-serif">In ℚ_${p} alone, leaves are totally disconnected.</text>`;
      svg += `<text x="340" y="146" text-anchor="middle" font-size="11.5" fill="#3c4043" font-family="Inter,sans-serif">No continuous path joins ${esc(startC)} and ${esc(preset.target.center)}; |θ − y|_${p} = ${esc(fmtNum(rec.qp_loss, 4))} is locally constant.</text>`;
    }

    svg += `</svg>`;
    return svg;
  }

  function buildStepLossSvg(steps, stepIdx, qpFlat) {
    const W = 440;
    const H = 152;
    const padL = 48;
    const padR = 16;
    const padT = 16;
    const padB = 28;
    const iw = W - padL - padR;
    const ih = H - padT - padB;
    const maxY = Math.max(
      0.01,
      ...steps.map((s) => Math.max(Number(s.loss) || 0, qpFlat ? Number(s.qp_loss) || 0 : 0))
    ) * 1.12;
    const xOf = (t) => padL + (t / Math.max(1, steps.length - 1)) * iw;
    const yOf = (v) => padT + ih - (Math.max(0, Number(v) || 0) / maxY) * ih;

    let svg = `<svg class="svg-stage" viewBox="0 0 ${W} ${H}" role="img" aria-label="Loss across optimization steps">`;
    svg += `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + ih}" stroke="#c9cfd6" stroke-width="1" />`;
    svg += `<line x1="${padL}" y1="${padT + ih}" x2="${W - padR}" y2="${padT + ih}" stroke="#c9cfd6" stroke-width="1" />`;
    svg += `<text x="${padL - 6}" y="${padT + 8}" text-anchor="end" font-size="9.5" fill="#5f6368" font-family="JetBrains Mono,monospace">${fmtNum(maxY / 1.12, 3)}</text>`;
    svg += `<text x="${padL - 6}" y="${padT + ih + 3}" text-anchor="end" font-size="9.5" fill="#5f6368" font-family="JetBrains Mono,monospace">0</text>`;
    svg += `<text x="${padL + iw / 2}" y="${H - 5}" text-anchor="middle" font-size="10" fill="#5f6368" font-family="Inter,sans-serif">Step t</text>`;

    if (qpFlat) {
      const qpPts = steps.map((s, i) => `${xOf(i).toFixed(1)},${yOf(s.qp_loss).toFixed(1)}`).join(' ');
      svg += `<polyline points="${qpPts}" fill="none" stroke="#c26401" stroke-width="1.8" stroke-dasharray="5,4" />`;
    }
    const pts = steps.map((s, i) => `${xOf(i).toFixed(1)},${yOf(s.loss).toFixed(1)}`).join(' ');
    svg += `<polyline points="${pts}" fill="none" stroke="#1a73e8" stroke-width="2.4" stroke-linejoin="round" />`;

    const cx = xOf(stepIdx);
    const cy = yOf(steps[stepIdx].loss);
    svg += `<line x1="${cx}" y1="${padT}" x2="${cx}" y2="${padT + ih}" stroke="#1a73e8" stroke-opacity="0.25" stroke-width="1" />`;
    svg += `<circle cx="${cx}" cy="${cy}" r="5" fill="#1a73e8" stroke="#ffffff" stroke-width="2" />`;
    svg += `</svg>`;
    return svg;
  }

  function renderPointStage(data, root) {
    const preset = data.presets.find((p) => p.id === state.point.preset) || data.presets[0];
    state.point.preset = preset.id;
    const copy = POINT_PRESET_COPY[preset.id] || {
      label: preset.title,
      meta: `p = ${preset.p}`,
      caption: preset.subtitle,
    };
    const maxStep = preset.steps.length - 1;
    state.point.step = Math.max(0, Math.min(maxStep, state.point.step));
    const rec = preset.steps[state.point.step];
    const d = rec.disk;
    const ev = rec.action ? rec.action.events : null;

    let stepSentence = `Final step reached ($\\ell_d = ${fmtNum(rec.loss, 5)}$).`;
    if (rec.action) {
      const dir = rec.action.ray_label.replace('down digit ', 'down branch ').replace('up (+r)', 'upward ($+r$)').replace('down (-r)', 'downward ($-r$)');
      const clipNote = ev && ev.clipped ? ', stopping at the first vertex reached' : '';
      stepSentence = `<strong>Step ${state.point.step} &rarr; ${state.point.step + 1}:</strong> move ${dir} at speed ${fmtNum(rec.action.speed, 3)}${clipNote}.`;
    }

    root.innerHTML = `
      <div class="stage-head">
        <h2>Why $\\mathbb{Q}_p$ Stalls and How $\\Gamma_p$ Connects It</h2>
        <p>
          In $\\mathbb{Q}_3$, changing the $3^2$ digit between $5$, $14$, and $23$ keeps
          $|\\theta - y|_3 = 1/9$ constant. Lifting $\\theta$ to a point $\\zeta_{c, r}$ on the
          ${termBtn('hull', '$p$-adic hull $\\Gamma_p$')} lets gradient descent climb to the
          least common ancestor and descend into the target branch under the
          ${termBtn('direct-loss', 'tree-distance loss $\\ell_d$')}.
        </p>
      </div>

      <div class="controls-bar">
        <div class="control-group">
          <span class="control-label">Example</span>
          <select id="pt-preset" class="ctrl-select" aria-label="Choose 1D descent example">
            ${data.presets.map((pr) => {
              const lbl = (POINT_PRESET_COPY[pr.id] && POINT_PRESET_COPY[pr.id].label) || pr.title;
              return `<option value="${esc(pr.id)}" ${pr.id === preset.id ? 'selected' : ''}>${esc(lbl)}</option>`;
            }).join('')}
          </select>
        </div>
        <div class="control-group">
          <span class="control-label">View</span>
          <div class="seg-group" role="group" aria-label="Space view mode">
            <button class="seg-btn ${state.point.view === 'tree' ? 'is-active' : ''}" data-pt-view="tree" type="button">Hull $\\Gamma_{${preset.p}}$</button>
            <button class="seg-btn ${state.point.view === 'leaves' ? 'is-active' : ''}" data-pt-view="leaves" type="button">Leaves $\\mathbb{Q}_{${preset.p}}$ only</button>
          </div>
        </div>
      </div>

      <div class="playback-bar">
        <button id="pt-play" class="play-btn" type="button">${playTimer ? 'Pause' : 'Play'}</button>
        <button id="pt-prev" class="step-btn" type="button" ${state.point.step === 0 ? 'disabled' : ''}>&larr; Prev</button>
        <button id="pt-next" class="step-btn" type="button" ${state.point.step === maxStep ? 'disabled' : ''}>Next &rarr;</button>
        <button id="pt-reset" class="step-btn" type="button">Reset</button>
        <input id="pt-scrub" class="scrubber" type="range" min="0" max="${maxStep}" value="${state.point.step}" aria-label="Optimization step" />
        <span class="step-readout">Step ${state.point.step} / ${maxStep}</span>
      </div>

      <div class="grid-2">
        <div>
          <div class="panel">
            <div class="panel-head">
              <h3 class="panel-title">${esc(copy.label)}</h3>
              <span class="panel-sub">${esc(copy.meta)}</span>
            </div>
            ${buildPointTreeSvg(preset, state.point.step, state.point.view)}
            <div class="legend">
              <span class="legend-item"><span class="swatch-dot swatch-blue"></span> Current state $\\theta$ (shaded disk scope)</span>
              <span class="legend-item"><span class="swatch-dot swatch-amber-ring"></span> Target ${preset.target.radius > 0 ? 'disk' : 'leaf'} $y$</span>
              <span class="legend-item"><span class="swatch-dot swatch-grey"></span> Sibling leaves</span>
            </div>
            <p class="caption-line">${copy.caption}</p>
          </div>

          <div class="panel panel-gap">
            <div class="panel-head">
              <h3 class="panel-title">Aligned Base-${preset.p} ${termBtn('places', 'Digits')}</h3>
              <span class="panel-sub">Right to left: $${preset.p}^0$ carries the largest $${preset.p}$-adic weight</span>
            </div>
            ${renderDualDigits(
              preset.p,
              preset.ndigits,
              `$\\theta$ (${esc(d.center_str)})`,
              d.digits,
              d.log_radius,
              `$y$ (${preset.target.center})`,
              preset.target.digits,
              preset.target.log_radius,
              false
            )}
            <div class="legend">
              <span class="legend-item"><span class="inline-badge inline-badge-blue"><u>digit</u></span> Shared prefix</span>
              <span class="legend-item"><span class="inline-badge" style="border-style:dashed;border-color:#d97706;color:#c26401;background:#fef3e6">digit</span> Inside disk radius $r$</span>
            </div>
          </div>
        </div>

        <div>
          <div class="panel">
            <div class="panel-head">
              <h3 class="panel-title">Loss Curve</h3>
              <span class="panel-sub">Solid blue: $\\ell_d$ &middot; Dashed amber: $|c - y|_{${preset.p}}$</span>
            </div>
            ${buildStepLossSvg(preset.steps, state.point.step, preset.target.radius === 0)}
          </div>

          <div class="panel panel-gap">
            <div class="panel-head">
              <h3 class="panel-title">Current State &amp; ${termBtn('descent', 'Directional Derivatives')}</h3>
              <span class="panel-sub">${d.is_vertex ? 'Inner vertex ($r \\in p^{\\mathbb{Z}}$)' : 'Open edge ($r \\notin p^{\\mathbb{Z}}$)'}</span>
            </div>
            <table class="booktabs">
              <tbody>
                <tr>
                  <td>Point $\\zeta_{c, r}$</td>
                  <td class="num">$c = ${esc(d.center_str)},\\; r = ${fmtRadiusTex(d.log_radius, d.p)}$</td>
                </tr>
                <tr>
                  <td>Direct loss $\\ell_d$</td>
                  <td class="num">${fmtNum(rec.loss, 5)}</td>
                </tr>
                <tr>
                  <td>Flat norm $|c - y|_{${d.p}}$</td>
                  <td class="num">${fmtNum(rec.qp_loss, 5)}</td>
                </tr>
              </tbody>
            </table>
            <p class="slope-heading">Slopes $D_{e_q}\\ell_d$ (negative = descent; ★ = steepest ray):</p>
            ${renderSlopeBars(rec.slopes.values, rec.slopes.available, preset.p, d.is_vertex, rec.action ? rec.action.ray : -1)}
            <p class="caption-line">${stepSentence}</p>
          </div>
        </div>
      </div>

      <details class="code-drawer">
        <summary><span>Code in <code>padic_ml</code></span></summary>
        <pre>${esc(preset.code)}\nstate = opt.init(params)\nloss, slopes = pml.value_and_grad(loss_fn)(params)\nupdates, state = opt.update(slopes, state, params)\nparams = pml.optimizers.apply_updates(params, updates)</pre>
      </details>
    `;

    root.querySelector('#pt-preset').addEventListener('change', (e) => {
      stopPlayback();
      state.point.preset = e.target.value;
      state.point.step = 0;
      render();
    });
    root.querySelectorAll('[data-pt-view]').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.point.view = btn.dataset.ptView;
        render();
      });
    });
    root.querySelector('#pt-prev').addEventListener('click', () => {
      stopPlayback();
      state.point.step = Math.max(0, state.point.step - 1);
      render();
    });
    root.querySelector('#pt-next').addEventListener('click', () => {
      stopPlayback();
      state.point.step = Math.min(maxStep, state.point.step + 1);
      render();
    });
    root.querySelector('#pt-reset').addEventListener('click', () => {
      stopPlayback();
      state.point.step = 0;
      render();
    });
    root.querySelector('#pt-scrub').addEventListener('input', (e) => {
      stopPlayback();
      state.point.step = Number(e.target.value);
      render();
    });
    root.querySelector('#pt-play').addEventListener('click', () => togglePlay(maxStep, 'point'));
  }

  /* ---------- Explorer 2: Coupled 3-adic Regression (Three Expanding Trees) ---------- */

  function computeContourX(node, gap) {
    if (!node.children || node.children.length === 0) {
      node.x = 0;
      return { left: [0], right: [0] };
    }
    const contours = node.children.map((ch) => computeContourX(ch, gap));
    const shift = (n, dx) => {
      n.x += dx;
      for (const c of n.children || []) shift(c, dx);
    };
    node.children[0].x = 0;
    const curL = [...contours[0].left];
    const curR = [...contours[0].right];

    for (let i = 1; i < node.children.length; i++) {
      const ch = node.children[i];
      const ct = contours[i];
      let dx = node.children[i - 1].x + gap;
      const lim = Math.min(curR.length, ct.left.length);
      for (let d = 0; d < lim; d++) {
        const req = curR[d] - ct.left[d] + gap;
        if (req > dx) dx = req;
      }
      shift(ch, dx);
      for (let d = 0; d < ct.left.length; d++) {
        const lv = ct.left[d] + dx;
        const rv = ct.right[d] + dx;
        if (d >= curL.length) {
          curL.push(lv);
          curR.push(rv);
        } else {
          curR[d] = rv;
        }
      }
    }

    const mid = (node.children[0].x + node.children[node.children.length - 1].x) / 2;
    node.x = mid;
    for (const ch of node.children) shift(ch, -mid);
    node.x = 0;
    return {
      left: [0, ...curL.map((v) => v - mid)],
      right: [0, ...curR.map((v) => v - mid)],
    };
  }

  function buildExpandingTreeSvg(run, coordIdx, stepIdx, trueVal, trueDigits) {
    const MAX_DEPTH = 4; // root k=0 down to vertices k=-1,-2,-3,-4, plus leaf at -5
    const rec = run.steps[stepIdx];
    const curDisk = rec.disks[coordIdx];
    const ev = rec.action ? rec.action.events : null;
    const clippedNow = Boolean(ev && ev.arrived[coordIdx]);

    // Collect prefixes expanded up to stepIdx, plus the target prefix path
    const expanded = new Set(['']); // root '' is always expanded to show digits 0,1,2
    const targetPrefix = new Set(['']);
    const visitedPrefix = new Set(['']);

    const addPath = (digits, maxD, set) => {
      let key = '';
      for (let d = 0; d < maxD; d++) {
        key += String(digits[d]);
        set.add(key);
      }
    };

    // Always outline the target path lightly down to MAX_DEPTH
    addPath(trueDigits, MAX_DEPTH, targetPrefix);
    for (let d = 0; d < MAX_DEPTH; d++) {
      let key = '';
      for (let j = 0; j < d; j++) key += String(trueDigits[j]);
      expanded.add(key);
    }

    // Expand every vertex the parameter has reached through stepIdx
    let maxLRSeen = 0;
    for (let t = 0; t <= stepIdx; t++) {
      const dk = run.steps[t].disks[coordIdx];
      const lr = dk.log_radius === '-inf' ? -5 : Number(dk.log_radius);
      if (lr > maxLRSeen) maxLRSeen = lr;
      const reachedDepth = lr >= 0 ? 0 : Math.min(MAX_DEPTH, Math.ceil(-lr));
      let key = '';
      for (let d = 0; d < reachedDepth; d++) {
        expanded.add(key);
        key += String(dk.digits[d]);
        visitedPrefix.add(key);
        if (d < MAX_DEPTH - 1 && -lr >= d + 1) expanded.add(key);
      }
    }

    // Build tree nodes recursively
    const nodeMap = new Map();
    const buildNode = (prefix, depth, digit) => {
      const isExp = depth < MAX_DEPTH && expanded.has(prefix);
      const node = {
        id: prefix,
        depth,
        digit,
        expanded: isExp || targetPrefix.has(prefix) || visitedPrefix.has(prefix),
        onTarget: targetPrefix.has(prefix),
        onVisited: visitedPrefix.has(prefix),
        children: [],
        x: 0,
      };
      nodeMap.set(prefix, node);
      if (isExp) {
        for (let d = 0; d < 3; d++) {
          node.children.push(buildNode(prefix + String(d), depth + 1, d));
        }
      }
      return node;
    };

    const rootNode = buildNode('', 0, null);
    computeContourX(rootNode, 34);

    // Measure horizontal span and fit cleanly into viewBox
    let minX = 0;
    let maxX = 0;
    for (const n of nodeMap.values()) {
      if (n.x < minX) minX = n.x;
      if (n.x > maxX) maxX = n.x;
    }

    const W = 330;
    const H = 266;
    const padL = 44;
    const padR = 20;
    const topY = maxLRSeen > 0.05 ? 36 : 26;
    const stepY = 41; // 5 levels: 0, -1, -2, -3, -4 -> leaf at -5
    const yOfDepth = (depth) => topY + depth * stepY;

    const spanX = Math.max(120, maxX - minX);
    const scaleX = Math.min(1.0, (W - padL - padR) / spanX);
    const centerShift = padL + (W - padL - padR) / 2 - ((minX + maxX) / 2) * scaleX;
    const sx = (rawX) => centerShift + rawX * scaleX;

    const posOfDisk = (dk) => {
      const lr = dk.log_radius === '-inf' ? -5 : Number(dk.log_radius);
      if (lr >= 0) {
        return [sx(rootNode.x), Math.max(12, topY - Math.min(lr, 0.5) * 34)];
      }
      const depthF = Math.min(MAX_DEPTH + 0.85, -lr);
      const d0 = Math.min(MAX_DEPTH, Math.floor(depthF));
      const frac = depthF - d0;
      let key0 = '';
      for (let j = 0; j < d0; j++) key0 += String(dk.digits[j]);
      const n0 = nodeMap.get(key0) || rootNode;
      if (d0 >= MAX_DEPTH) {
        return [sx(n0.x), yOfDepth(MAX_DEPTH) + frac * 34];
      }
      const key1 = key0 + String(dk.digits[d0]);
      const n1 = nodeMap.get(key1);
      if (!n1) return [sx(n0.x), yOfDepth(d0)];
      return [
        sx(n0.x) + (sx(n1.x) - sx(n0.x)) * frac,
        yOfDepth(d0) + (yOfDepth(d0 + 1) - yOfDepth(d0)) * frac,
      ];
    };

    let svg = `<svg class="svg-stage" viewBox="0 0 ${W} ${H}" role="img" aria-label="Expanding 3-adic Berkovich tree for weight w_${coordIdx + 1}">`;
    svg += `<rect x="0" y="0" width="${W}" height="${H}" fill="#ffffff" />`;

    // Horizontal radius gridlines (r = 1, 1/3, 1/9, 1/27, 1/81)
    const rLabels = ['1', '3⁻¹', '3⁻²', '3⁻³', '3⁻⁴'];
    for (let d = 0; d <= MAX_DEPTH; d++) {
      const y = yOfDepth(d);
      svg += `<line x1="34" y1="${y}" x2="${W - 10}" y2="${y}" stroke="#f1f3f5" stroke-width="1" />`;
      svg += `<text x="30" y="${y + 3.5}" text-anchor="end" font-size="9.5" fill="#80868b" font-family="JetBrains Mono,monospace">${rLabels[d]}</text>`;
    }

    // Small upward stem above root when adverse start climbs above r = 1
    if (maxLRSeen > 0.05) {
      svg += `<line x1="${sx(rootNode.x)}" y1="${topY}" x2="${sx(rootNode.x)}" y2="12" stroke="#c4c9d0" stroke-width="1.5" stroke-dasharray="2,2" />`;
    }

    // Draw tree edges (stubs vs. expanded)
    const drawEdges = (node) => {
      const x1 = sx(node.x);
      const y1 = yOfDepth(node.depth);
      for (const ch of node.children) {
        const x2 = sx(ch.x);
        const y2 = yOfDepth(ch.depth);
        const isStub = ch.children.length === 0 && !ch.onTarget && !ch.onVisited;
        if (isStub) {
          const ex = x1 + (x2 - x1) * 0.56;
          const ey = y1 + (y2 - y1) * 0.56;
          svg += `<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${ex.toFixed(1)}" y2="${ey.toFixed(1)}" stroke="#dadce0" stroke-width="1.2" />`;
          svg += `<text x="${(ex + (x2 > x1 ? 3 : x2 < x1 ? -3 : 0)).toFixed(1)}" y="${(ey + 10).toFixed(1)}" text-anchor="middle" font-size="8.5" fill="#9aa0a6" font-family="JetBrains Mono,monospace">${ch.digit}</text>`;
        } else {
          const stroke = ch.onVisited ? '#3c4043' : ch.onTarget ? '#c9cfd6' : '#dadce0';
          const sw = ch.onVisited ? 1.9 : 1.4;
          svg += `<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${stroke}" stroke-width="${sw}" />`;
          const mx = (x1 + x2) / 2 + (x2 < x1 ? -6 : x2 > x1 ? 6 : 7);
          const my = (y1 + y2) / 2 + 2;
          svg += `<text x="${mx.toFixed(1)}" y="${my.toFixed(1)}" text-anchor="middle" font-size="8.8" font-weight="${ch.onVisited ? 600 : 400}" fill="${ch.onVisited ? '#3c4043' : '#80868b'}" font-family="JetBrains Mono,monospace">${ch.digit}</text>`;
        }
        drawEdges(ch);
      }
    };
    drawEdges(rootNode);

    // Target leaf stem & marker at depth MAX_DEPTH -> bottom leaf
    const targetLeafKey = trueDigits.slice(0, MAX_DEPTH).join('');
    const targetTop = nodeMap.get(targetLeafKey);
    if (targetTop) {
      const tx = sx(targetTop.x);
      const ty0 = yOfDepth(MAX_DEPTH);
      const tyLeaf = ty0 + 34;
      svg += `<line x1="${tx.toFixed(1)}" y1="${ty0}" x2="${tx.toFixed(1)}" y2="${tyLeaf}" stroke="#d97706" stroke-width="1.4" stroke-dasharray="3,2" />`;
      svg += `<circle cx="${tx.toFixed(1)}" cy="${tyLeaf}" r="6.5" fill="#ffffff" stroke="#c26401" stroke-width="2.4" />`;
      svg += `<circle cx="${tx.toFixed(1)}" cy="${tyLeaf}" r="2.2" fill="#c26401" />`;
      svg += `<text x="${tx.toFixed(1)}" y="${tyLeaf + 17}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#c26401" font-family="JetBrains Mono,monospace">target ${trueVal}</text>`;
    }

    // Inner vertex circles on visited/target branches
    for (const n of nodeMap.values()) {
      if (n.depth === 0 || n.children.length > 0 || n.onTarget || n.onVisited) {
        svg += `<circle cx="${sx(n.x).toFixed(1)}" cy="${yOfDepth(n.depth)}" r="3.4" fill="#ffffff" stroke="${n.onVisited ? '#5f6368' : '#c4c9d0'}" stroke-width="1.4" />`;
      }
    }

    // Blue traversed trajectory through stepIdx
    if (stepIdx > 0) {
      const pts = [];
      for (let t = 0; t <= stepIdx; t++) {
        const [px, py] = posOfDisk(run.steps[t].disks[coordIdx]);
        pts.push(`${px.toFixed(1)},${py.toFixed(1)}`);
      }
      svg += `<polyline points="${pts.join(' ')}" fill="none" stroke="#1a73e8" stroke-width="2.8" stroke-opacity="0.38" stroke-linecap="round" stroke-linejoin="round" />`;
    }

    // Current state marker
    const [cx, cy] = posOfDisk(curDisk);
    svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="6.8" fill="#1a73e8" stroke="#ffffff" stroke-width="2.2" />`;

    // Clean on-canvas callout only when clipping at a vertex (matching poster's "clip" label)
    if (clippedNow) {
      const lblX = cx > W - 78 ? cx - 12 : cx + 12;
      const anchor = cx > W - 78 ? 'end' : 'start';
      svg += `<text x="${lblX.toFixed(1)}" y="${(cy - 6).toFixed(1)}" text-anchor="${anchor}" font-size="10" font-weight="600" fill="#c26401" stroke="#ffffff" stroke-width="3" paint-order="stroke" font-family="Inter,sans-serif">clip</text>`;
    }

    svg += `</svg>`;
    return svg;
  }

  function renderRegressionStage(data, root) {
    const run = data.runs.find((r) => r.id === state.regression.run) || data.runs[0];
    state.regression.run = run.id;
    const copy = REGRESSION_RUN_COPY[run.id] || {
      label: run.title,
      caption: run.subtitle,
      showEvictions: false,
    };
    const maxStep = run.steps.length - 1;
    state.regression.step = Math.max(0, Math.min(maxStep, state.regression.step));
    const rec = run.steps[state.regression.step];
    const ev = rec.action ? rec.action.events : null;

    // Build readable step summary
    const movedNames = ev
      ? [0, 1, 2].filter((i) => ev.moved[i]).map((i) => `$w_{${i + 1}}$`)
      : [];
    const clippedNames = ev
      ? [0, 1, 2].filter((i) => ev.arrived[i]).map((i) => `$w_{${i + 1}}$`)
      : [];
    let stepSummary = `Final step: weights at $(${rec.disks.map((d) => d.center_str).join(', ')})$, loss $${fmtNum(rec.loss, 5)}$.`;
    if (ev) {
      if (movedNames.length === 0) {
        stepSummary = `<strong>Step ${state.regression.step}:</strong> no coordinate branch lowers the loss from the root.`;
      } else {
        const clipPart = clippedNames.length > 0
          ? ` and clipped at a vertex on ${clippedNames.join(', ')}`
          : '';
        const evictPart = copy.showEvictions
          ? ` &middot; Vertex-cache evictions so far: ${rec.evictions} (of ${run.final_evictions} total).`
          : '';
        stepSummary = `<strong>Step ${state.regression.step}:</strong> moved ${movedNames.join(', ')}${clipPart}. Current centers: $(${rec.disks.map((d) => d.center_str).join(', ')})$.${evictPart}`;
      }
    }

    // Log3 loss curve SVG
    const LW = 760;
    const LH = 136;
    const minLog = Math.min(-6, ...run.steps.map((s) => Number(s.log3_loss)));
    const maxLog = Math.max(0.2, ...run.steps.map((s) => Number(s.log3_loss)));
    const lx = (t) => 52 + (t / Math.max(1, maxStep)) * (LW - 74);
    const ly = (v) => 16 + ((maxLog - Number(v)) / Math.max(0.5, maxLog - minLog)) * (LH - 44);
    const lossPts = run.steps.map((s, i) => `${lx(i).toFixed(1)},${ly(s.log3_loss).toFixed(1)}`).join(' ');
    const lossSvg = `
      <svg class="svg-stage" viewBox="0 0 ${LW} ${LH}" role="img" aria-label="Log base 3 direct loss over training steps">
        <line x1="52" y1="16" x2="52" y2="${LH - 28}" stroke="#c9cfd6" />
        <line x1="52" y1="${LH - 28}" x2="${LW - 22}" y2="${LH - 28}" stroke="#c9cfd6" />
        <text x="45" y="21" text-anchor="end" font-size="9.5" fill="#5f6368" font-family="JetBrains Mono,monospace">${fmtNum(maxLog, 1)}</text>
        <text x="45" y="${LH - 25}" text-anchor="end" font-size="9.5" fill="#5f6368" font-family="JetBrains Mono,monospace">${fmtNum(minLog, 1)}</text>
        <text x="${52 + (LW - 74) / 2}" y="${LH - 6}" text-anchor="middle" font-size="10" fill="#5f6368" font-family="Inter,sans-serif">Step t (log₃ loss)</text>
        <polyline points="${lossPts}" fill="none" stroke="#1a73e8" stroke-width="2.4" stroke-linejoin="round" />
        <line x1="${lx(state.regression.step)}" y1="16" x2="${lx(state.regression.step)}" y2="${LH - 28}" stroke="#1a73e8" stroke-opacity="0.22" />
        <circle cx="${lx(state.regression.step)}" cy="${ly(rec.log3_loss)}" r="5" fill="#1a73e8" stroke="#ffffff" stroke-width="2" />
      </svg>`;

    root.innerHTML = `
      <div class="stage-head">
        <h2>3&#8209;adic Linear Regression on $\\Gamma_3^3$</h2>
        <p>
          Recover $w^* = (19, 41, 73)$ from noisy linear observations $y = x^\\top w^*$ under mean $3$-adic
          ${termBtn('direct-loss', 'direct loss')}. Because parameters interact inside output radius maxima,
          we partition weights into ${termBtn('groups', 'coupled groups')} and step one selected coordinate
          per group together under vertex clipping.
        </p>
      </div>

      <div class="controls-bar">
        <div class="control-group">
          <span class="control-label">Optimizer &amp; setup</span>
          <select id="reg-run" class="ctrl-select" aria-label="Choose regression run">
            ${data.runs.map((r) => {
              const lbl = (REGRESSION_RUN_COPY[r.id] && REGRESSION_RUN_COPY[r.id].label) || r.title;
              return `<option value="${esc(r.id)}" ${r.id === run.id ? 'selected' : ''}>${esc(lbl)}</option>`;
            }).join('')}
          </select>
        </div>
      </div>

      <div class="playback-bar">
        <button id="reg-play" class="play-btn" type="button">${playTimer ? 'Pause' : 'Play'}</button>
        <button id="reg-prev" class="step-btn" type="button" ${state.regression.step === 0 ? 'disabled' : ''}>&larr; Prev</button>
        <button id="reg-next" class="step-btn" type="button" ${state.regression.step === maxStep ? 'disabled' : ''}>Next &rarr;</button>
        <button id="reg-reset" class="step-btn" type="button">Reset</button>
        <input id="reg-scrub" class="scrubber" type="range" min="0" max="${maxStep}" value="${state.regression.step}" aria-label="Regression step" />
        <span class="step-readout">Step ${state.regression.step} / ${maxStep}</span>
      </div>

      <div class="grid-3">
        ${[0, 1, 2].map((i) => {
          const movedNow = Boolean(ev && ev.moved[i]);
          const exact = rec.disks[i].center === data.w_true[i];
          return `
            <div class="panel ${movedNow ? 'tree-card-active' : ''}">
              <div class="panel-head">
                <h3 class="panel-title">$w_{${i + 1}} = ${esc(rec.disks[i].center_str)}$</h3>
                <span class="panel-sub">${exact ? 'matched $' + data.w_true[i] + '$' : `${rec.matched_digits[i]}/5 digits &rarr; $${data.w_true[i]}$`}</span>
              </div>
              ${buildExpandingTreeSvg(run, i, state.regression.step, data.w_true[i], data.w_true_digits[i])}
              <div class="digit-strip-foot">
                ${renderDualDigits(3, 5, '$w$', rec.disks[i].digits, rec.disks[i].log_radius, '$w^*$', data.w_true_digits[i], '-inf', true)}
              </div>
            </div>
          `;
        }).join('')}
      </div>

      <div class="panel panel-gap">
        <div class="panel-head">
          <h3 class="panel-title">Training Loss ($\\log_3 \\ell_d$)</h3>
          <span class="panel-sub">$\\ell_d = ${fmtNum(rec.loss, 5)}$</span>
        </div>
        ${lossSvg}
        <p class="caption-line">${stepSummary} ${copy.caption}</p>
      </div>

      <details class="code-drawer">
        <summary><span>Code in <code>padic_ml</code></span></summary>
        <pre>${esc(run.code)}</pre>
      </details>
    `;

    root.querySelector('#reg-run').addEventListener('change', (e) => {
      stopPlayback();
      state.regression.run = e.target.value;
      state.regression.step = 0;
      render();
    });
    root.querySelector('#reg-prev').addEventListener('click', () => {
      stopPlayback();
      state.regression.step = Math.max(0, state.regression.step - 1);
      render();
    });
    root.querySelector('#reg-next').addEventListener('click', () => {
      stopPlayback();
      state.regression.step = Math.min(maxStep, state.regression.step + 1);
      render();
    });
    root.querySelector('#reg-reset').addEventListener('click', () => {
      stopPlayback();
      state.regression.step = 0;
      render();
    });
    root.querySelector('#reg-scrub').addEventListener('input', (e) => {
      stopPlayback();
      state.regression.step = Number(e.target.value);
      render();
    });
    root.querySelector('#reg-play').addEventListener('click', () => togglePlay(maxStep, 'regression'));
  }

  /* ---------- Explorer 3: Quillian Semantic Memory ---------- */

  function renderQuillianStage(data, root) {
    const relF = state.quillian.relationFilter;
    const filtered = relF === 'ALL' ? data.heads : data.heads.filter((h) => h.relation === relF);
    const head = filtered.find((h) => h.name === state.quillian.head) || filtered[0];
    state.quillian.head = head.name;

    const pos = {
      'living thing': [440, 38],
      'plant': [225, 114],
      'animal': [655, 114],
      'tree': [118, 198],
      'flower': [332, 198],
      'bird': [548, 198],
      'fish': [762, 198],
      'pine': [64, 290],
      'oak': [172, 290],
      'rose': [278, 290],
      'daisy': [386, 290],
      'robin': [494, 290],
      'canary': [602, 290],
      'sunfish': [708, 290],
      'salmon': [816, 290],
    };

    const sufLen = head.shared_trailing_bits;
    const W = 880;
    const H = 352;
    let svg = `<svg class="svg-stage" viewBox="0 0 ${W} ${H}" role="img" aria-label="Quillian 15-entity 2-adic taxonomy tree for ${esc(head.name)}">`;
    svg += `<rect x="0" y="0" width="${W}" height="${H}" fill="#ffffff" />`;

    for (const e of data.entities) {
      if (!e.parent || !pos[e.parent]) continue;
      const [px, py] = pos[e.parent];
      const [cx, cy] = pos[e.name];
      const ep = head.entities[e.name];
      const isPos = ep && ep.label === 1;
      svg += `<line x1="${px}" y1="${py}" x2="${cx}" y2="${cy}" stroke="${isPos ? '#1a73e8' : '#dadce0'}" stroke-width="${isPos ? 2.2 : 1.5}" />`;
    }

    for (const e of data.entities) {
      const [cx, cy] = pos[e.name];
      const ep = head.entities[e.name] || { label: 0, pred: 0, in_test: false, norm: 0 };
      const tp = ep.label === 1 && ep.pred === 1;
      const err = ep.label !== ep.pred;
      const fill = tp ? '#1a73e8' : err && ep.pred === 1 ? '#fef3e6' : '#ffffff';
      const stroke = err ? '#c26401' : tp ? '#1557b0' : '#80868b';
      svg += `<circle cx="${cx}" cy="${cy}" r="${tp || err ? 11 : 8.5}" fill="${fill}" stroke="${stroke}" stroke-width="${err ? 3 : 2}" ${err ? 'stroke-dasharray="3,2"' : ''} />`;
      if (tp) {
        svg += `<text x="${cx}" y="${cy + 3.5}" text-anchor="middle" font-size="10" font-weight="700" fill="#ffffff" font-family="Inter,sans-serif">✓</text>`;
      } else if (err) {
        svg += `<text x="${cx}" y="${cy + 3.5}" text-anchor="middle" font-size="10" font-weight="700" fill="#c26401" font-family="Inter,sans-serif">!</text>`;
      }
      if (ep.in_test) {
        svg += `<rect x="${cx + 10}" y="${cy - 18}" width="15" height="13" rx="3" fill="#ffffff" stroke="#c9cfd6" />`;
        svg += `<text x="${cx + 17.5}" y="${cy - 8.5}" text-anchor="middle" font-size="8.5" font-weight="600" fill="#3c4043" font-family="JetBrains Mono,monospace">T</text>`;
      }
      svg += `<text x="${cx}" y="${cy + 26}" text-anchor="middle" font-size="11.5" font-weight="${ep.label === 1 ? 600 : 500}" fill="${ep.label === 1 ? '#1f1f1f' : '#5f6368'}" font-family="Inter,sans-serif">${esc(e.name)}</text>`;
      const bStr = e.x_str;
      const cut = Math.max(0, bStr.length - sufLen);
      const matchesSuf = sufLen > 0 && bStr.length >= sufLen && bStr.slice(cut) === head.shared_suffix && ep.label === 1;
      if (matchesSuf) {
        const pre = bStr.slice(0, cut);
        const suf = bStr.slice(cut);
        svg += `<text x="${cx}" y="${cy + 41}" text-anchor="middle" font-size="10" font-family="JetBrains Mono,monospace"><tspan fill="#5f6368">${esc(pre)}</tspan><tspan fill="#1557b0" font-weight="700" text-decoration="underline">${esc(suf)}</tspan><tspan fill="#5f6368">₂</tspan></text>`;
      } else {
        svg += `<text x="${cx}" y="${cy + 41}" text-anchor="middle" font-size="10" fill="#5f6368" font-family="JetBrains Mono,monospace">${esc(bStr)}₂</text>`;
      }
    }
    svg += `</svg>`;

    const weightRows = [
      { sym: '$w_x$', role: 'Primary taxonomy coordinate $x$', val: head.weights_str[0], sep: false },
      { sym: "$w_{x'}$", role: "Secondary coordinate $x'$", val: head.weights_str[1], sep: false },
      { sym: "$w_{x''}$", role: "Tertiary coordinate $x''$", val: head.weights_str[2], sep: false },
      { sym: '$b_{\\text{ISA}}$', role: 'Relation bias (ISA)', val: head.weights_str[3], sep: true },
      { sym: '$b_{\\text{IS}}$', role: 'Relation bias (IS)', val: head.weights_str[4], sep: false },
      { sym: '$b_{\\text{CAN}}$', role: 'Relation bias (CAN)', val: head.weights_str[5], sep: false },
      { sym: '$b_{\\text{HAS}}$', role: 'Relation bias (HAS)', val: head.weights_str[6], sep: false },
    ];

    const fmtTestMetric = (acc, val) => (acc === 1 && val === 0 ? '—' : fmtNum(val, 3));

    root.innerHTML = `
      <div class="stage-head">
        <h2>Quillian Semantic Hierarchy ($2$-adic Classification)</h2>
        <p>
          Each of the 15 entities carries a 3-coordinate $2$-adic code (Martins, 2025) in which
          semantically related concepts share trailing bits (for example, <em>salmon</em>
          <code>1101010₂</code> and <em>sunfish</em> <code>1001010₂</code> both end in <code>1010₂</code>).
          Each ${termBtn('classification', 'binary linear classifier')} predicts positive when
          $|w^\\top x + b_r|_2 \\le 1$.
        </p>
      </div>

      <div class="controls-bar">
        <div class="control-group">
          <span class="control-label">Relation</span>
          <div class="seg-group">
            ${['ALL', 'ISA', 'IS', 'CAN', 'HAS'].map((r) => `<button class="seg-btn ${relF === r ? 'is-active' : ''}" data-q-rel="${r}" type="button">${r}</button>`).join('')}
          </div>
        </div>
        <div class="control-group">
          <span class="control-label">Property</span>
          <select id="q-head" class="ctrl-select" aria-label="Choose Quillian property">
            ${filtered.map((h) => `<option value="${esc(h.name)}" ${h.name === head.name ? 'selected' : ''}>${esc(h.relation)} ${esc(h.attribute)}</option>`).join('')}
          </select>
        </div>
        ${head.shared_trailing_bits > 0 ? `<span class="panel-sub">Shared positive suffix: <span class="mono">…<u>${esc(head.shared_suffix)}</u>₂</span> (${head.shared_trailing_bits} bits)</span>` : `<span class="panel-sub">Separated across secondary coordinate $x'$</span>`}
      </div>

      <div class="panel">
        <div class="panel-head">
          <h3 class="panel-title">Martins (2025) $2$-adic Taxonomy: ${esc(head.relation)} ${esc(head.attribute)}</h3>
          <span class="panel-sub">Predictions across all 15 entities</span>
        </div>
        ${svg}
        <div class="legend">
          <span class="legend-item"><span class="swatch-dot swatch-blue"></span> True positive (✓)</span>
          <span class="legend-item"><span class="swatch-dot" style="border:2px solid #80868b;background:#fff"></span> True negative</span>
          <span class="legend-item"><span class="swatch-dot" style="border:2.5px dashed #c26401;background:#fef3e6"></span> Misclassification (!)</span>
          <span class="legend-item"><span class="inline-badge">T</span> Held-out test proposition</span>
        </div>
      </div>

      <div class="grid-equal panel-gap">
        <div class="panel">
          <div class="panel-head">
            <h3 class="panel-title">Held-Out Test Metrics vs. Permuted Control</h3>
            <span class="panel-sub">80/20 proposition split</span>
          </div>
          <table class="booktabs">
            <thead>
              <tr><th>Scope</th><th class="num">Accuracy</th><th class="num">F1</th><th class="num">AP</th></tr>
            </thead>
            <tbody>
              <tr class="row-emphasis">
                <td>${esc(head.relation)} ${esc(head.attribute)}</td>
                <td class="num">${(head.test_acc * 100).toFixed(1)}%</td>
                <td class="num">${fmtTestMetric(head.test_acc, head.test_f1)}</td>
                <td class="num">${fmtTestMetric(head.test_acc, head.test_ap)}</td>
              </tr>
              <tr>
                <td>Same property (permuted codes)</td>
                <td class="num">${(head.perm_acc * 100).toFixed(1)}%</td>
                <td class="num">${fmtTestMetric(head.perm_acc, head.perm_f1)}</td>
                <td class="num">${fmtTestMetric(head.perm_acc, head.perm_ap)}</td>
              </tr>
              <tr class="row-emphasis row-group-sep">
                <td>Pooled (14 properties)</td>
                <td class="num">${(data.pooled_selected.ours.accuracy * 100).toFixed(1)}%</td>
                <td class="num">${fmtNum(data.pooled_selected.ours.f1, 3)}</td>
                <td class="num">${fmtNum(data.pooled_selected.ours.ap, 3)}</td>
              </tr>
              <tr>
                <td>Pooled (permuted codes)</td>
                <td class="num">${(data.pooled_selected.permuted.accuracy * 100).toFixed(1)}%</td>
                <td class="num">${fmtNum(data.pooled_selected.permuted.f1, 3)}</td>
                <td class="num">${fmtNum(data.pooled_selected.permuted.ap, 3)}</td>
              </tr>
            </tbody>
          </table>
          <p class="panel-sub" style="margin:10px 0 0">A dash indicates no positive proposition fell in this property&rsquo;s 20% test split.</p>
        </div>

        <div class="panel">
          <div class="panel-head">
            <h3 class="panel-title">Learned $2$-adic Linear Weights</h3>
            <span class="panel-sub">Positive when $|w^\\top x + b_r|_2 \\le 1$</span>
          </div>
          <table class="booktabs">
            <thead>
              <tr><th>Parameter</th><th>Role</th><th class="num">Value in $\\mathbb{Q}_2$</th></tr>
            </thead>
            <tbody>
              ${weightRows.map((row) => `
                <tr class="${row.sep ? 'row-group-sep' : ''}">
                  <td>${row.sym}</td>
                  <td>${row.role}</td>
                  <td class="num">${esc(row.val)}</td>
                </tr>
              `).join('')}
            </tbody>
          </table>
        </div>
      </div>

      <details class="code-drawer">
        <summary><span>Code in <code>padic_ml</code></span></summary>
        <pre>python -m padic_ml.examples.quillian --full --vertex_capacity=64 --second_moment=paired</pre>
      </details>
    `;

    root.querySelectorAll('[data-q-rel]').forEach((b) => {
      b.addEventListener('click', () => {
        state.quillian.relationFilter = b.dataset.qRel;
        render();
      });
    });
    root.querySelector('#q-head').addEventListener('change', (e) => {
      state.quillian.head = e.target.value;
      render();
    });
  }

  /* ---------- Intro: Full-Width 3-Step Visual Walkthrough ---------- */

  function buildHullAnatomySvg() {
    const W = 540;
    const H = 330;
    const y0 = 42;   // r = 1
    const y1 = 104;  // r = 1/3
    const y2 = 176;  // r = 1/9 (LCA of 5, 14, 23)
    const y3 = 264;  // leaves r = 0

    const xRoot = 270;
    const xL = 104;
    const xM = 196;
    const xR = 358;
    const xBird = 248;
    const xFish = 398;
    const x5 = 312;
    const x14 = 398;
    const x23 = 484;

    return `
      <svg class="svg-stage" viewBox="0 0 ${W} ${H}" role="img" aria-label="Anatomy of the 3-adic hull Gamma_3">
        <rect x="0" y="0" width="${W}" height="${H}" fill="#ffffff" />

        <!-- Radius axis -->
        <line x1="48" y1="${y3}" x2="48" y2="${y0 - 12}" stroke="#80868b" stroke-width="1.3" />
        <polygon points="48,${y0 - 18} 44,${y0 - 9} 52,${y0 - 9}" fill="#80868b" />
        <text x="48" y="${y0 - 24}" text-anchor="middle" font-size="10.5" fill="#5f6368" font-family="Inter,sans-serif">radius r</text>

        <line x1="44" y1="${y0}" x2="${W - 14}" y2="${y0}" stroke="#f1f3f5" />
        <text x="39" y="${y0 + 3.5}" text-anchor="end" font-size="10" fill="#5f6368" font-family="JetBrains Mono,monospace">1</text>
        <line x1="44" y1="${y1}" x2="${W - 14}" y2="${y1}" stroke="#f1f3f5" />
        <text x="39" y="${y1 + 3.5}" text-anchor="end" font-size="10" fill="#5f6368" font-family="JetBrains Mono,monospace">1/3</text>
        <line x1="44" y1="${y2}" x2="${W - 14}" y2="${y2}" stroke="#f1f3f5" />
        <text x="39" y="${y2 + 3.5}" text-anchor="end" font-size="10" fill="#5f6368" font-family="JetBrains Mono,monospace">1/9</text>
        <line x1="44" y1="${y3}" x2="${W - 14}" y2="${y3}" stroke="#dfe3e8" />
        <text x="39" y="${y3 + 3.5}" text-anchor="end" font-size="10" fill="#5f6368" font-family="JetBrains Mono,monospace">0</text>

        <!-- Background tree branches -->
        <line x1="${xRoot}" y1="${y0}" x2="${xL}" y2="${y1}" stroke="#dadce0" stroke-width="1.5" />
        <line x1="${xL}" y1="${y1}" x2="${xL - 26}" y2="${y3}" stroke="#e8eaed" stroke-width="1.2" />
        <line x1="${xL}" y1="${y1}" x2="${xL}" y2="${y3}" stroke="#e8eaed" stroke-width="1.2" />
        <line x1="${xL}" y1="${y1}" x2="${xL + 26}" y2="${y3}" stroke="#e8eaed" stroke-width="1.2" />

        <line x1="${xRoot}" y1="${y0}" x2="${xM}" y2="${y1}" stroke="#dadce0" stroke-width="1.5" />
        <line x1="${xM}" y1="${y1}" x2="${xM - 20}" y2="${y3}" stroke="#e8eaed" stroke-width="1.2" />
        <line x1="${xM}" y1="${y1}" x2="${xM + 20}" y2="${y3}" stroke="#e8eaed" stroke-width="1.2" />

        <line x1="${xRoot}" y1="${y0}" x2="${xR}" y2="${y1}" stroke="#5f6368" stroke-width="1.8" />
        <line x1="${xR}" y1="${y1}" x2="${xBird}" y2="${y3}" stroke="#c4c9d0" stroke-width="1.4" />
        <line x1="${xR}" y1="${y1}" x2="${xFish}" y2="${y2}" stroke="#5f6368" stroke-width="1.8" />
        <line x1="${xFish}" y1="${y2}" x2="${x5}" y2="${y3}" stroke="#c4c9d0" stroke-width="1.5" />

        <!-- Highlighted geodesic arc between 14 and 23 via LCA at r = 1/9 -->
        <polyline points="${x14},${y3} ${xFish},${y2} ${x23},${y3}" fill="none" stroke="#1a73e8" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" />

        <!-- Inner vertex markers -->
        <circle cx="${xRoot}" cy="${y0}" r="5" fill="#ffffff" stroke="#3c4043" stroke-width="1.8" />
        <circle cx="${xL}" cy="${y1}" r="3.5" fill="#ffffff" stroke="#c4c9d0" stroke-width="1.4" />
        <circle cx="${xM}" cy="${y1}" r="3.5" fill="#ffffff" stroke="#c4c9d0" stroke-width="1.4" />
        <circle cx="${xR}" cy="${y1}" r="4.5" fill="#ffffff" stroke="#5f6368" stroke-width="1.6" />
        <circle cx="${xFish}" cy="${y2}" r="6" fill="#1a73e8" stroke="#ffffff" stroke-width="2" />

        <!-- Direct annotations (matching poster) -->
        <text x="${xRoot + 12}" y="${y0 + 4}" font-size="11" font-weight="600" fill="#1f1f1f" font-family="Inter,sans-serif">Inner vertices (r ∈ p<tspan baseline-shift="super" font-size="8">ℤ</tspan>, p + 1 edges)</text>
        <text x="${xR + 28}" y="${(y1 + y2) / 2 + 4}" font-size="10.5" fill="#5f6368" font-family="Inter,sans-serif">Open edges (r ∉ p<tspan baseline-shift="super" font-size="7.5">ℤ</tspan>)</text>
        <text x="${xFish - 14}" y="${y2 - 8}" text-anchor="end" font-size="10.5" font-weight="600" fill="#1557b0" stroke="#ffffff" stroke-width="3.5" paint-order="stroke" font-family="Inter,sans-serif">LCA ζ(14, 1/9) = ζ(23, 1/9)</text>

        <!-- Leaves -->
        <circle cx="${x5}" cy="${y3}" r="4.5" fill="#80868b" />
        <text x="${x5}" y="${y3 + 19}" text-anchor="middle" font-size="11" fill="#5f6368" font-family="Inter,sans-serif">5</text>
        <text x="${x5}" y="${y3 + 33}" text-anchor="middle" font-size="9.8" fill="#80868b" font-family="JetBrains Mono,monospace">…012₃</text>

        <circle cx="${x14}" cy="${y3}" r="6.5" fill="#1a73e8" stroke="#ffffff" stroke-width="2" />
        <text x="${x14}" y="${y3 + 19}" text-anchor="middle" font-size="11" font-weight="600" fill="#1557b0" font-family="Inter,sans-serif">14</text>
        <text x="${x14}" y="${y3 + 33}" text-anchor="middle" font-size="9.8" fill="#1557b0" font-family="JetBrains Mono,monospace">…112₃</text>

        <circle cx="${x23}" cy="${y3}" r="7" fill="#ffffff" stroke="#c26401" stroke-width="2.6" />
        <circle cx="${x23}" cy="${y3}" r="2.3" fill="#c26401" />
        <text x="${x23}" y="${y3 + 19}" text-anchor="middle" font-size="11" font-weight="600" fill="#c26401" font-family="Inter,sans-serif">23</text>
        <text x="${x23}" y="${y3 + 33}" text-anchor="middle" font-size="9.8" fill="#c26401" font-family="JetBrains Mono,monospace">…212₃</text>

        <text x="150" y="${y3 + 28}" text-anchor="middle" font-size="11" font-weight="500" fill="#5f6368" font-family="Inter,sans-serif">Leaves ∈ ℚ₃ (r = 0)</text>
      </svg>`;
  }

  function renderIntroStage(root) {
    const slide = Math.max(0, Math.min(2, state.intro.slide));
    state.intro.slide = slide;

    const slideMeta = [
      { id: 0, label: '1. Why $p$-adics?' },
      { id: 1, label: '2. Lifting to $\\Gamma_p$' },
      { id: 2, label: '3. Optimization' },
    ];

    let bodyHtml = '';

    if (slide === 0) {
      const martinsRows = [
        { name: 'pine (plant)', pre: '100000', hl: '0', x: 64, dist: '1/2', ref: false },
        { name: 'rose (plant)', pre: '100100', hl: '0', x: 72, dist: '1/2', ref: false },
        { name: 'robin (bird)', pre: '10000', hl: '10', x: 66, dist: '1/8', ref: false },
        { name: 'canary (bird)', pre: '11000', hl: '10', x: 98, dist: '1/8', ref: false },
        { name: 'sunfish (fish)', pre: '100', hl: '1010', x: 74, dist: '1/32', ref: false },
        { name: 'salmon (fish, ref)', pre: '', hl: '1101010', x: 106, dist: '0', ref: true },
      ];
      bodyHtml = `
        <div class="intro-grid">
          <div class="panel intro-copy">
            <h3>Hierarchies in $\\mathbb{Q}_p$, and why flat losses stall</h3>
            <p>
              Most machine learning models assume Euclidean space $\\mathbb{R}^n$. In the
              ${termBtn('valuation', '$p$-adic numbers $\\mathbb{Q}_p$')}, distance depends on
              divisibility by a prime $p$: two integers are close when they share trailing
              ${termBtn('places', 'base-$p$ digits')}.
            </p>
            <div class="eq-block">
              $$|x - z|_p \\le \\max\\!\\bigl(|x - y|_p,\\; |y - z|_p\\bigr)$$
            </div>
            <ul class="intro-points">
              <li><strong>Compact hierarchies:</strong> an isometric embedding of $N$ ultrametric points in $\\mathbb{R}^d$ takes at least $N - 1$ axes, whereas $\\mathbb{Q}_p$ encodes trees in a single coordinate.</li>
              <li><strong>Zero gradients on $\\mathbb{Q}_p$:</strong> because $\\mathbb{Q}_p$ is totally path-disconnected, losses such as $|c - y|_p$ stay locally constant away from their minima, confining prior native optimizers to discrete search.</li>
            </ul>
          </div>

          <div class="panel">
            <div class="panel-head">
              <h3 class="panel-title">Base-2 Hierarchical Encoding (Martins, 2025)</h3>
              <span class="panel-sub">Shared trailing bits = smaller $2$-adic distance</span>
            </div>
            <table class="booktabs">
              <thead>
                <tr>
                  <th>Entity (clade)</th>
                  <th class="num">Base-2 code</th>
                  <th class="num">$x$</th>
                  <th class="num">$|x - 106|_2$</th>
                </tr>
              </thead>
              <tbody>
                ${martinsRows.map((r) => `
                  <tr class="${r.ref ? 'row-emphasis row-group-sep' : ''}">
                    <td>${esc(r.name)}</td>
                    <td class="num">${esc(r.pre)}<span class="bit-hl">${esc(r.hl)}</span><sub>2</sub></td>
                    <td class="num">${r.x}</td>
                    <td class="num">${r.dist}</td>
                  </tr>
                `).join('')}
              </tbody>
            </table>
            <p class="caption-line">
              Every matching trailing bit halves the $2$-adic distance to <em>salmon</em> ($106 = 1101010_2$).
              The <strong>Quillian</strong> tab trains linear $2$-adic classifiers directly on this encoding.
            </p>
          </div>
        </div>
      `;
    } else if (slide === 1) {
      bodyHtml = `
        <div class="intro-grid">
          <div class="panel intro-copy">
            <h3>Lifting $\\mathbb{Q}_p$ to its $p$-adic hull $\\Gamma_p$</h3>
            <p>
              To create continuous paths between $p$-adic numbers, we pair each center $x \\in \\mathbb{Q}_p$
              with a radius $r \\ge 0$ to form a point $\\zeta_{x, r}$ in the
              ${termBtn('hull', '$p$-adic hull $\\Gamma_p$')}, the tight span of $\\mathbb{Q}_p$ inside the
              Berkovich affine line:
            </p>
            <div class="eq-block">
              $$\\zeta_{x, r} = \\zeta_{x', r'} \\iff r = r' \\text{ and } |x - x'|_p \\le r$$
            </div>
            <p>
              Analytic maps extend continuously across $\\Gamma_p$. For regression, the
              ${termBtn('direct-loss', 'tree-distance loss')} varies linearly along every edge and matches
              $|\\hat y - y|_p$ on $\\mathbb{Q}_p$:
            </p>
            <div class="eq-block">
              $$\\ell_d(\\zeta_{\\hat y, \\hat r}, y) = \\max\\!\\bigl(|\\hat y - y|_p,\\; \\hat r\\bigr) - \\tfrac{1}{2}\\hat r$$
            </div>
          </div>

          <div class="panel">
            <div class="panel-head">
              <h3 class="panel-title">Tree Geometry of $\\Gamma_3$</h3>
              <span class="panel-sub">Path from $14$ to $23$ via least common ancestor $r = 1/9$</span>
            </div>
            ${buildHullAnatomySvg()}
            <p class="caption-line">
              Choosing one of the $p$ downward edges at an inner vertex fixes the next base-$p$ digit.
              Moving upward widens the disk until distant branches meet.
            </p>
          </div>
        </div>
      `;
    } else {
      bodyHtml = `
        <div class="intro-grid">
          <div class="panel intro-copy">
            <h3>Gradient descent, Momentum, and Adam on $\\Gamma_p$</h3>
            <ul class="intro-points">
              <li><strong>Steepest branch &amp; vertex clipping:</strong> pick the steepest ${termBtn('descent', 'directional derivative')} over $2$ directions on an edge or $p + 1$ at a vertex. Because geodesics branch into $p$ continuations at every vertex, steps clip at the first vertex reached.</li>
              <li><strong>Momentum, Adam &amp; coupled groups:</strong> average shared up/down edge slopes with local per-vertex histories. In multi-parameter models, partition interacting weights into ${termBtn('groups', 'coupled groups')} so one coordinate per group steps together.</li>
              <li><strong>Classification:</strong> ${termBtn('classification', 'valuation logits')} score each class output disk for softmax, and binary heads threshold $|w^\\top x + b|_p \\le 1$:</li>
            </ul>
            <div class="eq-block">
              $$z_k = -\\log_p \\max\\!\\bigl(|\\hat c_k|_p,\\; \\hat r_k\\bigr)$$
            </div>
          </div>

          <div class="panel">
            <div class="panel-head">
              <h3 class="panel-title">Explore the Interactive Walkthrough</h3>
              <span class="panel-sub">Three worked examples from the paper</span>
            </div>
            <div class="jump-list">
              <button class="jump-card" type="button" data-jump="point">
                <div class="jump-card-head">
                  <span class="jump-card-title">Point &amp; Disk</span>
                  <span class="jump-card-arrow">Open &rarr;</span>
                </div>
                <p class="jump-card-desc">
                  Follow a single $3$-adic parameter climbing from <em>salmon</em> ($14$) to the vertex shared with
                  <em>tuna</em> ($23$) and descending to the leaf, contrasted against flat $\\mathbb{Q}_3$.
                </p>
              </button>

              <button class="jump-card" type="button" data-jump="regression">
                <div class="jump-card-head">
                  <span class="jump-card-title">Regression</span>
                  <span class="jump-card-arrow">Open &rarr;</span>
                </div>
                <p class="jump-card-desc">
                  Watch three coupled $3$-adic weights recover $w^* = (19, 41, 73)$ through expanding Berkovich
                  trees under gradient descent, Momentum, and Adam (including wrong-branch escapes).
                </p>
              </button>

              <button class="jump-card" type="button" data-jump="quillian">
                <div class="jump-card-head">
                  <span class="jump-card-title">Quillian</span>
                  <span class="jump-card-arrow">Open &rarr;</span>
                </div>
                <p class="jump-card-desc">
                  Inspect learned $2$-adic linear classifiers across Martins&rsquo;s (2025) 15-entity taxonomy,
                  comparing held-out accuracy against permuted-code controls.
                </p>
              </button>
            </div>
          </div>
        </div>
      `;
    }

    root.innerHTML = `
      <div class="stage-head">
        <h2>Walkthrough Introduction</h2>
        <p>Three concepts behind continuous optimization on the $p$-adic hull $\\Gamma_p$.</p>
      </div>

      <div class="intro-bar">
        <div class="seg-group" role="tablist" aria-label="Introduction steps">
          ${slideMeta.map((m) => `
            <button
              class="seg-btn ${m.id === slide ? 'is-active' : ''}"
              role="tab"
              type="button"
              aria-selected="${m.id === slide}"
              data-intro-slide="${m.id}"
            >${m.label}</button>
          `).join('')}
        </div>
        <div class="intro-stepper">
          <button id="intro-prev-top" class="step-btn" type="button" ${slide === 0 ? 'disabled' : ''}>&larr; Prev</button>
          <span class="step-readout" style="min-width:48px;text-align:center">${slide + 1} / 3</span>
          <button id="intro-next-top" class="step-btn" type="button">${slide === 2 ? 'Point &amp; Disk &rarr;' : 'Next &rarr;'}</button>
        </div>
      </div>

      ${bodyHtml}

      <nav class="stage-pager" aria-label="Introduction navigation">
        <button id="intro-prev-bot" class="pager-btn" type="button" ${slide === 0 ? 'disabled' : ''}><span>&larr; ${slide > 0 ? slideMeta[slide - 1].label.replace(/^\d+\.\s*/, '') : 'Previous'}</span></button>
        <button id="intro-next-bot" class="pager-btn" type="button"><span>${slide < 2 ? `${slideMeta[slide + 1].label.replace(/^\d+\.\s*/, '')} &rarr;` : 'Point &amp; Disk &rarr;'}</span></button>
      </nav>
    `;

    root.querySelectorAll('[data-intro-slide]').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.intro.slide = Number(btn.dataset.introSlide);
        render();
      });
    });

    const goPrev = () => {
      if (state.intro.slide > 0) {
        state.intro.slide -= 1;
        render();
      }
    };
    const goNext = () => {
      if (state.intro.slide < 2) {
        state.intro.slide += 1;
        render();
      } else {
        switchTab('point');
      }
    };

    root.querySelector('#intro-prev-top').addEventListener('click', goPrev);
    root.querySelector('#intro-next-top').addEventListener('click', goNext);
    root.querySelector('#intro-prev-bot').addEventListener('click', goPrev);
    root.querySelector('#intro-next-bot').addEventListener('click', goNext);

    root.querySelectorAll('[data-jump]').forEach((btn) => {
      btn.addEventListener('click', () => switchTab(btn.dataset.jump));
    });
    root.querySelectorAll('[data-glossary]').forEach((btn) => {
      btn.addEventListener('click', () => openGlossary(btn.dataset.glossary));
    });

    renderMath(root);
  }

  /* ---------- Playback & Core Render ---------- */

  function togglePlay(maxStep, key) {
    if (playTimer !== null) {
      stopPlayback();
      render();
      return;
    }
    if (state[key].step >= maxStep) state[key].step = 0;
    playTimer = window.setInterval(() => {
      if (state[key].step >= maxStep) {
        stopPlayback();
        render();
        return;
      }
      state[key].step += 1;
      render();
    }, 650);
    render();
  }

  async function render() {
    document.querySelectorAll('.nav-tab').forEach((t) => {
      const active = t.dataset.tab === state.tab;
      t.setAttribute('aria-selected', String(active));
      if (active && t.scrollIntoView) {
        t.scrollIntoView({ inline: 'nearest', block: 'nearest' });
      }
    });

    const viewHome = document.getElementById('view-home');
    const viewIntro = document.getElementById('view-intro');
    const viewExplorer = document.getElementById('view-explorer');

    const isHome = state.tab === 'home';
    const isIntro = state.tab === 'intro';
    const isExplorer = !isHome && !isIntro;

    viewHome.hidden = !isHome;
    viewIntro.hidden = !isIntro;
    viewExplorer.hidden = !isExplorer;

    if (!isHome) {
      const video = document.getElementById('explainer-video');
      if (video && !video.paused) video.pause();
    }

    writeHash();

    if (isIntro) {
      renderIntroStage(document.getElementById('intro-root'));
      return;
    }

    if (!isExplorer) return;

    viewExplorer.setAttribute('aria-labelledby', `tab-${state.tab}`);

    const idx = WALKTHROUGH_STEPS.findIndex((s) => s.id === state.tab);
    const prevBtn = document.getElementById('prev-stage-btn');
    const nextBtn = document.getElementById('next-stage-btn');
    prevBtn.disabled = idx <= 0;
    nextBtn.disabled = idx >= WALKTHROUGH_STEPS.length - 1;
    if (idx > 0) prevBtn.textContent = `← ${WALKTHROUGH_STEPS[idx - 1].title}`;
    if (idx < WALKTHROUGH_STEPS.length - 1) nextBtn.textContent = `${WALKTHROUGH_STEPS[idx + 1].title} →`;

    const root = document.getElementById('stage-root');
    try {
      const data = await loadTrace(state.tab);
      if (state.tab === 'point') renderPointStage(data, root);
      else if (state.tab === 'regression') renderRegressionStage(data, root);
      else if (state.tab === 'quillian') renderQuillianStage(data, root);

      renderMath(root);

      root.querySelectorAll('[data-glossary]').forEach((btn) => {
        btn.addEventListener('click', () => openGlossary(btn.dataset.glossary));
      });
    } catch (err) {
      root.innerHTML = `<div class="panel"><strong>Could not load trace data.</strong><p class="caption-line">${esc(err.message)}</p></div>`;
    }
  }

  /* ---------- Glossary Drawer ---------- */

  function populateGlossary() {
    const body = document.getElementById('glossary-body');
    body.innerHTML = GLOSSARY.map((g) => `
      <div class="glossary-entry" id="gloss-${esc(g.id)}">
        <h3 class="glossary-term">${g.term}</h3>
        <p class="glossary-def">${g.def}</p>
      </div>
    `).join('');
    renderMath(body);
  }

  function openGlossary(entryId) {
    const drawer = document.getElementById('glossary-drawer');
    const back = document.getElementById('drawer-backdrop');
    drawer.classList.add('is-open');
    back.classList.add('is-open');
    drawer.setAttribute('aria-hidden', 'false');
    back.setAttribute('aria-hidden', 'false');
    renderMath(drawer);
    document.querySelectorAll('.glossary-entry.is-flash').forEach((el) => el.classList.remove('is-flash'));
    if (entryId) {
      const target = document.getElementById(`gloss-${entryId}`);
      if (target) {
        target.scrollIntoView({ behavior: 'smooth', block: 'center' });
        target.classList.add('is-flash');
      }
    }
    document.getElementById('glossary-close-btn').focus();
  }

  function closeGlossary() {
    const drawer = document.getElementById('glossary-drawer');
    const back = document.getElementById('drawer-backdrop');
    drawer.classList.remove('is-open');
    back.classList.remove('is-open');
    drawer.setAttribute('aria-hidden', 'true');
    back.setAttribute('aria-hidden', 'true');
  }

  /* ---------- Home Video & BibTeX Controls ---------- */

  function initHomeControls() {
    const video = document.getElementById('explainer-video');
    const playBtn = document.getElementById('play-explainer-btn');
    if (video && playBtn) {
      video.removeAttribute('controls');
      const revealControls = () => {
        video.setAttribute('controls', '');
        playBtn.classList.add('is-hidden');
        playBtn.setAttribute('tabindex', '-1');
      };
      playBtn.addEventListener('click', () => {
        revealControls();
        const playPromise = video.play();
        if (playPromise && typeof playPromise.catch === 'function') {
          playPromise.catch(() => video.setAttribute('controls', ''));
        }
        video.focus();
      });
      video.addEventListener('play', revealControls);
      video.addEventListener('seeking', revealControls);
    }

    const copyBtn = document.getElementById('copy-bibtex-btn');
    const bibEl = document.getElementById('bibtex-code');
    if (copyBtn && bibEl) {
      copyBtn.addEventListener('click', () => {
        const text = bibEl.textContent || '';
        const markCopied = () => {
          copyBtn.textContent = 'Copied';
          copyBtn.classList.add('is-copied');
          window.clearTimeout(copyBtn._t);
          copyBtn._t = window.setTimeout(() => {
            copyBtn.textContent = 'Copy';
            copyBtn.classList.remove('is-copied');
          }, 1800);
        };
        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(text).then(markCopied, () => {});
        } else {
          const ta = document.createElement('textarea');
          ta.value = text;
          ta.setAttribute('readonly', '');
          ta.style.position = 'fixed';
          ta.style.opacity = '0';
          document.body.appendChild(ta);
          ta.select();
          try {
            document.execCommand('copy');
            markCopied();
          } finally {
            document.body.removeChild(ta);
          }
        }
      });
    }
  }

  /* ---------- Bootstrap ---------- */

  function switchTab(nextTab) {
    if (!TABS.includes(nextTab)) return;
    stopPlayback();
    state.tab = nextTab;
    window.scrollTo({ top: 0, behavior: 'auto' });
    render();
  }

  function init() {
    populateGlossary();
    initHomeControls();
    readHash();

    document.querySelectorAll('.nav-tab').forEach((tab) => {
      tab.addEventListener('click', () => switchTab(tab.dataset.tab));
    });

    const homeWalkthroughBtn = document.getElementById('home-walkthrough-btn');
    if (homeWalkthroughBtn) {
      homeWalkthroughBtn.addEventListener('click', () => switchTab('intro'));
    }

    document.getElementById('prev-stage-btn').addEventListener('click', () => {
      const i = WALKTHROUGH_STEPS.findIndex((s) => s.id === state.tab);
      if (i > 0) switchTab(WALKTHROUGH_STEPS[i - 1].id);
    });

    document.getElementById('next-stage-btn').addEventListener('click', () => {
      const i = WALKTHROUGH_STEPS.findIndex((s) => s.id === state.tab);
      if (i >= 0 && i < WALKTHROUGH_STEPS.length - 1) switchTab(WALKTHROUGH_STEPS[i + 1].id);
    });

    document.getElementById('glossary-open-btn').addEventListener('click', () => openGlossary());
    document.getElementById('glossary-close-btn').addEventListener('click', closeGlossary);
    document.getElementById('drawer-backdrop').addEventListener('click', closeGlossary);

    document.addEventListener('keydown', (e) => {
      if (e.target && ['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
      if (e.key === 'Escape') {
        closeGlossary();
        return;
      }
      if (e.key === 'g' || e.key === 'G') {
        const open = document.getElementById('glossary-drawer').classList.contains('is-open');
        if (open) closeGlossary();
        else openGlossary();
        return;
      }
      if (state.tab === 'intro') {
        if (e.key === 'ArrowRight') {
          e.preventDefault();
          if (state.intro.slide < 2) {
            state.intro.slide += 1;
            render();
          }
        } else if (e.key === 'ArrowLeft') {
          e.preventDefault();
          if (state.intro.slide > 0) {
            state.intro.slide -= 1;
            render();
          }
        }
        return;
      }
      if (state.tab === 'point' || state.tab === 'regression') {
        const data = cache.get(state.tab);
        if (!data) return;
        const maxStep = state.tab === 'point'
          ? (data.presets.find((p) => p.id === state.point.preset) || data.presets[0]).steps.length - 1
          : (data.runs.find((r) => r.id === state.regression.run) || data.runs[0]).steps.length - 1;
        if (e.key === 'ArrowRight') {
          e.preventDefault();
          stopPlayback();
          state[state.tab].step = Math.min(maxStep, state[state.tab].step + 1);
          render();
        } else if (e.key === 'ArrowLeft') {
          e.preventDefault();
          stopPlayback();
          state[state.tab].step = Math.max(0, state[state.tab].step - 1);
          render();
        } else if (e.key === ' ') {
          e.preventDefault();
          togglePlay(maxStep, state.tab);
        }
      }
    });

    window.addEventListener('hashchange', () => {
      stopPlayback();
      readHash();
      render();
    });

    render();
  }

  document.addEventListener('DOMContentLoaded', init);
  window.addEventListener('load', () => {
    renderMath(document.getElementById('glossary-body'));
    renderMath(document.getElementById('intro-root'));
    renderMath(document.getElementById('stage-root'));
  });
})();
