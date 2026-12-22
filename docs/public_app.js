"use strict";
/* ============ MoMoBench Public External Benchmark Page (100% English) ============ */

let DATA = null;
let curLbView = "overall";   // "overall" | "环境与空间" | "物件与载具" | "角色与生物"
let curLbSort = { key: "avg_total", dir: -1 };
let curShowcase = [];

const LNAME_EN = {
  L1: "Geometry",
  L2: "Visual",
  L3: "Compliance",
  L4: "Structure",
  L6: "Space & Craft",
  L7: "Motion & Video",
};
const LCOLOR = {
  L0: "#112532",
  L1: "var(--l1,#c2d2dc)",
  L2: "var(--l2,#94b0c2)",
  L3: "var(--l3,#63889e)",
  L4: "var(--l4,#3a627a)",
  L5: "#204358",
  L6: "var(--l6,#204358)",
  L7: "var(--l7,#112532)",
};
const LID = id => id === "L6" ? "L5" : id === "L7" ? "L6" : id;
const CAT_KEYS = ["环境与空间", "物件与载具", "角色与生物"];
const CAT_EN = {
  "环境与空间": "Environments & Spaces",
  "物件与载具": "Objects & Vehicles",
  "角色与生物": "Characters & Creatures",
};
const LAY_KEYS = ["L1", "L2", "L3", "L4", "L6", "L7"];
const MEDAL = ["", "\u{1F947}", "\u{1F948}", "\u{1F949}"];

const MICON = [
  [/gpt|openai|astra/i, "openai"],
  [/opus|claude|anthropic/i, "claude"],
  [/grok|xai/i, "grok"],
  [/deepseek/i, "deepseek"],
  [/kimi|moonshot/i, "kimi"],
  [/glm|zhipu/i, "zhipu"],
  [/minimax/i, "minimax"],
  [/gemini|gemma/i, "gemini"],
  [/ernie|wenxin/i, "wenxin"],
  [/^hy\d|hunyuan|tencent/i, "hunyuan"],
  [/mimo|xiaomi/i, "mimo"],
];

function esc(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

function modelIcon(name, size) {
  const t = MICON.find(x => x[0].test(name || ""));
  const s = size || 26, pad = Math.round(s * 0.17);
  if (!t) return '<span class="mico" style="width:' + s + "px;height:" + s + 'px;font-size:11px;color:var(--muted)">?</span>';
  return '<span class="mico" style="width:' + s + "px;height:" + s + "px;padding:" + pad + 'px"><img alt="" src="assets/icons/' + t[1] + '.svg"></span>';
}

function fmt4(v) { return v == null ? "—" : Number(v).toFixed(4); }
function fmt3(v) { return v == null ? "—" : Number(v).toFixed(3); }
function pct1(v) { return v == null ? "—" : (Number(v) * 100).toFixed(1) + "%"; }
function bar(v) {
  const w = Math.max(0, Math.min(100, (Number(v) || 0) * 100)).toFixed(1);
  return '<div class="bar"><i style="width:' + w + '%"></i></div>';
}
function heat(v, lo, hi, rgb) {
  if (v == null || !isFinite(lo) || !isFinite(hi)) return "";
  const t = hi > lo ? (v - lo) / (hi - lo) : 1;
  return "background:rgba(" + (rgb || "224,104,14") + "," + (0.025 + 0.155 * t).toFixed(3) + ")";
}

/* ============ 1. FULL-VIEWPORT HERO (10 DRAGGABLE 3D MODELS + 3 BALANCED ORBITS) ============ */
/* Three graceful, well-proportioned rotating ellipses (flattest elongated orbits removed) */
const HM_ORB = [
  [[465, 275, 24]],
  [[260, 495, 16]],
  [[345, 515, -26]],
];
function hmOrbGeo(w, h) {
  const W = w || document.documentElement.clientWidth || innerWidth;
  const H = h || innerHeight;
  const S = Math.ceil(Math.hypot(W, H) * 1.15);
  const sx = W / 1000, sy = H / 1000;
  return {
    S,
    groups: HM_ORB.map(g => g.map(([rx, ry, deg]) => {
      const t = deg * Math.PI / 180, c = Math.cos(t), s = Math.sin(t);
      const a11 = sx * c * rx, a12 = -sx * s * ry, a21 = sy * s * rx, a22 = sy * c * ry;
      const p = a11 * a11 + a12 * a12, q = a11 * a21 + a12 * a22, r = a21 * a21 + a22 * a22;
      const m = (p + r) / 2, d = Math.sqrt(((p - r) / 2) ** 2 + q * q);
      return { rx: Math.sqrt(m + d), ry: Math.sqrt(Math.max(0, m - d)), deg: Math.atan2(2 * q, p - r) * 90 / Math.PI };
    }))
  };
}
const hmEll = (e, S) => {
  const c = S / 2;
  return { cx: c, cy: c, rx: e.rx.toFixed(1), ry: e.ry.toFixed(1), transform: "rotate(" + e.deg.toFixed(3) + " " + c + " " + c + ")" };
};
function hmOrbSvg() {
  const { S, groups } = hmOrbGeo();
  return groups.map((g, i) => '<svg class="hm-orb r' + i + '" width="' + S + '" height="' + S + '" viewBox="0 0 ' + S + " " + S + '" aria-hidden="true">'
    + g.map(e => "<ellipse " + Object.entries(hmEll(e, S)).map(([k, v]) => k + '="' + v + '"').join(" ") + "/>").join("") + "</svg>").join("");
}

function renderHomeSection() {
  const st = DATA.stats;
  const title = '<span><em class="hm-pink">Mo</em><em class="hm-blue">Mo</em></span><span class="hm-bench-split">Bench</span>';
  const fr = (s, cls) => '<div class="hm-fr' + (cls ? " " + cls : "") + '" style="' + s + '"></div>';
  return '<section class="pub-hero-wrap" id="home">'
    + '<div class="hm" id="hm">'
    + '<div class="hm-t back">' + title + "</div>"
    + '<canvas class="hm-cv" id="hm-cv"></canvas>'
    + '<div class="hm-t front">' + title + "</div>"
    + hmOrbSvg()
    + fr("left:76px;bottom:84px;width:110px;height:110px;border-left-width:1.5px;border-bottom-width:1.5px", "blue")
    + fr("right:76px;top:92px;width:150px;height:24%;border-top-width:1.5px;border-right-width:1.5px")
    + '<a class="hm-scroll" href="#overview">Scroll to explore ↓</a>'
    + '<div class="hm-tip" id="hm-tip"></div>'
    + '<div class="hm-load" id="hm-load">LOADING 3D MODELS</div>'
    + "</div>"
    + '<div class="overview-band" id="overview">'
    + '<div class="hero-intro">'
    + "<p>MoMoBench (Modeling &amp; Motion Benchmark) is a benchmark comprised of end-to-end tasks evaluating whether frontier LLMs with dedicated agent harnesses can transform natural-language production briefs into animated native Blender projects and showcase videos—spanning 3D modeling, diverse animation &amp; physical motion, and fine-grained geometric and kinematic verification.</p>"
    + '<div class="hero-actions">'
    + '<a class="pub-btn primary" href="#leaderboard">View Leaderboard ↓</a>'
    + '<a class="pub-btn" href="#showcase">Explore Showcase ↓</a>'
    + "</div></div>"
    + '<div class="stat-strip">'
    + '<div class="stat-item"><div class="stat-num">' + st.tasks + '</div><div class="stat-label">Tasks</div><div class="stat-sub">Real-world production briefs covering end-to-end 3D modeling and animation</div></div>'
    + '<div class="stat-item"><div class="stat-num">' + st.rubrics + '</div><div class="stat-label">Atomic Rubrics</div><div class="stat-sub">Hidden structural, visual, and temporal rubrics averaging 46.4 per task</div></div>'
    + '<div class="stat-item"><div class="stat-num">' + st.subcategories + '</div><div class="stat-label">Subcategories</div><div class="stat-sub">Balanced across ' + st.categories_l1 + " domains and " + st.categories_l2 + " mid-level categories (3 tasks each)</div></div>"
    + '<div class="stat-item"><div class="stat-num">' + st.models + '</div><div class="stat-label">Evaluated Models</div><div class="stat-sub">' + st.deliverables + " native .blend and video deliveries verified in isolated containers</div></div>"
    + "</div></div></section>";
}

async function initHeroScene() {
  const box = document.getElementById("hm");
  const cv = document.getElementById("hm-cv");
  const loadEl = document.getElementById("hm-load");
  const tip = document.getElementById("hm-tip");
  if (!box || !cv || !DATA || !DATA.heroPool || !DATA.heroPool.length) {
    if (loadEl) loadEl.remove();
    return;
  }
  const pool = [...DATA.heroPool];
  for (let i = pool.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [pool[i], pool[j]] = [pool[j], pool[i]];
  }
  const picked = pool.slice(0, 10).sort((a, b) => (a.sz || 9e9) - (b.sz || 9e9));

  let T, R;
  try {
    T = await import("./assets/vendor/three_bundle.js");
    if (!cv.isConnected) return;
    R = new T.WebGLRenderer({ canvas: cv, antialias: true, alpha: true, powerPreference: "high-performance" });
  } catch (e) {
    if (loadEl) loadEl.remove();
    return;
  }
  R.setPixelRatio(Math.min(devicePixelRatio || 1, 1.5));
  R.toneMapping = T.ACESFilmicToneMapping;
  R.toneMappingExposure = 1.05;

  const scene = new T.Scene();
  const cam = new T.PerspectiveCamera(30, 1, 0.1, 200);
  const pm = new T.PMREMGenerator(R);
  scene.environment = pm.fromScene(new T.RoomEnvironment(), 0.04).texture;
  pm.dispose();
  const gnd = getComputedStyle(document.documentElement).getPropertyValue("--bg").trim() || "#fdfaf7";
  scene.add(new T.HemisphereLight(0xffffff, new T.Color(gnd), 0.92));
  const sun = new T.DirectionalLight(0xffffff, 1.4);
  sun.position.set(3, 6, 5);
  scene.add(sun);
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;

  let camZ = 14;
  function resize() {
    const w = box.clientWidth || innerWidth, h = box.clientHeight || innerHeight;
    R.setSize(w, h, false);
    cam.aspect = w / h;
    camZ = 2.75 / Math.tan(T.MathUtils.degToRad(15)) / Math.min(1, cam.aspect) * 1.48;
    cam.updateProjectionMatrix();
    const { S, groups } = hmOrbGeo(w, h);
    box.querySelectorAll(".hm-orb").forEach((svg, i) => {
      svg.setAttribute("width", S);
      svg.setAttribute("height", S);
      svg.setAttribute("viewBox", "0 0 " + S + " " + S);
      svg.querySelectorAll("ellipse").forEach((el, j) => {
        for (const [k, v] of Object.entries(hmEll(groups[i][j], S))) el.setAttribute(k, v);
      });
    });
  }
  resize();
  addEventListener("resize", resize);

  const bodies = [], meshes = [], ready = [], TGT = 2.25;
  const loader = new T.GLTFLoader();
  loader.setMeshoptDecoder(T.MeshoptDecoder);

  function add(b, gltf, unf) {
    const root = gltf.scene, drop = [];
    root.traverse(o => { if (o.isLight || o.isCamera) drop.push(o); });
    drop.forEach(o => o.parent && o.parent.remove(o));
    try {
      if (unf && unf.v === 1 && typeof hmUnfightApply === "function") hmUnfightApply(T, root, unf.l);
    } catch (_) {}
    const bb = new T.Box3().setFromObject(root), sz = bb.getSize(new T.Vector3()), md = Math.max(sz.x, sz.y, sz.z);
    if (!(md > 0) || !isFinite(md)) return;
    root.position.sub(bb.getCenter(new T.Vector3()));
    const k = TGT * (0.78 + Math.random() * 0.46) / md, g = new T.Group();
    g.add(root);
    g.scale.setScalar(k);
    g.rotation.set(Math.random() * 6.28, Math.random() * 6.28, 0);
    const body = {
      b, g, k, ms: [], r: md * k * 0.42, s: 1, drag: false,
      p: new T.Vector3(), v: new T.Vector3(), home: new T.Vector3(),
      ax: new T.Vector3(Math.random() - 0.5, Math.random() - 0.5, Math.random() - 0.5).normalize(),
      w: (0.15 + Math.random() * 0.25) * (Math.random() < 0.5 ? -1 : 1)
    };
    const dir = new T.Vector3().randomDirection();
    body.home.copy(dir).multiplyScalar(Math.random() * 0.45);
    body.p.copy(dir).multiplyScalar(9 + Math.random() * 4);
    root.traverse(o => {
      if (!o.isMesh) return;
      o.userData.body = body;
      body.ms.push(o);
    });
    g.position.copy(body.p);
    const go = () => { if (cv.isConnected) ready.push(body); };
    (R.compileAsync ? R.compileAsync(g, cam, scene) : Promise.resolve()).then(go, go);
  }

  const uploadedTex = new WeakSet();
  let lastEnter = 0;
  function enter(now) {
    if (now - lastEnter < 110) return;
    lastEnter = now;
    const body = ready.shift();
    body.g.traverse(o => {
      if (!o.isMesh) return;
      [].concat(o.material).forEach(m => {
        if (!m) return;
        for (const k in m) {
          const tx = m[k];
          if (tx && tx.isTexture && !uploadedTex.has(tx)) {
            uploadedTex.add(tx);
            R.initTexture(tx);
          }
        }
      });
    });
    scene.add(body.g);
    bodies.push(body);
    meshes.push(...body.ms);
  }

  let done = 0, qi = 0;
  const fin = () => {
    done++;
    if (loadEl) {
      loadEl.textContent = "LOADING 3D MODELS " + done + " / " + picked.length;
      if (done >= picked.length) loadEl.style.opacity = 0;
    }
    setTimeout(next, 30);
  };
  const next = () => {
    if (qi >= picked.length || !cv.isConnected) return;
    const b = picked[qi++];
    const unfP = b.unf ? fetch(b.unf).then(r => r.ok ? r.json() : null).catch(() => null) : Promise.resolve(null);
    Promise.all([loader.loadAsync(b.glb), unfP]).then(([g, u]) => {
      if (!cv.isConnected) return;
      requestAnimationFrame(() => { if (cv.isConnected) add(b, g, u); });
    }).catch(() => {}).then(fin);
  };
  for (let i = 0; i < 2; i++) next();

  /* Exact original drag & spring-back interaction */
  const ray = new T.Raycaster(), ndc = new T.Vector2(), plane = new T.Plane();
  const hit = new T.Vector3(), off = new T.Vector3(), tgt = new T.Vector3();
  const tmp = new T.Vector3(), tmp2 = new T.Vector3();
  const ms = { x: 0, y: 0, sx: 0, sy: 0, cx: 0, cy: 0, in: false, dirty: false };
  let hov = null, drag = null;

  function setNdc(e) {
    const r = cv.getBoundingClientRect();
    ms.cx = e.clientX - r.left;
    ms.cy = e.clientY - r.top;
    ndc.set((ms.cx / r.width) * 2 - 1, -(ms.cy / r.height) * 2 + 1);
    ray.setFromCamera(ndc, cam);
  }
  function pick() {
    const cand = [];
    for (const b of bodies) {
      const rr = b.r * b.s * 1.25;
      if (ray.ray.distanceSqToPoint(b.p) < rr * rr) cand.push(b);
    }
    if (!cand.length) return null;
    const candMeshes = [];
    for (const b of cand) candMeshes.push(...b.ms);
    const h = ray.intersectObjects(candMeshes, false)[0];
    if (h) return h.object.userData.body;
    let best = null, bd = 1e9;
    for (const b of cand) {
      if (ray.ray.distanceSqToPoint(b.p) < (b.r * 0.85) ** 2) {
        const d = ray.ray.origin.distanceTo(b.p);
        if (d < bd) { bd = d; best = b; }
      }
    }
    return best;
  }
  function showTip(b) {
    if (!b) { tip.style.display = "none"; return; }
    tip.innerHTML = "<b>" + esc(b.b.title) + "</b><span>" + esc(b.b.model) + "</span>";
    tip.style.display = "block";
    tip.style.left = Math.min(ms.cx + 16, box.clientWidth - tip.offsetWidth - 12) + "px";
    tip.style.top = Math.min(ms.cy + 18, box.clientHeight - tip.offsetHeight - 12) + "px";
  }

  cv.addEventListener("pointerdown", e => {
    if (e.button) return;
    setNdc(e);
    const b = pick();
    if (!b) return;
    e.preventDefault();
    drag = b;
    b.drag = true;
    cv.setPointerCapture(e.pointerId);
    plane.setFromNormalAndCoplanarPoint(cam.getWorldDirection(tmp).negate(), b.p);
    if (ray.ray.intersectPlane(plane, hit)) off.copy(b.p).sub(hit); else off.set(0, 0, 0);
    tgt.copy(b.p);
    cv.className = "hm-cv drag";
  });
  cv.addEventListener("pointermove", e => {
    setNdc(e);
    ms.x = ndc.x; ms.y = ndc.y; ms.in = true; ms.dirty = true;
    if (drag && ray.ray.intersectPlane(plane, hit)) tgt.copy(hit).add(off);
  });
  const up = e => {
    if (!drag) return;
    drag.drag = false;
    drag = null;
    ms.dirty = true;
    try { cv.releasePointerCapture(e.pointerId); } catch (_) {}
  };
  cv.addEventListener("pointerup", up);
  cv.addEventListener("pointercancel", up);
  cv.addEventListener("pointerleave", () => { if (!drag) { ms.in = false; hov = null; showTip(null); } });

  function step(dt) {
    for (const b of bodies) {
      if (b.drag) {
        tmp.copy(tgt).sub(b.p).multiplyScalar(18);
        b.v.lerp(tmp, 0.5);
      } else {
        tmp.copy(b.home).sub(b.p);
        b.v.addScaledVector(tmp, (5 + tmp.length() * 1.2) * dt);
        b.v.multiplyScalar(Math.exp(-3.2 * dt));
      }
      b.p.addScaledVector(b.v, dt);
    }
    for (let it = 0; it < 2; it++) {
      for (let i = 0; i < bodies.length; i++) {
        for (let j = i + 1; j < bodies.length; j++) {
          const a = bodies[i], c = bodies[j];
          tmp.copy(c.p).sub(a.p);
          const d = tmp.length(), min = a.r * a.s + c.r * c.s;
          if (d >= min) continue;
          if (d < 1e-4) tmp.randomDirection(); else tmp.divideScalar(d);
          const pen = min - d, wa = a.drag ? 0 : c.drag ? 1 : 0.5, wc = 1 - wa;
          a.p.addScaledVector(tmp, -pen * wa);
          c.p.addScaledVector(tmp, pen * wc);
          const rv = tmp.dot(tmp2.copy(c.v).sub(a.v));
          if (rv < 0) { a.v.addScaledVector(tmp, rv * wa); c.v.addScaledVector(tmp, -rv * wc); }
        }
      }
    }
  }

  let visible = true;
  if ("IntersectionObserver" in window) {
    new IntersectionObserver(entries => { visible = entries[0].isIntersecting; }, { threshold: 0.02 }).observe(box);
  }

  let last = 0;
  (function frame(t) {
    if (!cv.isConnected) return;
    requestAnimationFrame(frame);
    if (!visible) { last = 0; return; }
    const dt = last ? Math.min(0.05, (t - last) / 1000) : 1 / 60;
    last = t;
    const n = Math.max(1, Math.ceil(dt * 120));
    if (ready.length) enter(t);
    for (let i = 0; i < n; i++) step(dt / n);
    ms.sx += ((ms.in ? ms.x : 0) - ms.sx) * 0.04;
    ms.sy += ((ms.in ? ms.y : 0) - ms.sy) * 0.04;
    cam.position.set(ms.sx * 0.9, ms.sy * 0.6, camZ);
    cam.lookAt(0, 0, 0);
    if (ms.dirty || drag) {
      ms.dirty = false;
      if (!drag) { ray.setFromCamera(ndc, cam); hov = ms.in ? pick() : null; }
      cv.className = "hm-cv " + (drag ? "drag" : hov ? "hov" : "idle");
      showTip(drag || hov);
    }
    for (const b of bodies) {
      b.s += ((b.drag ? 1.14 : b === hov ? 1.05 : 1) - b.s) * 0.15;
      b.g.position.copy(b.p);
      b.g.scale.setScalar(b.k * b.s);
      if (!still) b.g.rotateOnAxis(b.ax, b.w * dt * (b.drag ? 2.5 : 1));
    }
    if (bodies.length) {
      let nr = 1e9, fa = 0;
      for (const b of bodies) {
        const d = cam.position.distanceTo(b.p), rr = b.r * b.s * 2.2;
        if (d - rr < nr) nr = d - rr;
        if (d + rr > fa) fa = d + rr;
      }
      const nn = Math.max(0.1, nr * 0.9), ff = Math.max(nn + 1, fa * 1.1);
      if (Math.abs(nn - cam.near) > cam.near * 0.02 || Math.abs(ff - cam.far) > cam.far * 0.02) {
        cam.near = nn; cam.far = ff; cam.updateProjectionMatrix();
      }
    }
    R.render(scene, cam);
  })(performance.now());
}

/* ============ 2. SHOWCASE (6 CURATED TASKS WITH PER-CARD 13-MODEL SWITCHER, NO SCORES) ============ */
let scState = [];   // [{ model, mode }] per showcase slot

const _glbPrefetched = new Set();
window.prefetchShowcaseGlb = function (idx) {
  const item = curShowcase[idx];
  const st = scState[idx];
  if (!item || !st) return;
  const m = (item.by_model || {})[st.model] || {};
  if (!m.glb || _glbPrefetched.has(m.glb)) return;
  _glbPrefetched.add(m.glb);
  fetch(m.glb).catch(() => {});
};

function bindModelProgress(stage) {
  const mv = stage && stage.querySelector("model-viewer");
  if (!mv) return;
  const fill = mv.querySelector(".sc-3d-fill");
  const pctEl = mv.querySelector(".sc-3d-pct");
  mv.addEventListener("progress", e => {
    const p = Math.round(((e.detail && e.detail.totalProgress) || 0) * 100);
    if (fill) fill.style.width = p + "%";
    if (pctEl) pctEl.textContent = p < 100 ? p + "%" : "Rendering…";
  });
}

function renderShowcaseMedia(item, modelName, mode) {
  const m = (item.by_model || {})[modelName] || {};
  if (mode === "3d" && m.glb) {
    let camAttrs = ' camera-orbit="30deg 70deg 55%" min-camera-orbit="auto auto 5%" field-of-view="30deg" min-field-of-view="10deg"';
    if (m.cam && Array.isArray(m.cam.t) && m.cam.r > 0) {
      const t = m.cam.t;
      const th = m.cam.th != null ? m.cam.th : 30;
      const ph = m.cam.ph != null ? m.cam.ph : 70;
      const fov = m.cam.fov != null ? m.cam.fov : 30;
      camAttrs = ' camera-target="' + t[0] + "m " + t[1] + "m " + t[2] + 'm"'
        + ' camera-orbit="' + th + "deg " + ph + "deg " + m.cam.r + 'm"'
        + ' min-camera-orbit="auto auto ' + m.cam.min + 'm"'
        + ' max-camera-orbit="auto auto ' + m.cam.max + 'm"'
        + ' field-of-view="' + fov + 'deg" min-field-of-view="10deg" max-field-of-view="90deg"';
    }
    return '<model-viewer src="' + esc(m.glb) + '" loading="eager" reveal="auto"'
      + camAttrs
      + ' camera-controls touch-action="pan-y" shadow-intensity="0.85" exposure="1.1" interaction-prompt="none">'
      + '<div slot="poster" class="sc-3d-wait">'
      + '<span class="sc-3d-lbl">Loading 3D <b class="sc-3d-pct">0%</b></span>'
      + '<div class="sc-3d-track"><i class="sc-3d-fill"></i></div>'
      + "</div></model-viewer>";
  }
  if (m.video) {
    return '<video data-src="' + esc(m.video) + '" poster="' + esc(m.thumb || "") + '" muted loop playsinline controls preload="none"></video>';
  }
  return m.thumb ? '<img src="' + esc(m.thumb) + '" alt="' + esc(item.title) + '">' : "";
}

let _vidObserver = null;
function _activateVideo(v) {
  if (!v) return;
  if (!v.getAttribute("src") && v.dataset && v.dataset.src) {
    v.src = v.dataset.src;
    v.load();
  }
  v.muted = true;
  v.loop = true;
  v.playsInline = true;
  const p = v.play();
  if (p && typeof p.catch === "function") p.catch(() => {});
}
function ensureVideoLoop(root) {
  if (!root) return;
  if (!_vidObserver && "IntersectionObserver" in window) {
    _vidObserver = new IntersectionObserver(entries => {
      for (const e of entries) {
        const v = e.target;
        if (e.isIntersecting) _activateVideo(v);
        else if (!v.paused) { try { v.pause(); } catch (_) {} }
      }
    }, { rootMargin: "360px 0px" });
  }
  root.querySelectorAll("video").forEach(v => {
    v.muted = true;
    v.loop = true;
    v.playsInline = true;
    if (_vidObserver) {
      _vidObserver.observe(v);
    } else {
      _activateVideo(v);
    }
  });
}

function renderShowcaseCards() {
  const prevSvg = '<svg width="14" height="14" viewBox="0 0 14 14" fill="none" aria-hidden="true"><path d="M8.75 3L4.75 7L8.75 11" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"/></svg>';
  const nextSvg = '<svg width="14" height="14" viewBox="0 0 14 14" fill="none" aria-hidden="true"><path d="M5.25 3L9.25 7L5.25 11" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"/></svg>';
  return curShowcase.map((item, idx) => {
    const st = scState[idx] || { model: item.default_model, mode: "video" };
    const pid = "sc-stage-" + idx;
    const catEn = item.level1_en || CAT_EN[item.level1] || item.level1;
    const models = item.models || [];
    const mIdx = Math.max(0, models.indexOf(st.model));
    return '<article class="sc-card" data-idx="' + idx + '">'
      + '<div class="sc-bar">'
      + '<span class="sc-cat">' + esc(catEn) + "</span>"
      + '<div class="sc-modes">'
      + '<button type="button" class="' + (st.mode === "video" ? "on" : "") + '" onclick="setShowcaseMode(' + idx + ',\'video\',this)">Animation</button>'
      + '<button type="button" class="' + (st.mode === "3d" ? "on" : "") + '" onmouseenter="prefetchShowcaseGlb(' + idx + ')" onclick="setShowcaseMode(' + idx + ',\'3d\',this)">3D</button>'
      + "</div></div>"
      + '<div class="sc-stage" id="' + pid + '">'
      + renderShowcaseMedia(item, st.model, st.mode)
      + "</div>"
      + '<div class="sc-body">'
      + '<div class="sc-top"><div class="sc-title" title="' + esc(item.title) + '">' + esc(item.title) + "</div></div>"
      + '<div class="sc-meta-row">'
      + '<span class="sc-meta"><span id="sc-ico-' + idx + '">' + modelIcon(st.model, 18) + '</span>'
      + '<span class="sc-mname" id="sc-mname-' + idx + '" title="' + esc(st.model) + '">' + esc(st.model) + "</span></span>"
      + '<div class="sc-pager">'
      + '<button type="button" class="sc-nav-btn" aria-label="Previous model" title="Previous model" onclick="stepShowcaseModel(' + idx + ',-1)">' + prevSvg + "</button>"
      + '<span class="sc-idx" id="sc-idx-' + idx + '">' + (mIdx + 1) + "/" + models.length + "</span>"
      + '<button type="button" class="sc-nav-btn" aria-label="Next model" title="Next model" onclick="stepShowcaseModel(' + idx + ',1)">' + nextSvg + "</button>"
      + "</div></div>"
      + "</div></article>";
  }).join("");
}

window.setShowcaseMode = function (idx, mode, btn) {
  const item = curShowcase[idx];
  const stage = document.getElementById("sc-stage-" + idx);
  if (!item || !stage) return;
  scState[idx].mode = mode;
  const card = stage.closest(".sc-card");
  if (card) card.querySelectorAll(".sc-modes button").forEach(b => b.classList.remove("on"));
  if (btn) btn.classList.add("on");
  stage.innerHTML = renderShowcaseMedia(item, scState[idx].model, mode);
  if (mode === "video") ensureVideoLoop(stage);
  else if (mode === "3d") bindModelProgress(stage);
};

window.stepShowcaseModel = function (idx, delta) {
  const item = curShowcase[idx];
  const stage = document.getElementById("sc-stage-" + idx);
  if (!item || !stage) return;
  const models = item.models || [];
  if (!models.length) return;
  const cur = Math.max(0, models.indexOf(scState[idx].model));
  const nextIdx = (cur + delta + models.length) % models.length;
  const modelName = models[nextIdx];
  scState[idx].model = modelName;
  const ico = document.getElementById("sc-ico-" + idx);
  if (ico) ico.innerHTML = modelIcon(modelName, 18);
  const nameEl = document.getElementById("sc-mname-" + idx);
  if (nameEl) { nameEl.textContent = modelName; nameEl.title = modelName; }
  const idxEl = document.getElementById("sc-idx-" + idx);
  if (idxEl) idxEl.textContent = (nextIdx + 1) + "/" + models.length;
  stage.innerHTML = renderShowcaseMedia(item, modelName, scState[idx].mode);
  if (scState[idx].mode === "video") ensureVideoLoop(stage);
  else if (scState[idx].mode === "3d") bindModelProgress(stage);
};

function renderShowcaseSection() {
  curShowcase = DATA.showcaseFixed || [];
  scState = curShowcase.map(item => ({ model: item.default_model, mode: "video" }));
  return '<section class="pub-sec" id="showcase">'
    + '<div class="sec-head"><div>'
    + '<div class="sec-eyebrow">Showcase</div>'
    + '<h2 class="sec-title">Selected Deliveries: From Natural Language to Native 3D &amp; Motion</h2>'
    + "</div></div>"
    + '<div class="sc-grid" id="sc-grid">' + renderShowcaseCards() + "</div>"
    + "</section>";
}


/* ============ 2B. FAILURE MODES (6 REAL CAUGHT BAD CASES, 3 DOMAIN COLUMNS) ============ */
let fmModes = [];

window.prefetchFailure3d = function (idx) {
  const c = (DATA.failureCases || [])[idx];
  if (!c || !c.ref_glb || _glbPrefetched.has(c.ref_glb)) return;
  _glbPrefetched.add(c.ref_glb);
  fetch(c.ref_glb).catch(() => {});
};

function renderFailureStage(c, mode) {
  if (mode === "still") {
    return '<div class="fm-single"><img src="' + esc(c.fail_img) + '" alt="' + esc(c.title) + ' failure close-up" loading="lazy">'
      + '<span class="fm-tag bad">Failure Still</span></div>';
  }
  if (mode === "3d" && c.ref_glb) {
    const orbit = c.ref_orbit || "35deg 68deg 105%";
    const badge = c.ref_model ? "Intact 3D · " + c.ref_model : "Intact 3D";
    return '<div class="fm-single">'
      + '<model-viewer src="' + esc(c.ref_glb) + '" loading="eager" reveal="auto"'
      + ' camera-orbit="' + esc(orbit) + '" min-camera-orbit="auto auto 10%"'
      + ' field-of-view="30deg" min-field-of-view="10deg"'
      + ' camera-controls touch-action="pan-y" shadow-intensity="0.85" exposure="1.1" interaction-prompt="none">'
      + '<div slot="poster" class="sc-3d-wait">'
      + '<span class="sc-3d-lbl">Loading 3D <b class="sc-3d-pct">0%</b></span>'
      + '<div class="sc-3d-track"><i class="sc-3d-fill"></i></div>'
      + '</div></model-viewer>'
      + '<span class="fm-tag">' + esc(badge) + '</span>'
      + '</div>';
  }
  const poster = c.fail_img ? ' poster="' + esc(c.fail_img) + '"' : "";
  return '<div class="fm-single"><video data-src="' + esc(c.video || "") + '" muted loop playsinline controls preload="none"' + poster + '></video></div>';
}

window.setFailureMode = function (idx, mode, btn) {
  const cases = DATA.failureCases || [];
  const c = cases[idx];
  const st = document.getElementById("fm-stage-" + idx);
  if (!c || !st) return;
  fmModes[idx] = mode;
  const card = st.closest(".fm-card");
  if (card) card.querySelectorAll(".fm-modes button").forEach(b => b.classList.remove("on"));
  if (btn) btn.classList.add("on");
  st.innerHTML = renderFailureStage(c, mode);
  if (mode === "video") ensureVideoLoop(st);
  if (mode === "3d") bindModelProgress(st);
};

function renderFailuresSection() {
  const cases = DATA.failureCases || [];
  if (!cases.length) return "";
  fmModes = cases.map(() => "video");
  const cards = cases.map((c, idx) => {
    return '<article class="fm-card">'
      + '<div class="fm-bar">'
      + '<span class="fm-dom">' + esc(c.domain) + "</span>"
      + '<div class="fm-modes">'
      + '<button type="button" class="on" onclick="setFailureMode(' + idx + ',\'video\',this)">Animation</button>'
      + '<button type="button" onmouseenter="prefetchFailure3d(' + idx + ')" onclick="setFailureMode(' + idx + ',\'3d\',this)">3D</button>'
      + "</div></div>"
      + '<div class="fm-stage" id="fm-stage-' + idx + '">' + renderFailureStage(c, "video") + "</div>"
      + '<div class="fm-body">'
      + '<div class="fm-top"><div class="fm-title">' + esc(c.title) + '</div>'
      + '<span class="fm-drop">R ' + Number(c.r_score).toFixed(2) + " → T " + Number(c.t_score).toFixed(2) + "</span></div>"
      + '<p class="fm-note">' + esc(c.note) + "</p>"
      + '<div class="fm-foot"><span class="fm-gate">' + esc(c.gate) + "</span></div>"
      + "</div></article>";
  }).join("");

  return '<section class="pub-sec" id="failures">'
    + '<div class="sec-head"><div>'
    + '<div class="sec-eyebrow">Failure Modes</div>'
    + '<h2 class="sec-title">Why Static Renders Mislead: Six Real Caught Engineering Failures</h2>'
    + "</div></div>"
    + '<div class="fm-grid" id="fm-grid">' + cards + "</div>"
    + renderLbRadarSection()
    + "</section>";
}

/* ============ 2C. TASK TAXONOMY — INTERACTIVE CIRCOS CHORD DIAGRAM (OPTION C) ============ */
let txNodes = [];
let txCrafts = [];
let txPinned = null;   // { kind: "node" | "craft", id: string }
let txHover  = null;
const txSampleIdx = {};

function txPolar(cx, cy, r, deg) {
  const rad = (deg - 90) * Math.PI / 180;
  return [cx + r * Math.cos(rad), cy + r * Math.sin(rad)];
}

function txArcPath(cx, cy, rIn, rOut, a0, a1) {
  const span = Math.max(0.08, a1 - a0);
  const large = span > 180 ? 1 : 0;
  const [x0, y0] = txPolar(cx, cy, rOut, a0);
  const [x1, y1] = txPolar(cx, cy, rOut, a1);
  const [x2, y2] = txPolar(cx, cy, rIn, a1);
  const [x3, y3] = txPolar(cx, cy, rIn, a0);
  return "M" + x0.toFixed(2) + "," + y0.toFixed(2)
    + "A" + rOut + "," + rOut + " 0 " + large + " 1 " + x1.toFixed(2) + "," + y1.toFixed(2)
    + "L" + x2.toFixed(2) + "," + y2.toFixed(2)
    + "A" + rIn + "," + rIn + " 0 " + large + " 0 " + x3.toFixed(2) + "," + y3.toFixed(2) + "Z";
}

function txRibbonPath(cx, cy, r, a0, a1, b0, b1) {
  const [ax0, ay0] = txPolar(cx, cy, r, a0);
  const [ax1, ay1] = txPolar(cx, cy, r, a1);
  const [bx0, by0] = txPolar(cx, cy, r, b0);
  const [bx1, by1] = txPolar(cx, cy, r, b1);
  const la = Math.abs(a1 - a0) > 180 ? 1 : 0;
  const lb = Math.abs(b1 - b0) > 180 ? 1 : 0;
  return "M" + ax0.toFixed(2) + "," + ay0.toFixed(2)
    + "A" + r + "," + r + " 0 " + la + " 1 " + ax1.toFixed(2) + "," + ay1.toFixed(2)
    + "Q" + cx + "," + cy + " " + bx0.toFixed(2) + "," + by0.toFixed(2)
    + "A" + r + "," + r + " 0 " + lb + " 1 " + bx1.toFixed(2) + "," + by1.toFixed(2)
    + "Q" + cx + "," + cy + " " + ax0.toFixed(2) + "," + ay0.toFixed(2) + "Z";
}

function txBuildNodes() {
  const tax = DATA.taxonomy || [];
  const total = tax.reduce((s, d) => s + d.count, 0) || 303;
  const domPalette = {
    "环境与空间": { base: "#112532", short: "Environments & Spaces" },
    "物件与载具": { base: "#e0680e", short: "Objects & Vehicles" },
    "角色与生物": { base: "#f4b044", short: "Characters & Creatures" },
  };

  txNodes = [];
  let nid = 0;
  for (const dom of tax) {
    const pal = domPalette[dom.id] || domPalette["环境与空间"];
    const domNodeId = "n" + (nid++);
    const domNode = {
      id: domNodeId, ring: 1, parentId: null, lineage: [domNodeId],
      domId: dom.id, domName: dom.name, domColor: pal.base,
      name: dom.name, count: dom.count, pct: (dom.count / total * 100).toFixed(1),
      color: pal.base, children: [], l2_count: dom.l2_count, l3_count: dom.l3_count,
      l3Nodes: []
    };
    txNodes.push(domNode);
    (dom.categories || []).forEach(l2 => {
      const l2NodeId = "n" + (nid++);
      const l2Node = {
        id: l2NodeId, ring: 2, parentId: domNodeId, lineage: [domNodeId, l2NodeId],
        domId: dom.id, domName: dom.name, domColor: pal.base,
        name: l2.name, count: l2.count, pct: (l2.count / total * 100).toFixed(1),
        color: pal.base, children: []
      };
      domNode.children.push(l2Node);
      txNodes.push(l2Node);
      (l2.subcategories || []).forEach(l3 => {
        const l3NodeId = "n" + (nid++);
        const l3Node = {
          id: l3NodeId, ring: 3, parentId: l2NodeId, lineage: [domNodeId, l2NodeId, l3NodeId],
          domId: dom.id, domName: dom.name, domColor: pal.base, l2Name: l2.name,
          name: l3.name, count: l3.count, pct: (l3.count / total * 100).toFixed(1),
          color: pal.base, samples: l3.samples || []
        };
        l2Node.children.push(l3Node);
        domNode.l3Nodes.push(l3Node);
        txNodes.push(l3Node);
      });
    });
  }

  const craftColors = ["#112532", "#1f4359", "#356582", "#e0680e", "#eb8130", "#f4b044", "#d89428", "#657e8e", "#8da2b0"];
  txCrafts = (DATA.taxonomyChords || []).map((c, i) => ({
    ...c,
    color: craftColors[i % craftColors.length]
  }));
}

function txFormatBriefParas(text) {
  const parts = String(text || "").trim().split(/\n\s*\n/).map(s => s.trim()).filter(Boolean);
  if (!parts.length) return "";
  return parts.map(p => "<p>" + esc(p).replace(/\n/g, "<br>") + "</p>").join("");
}

function txRenderDefaultHtml() {
  const domNodes = txNodes.filter(n => n.ring === 1);
  return '<div class="tx-crumb">MoMoBench · 3-Level Taxonomy</div>'
    + '<div class="tx-detail-top"><h3 class="tx-detail-title">101 Fine-Grained 3D Subcategories</h3><span class="tx-detail-metric">303 Tasks</span></div>'
    + '<p class="tx-detail-sub">Hover or click any Domain arc, outer subcategory tick, or Native Blender Craft arc on the chord diagram to inspect categories, engineering skill links, and complete client briefs.</p>'
    + '<div class="tx-dir-list single-col">'
    + domNodes.map(d => '<button type="button" class="tx-dir-row" onclick="txSelectNode(\'' + d.id + '\')"><span class="tx-dir-name"><span class="tx-leg-dot" style="background:' + d.color + '"></span>' + esc(d.name) + '</span><span class="tx-dir-cnt">' + d.l2_count + ' cat · ' + d.l3_count + ' sub · ' + d.count + ' tasks</span></button>').join("")
    + "</div>"
    ;
}

function txRenderBriefReader(key, samples, accent) {
  const totalS = samples.length;
  const curI = totalS ? (((txSampleIdx[key] || 0) % totalS) + totalS) % totalS : 0;
  const smp = samples[curI] || {};
  const fullText = smp.query || smp.title || "";
  const pager = totalS > 1
    ? '<div class="tx-brief-pager">'
      + '<button type="button" class="tx-pager-btn" aria-label="Previous brief" onclick="txStepSample(\'' + key + '\',-1)">‹</button>'
      + '<span>' + (curI + 1) + " / " + totalS + '</span>'
      + '<button type="button" class="tx-pager-btn" aria-label="Next brief" onclick="txStepSample(\'' + key + '\',1)">›</button>'
      + "</div>"
    : "";
  return '<div class="tx-brief-wrap">'
    + '<div class="tx-brief-bar">'
    + '<div class="tx-brief-id"><b>' + esc(smp.id || "") + '</b><span>Full Client Brief</span></div>'
    + pager
    + "</div>"
    + '<div class="tx-brief-body">' + txFormatBriefParas(fullText) + "</div>"
    + "</div>";
}

function txRenderInspector(sel) {
  const panel = document.getElementById("tx-detail-panel");
  if (!panel) return;

  if (!sel) {
    panel.style.setProperty("--tx-accent", "#112532");
    panel.innerHTML = txRenderDefaultHtml();
    return;
  }

  const isPinned = !!txPinned;
  const pinText = isPinned ? "Pinned · click Reset to return to overview" : "Hover preview · click arc to pin";

  if (sel.kind === "craft") {
    const craft = txCrafts.find(c => c.id === sel.id);
    if (!craft) return;
    panel.style.setProperty("--tx-accent", craft.color);
    const bd = craft.by_dom || {};
    const splitHtml = '<div class="tx-craft-split">'
      + '<span><i class="tx-leg-dot" style="background:#112532"></i>Environments <b>' + (bd["环境与空间"] || 0) + '</b></span>'
      + '<span><i class="tx-leg-dot" style="background:#e0680e"></i>Objects <b>' + (bd["物件与载具"] || 0) + '</b></span>'
      + '<span><i class="tx-leg-dot" style="background:#f4b044"></i>Characters <b>' + (bd["角色与生物"] || 0) + '</b></span>'
      + '</div>';
    panel.innerHTML =
      '<div class="tx-crumb">Native Blender Engineering Skill</div>'
      + '<div class="tx-detail-top"><h3 class="tx-detail-title">' + esc(craft.name) + '</h3><span class="tx-detail-metric">' + craft.count + ' tasks</span></div>'
      + splitHtml
      + txRenderBriefReader("craft:" + craft.id, craft.samples || [], craft.color)
      + '<div class="tx-pin-bar"><span>' + pinText + "</span>"
      + (isPinned ? '<button type="button" class="tx-reset-btn" onclick="txResetNode()">Reset</button>' : "")
      + "</div>";
    return;
  }

  const node = txNodes.find(n => n.id === sel.id);
  if (!node) return;
  const accent = node.domColor || node.color || "#112532";
  panel.style.setProperty("--tx-accent", accent);

  let crumb = node.domName;
  if (node.ring === 2) crumb = node.domName + "  ›  Category";
  if (node.ring === 3) crumb = node.domName + "  ›  " + node.l2Name;

  let bodyHtml = "";
  if (node.ring === 1) {
    bodyHtml = '<p class="tx-detail-sub">' + node.l2_count + " mid-level categories · " + node.l3_count + " subcategories · " + node.count + " tasks.</p>"
      + '<div class="tx-dir-list">'
      + node.children.map(c => '<button type="button" class="tx-dir-row" onclick="txSelectNode(\'' + c.id + '\')"><span class="tx-dir-name">' + esc(c.name) + '</span><span class="tx-dir-cnt">' + c.count + '</span></button>').join("")
      + "</div>";
  } else if (node.ring === 2) {
    bodyHtml = '<p class="tx-detail-sub">' + node.children.length + " fine-grained subcategories · select one below to read a complete brief.</p>"
      + '<div class="tx-dir-list' + (node.children.length <= 4 ? " single-col" : "") + '">'
      + node.children.map(c => '<button type="button" class="tx-dir-row" onclick="txSelectNode(\'' + c.id + '\')"><span class="tx-dir-name">' + esc(c.name) + '</span><span class="tx-dir-cnt">' + c.count + '</span></button>').join("")
      + "</div>";
  } else {
    bodyHtml = txRenderBriefReader("node:" + node.id, node.samples || [], accent);
  }

  panel.innerHTML =
    '<div class="tx-crumb">' + esc(crumb) + "</div>"
    + '<div class="tx-detail-top"><h3 class="tx-detail-title">' + esc(node.name) + '</h3><span class="tx-detail-metric">' + node.count + " tasks · " + node.pct + "%</span></div>"
    + bodyHtml
    + (isPinned ? '<div class="tx-pin-bar"><span></span><button type="button" class="tx-reset-btn" onclick="txResetNode()">Reset</button></div>' : "");
}

window.txStepSample = function (key, delta) {
  if (key.startsWith("craft:")) {
    const cid = key.slice(6);
    const craft = txCrafts.find(c => c.id === cid);
    if (!craft || !(craft.samples || []).length) return;
    const n = craft.samples.length;
    txSampleIdx[key] = (((txSampleIdx[key] || 0) + delta) % n + n) % n;
    txPinned = { kind: "craft", id: cid };
    txApplyHighlight(txPinned);
  } else {
    const nid = key.slice(5);
    const node = txNodes.find(n => n.id === nid);
    if (!node || !(node.samples || []).length) return;
    const n = node.samples.length;
    txSampleIdx[key] = (((txSampleIdx[key] || 0) + delta) % n + n) % n;
    txPinned = { kind: "node", id: nid };
    txApplyHighlight(txPinned);
  }
};

function txApplyHighlight(sel) {
  const svg = document.getElementById("tx-chord-svg");
  if (!svg) return;
  if (!sel) {
    svg.classList.remove("has-focus");
    svg.querySelectorAll(".tx-c-arc, .tx-c-ribbon, .tx-c-lbl, .tx-c-ldr, .tx-c-tick").forEach(el => el.classList.remove("lit", "active"));
    document.querySelectorAll(".tx-leg-btn").forEach(b => b.classList.remove("on"));
    txRenderInspector(null);
    return;
  }

  svg.classList.add("has-focus");
  const litRibbons = new Set();
  const litArcs = new Set();
  const activeArcs = new Set();
  let activeDomId = null;
  let activeTickId = null;

  if (sel.kind === "craft") {
    activeArcs.add(sel.id);
    litArcs.add(sel.id);
    svg.querySelectorAll('.tx-c-ribbon[data-craft="' + sel.id + '"]').forEach(el => {
      litRibbons.add(el.dataset.rid);
      litArcs.add(el.dataset.domNode);
    });
  } else {
    const node = txNodes.find(n => n.id === sel.id);
    if (node) {
      activeDomId = node.domId;
      const domNodeId = node.lineage[0];
      activeArcs.add(domNodeId);
      litArcs.add(domNodeId);
      if (node.ring === 3) activeTickId = node.id;
      svg.querySelectorAll('.tx-c-ribbon[data-dom-node="' + domNodeId + '"]').forEach(el => {
        litRibbons.add(el.dataset.rid);
        litArcs.add(el.dataset.craft);
      });
    }
  }

  svg.querySelectorAll(".tx-c-ribbon").forEach(el => {
    el.classList.toggle("lit", litRibbons.has(el.dataset.rid));
  });
  svg.querySelectorAll(".tx-c-arc").forEach(el => {
    const id = el.dataset.aid;
    el.classList.toggle("lit", litArcs.has(id));
    el.classList.toggle("active", activeArcs.has(id));
  });
  svg.querySelectorAll(".tx-c-lbl, .tx-c-ldr").forEach(el => {
    el.classList.toggle("lit", litArcs.has(el.dataset.aid));
  });
  svg.querySelectorAll(".tx-c-tick").forEach(el => {
    el.classList.toggle("active", activeTickId && el.dataset.nid === activeTickId);
  });
  document.querySelectorAll(".tx-leg-btn").forEach(b => {
    b.classList.toggle("on", activeDomId && b.dataset.dom === activeDomId);
  });
  txRenderInspector(sel);
}

window.txHoverNode = function (id) { txHover = { kind: "node", id }; txApplyHighlight(txHover); };
window.txHoverCraft = function (id) { txHover = { kind: "craft", id }; txApplyHighlight(txHover); };
window.txLeaveWheel = function () { txHover = null; txApplyHighlight(txPinned); };
window.txSelectNode = function (id) {
  txPinned = (txPinned && txPinned.kind === "node" && txPinned.id === id) ? null : { kind: "node", id };
  txApplyHighlight(txPinned);
};
window.txSelectCraft = function (id) {
  txPinned = (txPinned && txPinned.kind === "craft" && txPinned.id === id) ? null : { kind: "craft", id };
  txApplyHighlight(txPinned);
};
window.txResetNode = function () { txPinned = null; txHover = null; txApplyHighlight(null); };

function renderTaxonomySection() {
  const tax = DATA.taxonomy || [];
  if (!tax.length) return "";
  txBuildNodes();

  // Generous central chord ring + strictly horizontal labels on left & right (0 deg, zero rotation)
  const W = 880, H = 560, cx = 420, cy = 280;
  const rOut = 216, rIn = 194, rRib = 190, rTick0 = 220, rTick1 = 230;
  const domNodes = txNodes.filter(n => n.ring === 1);

  const domOrder = [...domNodes].reverse(); // bottom-left -> top-left
  const domTotals = {};
  domOrder.forEach(d => {
    domTotals[d.id] = txCrafts.reduce((s, c) => s + ((c.by_dom || {})[d.domId] || 0), 0) || d.count;
  });
  function allocArcs(items, valFn, aStart, aEnd, gap) {
    const sum = items.reduce((s, x) => s + valFn(x), 0) || 1;
    const avail = (aEnd - aStart) - gap * (items.length - 1);
    let cur = aStart;
    return items.map(x => {
      const sp = (valFn(x) / sum) * avail;
      const obj = { item: x, a0: cur, a1: cur + sp, cursor: cur, tot: valFn(x) };
      cur += sp + gap;
      return obj;
    });
  }

  const domArcs = allocArcs(domOrder, d => domTotals[d.id], 196, 344, 5.2);
  const craftArcs = allocArcs(txCrafts, c => c.count, 16, 164, 3.0);

  // Sweeping quadratic Bezier ribbons connecting Domain <-> Craft
  let ribbonsSvg = "";
  let rid = 0;
  const domArcsTopDown = [...domArcs].reverse();
  domArcsTopDown.forEach(da => { da.cursor = da.a1; });
  craftArcs.forEach(ca => { ca.cursor = ca.a0; });

  for (const da of domArcsTopDown) {
    const d = da.item;
    const dSpan = da.a1 - da.a0;
    for (const ca of craftArcs) {
      const c = ca.item;
      const cnt = (c.by_dom || {})[d.domId] || 0;
      if (cnt <= 0) continue;
      const dDelta = (cnt / (da.tot || 1)) * dSpan;
      const cTot = domNodes.reduce((s, dn) => s + ((c.by_dom || {})[dn.domId] || 0), 0) || 1;
      const cDelta = (cnt / cTot) * (ca.a1 - ca.a0);
      const a1 = da.cursor, a0 = da.cursor - dDelta;
      const b0 = ca.cursor, b1 = ca.cursor + cDelta;
      da.cursor -= dDelta;
      ca.cursor += cDelta;
      const rId = "rb" + (rid++);
      const pathD = txRibbonPath(cx, cy, rRib, a0, a1, b0, b1);
      ribbonsSvg += '<path class="tx-c-ribbon" data-rid="' + rId + '" data-dom-node="' + d.id + '" data-craft="' + c.id
        + '" d="' + pathD + '" fill="' + d.color + '" fill-opacity="0.30" stroke="' + d.color + '" stroke-width="0.4" stroke-opacity="0.35"'
        + ' onmouseenter="txHoverNode(\'' + d.id + '\')" onclick="txSelectNode(\'' + d.id + '\')">'
        + "<title>" + esc(d.name) + " ↔ " + esc(c.name) + ": " + cnt + " tasks</title></path>";
    }
  }

  // Helper: relax vertical label positions so horizontal labels never overlap
  function relaxY(items, minGap, yMin, yMax) {
    items.sort((a, b) => a.y - b.y);
    for (let pass = 0; pass < 16; pass++) {
      for (let i = 1; i < items.length; i++) {
        const diff = items[i].y - items[i - 1].y;
        if (diff < minGap) {
          const shift = (minGap - diff) / 2;
          items[i - 1].y -= shift;
          items[i].y += shift;
        }
      }
      if (items.length && items[0].y < yMin) items[0].y = yMin;
      for (let i = 1; i < items.length; i++) {
        if (items[i].y < items[i - 1].y + minGap) items[i].y = items[i - 1].y + minGap;
      }
      if (items.length && items[items.length - 1].y > yMax) {
        items[items.length - 1].y = yMax;
        for (let i = items.length - 2; i >= 0; i--) {
          if (items[i].y > items[i + 1].y - minGap) items[i].y = items[i + 1].y - minGap;
        }
      }
    }
    return items;
  }

  let arcsSvg = "";
  let ticksSvg = "";
  let lblsSvg = "";

  // Left 3 Domain arcs + 101 outer subcategory ticks
  const leftLabels = [];
  for (const da of domArcs) {
    const d = da.item;
    arcsSvg += '<path class="tx-c-arc" data-aid="' + d.id + '" d="' + txArcPath(cx, cy, rIn, rOut, da.a0, da.a1)
      + '" fill="' + d.color + '" stroke="#ffffff" stroke-width="1.5"'
      + ' onmouseenter="txHoverNode(\'' + d.id + '\')" onclick="txSelectNode(\'' + d.id + '\')">'
      + "<title>" + esc(d.name) + " · " + d.count + " tasks · " + d.l3_count + " subcategories</title></path>";

    const l3s = d.l3Nodes || [];
    const span = da.a1 - da.a0;
    l3s.forEach((sub, si) => {
      const a = da.a1 - ((si + 0.5) / (l3s.length || 1)) * span;
      const [x0, y0] = txPolar(cx, cy, rTick0, a);
      const [x1, y1] = txPolar(cx, cy, rTick1, a);
      ticksSvg += '<line class="tx-c-tick" data-aid="' + d.id + '" data-tid="' + sub.id
        + '" x1="' + x0.toFixed(1) + '" y1="' + y0.toFixed(1) + '" x2="' + x1.toFixed(1) + '" y2="' + y1.toFixed(1)
        + '" stroke="' + d.color + '" stroke-width="2.1" stroke-linecap="round" opacity="0.74"'
        + ' onmouseenter="txHoverNode(\'' + sub.id + '\')" onclick="txSelectNode(\'' + sub.id + '\')">'
        + "<title>" + esc(sub.l2Name) + " › " + esc(sub.name) + " (3 tasks)</title></line>";
    });

    const mid = (da.a0 + da.a1) / 2;
    const [p0x, p0y] = txPolar(cx, cy, rTick1 + 5, mid);
    const [p1x, p1y] = txPolar(cx, cy, rTick1 + 20, mid);
    // Split domain name into 2 neat horizontal lines for compact left alignment
    const parts = d.name.split(" & ");
    const line1 = parts.length === 2 ? parts[0] + " &" : d.name;
    const line2 = parts.length === 2 ? parts[1] : "";
    leftLabels.push({ d, mid, p0x, p0y, p1x, y: p1y, line1, line2 });
  }
  relaxY(leftLabels, 64, 72, H - 72);
  const leftTextX = 152;
  for (const it of leftLabels) {
    const d = it.d;
    const elbowX = Math.min(it.p1x, leftTextX + 14);
    lblsSvg += '<polyline class="tx-c-ldr" data-aid="' + d.id + '" points="'
      + it.p0x.toFixed(1) + ',' + it.p0y.toFixed(1) + ' '
      + elbowX.toFixed(1) + ',' + it.y.toFixed(1) + ' '
      + (leftTextX + 8).toFixed(1) + ',' + it.y.toFixed(1)
      + '" fill="none" stroke="' + d.color + '" stroke-opacity="0.38" stroke-width="1.1"/>';
    lblsSvg += '<g class="tx-c-lbl" data-aid="' + d.id + '" style="cursor:pointer"'
      + ' onmouseenter="txHoverNode(\'' + d.id + '\')" onclick="txSelectNode(\'' + d.id + '\')">'
      + '<text x="' + leftTextX + '" y="' + (it.y - 8).toFixed(1) + '" text-anchor="end" font-size="13" font-weight="750" fill="#112532">' + esc(it.line1) + '</text>'
      + (it.line2 ? '<text x="' + leftTextX + '" y="' + (it.y + 8).toFixed(1) + '" text-anchor="end" font-size="13" font-weight="750" fill="#112532">' + esc(it.line2) + '</text>' : '')
      + '<text x="' + leftTextX + '" y="' + (it.y + (it.line2 ? 23 : 10)).toFixed(1) + '" text-anchor="end" font-family="var(--font-mono)" font-size="10.8" font-weight="600" fill="' + d.color + '">' + d.count + ' tasks · ' + d.l3_count + ' sub</text>'
      + '</g>';
  }

  // Right 9 Native Blender Craft arcs + horizontal labels with anti-collision spacing
  const rightLabels = [];
  for (const ca of craftArcs) {
    const c = ca.item;
    arcsSvg += '<path class="tx-c-arc" data-aid="' + c.id + '" d="' + txArcPath(cx, cy, rIn, rOut, ca.a0, ca.a1)
      + '" fill="' + c.color + '" stroke="#ffffff" stroke-width="1.4"'
      + ' onmouseenter="txHoverCraft(\'' + c.id + '\')" onclick="txSelectCraft(\'' + c.id + '\')">'
      + "<title>" + esc(c.name) + " · " + c.count + " tasks</title></path>";
    const mid = (ca.a0 + ca.a1) / 2;
    const [p0x, p0y] = txPolar(cx, cy, rOut + 5, mid);
    const [p1x, p1y] = txPolar(cx, cy, rOut + 20, mid);
    rightLabels.push({ c, mid, p0x, p0y, p1x, y: p1y });
  }
  relaxY(rightLabels, 36, 44, H - 44);
  const rightTextX = 674;
  for (const it of rightLabels) {
    const c = it.c;
    const elbowX = Math.max(it.p1x, rightTextX - 18);
    lblsSvg += '<polyline class="tx-c-ldr" data-aid="' + c.id + '" points="'
      + it.p0x.toFixed(1) + ',' + it.p0y.toFixed(1) + ' '
      + elbowX.toFixed(1) + ',' + it.y.toFixed(1) + ' '
      + (rightTextX - 8).toFixed(1) + ',' + it.y.toFixed(1)
      + '" fill="none" stroke="rgba(17,37,50,.28)" stroke-width="1"/>';
    lblsSvg += '<g class="tx-c-lbl" data-aid="' + c.id + '" style="cursor:pointer"'
      + ' onmouseenter="txHoverCraft(\'' + c.id + '\')" onclick="txSelectCraft(\'' + c.id + '\')">'
      + '<text x="' + rightTextX + '" y="' + (it.y + 4).toFixed(1) + '" text-anchor="start" font-size="12.6" font-weight="650" fill="#112532">' + esc(c.name) + '</text>'
      + '</g>';
  }

  const svg = '<svg class="tx-chord-svg" id="tx-chord-svg" viewBox="0 0 ' + W + " " + H + '" onmouseleave="txLeaveWheel()" role="img" aria-label="MoMoBench Circos chord diagram connecting 3 domains and 9 Blender craft skills">'
    + ribbonsSvg + arcsSvg + ticksSvg + lblsSvg
    + "</svg>";

  const legHtml = '<div class="tx-legend-row">' + domNodes.map(d =>
    '<button type="button" class="tx-leg-btn" data-dom="' + esc(d.domId) + '" style="--dc:' + d.color + '" onmouseenter="txHoverNode(\'' + d.id + '\')" onclick="txSelectNode(\'' + d.id + '\')">'
    + '<span class="tx-leg-dot"></span><span>' + esc(d.name) + "</span><i>" + d.count + "</i></button>"
  ).join("") + "</div>";

  const defaultInspector = txRenderDefaultHtml();

  return '<section class="pub-sec" id="taxonomy">'
    + '<div class="sec-head"><div>'
    + '<div class="sec-eyebrow">Task Taxonomy</div>'
    + '<h2 class="sec-title">101 Balanced 3D Subcategories Across 3 Domains</h2>'
    + '<p class="sec-lead">Explore how 3 domains, 29 mid-level categories, and 101 subcategories connect with 9 native Blender engineering skills across all 303 tasks.</p>'
    + "</div></div>"
    + '<div class="tx-sunburst-layout">'
    + '<div class="tx-wheel-wrap">' + svg + '</div>'
    + '<div class="tx-inspector">' + legHtml + '<div class="tx-detail-panel" id="tx-detail-panel">' + defaultInspector + "</div></div>"
    + "</div>"
    + "</section>";
}

/* ============ 3. LEADERBOARD (OVERALL + 3 LEVEL-1 CATEGORY TABS, NO REDUNDANT CAT COLS ON OVERALL) ============ */
function lbGetVal(row, key) {
  if (key === "avg_total") return row.avg_total;
  if (key === "avg_raw") return row.avg_raw;
  if (key === "retention") return row.retention;
  if (LAY_KEYS.includes(key)) return (row.layer_avg || {})[key];
  return row.avg_total;
}

function renderLbTableHtml() {
  const isOverall = curLbView === "overall";
  const src = isOverall ? DATA.leaderboard.overall : (DATA.leaderboard.by_category[curLbView] || []);
  const rows = [...src].sort((a, b) => {
    const va = lbGetVal(a, curLbSort.key) ?? -1;
    const vb = lbGetVal(b, curLbSort.key) ?? -1;
    return curLbSort.dir * (va - vb);
  });

  const rng = fn => {
    const vals = rows.map(fn).filter(v => v != null && isFinite(v));
    return [Math.min(...vals), Math.max(...vals)];
  };
  const layR = {};
  LAY_KEYS.forEach(k => { layR[k] = rng(m => (m.layer_avg || {})[k]); });

  const thSort = (key, label) => {
    const on = curLbSort.key === key;
    const arr = on ? (curLbSort.dir < 0 ? " ↓" : " ↑") : "";
    return '<th class="num sortable' + (on ? " sorted" : "") + '" onclick="sortLb(\'' + key + '\')">' + label + arr + "</th>";
  };

  let h = '<div class="flat"><div class="twrap"><table><thead><tr>'
    + "<th>Rank</th><th>Model / Agent</th>"
    + thSort("avg_total", isOverall ? "Overall T" : esc(CAT_EN[curLbView] || curLbView) + " T")
    + thSort("avg_raw", "Base R")
    + thSort("retention", "Retention<br>T/R")
    + LAY_KEYS.map(k => thSort(k, LID(k) + "<br>" + LNAME_EN[k])).join("")
    + "</tr></thead><tbody>";

  rows.forEach((m, idx) => {
    const dispRank = idx + 1;
    const top3 = dispRank <= 3;
    const la = m.layer_avg || {};
    h += "<tr" + (top3 ? ' class="top' + dispRank + '"' : "") + ">"
      + '<td class="num rkc">' + (top3 ? '<span class="medal">' + MEDAL[dispRank] + "</span>" : dispRank) + "</td>"
      + '<td><span class="mcell">' + modelIcon(m.name, 28) + "<div><strong>" + esc(m.name) + "</strong>"
      + (m.harness ? '<div class="muted" style="font-size:11px">' + esc(m.harness) + "</div>" : "") + "</div></span></td>"
      + '<td class="num" style="font-size:15.5px;font-weight:750;color:var(--accent)">' + fmt4(m.avg_total) + bar(m.avg_total) + "</td>"
      + '<td class="num muted">' + fmt4(m.avg_raw) + "</td>"
      + '<td class="num">' + pct1(m.retention) + "</td>"
      + LAY_KEYS.map((k, li) => '<td class="num" style="' + heat(la[k], layR[k][0], layR[k][1], "224,104,14") + '">' + (la[k] == null ? "—" : (la[k] * 100).toFixed(1) + "%") + "</td>").join("")
      + "</tr>";
  });
  h += "</tbody></table></div></div>";
  return h;
}

window.switchLbView = function (view) {
  curLbView = view;
  curLbSort = { key: "avg_total", dir: -1 };
  document.querySelectorAll("#lb-tabs button").forEach(b => b.classList.toggle("on", b.dataset.view === view));
  const box = document.getElementById("lb-table-box");
  if (box) box.innerHTML = renderLbTableHtml();
};

window.sortLb = function (key) {
  if (curLbSort.key === key) curLbSort.dir *= -1;
  else curLbSort = { key, dir: -1 };
  const box = document.getElementById("lb-table-box");
  if (box) box.innerHTML = renderLbTableHtml();
};

function renderLeaderboardSection() {
  const cats = DATA.categories || [];
  const tabs = [
    ["overall", "Overall", DATA.stats.tasks],
    ...cats.map(c => [c.name, c.en || CAT_EN[c.name] || c.name, c.count])
  ];
  return '<section class="pub-sec" id="leaderboard">'
    + '<div class="sec-head"><div>'
    + '<div class="sec-eyebrow">Leaderboard</div>'
    + '<h2 class="sec-title">Overall &amp; Domain-Level Rankings</h2>'
    + "</div></div>"
    + '<div class="lb-controls"><div class="pub-tabs" id="lb-tabs">'
    + tabs.map(([v, lbl, n]) => '<button type="button" data-view="' + esc(v) + '" class="' + (v === curLbView ? "on" : "") + '" onclick="switchLbView(\'' + esc(v) + '\')">' + esc(lbl) + "<i>" + n + "</i></button>").join("")
    + "</div></div>"
    + '<div id="lb-table-box">' + renderLbTableHtml() + "</div>"
    + "</section>";
}


/* ============ 3B. INTERACTIVE DISTRIBUTION DOT STRIP (OPTION B — ZERO OVERLAP, ALL 15 MODELS VISIBLE) ============ */
const RADAR_FAMILIES = [
  { key: "gpt",      match: /^GPT-/i,        colors: ["#e0680e", "#f08533", "#c95808"] },
  { key: "claude",   match: /^Claude/i,      colors: ["#1e7898"] },
  { key: "deepseek", match: /^DeepSeek/i,    colors: ["#e6a019", "#d48814"] },
  { key: "minimax",  match: /^MiniMax/i,     colors: ["#2a9d8f"] },
  { key: "hunyuan",  match: /^(?:Hy4|Hunyuan)/i,     colors: ["#3b82b6"] },
  { key: "ernie",    match: /^ERNIE/i,       colors: ["#d9534f"] },
  { key: "mimo",     match: /^MiMo/i,        colors: ["#e89c31"] },
  { key: "glm",      match: /^GLM/i,         colors: ["#6c8ead", "#8ca8c2"] },
  { key: "grok",     match: /^Grok/i,        colors: ["#b56576"] },
  { key: "kimi",     match: /^Kimi/i,        colors: ["#529471"] },
  { key: "gemini",   match: /^Gemini/i,      colors: ["#5b7db1"] },
];
const RADAR_FALLBACK = ["#e0680e", "#1e7898", "#e6a019", "#2a9d8f", "#d9534f", "#5b7db1"];

function computeRadarModelMeta(rows) {
  const famUsed = {};
  const colors = [];
  const groups = [];
  const groupMap = {};
  rows.forEach((r, idx) => {
    const fam = RADAR_FAMILIES.find(f => f.match.test(r.name || ""));
    const fkey = fam ? fam.key : ("other_" + idx);
    const k = famUsed[fkey] || 0;
    famUsed[fkey] = k + 1;
    const col = fam ? fam.colors[k % fam.colors.length] : RADAR_FALLBACK[idx % RADAR_FALLBACK.length];
    colors[idx] = col;
    if (!groupMap[fkey]) {
      groupMap[fkey] = { key: fkey, items: [] };
      groups.push(groupMap[fkey]);
    }
    groupMap[fkey].items.push({ idx, row: r, color: col });
  });
  return { colors, groups };
}

const RADAR_BASE_AXES = [
  { key: "L1", label: "L1 Geometry" },
  { key: "L2", label: "L2 Visual" },
  { key: "L3", label: "L3 Compliance" },
  { key: "L4", label: "L4 Structure" },
  { key: "L6", label: "L5 Space & Craft" },
  { key: "L7", label: "L6 Motion & Video" },
];
const RADAR_PEN_AXES = [
  { key: "usability", label: "Usability" },
  { key: "clip",      label: "Clipping" },
  { key: "zfight",    label: "Z-Fight" },
  { key: "video",     label: "Video Sync" },
  { key: "vquality",  label: "Video Quality" },
  { key: "gait",      label: "Gait & Pose" },
  { key: "act",       label: "Action" },
];
let radarSelected = null;

function pickDistinctTop(rows, count) {
  const s = new Set();
  const seenFam = new Set();
  for (let i = 0; i < rows.length && s.size < count; i++) {
    const nm = String(rows[i].name || "");
    const fam = RADAR_FAMILIES.find(f => f.match.test(nm));
    const fk = fam ? fam.key : nm;
    if (!seenFam.has(fk)) {
      seenFam.add(fk);
      s.add(i);
    }
  }
  if (!s.size && rows.length) s.add(0);
  return s;
}

function ensureRadarSelected(rows) {
  if (!radarSelected) {
    radarSelected = pickDistinctTop(rows, 3); // Top 3 distinct frontier families highlighted over full 15-model spread
  }
}

function buildDotStripSvg(axes, allSeries, focusSet, minV, maxV, ticks) {
  const W = 540, H = 336;
  const padL = 122, padR = 46, padT = 18, padB = 34;
  const pw = W - padL - padR;
  const ph = H - padT - padB;
  const n = axes.length;
  const rowStep = ph / Math.max(1, n);
  const sx = v => padL + Math.max(0, Math.min(1, (v - minV) / (maxV - minV))) * pw;

  let svg = '<svg class="lb-dot-svg" viewBox="0 0 ' + W + " " + H + '" role="img" onmouseleave="hoverRadarModel(-1)">';

  // Subtle vertical dashed grid lines + x-axis % ticks
  for (const tv of ticks) {
    const x = sx(tv).toFixed(1);
    svg += '<line x1="' + x + '" y1="' + (padT - 4) + '" x2="' + x + '" y2="' + (H - padB + 2) + '" stroke="rgba(17,37,50,.08)" stroke-dasharray="3,4"/>';
    svg += '<text x="' + x + '" y="' + (H - padB + 19) + '" text-anchor="middle" font-size="10" font-family="var(--font-mono)" fill="#94a3b8">' + Math.round(tv * 100) + '%</text>';
  }
  // Bottom baseline rule
  svg += '<line x1="' + padL + '" y1="' + (H - padB + 2) + '" x2="' + (W - padR) + '" y2="' + (H - padB + 2) + '" stroke="rgba(17,37,50,.14)" stroke-width="1"/>';

  // Render each metric row: label + min-max pill track + end labels
  axes.forEach((ax, ri) => {
    const y = padT + (ri + 0.5) * rowStep;
    const vals = allSeries.map(s => s.vals[ax.key]).filter(v => v != null);
    const lo = vals.length ? Math.min(...vals) : minV;
    const hi = vals.length ? Math.max(...vals) : maxV;
    const xLo = sx(lo), xHi = sx(hi);

    // Row label
    svg += '<text x="' + (padL - 14) + '" y="' + (y + 3.8).toFixed(1) + '" text-anchor="end" font-size="11.5" font-weight="700" fill="#112532">' + esc(ax.label) + "</text>";

    // Soft range track capsule (min -> max)
    svg += '<line x1="' + xLo.toFixed(1) + '" y1="' + y.toFixed(1) + '" x2="' + Math.max(xLo + 2, xHi).toFixed(1) + '" y2="' + y.toFixed(1) + '" stroke="#ebeef3" stroke-width="9" stroke-linecap="round"/>';

    // Crisp min & max value labels outside ends (safe margin from row label)
    const loTxtX = Math.max(padL + 2, xLo - 9);
    const loAnchor = xLo - padL > 28 ? "end" : "start";
    svg += '<text class="lb-d-minmax" x="' + (loAnchor === "end" ? (xLo - 9) : (xLo + 9)).toFixed(1) + '" y="' + (y + (loAnchor === "end" ? 3.5 : -10)).toFixed(1)
      + '" text-anchor="' + loAnchor + '" font-size="9.5" font-family="var(--font-mono)" fill="#94a3b8">' + Math.round(lo * 100) + '%</text>';
    svg += '<text class="lb-d-minmax" x="' + (xHi + 9).toFixed(1) + '" y="' + (y + 3.5).toFixed(1)
      + '" text-anchor="start" font-size="9.8" font-weight="750" font-family="var(--font-mono)" fill="#112532">' + Math.round(hi * 100) + '%</text>';
  });

  // Render background unselected models first (one group per model so cross-track hover spotlight is instant!)
  for (const s of allSeries) {
    if (focusSet.has(s.rankIdx)) continue;
    svg += '<g class="lb-dot-series is-bg" data-idx="' + s.rankIdx + '" style="--sc:' + s.color + '" onmouseenter="hoverRadarModel(' + s.rankIdx + ')">';
    axes.forEach((ax, ri) => {
      const v = s.vals[ax.key];
      if (v == null) return;
      const x = sx(v), y = padT + (ri + 0.5) * rowStep;
      svg += '<circle class="lb-ddot" cx="' + x.toFixed(1) + '" cy="' + y.toFixed(1) + '" r="3.7" fill="#94a3b8" fill-opacity="0.62" stroke="#ffffff" stroke-width="0.9">'
        + '<title>' + esc(s.name) + ' · ' + esc(ax.label) + ': ' + (v * 100).toFixed(1) + '%</title></circle>';
      svg += '<text class="lb-dcallout" x="' + x.toFixed(1) + '" y="' + (y - 10).toFixed(1) + '" text-anchor="middle" font-size="9.5" font-weight="750" font-family="var(--font-mono)" fill="' + s.color + '">' + (v * 100).toFixed(1) + '%</text>';
    });
    svg += "</g>";
  }

  // Render selected foreground models on top (reverse order so #1 rank sits highest)
  const focused = allSeries.filter(s => focusSet.has(s.rankIdx)).reverse();
  const manyFocus = focused.length > 5;
  for (const s of focused) {
    const r = manyFocus ? "4.6" : "5.8";
    svg += '<g class="lb-dot-series is-focus" data-idx="' + s.rankIdx + '" style="--sc:' + s.color + '" onmouseenter="hoverRadarModel(' + s.rankIdx + ')">';
    axes.forEach((ax, ri) => {
      const v = s.vals[ax.key];
      if (v == null) return;
      const x = sx(v), y = padT + (ri + 0.5) * rowStep;
      svg += '<circle class="lb-ddot" cx="' + x.toFixed(1) + '" cy="' + y.toFixed(1) + '" r="' + r + '" fill="' + s.color + '" stroke="#ffffff" stroke-width="1.5">'
        + '<title>' + esc(s.name) + ' · ' + esc(ax.label) + ': ' + (v * 100).toFixed(1) + '%</title></circle>';
      svg += '<text class="lb-dcallout" x="' + x.toFixed(1) + '" y="' + (y - 10).toFixed(1) + '" text-anchor="middle" font-size="9.5" font-weight="750" font-family="var(--font-mono)" fill="' + s.color + '">' + (v * 100).toFixed(1) + '%</text>';
    });
    svg += "</g>";
  }

  svg += "</svg>";
  return svg;
}

function renderRadarLegendHtml(rows, meta) {
  const sel = [...radarSelected].filter(i => i >= 0 && i < rows.length).sort((a, b) => a - b);
  const rem = rows.length - sel.length;
  let html = sel.map(i =>
    '<span class="lb-rleg-item" onmouseenter="hoverRadarModel(' + i + ')" onmouseleave="hoverRadarModel(-1)">'
    + '<i class="dot" style="background:' + meta.colors[i] + '"></i>' + esc(rows[i].name) + '</span>'
  ).join("");
  if (rem > 0) {
    html += '<span class="lb-rleg-item is-band"><i class="dot muted"></i>Other ' + rem + (rem === 1 ? ' model' : ' models') + '</span>';
  }
  return html;
}

window.hoverRadarModel = function (idx) {
  const rows = (DATA.leaderboard && DATA.leaderboard.overall) || [];
  const meta = computeRadarModelMeta(rows);
  const active = idx >= 0 && idx < rows.length;
  document.querySelectorAll(".lb-dot-svg").forEach(svg => {
    svg.classList.toggle("has-hi", active);
    svg.querySelectorAll(".lb-dot-series").forEach(g => {
      const hit = active && Number(g.dataset.idx) === idx;
      g.classList.toggle("hi", hit);
      if (hit && g.parentNode) g.parentNode.appendChild(g);
    });
  });
  document.querySelectorAll(".lb-radar-chip").forEach(el => {
    el.classList.toggle("hi", active && Number(el.dataset.idx) === idx);
  });
  const badge = document.getElementById("lb-radar-hover-badge");
  if (badge) {
    if (active) {
      const r = rows[idx];
      badge.innerHTML = '<i style="background:' + meta.colors[idx] + '"></i>' + modelIcon(r.name, 16)
        + esc(r.name) + ' <span>#' + (idx + 1) + ' · T ' + fmt4(r.avg_total) + '</span>';
      badge.classList.add("show");
    } else {
      badge.classList.remove("show");
    }
  }
};

function renderRadarChartsInner() {
  const rows = (DATA.leaderboard && DATA.leaderboard.overall) || [];
  ensureRadarSelected(rows);
  const meta = computeRadarModelMeta(rows);
  const allBase = rows.map((r, i) => ({ rankIdx: i, name: r.name, color: meta.colors[i], vals: r.layer_avg || {} }));
  const allPen  = rows.map((r, i) => ({ rankIdx: i, name: r.name, color: meta.colors[i], vals: r.pen_clean || {} }));

  const baseSvg = buildDotStripSvg(RADAR_BASE_AXES, allBase, radarSelected, 0.50, 1.00, [0.50, 0.60, 0.70, 0.80, 0.90, 1.00]);
  const penSvg  = buildDotStripSvg(RADAR_PEN_AXES,  allPen,  radarSelected, 0.25, 1.00, [0.30, 0.50, 0.70, 0.90, 1.00]);

  const bEl = document.getElementById("lb-radar-base");
  const pEl = document.getElementById("lb-radar-pen");
  const lEl = document.getElementById("lb-radar-legend");
  if (bEl) bEl.innerHTML = baseSvg;
  if (pEl) pEl.innerHTML = penSvg;
  if (lEl) lEl.innerHTML = renderRadarLegendHtml(rows, meta);
}

window.toggleRadarModel = function (idx) {
  const rows = (DATA.leaderboard && DATA.leaderboard.overall) || [];
  ensureRadarSelected(rows);
  if (radarSelected.has(idx)) {
    if (radarSelected.size <= 1) return;
    radarSelected.delete(idx);
  } else {
    radarSelected.add(idx);
  }
  document.querySelectorAll(".lb-radar-chip").forEach(el => {
    el.classList.toggle("on", radarSelected.has(Number(el.dataset.idx)));
  });
  renderRadarChartsInner();
};

window.setRadarPreset = function (mode) {
  const rows = (DATA.leaderboard && DATA.leaderboard.overall) || [];
  if (mode === "all") {
    radarSelected = new Set(rows.map((_, i) => i));
  } else {
    radarSelected = pickDistinctTop(rows, 3);
  }
  document.querySelectorAll(".lb-radar-chip").forEach(el => {
    el.classList.toggle("on", radarSelected.has(Number(el.dataset.idx)));
  });
  renderRadarChartsInner();
};

function renderLbRadarSection() {
  const rows = (DATA.leaderboard && DATA.leaderboard.overall) || [];
  if (!rows.length || !rows[0].pen_clean) return "";
  ensureRadarSelected(rows);
  const meta = computeRadarModelMeta(rows);

  const chips = meta.groups.map(grp => {
    const btns = grp.items.map(({ idx, row, color }) => {
      const tip = row.name + " · #" + (idx + 1) + " · T " + fmt4(row.avg_total);
      return '<button type="button" class="lb-radar-chip' + (radarSelected.has(idx) ? " on" : "")
        + '" data-idx="' + idx + '" data-tip="' + esc(tip) + '" aria-label="' + esc(row.name)
        + '" style="--rc:' + color + '" onclick="toggleRadarModel(' + idx + ')" onmouseenter="hoverRadarModel(' + idx + ')" onmouseleave="hoverRadarModel(-1)">'
        + modelIcon(row.name, 22) + "</button>";
    }).join("");
    return '<div class="lb-radar-fam">' + btns + "</div>";
  }).join("");

  const allBase = rows.map((r, i) => ({ rankIdx: i, name: r.name, color: meta.colors[i], vals: r.layer_avg || {} }));
  const allPen  = rows.map((r, i) => ({ rankIdx: i, name: r.name, color: meta.colors[i], vals: r.pen_clean || {} }));
  const baseSvg = buildDotStripSvg(RADAR_BASE_AXES, allBase, radarSelected, 0.50, 1.00, [0.50, 0.60, 0.70, 0.80, 0.90, 1.00]);
  const penSvg  = buildDotStripSvg(RADAR_PEN_AXES,  allPen,  radarSelected, 0.25, 1.00, [0.30, 0.50, 0.70, 0.90, 1.00]);

  return '<div class="lb-radar-wrap">'
    + '<div class="lb-radar-head">'
    + '<h3>Diagnostic Breakdown: Base Capability vs. Defect Clean Rate</h3>'
    + '<div class="lb-radar-tools">'
    + '<div class="lb-radar-hover-badge" id="lb-radar-hover-badge"></div>'
    + '<button type="button" class="lb-radar-mini-btn" onclick="setRadarPreset(\'top3\')">Top 3</button>'
    + '<button type="button" class="lb-radar-mini-btn" onclick="setRadarPreset(\'all\')">All ' + rows.length + '</button>'
    + '</div></div>'
    + '<div class="lb-radar-chips">' + chips + "</div>"
    + '<div class="lb-radar-grid">'
    + '<div class="lb-radar-card"><div class="lb-radar-card-head">'
    + '<h4>Base Score R — 6-Layer Capability Spread</h4>'
    + '</div><div id="lb-radar-base">' + baseSvg + "</div></div>"
    + '<div class="lb-radar-card"><div class="lb-radar-card-head">'
    + '<h4>7-Gate Defect Clean Rate (%) Spread</h4>'
    + '</div><div id="lb-radar-pen">' + penSvg + "</div></div>"
    + "</div>"
    + '<div class="lb-radar-legend" id="lb-radar-legend">' + renderRadarLegendHtml(rows, meta) + "</div>"
    + "</div>";
}

/* ============ 4. EVALUATION (SECTION 2 + SECTION 3 + SECTION 4.1, 100% ENGLISH) ============ */
function mod(id, n, title, lead, body) {
  return '<section class="mod" id="ev-' + id + '"><div class="mh"><span class="mn">' + n + '</span><div><div class="mt">' + title
    + (lead ? '</div><div class="ml">' + lead : "") + '</div></div></div><div class="mb">' + body + "</div></section>";
}

function evalScoreOverview() {
  const fac = ["Usability", "Clipping", "Z-Fight", "Video Sync", "Video Quality", "Gait & Pose", "Action"];
  let h = '<div class="scard" style="border-top:0;padding-top:4px"><div class="sch">Score Formula</div><div class="formula-box"><span class="term total">Final T</span><span class="op">=</span>'
    + '<span class="term main">Base Score R</span>' + fac.map(f => '<span class="op">×</span><span class="term mul">' + f + "</span>").join("") + "</div>";
  const rl = DATA.refLayers || [];
  if (rl.length) {
    const tot = rl.reduce((a, L) => a + L.w, 0) || 1;
    h += '<div class="sch">Base Score R — Layer Weights</div><div class="wstack">' + rl.map(L => {
      const pct = (L.w / tot * 100);
      const pctStr = pct.toFixed(1).replace(/\.0$/, "") + "%";
      const lbl = LID(L.id) + " " + esc(LNAME_EN[L.id] || L.name);
      return '<div style="width:' + pct.toFixed(2) + "%;background:" + (LCOLOR[L.id] || "#888") + '" data-tip="' + lbl + " · " + pctStr + '" title="' + lbl + " · " + pctStr + '">' + lbl + "</div>";
    }).join("") + "</div>";
  }
  const PEN_DESC = [
    ["Usability", "VLM · Global", "Screens asset recognizability, structural completeness, and overall delivery usability—collapsing broken or unusable models."],
    ["Clipping", "BVH + VLM", "Detects static mesh interpenetration, hand-to-body pokes, cloth pierce, and dynamic motion clipping via BVH overlap plus closeups."],
    ["Z-Fight", "Code · Mesh", "Measures coplanar same-facing surface overlap and duplicate-face z-fighting flicker directly in the native .blend geometry."],
    ["Video Sync", "Code + VLM", "Cross-checks the delivered .mp4 frames against the .blend timeline for matching motion, camera framing, and duration coverage."],
    ["Video Quality", "Code · Signal", "Audits render resolution, frame integrity, and Immerkaer noise/grain artifacts across the showcase .mp4 delivery."],
    ["Gait & Pose", "Code + VLM", "Full-timeline kinematic probes catching 50× skinning tears, dismembered limbs, unnatural posture, and wheel-slip or foot-slide errors."],
    ["Action", "VLM · 24-Frame", "Audits the 24-frame sequence with local densification to verify the requested action completes without stalls or visibility dips."],
  ];
  h += '<div class="sch" style="margin-top:22px">7 Multiplicative Defect Factors</div><div class="ev-pen-grid">'
    + PEN_DESC.map(([name, modTag, desc], idx) =>
        '<div class="ev-pen-item"><div class="ev-pen-top"><span class="ev-pen-idx">P' + (idx + 1) + '</span><b>' + name + '</b><em>' + modTag + '</em></div><p>' + desc + '</p></div>'
      ).join("") + '</div>';
  h += "</div>";

  return h;
}

function buildPipelineDiagramSvg() {
  return '<svg class="ev-arch-svg" viewBox="0 0 1120 148" role="img" aria-label="MoMoBench 4-stage verification flow">'
    + '<defs><marker id="evArr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 1 L9 5 L0 9 Z" fill="#546875"/></marker></defs>'
    /* Box 1: Deliverable — Neutral structural chrome */
    + '<rect x="2" y="8" width="176" height="132" rx="2" fill="#ffffff" stroke="rgba(17,37,50,.16)" stroke-width="1.3"/>'
    + '<rect x="2" y="8" width="176" height="3" fill="#1a3342"/>'
    + '<text x="16" y="34" font-size="10.5" font-weight="700" fill="#546875" letter-spacing="1">01 · SUBMISSION</text>'
    + '<text x="16" y="64" font-size="13.5" font-weight="700" fill="#112532">Deliverable Only</text>'
    + '<text x="16" y="90" font-size="11.5" fill="#546875"><tspan font-style="italic">final.blend</tspan> + textures</text>'
    + '<text x="16" y="110" font-size="11.5" fill="#546875">+ showcase .mp4</text>'
    /* Arrow 1->2 */
    + '<line x1="178" y1="74" x2="212" y2="74" stroke="#546875" stroke-width="1.4" marker-end="url(#evArr)"/>'
    /* Box 2: Gate & Dual Copy — Neutral structural chrome */
    + '<rect x="216" y="8" width="212" height="132" rx="2" fill="#ffffff" stroke="rgba(17,37,50,.16)" stroke-width="1.3"/>'
    + '<rect x="216" y="8" width="212" height="3" fill="#1a3342"/>'
    + '<text x="230" y="34" font-size="10.5" font-weight="700" fill="#546875" letter-spacing="1">02 · GATE &amp; DUAL COPY</text>'
    + '<text x="230" y="64" font-size="13.5" font-weight="700" fill="#112532">L0 Gate → 2 Tracks</text>'
    + '<text x="230" y="90" font-size="11.5" fill="#546875">Track A · End-frame static</text>'
    + '<text x="230" y="110" font-size="11.5" fill="#546875">Track B · Sequential timeline</text>'
    /* Arrow 2->3 */
    + '<line x1="428" y1="74" x2="462" y2="74" stroke="#546875" stroke-width="1.4" marker-end="url(#evArr)"/>'
    /* Box 3: 4 Parallel Verification Streams — Neutral structural chrome */
    + '<rect x="466" y="8" width="406" height="132" rx="2" fill="#ffffff" stroke="rgba(17,37,50,.16)" stroke-width="1.3"/>'
    + '<rect x="466" y="8" width="406" height="3" fill="#1a3342"/>'
    + '<text x="480" y="31" font-size="10.5" font-weight="700" fill="#546875" letter-spacing="1">03 · FOUR VERIFICATION STREAMS</text>'
    + '<rect x="480" y="42" width="184" height="40" rx="2" fill="rgba(17,37,50,.038)"/>'
    + '<text x="490" y="59" font-size="11.5" font-weight="700" fill="#112532">Scene Graph &amp; BVH</text>'
    + '<text x="490" y="74" font-size="10.5" fill="#546875">Topology, slots, contacts, scale</text>'
    + '<rect x="674" y="42" width="184" height="40" rx="2" fill="rgba(17,37,50,.038)"/>'
    + '<text x="684" y="59" font-size="11.5" font-weight="700" fill="#112532">Adaptive Render + Encoders</text>'
    + '<text x="684" y="74" font-size="10.5" fill="#546875">Cycles/EEVEE, SigLIP-2, DINOv2</text>'
    + '<rect x="480" y="90" width="184" height="40" rx="2" fill="rgba(17,37,50,.038)"/>'
    + '<text x="490" y="107" font-size="11.5" font-weight="700" fill="#112532">Timeline &amp; 15 Probes</text>'
    + '<text x="490" y="122" font-size="10.5" fill="#546875">Clipping, skin tear, roll, gait</text>'
    + '<rect x="674" y="90" width="184" height="40" rx="2" fill="rgba(17,37,50,.038)"/>'
    + '<text x="684" y="107" font-size="11.5" font-weight="700" fill="#112532">Deliverable Video Audit</text>'
    + '<text x="684" y="122" font-size="10.5" fill="#546875">.mp4 sync, flicker, noise check</text>'
    /* Arrow 3->4 */
    + '<line x1="872" y1="74" x2="906" y2="74" stroke="#546875" stroke-width="1.4" marker-end="url(#evArr)"/>'
    /* Box 4: Final Score T — Dedicated Rose-Magenta anchor */
    + '<rect x="910" y="8" width="208" height="132" rx="2" fill="#e0680e"/>'
    + '<text x="926" y="34" font-size="10.5" font-weight="700" fill="rgba(255,255,255,.78)" letter-spacing="1">04 · AGGREGATION</text>'
    + '<text x="926" y="64" font-size="14" font-weight="700" fill="#ffffff">Final Score T ∈ [0,1]</text>'
    + '<text x="926" y="90" font-size="11.5" fill="rgba(255,255,255,.9)">6-Layer Geo. Mean R</text>'
    + '<text x="926" y="110" font-size="11.5" fill="rgba(255,255,255,.9)">× 7 Defect Factors · 5-Vote</text>'
    + "</svg>";
}

function evalFlowOverview() {
  const S = [
    ["Asset Gate", "Verifies <em>final.blend</em> opens cleanly with &gt; 50 valid faces and no NaN vertices."],
    ["End-Frame Structural Audit", "Inspects meshes, material slots, rigs, geometry nodes, and collections on a static end-frame copy."],
    ["Adaptive Multi-View Render", "Renders oblique views & closeups with EEVEE toon, interior, and occlusion adaptation plus SigLIP-2/DINOv2."],
    ["Usability & Coplanar Scan", "Screens global usability, confirms static clipping via closeups, and detects same-facing z-fighting."],
    ["Spatial Contact & Craft", "Computes BVH floating/sinking graphs and metric scale to ground 0–4 closeup craft ratings."],
    ["Timeline & Physical Probes", "Audits 24-frame sheets with local densification plus deterministic probes for clipping, skin tear, roll, and gait."],
    ["Deliverable Video Audit", "Cross-checks .mp4 frames against .blend motion, duration coverage, framing, and Immerkaer noise."],
    ["Hierarchical Aggregation", "Combines six quality layers into Base Score R and applies seven merged defect multipliers."],
  ];
  const LSHORT = { L1: "L1 Geo", L2: "L2 Visual", L3: "L3 Comp", L4: "L4 Struct", L6: "L5 Space &amp; Craft", L7: "L6 Motion" };
  const lay = ids => ids.map(id => '<span class="fchip layer"><i style="background:' + (LCOLOR[id] || "#112532") + '"></i>' + (LSHORT[id] || LID(id)) + "</span>").join("");
  const OUT = {
    0: '<span class="fchip zero">Fail → Score 0</span>',
    1: lay(["L1", "L3", "L4"]),
    2: lay(["L2", "L3"]),
    3: '<span class="fchip mul">× Usability</span><span class="fchip mul">× Clip</span><span class="fchip mul">× Z-Fight</span>',
    4: lay(["L6"]),
    5: lay(["L7"]) + '<span class="fchip mul">× Gait</span><span class="fchip mul">× Action</span>',
    6: '<span class="fchip mul">× Video Sync</span><span class="fchip mul">× Video Qual</span>',
    7: '<span class="fchip final">Final Score T</span>',
  };
  const legend = '<div class="ev-legend">'
    + '<span class="ev-lg"><i style="background:#112532"></i>Base Score R · Quality Layers L1–L6</span>'
    + '<span class="ev-lg"><i style="background:#d4a200"></i>Defect Multipliers (×)</span>'
    + '<span class="ev-lg"><i style="background:#e0680e"></i>Final Score T</span>'
    + '<span class="ev-lg"><i style="background:#112532"></i>L0 Hard Gate</span>'
    + "</div>";
  const card = i => '<div class="ev-step-card"><div class="ev-step-hd"><span class="sn">0' + (i + 1) + "</span><b>" + S[i][0]
    + '</b></div><div class="d">' + S[i][1] + '</div><div class="fout">' + OUT[i] + "</div></div>";
  return buildPipelineDiagramSvg() + legend + '<div class="ev-steps-grid">' + [0, 1, 2, 3, 4, 5, 6, 7].map(card).join("") + "</div>";
}

function evalThreeMethods() {
  const COLS = [
    [
      "rule", "Rule-Based Code", "Deterministic · 0 Variance",
      [
        "Reads Blender depsgraph meshes, rigs, and keyframes directly",
        "Measures BVH contacts, wall thickness, 50× skin stretch, and wheel roll",
        "5-level semantic name matching for scene structure",
      ],
      "L1 Geometry · L3 Facts · L4 Structure · L5 Spatial · Probes",
    ],
    [
      "embed", "Vision Encoders", "Open-Weight · Calibrated",
      [
        "Chunked long-text SigLIP-2 for prompt-to-render semantic coverage",
        "Cross-view DINOv2 for multi-angle visual self-consistency",
        "Normalized to [0, 1] against calibrated reference intervals",
      ],
      "L2 Visual Quality · Semantic Coverage & Consistency",
    ],
    [
      "vlm", "5-Vote VLM Judge", "Multi-Vote · Evidence-Grounded",
      [
        "Judges controlled renders, isolated closeups, and 24-frame sheets",
        "5 independent votes suppress single-call judge noise",
        "Infrastructure or missing verdicts trigger retries—never zero-filled",
      ],
      "L2 Aesthetics · L3 Visual · L5 Craft · L6 Motion · Defect Confirm",
    ],
  ];
  const VLM_FORMS = [
    ["Binary 0 / 1", "5-vote majority across weighted task rubrics"],
    ["Continuous [0, 1]", "5-vote median for aesthetics & integrity"],
    ["Ordinal 0–4 Craft", "5-vote mean normalized as level / 4"],
    ["Defect Severity", "5-vote ordinal median → multiplicative factor"],
  ];

  const colsHtml = '<div class="ev-mod-3col">' + COLS.map(([k, title, stat, pts, uses]) =>
    '<div class="ev-mcard m-' + k + '"><div class="ev-mhead"><span class="mk mk-' + k + '">' + title + '</span><span class="ev-mstat">' + stat + "</span></div>"
    + '<ul class="ev-mlist">' + pts.map(p => "<li>" + p + "</li>").join("") + "</ul>"
    + '<div class="kuse">' + uses + "</div></div>"
  ).join("") + "</div>";

  const stripHtml = '<div class="ev-vlm-strip">' + VLM_FORMS.map(([t, d]) =>
    '<div class="ev-vform"><b>' + t + "</b><span>" + d + "</span></div>"
  ).join("") + "</div>";

  return colsHtml + stripHtml;
}

function renderEvaluationSection() {
  return '<section class="pub-sec" id="evaluation">'
    + '<div class="sec-head"><div>'
    + '<div class="sec-eyebrow">Evaluation</div>'
    + '<h2 class="sec-title">Multi-Layer Verifier &amp; Non-Compensatory Scoring</h2>'
    + "</div></div>"
    + '<div class="mpage">'
    + mod("score", "01", "Score Composition", "Quality (six-layer geometric mean R) separated from reliability (seven multiplicative defect factors).", evalScoreOverview())
    + mod("flow", "02", "Multi-Layer Verifier", "Isolated container runs four verification streams across eight stages on <em>final.blend</em> and .mp4.", evalFlowOverview())
    + mod("methods", "03", "Three Judging Modalities", "Deterministic code checks physics, vision encoders score semantics, and 5-vote VLM reviews visuals.", evalThreeMethods())
    + "</div></section>";
}

/* ============ 5. HUMAN PREFERENCES (100% ENGLISH) ============ */
function buildScatterSvg(ranking, corr) {
  const W = 560, H = 310, pad = { l: 56, r: 44, t: 22, b: 46 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const xMin = 0.34, xMax = 0.85, yMin = 730, yMax = 1320;
  const sx = x => pad.l + ((x - xMin) / (xMax - xMin)) * pw;
  const sy = y => pad.t + ph - ((y - yMin) / (yMax - yMin)) * ph;

  const xs = ranking.map(r => r.auto_score), ys = ranking.map(r => r.bt_elo);
  const mx = xs.reduce((a, b) => a + b, 0) / xs.length;
  const my = ys.reduce((a, b) => a + b, 0) / ys.length;
  const num = xs.reduce((s, x, i) => s + (x - mx) * (ys[i] - my), 0);
  const den = xs.reduce((s, x) => s + (x - mx) ** 2, 0) || 1;
  const slope = num / den, intercept = my - slope * mx;

  const yTicks = [800, 900, 1000, 1100, 1200, 1300];
  const xTicks = [0.4, 0.5, 0.6, 0.7, 0.8];

  const placements = {
    "claude opus 5.5": [10, 4, "start"],
    "opus-5.5": [10, 4, "start"],
    "minimax-m3": [10, 4, "start"],
    "deepseek-v4.1-flash-1017": [-10, 4, "end"],
    "grok-4.7": [10, 4, "start"],
    "gpt-6-astra": [10, 4, "start"],
    "kimi-k3": [10, 4, "start"],
    "gemini-3.8-flash": [-10, 4, "end"],
    "gpt-5.6-sol": [10, 5, "start"],
    "glm-5.3": [10, 4, "start"],
  };

  let svg = '<svg class="hp-svg" viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="Model-level calibration scatter">';
  for (const yt of yTicks) {
    const y = sy(yt).toFixed(1);
    svg += '<line x1="' + pad.l + '" y1="' + y + '" x2="' + (W - pad.r) + '" y2="' + y + '" stroke="rgba(224,104,14,.11)" stroke-dasharray="3,4"/>';
    svg += '<text x="' + (pad.l - 10) + '" y="' + (Number(y) + 4) + '" text-anchor="end" font-size="11" fill="#546875">' + yt + "</text>";
  }
  for (const xt of xTicks) {
    const x = sx(xt).toFixed(1);
    svg += '<line x1="' + x + '" y1="' + pad.t + '" x2="' + x + '" y2="' + (H - pad.b) + '" stroke="rgba(224,104,14,.09)" stroke-dasharray="3,4"/>';
    svg += '<text x="' + x + '" y="' + (H - pad.b + 18) + '" text-anchor="middle" font-size="11" fill="#546875">' + xt.toFixed(1) + "</text>";
  }
  svg += '<line x1="' + pad.l + '" y1="' + (H - pad.b) + '" x2="' + (W - pad.r) + '" y2="' + (H - pad.b) + '" stroke="rgba(17,37,50,.28)"/>';
  svg += '<line x1="' + pad.l + '" y1="' + pad.t + '" x2="' + pad.l + '" y2="' + (H - pad.b) + '" stroke="rgba(17,37,50,.28)"/>';

  const rx1 = 0.36, rx2 = 0.78;
  svg += '<line x1="' + sx(rx1).toFixed(1) + '" y1="' + sy(slope * rx1 + intercept).toFixed(1)
    + '" x2="' + sx(rx2).toFixed(1) + '" y2="' + sy(slope * rx2 + intercept).toFixed(1)
    + '" stroke="#112532" stroke-width="2" stroke-dasharray="6,5" opacity="0.72"/>';

  for (const r of ranking) {
    const cx = sx(r.auto_score), cy = sy(r.bt_elo);
    const key = String(r.model || "").toLowerCase();
    const [dx, dy, anchor] = placements[key] || [10, 4, "start"];
    svg += '<circle cx="' + cx.toFixed(1) + '" cy="' + cy.toFixed(1) + '" r="5.5" fill="#e0680e" stroke="#ffffff" stroke-width="2">'
      + "<title>" + esc(r.model) + " · Auto " + fmt3(r.auto_score) + " · BT Elo " + r.bt_elo + "</title></circle>";
    svg += '<text x="' + (cx + dx).toFixed(1) + '" y="' + (cy + dy).toFixed(1) + '" text-anchor="' + anchor + '" font-size="11" font-weight="600" fill="#112532">' + esc(r.model) + "</text>";
  }
  svg += '<rect x="' + (pad.l + 12) + '" y="' + (pad.t + 8) + '" width="154" height="62" rx="2" fill="rgba(255,255,255,.96)" stroke="rgba(224,104,14,.22)"/>';
  svg += '<text x="' + (pad.l + 22) + '" y="' + (pad.t + 26) + '" font-size="11.5" font-weight="750" fill="#e0680e">Spearman ρ = ' + corr.spearman.toFixed(3) + "</text>";
  svg += '<text x="' + (pad.l + 22) + '" y="' + (pad.t + 43) + '" font-size="11.5" font-weight="750" fill="#112532">Kendall τ = ' + corr.kendall.toFixed(3) + "</text>";
  svg += '<text x="' + (pad.l + 22) + '" y="' + (pad.t + 60) + '" font-size="11.5" font-weight="700" fill="#c88212">Pearson r = ' + corr.pearson_bt.toFixed(3) + "</text>";
  svg += '<text x="' + (pad.l + pw / 2) + '" y="' + (H - 8) + '" text-anchor="middle" font-size="11.5" font-weight="650" fill="#112532">MoMoBench Auto Score (21 Calibration Tasks)</text>';
  svg += '<text x="16" y="' + (pad.t + ph / 2) + '" text-anchor="middle" font-size="11.5" font-weight="650" fill="#112532" transform="rotate(-90 16 ' + (pad.t + ph / 2) + ')">Human Arena Bradley-Terry Elo</text>';
  svg += "</svg>";
  return svg;
}

function buildMarginSvg(bins, ceiling) {
  /* Exact same 560x310 aspect ratio as Scatter SVG so left and right panels align pixel-for-pixel */
  const W = 560, H = 310, pad = { l: 50, r: 22, t: 26, b: 56 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const sy = v => pad.t + ph - (v / 1.18) * ph;
  const colors = ["#cddaf9", "#95b2f2", "#5880e4", "#2653c8", "#112532"];
  const bw = pw / bins.length;

  let svg = '<svg class="hp-svg" viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="Pairwise agreement by auto score margin">';
  for (const yt of [0.2, 0.4, 0.6, 0.8, 1.0]) {
    const y = sy(yt).toFixed(1);
    svg += '<line x1="' + pad.l + '" y1="' + y + '" x2="' + (W - pad.r) + '" y2="' + y + '" stroke="rgba(17,37,50,.12)" stroke-dasharray="3,4"/>';
    svg += '<text x="' + (pad.l - 8) + '" y="' + (Number(y) + 4) + '" text-anchor="end" font-size="11" fill="#546875">' + Math.round(yt * 100) + "%</text>";
  }
  const cy = sy(ceiling).toFixed(1);
  svg += '<line x1="' + pad.l + '" y1="' + cy + '" x2="' + (W - pad.r) + '" y2="' + cy + '" stroke="#e0680e" stroke-width="2" stroke-dasharray="5,4"/>';
  svg += '<text x="' + (pad.l + 8) + '" y="' + (Number(cy) - 7) + '" text-anchor="start" font-size="11" font-weight="700" fill="#e0680e">Human-Human Ceiling ' + (ceiling * 100).toFixed(1) + "%</text>";

  bins.forEach((b, i) => {
    const x = pad.l + i * bw + bw * 0.22;
    const w = bw * 0.56;
    const y = sy(b.rate);
    const h = pad.t + ph - y;
    svg += '<rect x="' + x.toFixed(1) + '" y="' + y.toFixed(1) + '" width="' + w.toFixed(1) + '" height="' + h.toFixed(1) + '" rx="2" fill="' + colors[i % colors.length] + '"/>';
    svg += '<text x="' + (x + w / 2).toFixed(1) + '" y="' + (y - 7).toFixed(1) + '" text-anchor="middle" font-size="11.5" font-weight="750" fill="#112532">' + (b.rate * 100).toFixed(1) + "%</text>";
    svg += '<text x="' + (x + w / 2).toFixed(1) + '" y="' + (H - pad.b + 18) + '" text-anchor="middle" font-size="11" font-weight="600" fill="#112532">' + esc(b.label) + "</text>";
    svg += '<text x="' + (x + w / 2).toFixed(1) + '" y="' + (H - pad.b + 33) + '" text-anchor="middle" font-size="10.5" fill="#546875">n=' + b.n + "</text>";
  });
  svg += '<line x1="' + pad.l + '" y1="' + (H - pad.b) + '" x2="' + (W - pad.r) + '" y2="' + (H - pad.b) + '" stroke="rgba(17,37,50,.28)"/>';
  svg += '<text x="' + (pad.l + pw / 2) + '" y="' + (H - 6) + '" text-anchor="middle" font-size="11.5" font-weight="650" fill="#112532">Automated Score Margin |Δ|</text>';
  svg += "</svg>";
  return svg;
}

function renderHumanSection() {
  const hp = DATA.human;
  const hiMargin = hp.margin_bins[hp.margin_bins.length - 1];

  const tblRows = hp.ranking.map(r => {
    const top3 = r.human_rank <= 3;
    return "<tr" + (top3 ? ' class="top' + r.human_rank + '"' : "") + ">"
      + '<td class="hp-rk">' + (top3 ? '<span class="medal">' + MEDAL[r.human_rank] + "</span>" : r.human_rank) + "</td>"
      + '<td class="hp-mod"><span class="mcell">' + modelIcon(r.model, 22) + "<strong>" + esc(r.model) + "</strong></span></td>"
      + '<td class="num" style="font-weight:700;color:#e0680e">' + r.bt_elo.toFixed(0) + "</td>"
      + '<td class="num muted">' + r.win_rate.toFixed(1) + "%</td>"
      + '<td class="num" style="font-weight:750;color:#112532">' + fmt3(r.auto_score) + "</td>"
      + '<td class="num muted">' + fmt3(r.raw_score) + "</td>"
      + '<td class="num">#' + r.auto_rank + "</td></tr>";
  }).join("");

  return '<section class="pub-sec" id="human">'
    + '<div class="sec-head"><div>'
    + '<div class="sec-eyebrow">Calibration</div>'
    + '<h2 class="sec-title">Human Calibration Study</h2>'
    + '<p class="sec-lead">Human annotators evaluate anonymous side-by-side deliveries using both the rendered animation video and an interactive 360° 3D GLB preview—covering ' + hp.n_tasks + " calibration tasks, 9 models, " + hp.n_pairs + " pairwise matchups, and " + hp.n_votes + " annotator votes.</p>"
    + "</div></div>"
    + '<div class="stat-strip">'
    + '<div class="stat-item"><div class="stat-num">' + hp.model_corr.spearman.toFixed(3) + '</div><div class="stat-label">Spearman ρ &amp; Kendall τ</div><div class="stat-sub">Perfect 36 / 36 concordant ordering across all 9 evaluated models</div></div>'
    + '<div class="stat-item"><div class="stat-num">' + hp.model_corr.pearson_bt.toFixed(3) + '</div><div class="stat-label">Pearson r vs. BT Elo</div><div class="stat-sub">Strong linear calibration between automated mean score and human Elo</div></div>'
    + '<div class="stat-item"><div class="stat-num">' + (hp.pairwise.rate * 100).toFixed(1) + '%</div><div class="stat-label">Pairwise Agreement</div><div class="stat-sub">Across 527 strict-majority pairs (ROC-AUC ' + hp.pairwise.auc.toFixed(3) + "; 7:0 unanimous " + (hp.pairwise.unanimous_7_0_rate * 100).toFixed(1) + "%)</div></div>"
    + '<div class="stat-item"><div class="stat-num">' + (hiMargin.rate * 100).toFixed(1) + '%</div><div class="stat-label">High-Margin Agreement</div><div class="stat-sub">Matches human annotators on ' + hiMargin.n + " pairs with auto score gap ≥ 0.20</div></div>"
    + "</div>"
    + '<div class="hp-charts-row">'
    + '<div class="hp-block"><h3>Model-Level Calibration: Auto Score vs. Annotator BT Elo</h3><p class="hp-sub">Automated scores reproduce the human Bradley-Terry ranking with zero inversions.</p>' + buildScatterSvg(hp.ranking, hp.model_corr) + "</div>"
    + '<div class="hp-block"><h3>Pairwise Agreement vs. Automated Score Margin</h3><p class="hp-sub">Direction agreement rises monotonically with margin, reaching 96.8% at Δ ≥ 0.20.</p>' + buildMarginSvg(hp.margin_bins, hp.iaa.human_ceiling) + "</div>"
    + "</div>"
    + '<div class="hp-table-block"><h3>9-Model Human Ranking vs. Automated Evaluation</h3><p class="hp-sub">Evaluated on the same 189 raw deliverables under blind human voting and automated scoring.</p>'
    + '<div class="flat"><div class="twrap"><table class="hp-table"><thead><tr>'
    + '<th class="hp-rk">#</th><th class="hp-mod">Model</th><th class="num">BT Elo</th><th class="num">Human Win %</th><th class="num">Auto Score T</th><th class="num">Base Score R</th><th class="num">Auto Rank</th>'
    + "</tr></thead><tbody>" + tblRows + "</tbody></table></div></div>"
    + '<div class="hp-notes">'
    + '<div class="hp-note-item"><b>High Rater Reliability</b><span>Sided votes reach mean Cohen\'s κ = ' + hp.iaa.cohen_k.toFixed(3) + " and Fleiss' κ = " + hp.iaa.fleiss_k.toFixed(3) + ", with 76.2% of pairs showing zero directional conflict.</span></div>"
    + '<div class="hp-note-item"><b>Zero Self-Judge Bias</b><span>Across 133 pairs involving ' + esc(hp.self_bias.judge) + ", agreement is 77.4% with strictly symmetric errors (" + hp.self_bias.overestimated + " over vs. " + hp.self_bias.underestimated + " under).</span></div>"
    + '<div class="hp-note-item"><b>Calibrated Absolute Scale</b><span>Human Tie pairs average ' + hp.buckets.T.mean_avg_score.toFixed(3) + " (mean gap " + hp.buckets.T.mean_abs_diff.toFixed(3) + "), whereas Both-Bad pairs drop sharply to " + hp.buckets.N.mean_avg_score.toFixed(3) + ".</span></div>"
    + "</div></div>"
    + "</section>";
}

/* ============ SCROLL SPY & BOOTSTRAP ============ */
function setupNavScroll() {
  const nav = document.getElementById("pub-nav");
  const links = [...document.querySelectorAll("#pub-nav a")];
  const secs = links.map(a => document.getElementById(a.dataset.sec)).filter(Boolean);

  function onScroll() {
    if (nav) nav.classList.toggle("scrolled", window.scrollY > 8);
    const pos = window.scrollY + 140;
    let active = secs[0] ? secs[0].id : "home";
    for (const s of secs) {
      if (s.offsetTop <= pos) active = s.id;
    }
    links.forEach(a => a.classList.toggle("active", a.dataset.sec === active));
  }
  addEventListener("scroll", onScroll, { passive: true });
  onScroll();
}

async function boot() {
  try {
    const res = await fetch("public_data.json?v=" + Date.now());
    if (!res.ok) throw new Error("HTTP " + res.status);
    DATA = await res.json();
  } catch (e) {
    document.getElementById("pub-main").innerHTML = '<div style="padding:120px 40px;text-align:center;color:var(--bad)">Failed to load benchmark data: ' + esc(e) + "</div>";
    return;
  }

  document.getElementById("pub-main").innerHTML =
    renderHomeSection()
    + renderShowcaseSection()
    + renderLeaderboardSection()
    + renderTaxonomySection()
    + renderEvaluationSection()
    + renderFailuresSection()
    + renderHumanSection()
    + '<footer class="pub-footer">'
    + '<span class="ft-brand"><svg width="20" height="20" viewBox="0 0 100 100" fill="none" aria-hidden="true" style="vertical-align:-3px;margin-right:7px"><polygon points="14,82 14,22 32,22 32,82" fill="#112532"/><polygon points="14,22 32,22 58,64 42,64" fill="#E0680E"/><polygon points="32,22 32,48 42,64" fill="#112532" opacity="0.16"/><polygon points="42,64 58,64 86,22 68,22" fill="#F4B044"/><polygon points="68,22 86,22 86,82 68,82" fill="#112532"/><polygon points="68,22 86,22 68,49" fill="#E0680E"/></svg>MoMo<i>Bench</i></span>'
    + '<span class="ft-mid">MoMoBench · Modeling &amp; Motion Benchmark — From language briefs to animated 3D projects.</span>'
    + '<a class="ft-top" href="#home" onclick="window.scrollTo({top:0,behavior:\'smooth\'});return false;">Back to top ↑</a>'
    + "</footer>";

  setupNavScroll();
  initHeroScene();
  ensureVideoLoop(document.getElementById("sc-grid"));
  ensureVideoLoop(document.getElementById("fm-grid"));

  if (location.hash && location.hash !== "#home") {
    const target = document.querySelector(location.hash);
    if (target) setTimeout(() => target.scrollIntoView({ behavior: "auto" }), 60);
  }
}

boot();
