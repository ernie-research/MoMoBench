/* 首页模型重面闪烁(z-fighting)的根治: 找出模型里"共面且互相重叠"的三角形对(不管是否同一 mesh), 把上层那片沿法线抬起 0.06% 模型尺寸。
   polygonOffset 只能按 mesh 分前后, 同一 mesh 里的重合面(大底板上贴的地砖、叠层地面)管不到, 所以直接改几何:
   被抬的三角形所在 mesh 转成非索引几何, 只移动这些三角形自己的 3 个顶点, 相邻面不受影响。骨骼网格跳过 (11-13)
   拆成两步 (11-16): hmUnfightFind 找要抬的三角形(重, 单个模型 60 ms 到 1 s 以上), hmUnfightApply 只做移动(轻)。
   查找结果由 bake_unfight.mjs 离线算好, 存成 home_lite/<glb 名>.unf.json, 首页直接 Apply; 没有离线结果时才在页面里 Find。
   离线和页面用同一个 three_bundle.js 解析同一个 GLB, mesh 遍历顺序和三角形序号一致。本文件同时被浏览器和 node 加载, 不依赖 DOM。 */
function hmUnfightMeshes(root) {
  const ms = [];
  root.traverse(o => { if (o.isMesh && !o.isSkinnedMesh && o.geometry.attributes.position) ms.push(o); });
  return ms;
}
function hmUnfightSize(T, root) {
  root.updateMatrixWorld(true);
  return Math.max(...new T.Box3().setFromObject(root).getSize(new T.Vector3()).toArray());
}
/* 取第 ti 片三角形的世界坐标顶点 a/b/c 和归一法线 n(符号按第一个非零分量取正, 共面的正反面归到同一组); 退化三角形返回 0 */
function hmUnfightTri(o, ti, a, b, c, n, e, md) {
  const pos = o.geometry.attributes.position, idx = o.geometry.index, i = ti * 3;
  a.fromBufferAttribute(pos, idx ? idx.getX(i) : i).applyMatrix4(o.matrixWorld);
  b.fromBufferAttribute(pos, idx ? idx.getX(i + 1) : i + 1).applyMatrix4(o.matrixWorld);
  c.fromBufferAttribute(pos, idx ? idx.getX(i + 2) : i + 2).applyMatrix4(o.matrixWorld);
  n.subVectors(b, a).cross(e.subVectors(c, a)); const ar = n.length() / 2;
  if (!(ar > 1e-10 * md * md)) return 0;
  n.normalize();
  n.multiplyScalar(Math.abs(n.x) > 1e-6 ? Math.sign(n.x) : Math.abs(n.y) > 1e-6 ? Math.sign(n.y) : Math.sign(n.z));
  return ar;
}
/* 返回 { pairs: 重叠对数, l: [mesh 序号, 三角形序号, 抬升档位, ...] } */
function hmUnfightFind(T, root) {
  const md = hmUnfightSize(T, root), out = { pairs: 0, l: [] };
  if (!(md > 0)) return out;
  const tol = 2e-4 * md, ms = hmUnfightMeshes(root), tris = [];
  const a = new T.Vector3(), b = new T.Vector3(), c = new T.Vector3(), n = new T.Vector3(), e = new T.Vector3();
  ms.forEach((o, mi) => {
    const g = o.geometry, cnt = g.index ? g.index.count : g.attributes.position.count;
    for (let ti = 0; ti * 3 + 2 < cnt; ti++) {
      const ar = hmUnfightTri(o, ti, a, b, c, n, e, md);
      if (ar) tris.push({ mi, ti, ar, nx: n.x, ny: n.y, nz: n.z, d: n.dot(a), p: [a.x, a.y, a.z, b.x, b.y, b.z, c.x, c.y, c.z], lv: 0 });
    }
  });
  const bk = new Map(), key = (t, k) => Math.round(t.nx * 100) + "," + Math.round(t.ny * 100) + "," + Math.round(t.nz * 100) + "," + k;
  for (const t of tris) { t.k = Math.floor(t.d / tol); const kk = key(t, t.k); (bk.get(kk) || bk.set(kk, []).get(kk)).push(t); }
  const P = new Map();   // 每片三角形在所在平面上的 2D 投影
  function proj(t, U, V) {
    let q = P.get(t); if (q) return q;
    const p = t.p; q = [];
    for (let i = 0; i < 9; i += 3) q.push(p[i] * U[0] + p[i + 1] * U[1] + p[i + 2] * U[2], p[i] * V[0] + p[i + 1] * V[1] + p[i + 2] * V[2]);
    P.set(t, q); return q;
  }
  function sep(A, B, ax, ay, m) {
    let a0 = 1e30, a1 = -1e30, b0 = 1e30, b1 = -1e30;
    for (let i = 0; i < 6; i += 2) { const x = A[i] * ax + A[i + 1] * ay, y = B[i] * ax + B[i + 1] * ay;
      if (x < a0) a0 = x; if (x > a1) a1 = x; if (y < b0) b0 = y; if (y > b1) b1 = y; }
    return a1 <= b0 + m || b1 <= a0 + m;
  }
  function overlap(A, B) {   // 2D 分离轴, 只认有面积的重叠(贴边不算)
    for (const S of [A, B]) for (let i = 0; i < 6; i += 2) {
      const j = (i + 2) % 6, ax = S[i + 1] - S[j + 1], ay = S[j] - S[i], L = Math.hypot(ax, ay);
      if (!L || sep(A, B, ax, ay, L * 1e-4 * md)) return false;
    }
    return true;
  }
  const pairs = [];
  let work = 0;   // 比较次数上限, 极少数超密模型(神殿柱廊)只处理前一部分
  for (const arr of bk.values()) {
    const t0 = arr[0], all = arr.concat(bk.get(key(t0, t0.k + 1)) || []);
    if (all.length < 2) continue;
    const N = new T.Vector3(t0.nx, t0.ny, t0.nz), u = Math.abs(N.x) > 0.9 ? new T.Vector3(0, 1, 0) : new T.Vector3(1, 0, 0);
    const U = u.cross(N).normalize().toArray(), V = N.clone().cross(new T.Vector3(...U)).normalize().toArray();
    const own = new Set(arr), it = all.map(t => {   // 按 U 向包围盒左端排序后扫描, 大平面上几千片三角形也不用两两比
      const q = proj(t, U, V);
      return { t, q, u0: Math.min(q[0], q[2], q[4]), u1: Math.max(q[0], q[2], q[4]), v0: Math.min(q[1], q[3], q[5]), v1: Math.max(q[1], q[3], q[5]) };
    }).sort((x, y) => x.u0 - y.u0);
    for (let i = 0; i < it.length; i++) {
      const X = it[i];
      for (let j = i + 1; j < it.length && it[j].u0 < X.u1 && ++work < 3e6; j++) {
        const Y = it[j], A = X.t, B = Y.t;
        if (!own.has(A) && !own.has(B)) continue;   // 两片都在下一档的, 留给下一档自己比
        if (Y.v0 >= X.v1 || X.v0 >= Y.v1 || Math.abs(A.d - B.d) > tol || !overlap(X.q, Y.q)) continue;
        pairs.push(A.mi > B.mi || (A.mi === B.mi && A.ar < B.ar) ? [B, A] : [A, B]);   // [下, 上]: 后出现的 mesh / 面积小的(贴花)在上
      }
    }
    P.clear();
  }
  out.pairs = pairs.length;
  for (let it = 0, ch = 1; ch && it < 8; it++) { ch = 0; for (const [lo, hi] of pairs) if (hi.lv < lo.lv + 1 && lo.lv < 6) { hi.lv = lo.lv + 1; ch = 1; } }
  const seen = new Set();
  for (const [, hi] of pairs) if (hi.lv && !seen.has(hi)) { seen.add(hi); out.l.push(hi.mi, hi.ti, hi.lv); }
  return out;
}
/* 按 Find 的结果移动三角形, l = [mesh 序号, 三角形序号, 档位, ...]; 返回移动的三角形数 */
function hmUnfightApply(T, root, l) {
  if (!l || !l.length) return 0;
  const md = hmUnfightSize(T, root);
  if (!(md > 0)) return 0;
  const eps = 6e-4 * md, ms = hmUnfightMeshes(root), byMesh = new Map();
  for (let i = 0; i + 2 < l.length; i += 3) if (ms[l[i]]) (byMesh.get(l[i]) || byMesh.set(l[i], []).get(l[i])).push(l[i + 1], l[i + 2]);
  const a = new T.Vector3(), b = new T.Vector3(), c = new T.Vector3(), n = new T.Vector3(), e = new T.Vector3(), inv = new T.Matrix4();
  let moved = 0;
  for (const [mi, lifted] of byMesh) {
    const o = ms[mi], g0 = o.geometry, cnt = g0.index ? g0.index.count : g0.attributes.position.count;
    const g = g0.index ? g0.toNonIndexed() : g0.clone(), p0 = g.attributes.position;
    const pos = new T.BufferAttribute(new Float32Array(p0.count * 3), 3);
    for (let i = 0; i < p0.count; i++) pos.setXYZ(i, p0.getX(i), p0.getY(i), p0.getZ(i));
    inv.copy(o.matrixWorld).invert();
    for (let k = 0; k < lifted.length; k += 2) {
      const ti = lifted[k];
      if (ti * 3 + 2 >= cnt || !hmUnfightTri(o, ti, a, b, c, n, e, md)) continue;
      const dz = eps * lifted[k + 1];
      [a, b, c].forEach((v, j) => { v.addScaledVector(n, dz).applyMatrix4(inv); pos.setXYZ(ti * 3 + j, v.x, v.y, v.z); });
      moved++;
    }
    g.setAttribute("position", pos); g.computeBoundingBox(); g.computeBoundingSphere();
    o.geometry = g;
  }
  return moved;
}
function hmUnfight(T, root) { return hmUnfightApply(T, root, hmUnfightFind(T, root).l); }
