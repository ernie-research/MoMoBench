#!/usr/bin/env python3
"""汇总每个 case 的 L0/L1/L4(audit) + L2(siglip/dino) + L5(meta 成本)，打印一张总表。
用法: python3 aggregate_report.py <cases_dir>
"""
import os, sys, json, glob

def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return {}

def gate_faces(audit):
    """门禁用面数: 原始网格面数与求值后面数(含几何节点生成的面/实例, audit gate_geo)取大。"""
    return max(audit.get("mesh", {}).get("tot_faces", 0) or 0,
               (audit.get("gate_geo") or {}).get("eval_faces", 0) or 0)

def has_volume(audit):
    return ((audit.get("gate_geo") or {}).get("volume_objs", 0) or 0) > 0

def gate(audit):
    if not audit.get("ok"):
        return "FAIL:" + audit.get("gate", "?")
    m = audit.get("mesh", {})
    if gate_faces(audit) < 50 and not has_volume(audit):
        return "FAIL:low_faces"
    if m.get("nan_verts", 0) > 0:
        return "FAIL:nan"
    return "PASS"

def main():
    cd = sys.argv[1] if len(sys.argv) > 1 else "."
    rows = []
    for d in sorted(glob.glob(os.path.join(cd, "q*/"))):
        name = os.path.basename(d.rstrip("/"))[:6]
        a = load(os.path.join(d, "audit.json"))
        l2 = load(os.path.join(d, "l2_score.json"))
        meta = load(os.path.join(d, "meta.json"))
        g = gate(a)
        m = a.get("mesh", {}); mat = a.get("materials", {}); rig = a.get("rig", {})
        ph = a.get("physics", {}); an = a.get("anim", {}); sc = a.get("scene", {})
        # 网格卫生：真非流形(>2面共边)占边数比；开放边界单列为 closure 信号
        ok = a.get("ok")
        E = m.get("tot_edges", 0) or 0
        nm_ratio = ((m.get("true_non_manifold_edges", 0) / max(E, 1)) if ok else None)
        bnd_ratio = ((m.get("boundary_edges", 0) / max(E, 1)) if ok else None)
        tok = meta.get("tokens", {})
        rows.append(dict(
            case=name, gate=g,
            F=m.get("tot_faces"), nm=m.get("non_manifold_edges"),
            E=E, V=m.get("tot_verts"),
            objs=m.get("mesh_objs"), empty=m.get("empty_objs"),
            bnd=m.get("boundary_edges"), tnm=m.get("true_non_manifold_edges"),
            wire=m.get("wire_edges"),
            deg=m.get("degenerate_faces"), loose=m.get("loose_verts"),
            nmr=round(nm_ratio, 5) if nm_ratio is not None else None,
            bndr=round(bnd_ratio, 4) if bnd_ratio is not None else None,
            mats=mat.get("count"), slots=mat.get("max_slots"),
            arm=rig.get("armatures"), acts=rig.get("action_count"),
            rbw=ph.get("has_rigidbody_world"), rb=ph.get("rb_objects"),
            anim=an.get("animated_objs"),
            sig=l2.get("siglip_query_cover"), dino=l2.get("dino_selfcon_mean"),
            dvar=l2.get("dino_selfcon_var"),
            turns=meta.get("turns"), calls=meta.get("tool_calls"),
            out_tok=tok.get("out"), hrs=meta.get("duration_h"),
        ))
    # 打印
    hdr = ["case", "gate", "F", "E", "nm", "bnd", "tnm", "nmr", "bndr",
           "mats", "slots", "arm", "acts",
           "rbw", "rb", "anim", "sig", "dino", "dvar", "turns", "calls", "hrs"]
    w = {h: max(len(h), *(len(str(r.get(h, ""))) for r in rows)) for h in hdr}
    print(" ".join(h.ljust(w[h]) for h in hdr))
    print(" ".join("-" * w[h] for h in hdr))
    for r in rows:
        print(" ".join(str(r.get(h, "")).ljust(w[h]) for h in hdr))
    json.dump(rows, open(os.path.join(cd, "eval_summary.json"), "w"),
              ensure_ascii=False, indent=1)
    print("\n-> eval_summary.json written")

if __name__ == "__main__":
    main()
