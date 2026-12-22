import bpy, sys, math, re, os, json, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_rungs
import numpy as np
from mathutils import Vector

# 统一的 4 视角渲染：绕物体 azimuth 45/135/225/315°，固定俯角与灯光，512²，Cycles CPU。
# 用法: run_blender --background <blend> --python render_views.py -- <out_dir> [samples]

AZIMUTHS = [45, 135, 225, 315]
ELEV_DEG = 20.0
RES = 512
PCTL = 2.0  # 按 2/98 分位裁剪，剔除主体上的稀疏离群点
TARGET_FILL = 0.82  # 主体投影半幅 / 画幅半幅 的目标值(留 ~18% 边距)
FIT_PCTL = 0.05     # 取景用的投影分位：近乎全幅(只剔掉千分之一级别的孤立离群顶点)。
                    # 不能沿用 PCTL=2：2% 顶点在天线/后视镜/四肢末端这类细长凸出上足以
                    # 构成肉眼可见的一截, 按 2/98 取景会把它们切在画幅外(用户反馈"没截全")。
SAFE_FILL = 0.97    # 安全边界：收敛后按**全量 min/max** 复核, 超过此值就拉远相机
SAFE_ITERS = 3      # 复核回退次数(只放大取景范围, 不缩小)
FIT_ITERS = 5       # 投影取景迭代次数(透视下 2~3 次即收敛, 取 5 保险)
# 影棚/天幕类"强环境"名字信号(词边界)：这些词几乎不出现在合法部件名里。
# 注意：floor/ground/wall/plane/platform 等泛词会误伤真部件(如 "Cab floor pan"
# "Pedal | ... platform")，故不作名字信号，环境判定主要靠几何(扁平板 + 相对全场偏大)。
ENV_STRONG = re.compile(r'(?i)(\b(studio|backdrop|cyclo(?:rama)?|cove|infinite|'
                        r'seamless|environ(?:ment)?|softbox|soft[_ ]?box|bg|'
                        r'shadow[_ ]?catch(?:er)?|contact[_ ]?shadow|'
                        r'sky(?:[_ ]?(?:dome|sphere|box))?|skydome|skybox|star[_ ]?field|'
                        r'horizon[_ ]?dome|haze[_ ]?(?:base|dome|sphere))\b|\bsweep\b)')
SKY_NAME = re.compile(r'(?i)\b(sky(?:[_ ]?(?:dome|sphere|box))?|skydome|skybox|star[_ ]?field|celestial|'
                      r'(?:horizon|haze|cloud|space|env|world)[_ ]?(?:dome|sphere))\b')

# 12-01: 巨大背景天体/地平线(gemini q01744 的 180 m Earth_Horizon 球, ISS 只有十几米)。顶点占比 23%,
# 过不了稀疏/容器判据, 又把稠密范围撑到 138 m -> 4 视角只拍到一个蓝球。名字信号 + 尺寸 >5x 其余物体稠密范围。
GIANT_NAME = re.compile(r'(?i)\b(earth|planet\w*|moon|lunar|globe|horizon|ocean|mars|jupiter|saturn|venus|'
                        r'neptune|uranus|mercury|atmosphere|atmo)\b')
GIANT_RATIO = 5.0
GIANT = set()

def _norm_name(s):
    """把 camelCase / snake_case / 连字符名拆成空格分词，使 \\b 词边界正则能命中
       'StudioBackdrop'、'Studio_Backdrop_Wall' 这类拼接名(否则下划线=词字符、
       大小写衔接处无 \\b，强环境词永远匹配不到)。"""
    s = re.sub(r'(?<=[a-z0-9])(?=[A-Z])', ' ', s)
    return s.replace('_', ' ').replace('-', ' ')

def _obj_world_pts(ob_eval):
    me = ob_eval.to_mesh()
    if me is None or len(me.vertices) == 0:
        ob_eval.to_mesh_clear(); return None
    n = len(me.vertices)
    co = np.empty(n * 3, dtype=np.float64)
    me.vertices.foreach_get('co', co)
    co = co.reshape(n, 3)
    mw = np.array(ob_eval.matrix_world)
    pts = (np.c_[co, np.ones(n)] @ mw.T)[:, :3]
    ob_eval.to_mesh_clear()
    # 11-22: 交付里的退化网格可能带 NaN/inf 顶点(sol-sc q06219: 2 个 7 顶点全 NaN 的物体),
    # 渲染器不画它们, 但会把取景盒/相机位置算成 NaN -> 4 视角纯底色。取景只用有限值顶点。
    pts = pts[np.isfinite(pts).all(1)]
    return pts if len(pts) else None

INST_CAP = 2_000_000   # 实例点云总量上限, 超出按步长抽样(防 10 万级实例把取景拖死)

def _inst_pts(dg):
    """depsgraph 实例(geonodes / 粒子散布出的 instance)的世界点云, 按宿主物体归并。
       —— to_mesh() 只返回物体自身的 realized mesh, **拿不到 instance**。对
          "扁平地基 + geonodes 散布"这类产物(草地/森林/人群), 主体几何全在 instance 里:
          地基自身只是个薄盘 → 被 classify_env 判成 plane_big 从取景核心剔除 → 锚落到
          舞台外的原型件上 → main_cluster 把原点的真主体整个丢掉。
          gemini38/q03668 就这样渲成了 z=-50 处的几根孤立原型草, 1703 个草丛实例一个没进画面。
       —— 渲染器(Cycles)走的是 depsgraph, 实例**本来就会出现在成图里**;
          漏的只是取景用的点云, 所以症状是"东西渲出来了但相机没框它"。"""
    acc = {}
    for inst in dg.object_instances:
        if not inst.is_instance:
            continue
        ob = inst.object
        if ob is None or ob.type != 'MESH' or ob.data is None:
            continue
        par = inst.parent
        if par is None:
            continue
        # 用**原始**物体判可见性: inst.parent 是 evaluated 副本, 对它调 visible_get()
        # 在后台模式恒为 False(无 view_layer 上下文) → 会把全部实例误丢。
        # gemini38/q03668 的 1703 个草丛实例就是这样被滤空的。
        src = bpy.context.scene.objects.get(par.name)
        if src is not None and not src.visible_get():
            continue
        me = ob.data
        n = len(me.vertices)
        if not n:
            continue
        co = np.empty(n * 3, dtype=np.float64)
        me.vertices.foreach_get('co', co)
        mw = np.array(inst.matrix_world)
        pts = (np.c_[co.reshape(n, 3), np.ones(n)] @ mw.T)[:, :3]
        pts = pts[np.isfinite(pts).all(1)]
        if len(pts):
            acc.setdefault(par.name, []).append(pts)
    out = {}
    for k, v in acc.items():
        P = np.vstack(v)
        if len(P) > INST_CAP:
            P = P[::int(np.ceil(len(P) / INST_CAP))]
        out[k] = P
    return out


def _collect():
    """收集可见 mesh 的世界点云 + 几何特征(尺寸/对角/扁平度/质心/顶点数)。
       点云 = 物体自身 evaluated mesh + 它散布出的 depsgraph 实例(见 _inst_pts)。"""
    dg = bpy.context.evaluated_depsgraph_get()
    ipts = _inst_pts(dg)
    out = []
    for ob in bpy.context.scene.objects:
        if ob.type != 'MESH' or not ob.visible_get():
            continue
        pts = _obj_world_pts(ob.evaluated_get(dg))
        ex = ipts.pop(ob.name, None)
        if ex is not None:
            pts = ex if pts is None else np.vstack([pts, ex])
        if pts is None:
            continue
        dims = pts.max(0) - pts.min(0)
        mx = float(dims.max()) or 1e-6
        ds = np.sort(dims)[::-1]            # 降序: [最大, 中间, 最小]
        out.append({'name': ob.name, 'pts': pts, 'dims': dims,
                    'diag': float(np.linalg.norm(dims)),
                    'flat': float(dims.min()) / mx,     # ~0=薄板, ~1=立方
                    'mid': float(ds[1]) / mx,           # 第二大维/最大维: ~1=双向大(真平面/地板),
                                                        #                  ~0=单向长(梁/贴纸条/杆)
                    'c': pts.mean(0), 'nv': len(pts)})
    # 宿主不是 mesh 的实例(EMPTY 挂集合实例 / 已隐藏宿主的遗留)单列成条目,
    # 否则这部分几何虽然会渲出来却不参与取景。
    for name, pts in ipts.items():
        dims = pts.max(0) - pts.min(0)
        mx = float(dims.max()) or 1e-6
        ds = np.sort(dims)[::-1]
        out.append({'name': name, 'pts': pts, 'dims': dims,
                    'diag': float(np.linalg.norm(dims)),
                    'flat': float(dims.min()) / mx,
                    'mid': float(ds[1]) / mx,
                    'c': pts.mean(0), 'nv': len(pts)})
    return out

# 11-24: 叠层件 = 挂在相机下的 HUD 文字/标尺(只为交付相机的画面服务, 换个机位就是空中漂浮的碎字),
# 和骨架控制器的显示形状(pose bone custom shape / WGT- 命名件)。它们不是主体: 不进取景、四视角不渲染。
# gpt-6.1 q05072: 13 个 Title/Timeline 文字挂在 HERO 相机下, 占主体点云大头 -> 取景半径 5.1 m(opus 1.4 m),
# 四视角主体偏小、贴边, 背景漂着"MILO"等碎字, VLM 判 no_broken=0 / aesthetic 低。
WIDGET_RE = re.compile(r'^\s*(wgt|wdgt|widget)\b', re.I)

def overlay_names():
    cams = {o for o in bpy.data.objects if o.type == 'CAMERA'}
    shapes = {pb.custom_shape.name for o in bpy.data.objects if o.type == 'ARMATURE' and o.pose
              for pb in o.pose.bones if pb.custom_shape}
    out = {}
    for ob in bpy.context.scene.objects:
        if ob.type in ('CAMERA', 'LIGHT', 'ARMATURE', 'EMPTY'):
            continue
        p = ob.parent
        while p is not None and p not in cams:
            p = p.parent
        if p is not None:
            out[ob.name] = 'camchild'
        elif ob.name in shapes:
            out[ob.name] = 'custom_shape'
        elif WIDGET_RE.match(_norm_name(ob.name)) and (ob.type != 'MESH' or len(ob.data.vertices) <= 500):
            out[ob.name] = 'widget'
    return out

SPARSE_NV = 0.02    # 顶点占全场 <2% 才算"稀疏物体"(地台/天幕/坐标轴线/雾体这类几何极少的布景)
SPARSE_FAR = 4.0    # 稀疏物体对角线 > 4×主体稠密范围 才判布景(见 classify_env)
STRONG_MAX_NV = 0.15  # 强环境名物体的顶点占比上限: 超过则视为主体(地形), 不隐藏

def ref_scale(objs):
    """物体尺度参照 med。旧版取对角线中位数: 场景只有 2~4 个物体(主体+背景板/地台/天穹)时,
       中位数本身就被布景拉大(2 个物体取均值 = 布景对角的一半), 于是 diag > 6*med 永远不成立,
       背景板/天穹既不被隐藏也不被剔除出取景 → 相机框住整块布景, 主体缩成一个点
       (q03677 背景板 85m vs 人物 1.3m、q04682 120m 天穹、q01603 600m 太空穹顶 …)。
       另取**顶点加权**中位对角线(细节在哪、尺度就看哪), 两者取小: 只会让更多布景被识别,
       不会让原本已识别的变少; 主体本身是大物体的场景(城市/地形)加权中位也大, 行为不变。"""
    med = float(np.median([o['diag'] for o in objs])) or 1e-4
    order = sorted(objs, key=lambda o: o['diag'])
    half, acc, wmed = 0.5 * (sum(o['nv'] for o in order) or 1), 0, med
    for o in order:
        acc += o['nv']
        if acc >= half:
            wmed = o['diag']; break
    return min(med, wmed or med)

def dense_diag(objs):
    """主体稠密范围: 全场顶点池的 10/90 分位盒对角线。地台/天穹/坐标轴线顶点极少, 不影响它。"""
    tot = sum(o['nv'] for o in objs) or 1
    stride = max(1, tot // 300000)
    pool = np.vstack([o['pts'][::stride] for o in objs])
    return float(np.linalg.norm(np.percentile(pool, 90, axis=0) - np.percentile(pool, 10, axis=0)))

def classify_env(objs, med, dense=None):
    """判定需隐藏的布景(hide)与仅取景剔除的大平面(plane_big)。
       hide(渲染隐藏) = 大 且 强环境名字(studio/backdrop/cyclo/sweep/seamless/...) 且 **会遮挡**
          —— 会遮挡 = 竖向尺寸 dims[2] > max(1.0, 2*med)：弧形天幕/背景墙/高台这类抬升>1m 的
             布景在 20° 俯角机位会糊满整帧挡住主体(q05610 弧形天幕 z=5 的 BUG)。
          —— 旧版 \"仅竖直薄板(argmin!=Z)\" 判据漏掉\"碗状天幕\"(最薄轴恰是 Z)，故改用竖向尺寸。
          —— 薄地板(z<1m 的 studio floor/turntable)不遮挡 → 保留，用于承托主体与投影。
          —— 名字不带环境词的**球壳/天穹**(Space_Dome/ENV_Dome): 稀疏 + 立方包围盒 + 把其余物体罩在里面,
             相机在壳外只能拍到一个黑球, 同样隐藏。
       plane_big(仅取景剔除、不隐藏) = 大 且 真平面(flat<0.12 且 mid>0.25)：地板/地台会撑爆包围盒，
          取景时从核心包围盒剔除；但**仍渲染**，且当它本身就是主体(草地/地形)时由 scene_bbox 退回保留。
          —— 另: 稀疏 且 对角 > SPARSE_FAR×主体稠密范围 的物体(坐标轴线 700m、雾体 640m、
             不够\"平\"的大布景盒)也按此处理, 否则它们撑大取景盒, 主体缩成角落一小团。
             \"远大于稠密范围\"这一条保证低面数的**真主体部件**(如 100m 船体)不会被误剔。"""
    hide, plane_big = set(), set()
    plain = float(np.median([o['diag'] for o in objs])) or 1e-4   # 旧口径(纯中位): 命中者行为保持不变
    tot_nv = sum(o['nv'] for o in objs) or 1
    if dense is None:
        dense = dense_diag(objs)
    for o in objs:
        big_old = o['diag'] > 6 * plain
        # 新增口径(med=顶点加权中位, 更小)只补抓旧口径漏掉的布景, 且要求对角确实大于主体稠密范围的 1.5 倍,
        # 否则"许多同尺寸薄板拼成的主体"(沙袋四面墙/箱体各面)会被误当大平面剔除。
        big = big_old or (o['diag'] > 6 * med and o['diag'] > 1.5 * dense)
        # V3.1.8: 主体本身很大(900m 草地)时, 罩住全场的天穹(kimi q09393 SkyDome 2800m 球, 中位对角的 ~4 倍)
        # 过不了上面的 6× 门槛, 旧版直接跳过 → 相机退到 4km 外, 4 视角只拍到一个蓝色球壳。
        # 罩住其余物体的容器壳(is_container)若带天穹类名字(SKY_NAME)或是稀疏立方壳(shell), 照样隐藏;
        # 其余情况保持原样(不进 plane_big; 带 studio/backdrop 名的房间盒也不动, 避免误隐藏室内场景的墙)。
        encl = not big and is_container(o, objs, tot_nv, dense)
        if not big and not encl:
            continue
        tall_thr = max(1.0, 2 * (plain if big_old else med))
        strong = bool((SKY_NAME if encl else ENV_STRONG).search(_norm_name(o['name'])))
        plane = o['flat'] < 0.12 and o['mid'] > 0.25
        sparse_far = o['nv'] < SPARSE_NV * tot_nv and o['diag'] > SPARSE_FAR * dense
        shell = False
        if sparse_far and o['flat'] > 0.9 and o['mid'] > 0.9:
            rest = [r for r in objs if r is not o]
            if rest:
                w = np.array([float(r['nv']) for r in rest])
                cr = (np.array([r['c'] for r in rest]) * w[:, None]).sum(0) / (w.sum() or 1.0)
                shell = bool(np.all(np.abs(cr - o['c']) < 0.45 * o['dims']))
        # 强环境名(Cyclorama/Backdrop/...)只要竖向 >1m 就会遮挡主体, 不再用 2*med 门槛:
        # med 被大件(22m 链条、1.7m 人像)拉高时, 3.4m 高的 Cyclorama 恰好漏判(q01119/q04634)。
        # V3.1.6: 名字带环境词但吃掉全场 >=15% 顶点的物体是主体, 不是布景(q00810 的 "8K Seamless Spring Relief"
        # 地形 50.9% / "TERRAIN_Seamless_8K_Tile" 47.5%; 实测真正的影棚背景/天幕 <=7.6%)。
        if (strong and o['dims'][2] > 1.0 and o['nv'] < STRONG_MAX_NV * tot_nv) or (shell and o['dims'][2] > tall_thr):
            hide.add(o['name'])
        elif big and (plane or sparse_far or is_container(o, objs, tot_nv, dense)):
            plane_big.add(o['name'])
    return hide, plane_big

def is_container(o, objs, tot_nv, dense):
    """容器壳: 几何极少(<2% 顶点)、对角 >1.5×主体稠密范围、且把其余物体的绝大多数顶点都罩在自己的
       包围盒里的物体 = 展厅/房间/影棚外壳(q00935 MWR_Showroom: 7.6×7.6×3.6 的盒子里放着机器人)。
       它不该参与取景(否则相机框住整间房、主体缩成小团), 但仍渲染, 由渲染阶段的剖切处理遮挡。"""
    if o['nv'] >= 0.05 * tot_nv or o['diag'] <= 1.5 * dense:
        return False
    lo, hi = o['pts'].min(0), o['pts'].max(0)
    inside, rest_nv = 0, 0
    for r in objs:
        if r is o:
            continue
        c = r['c']
        rest_nv += r['nv']
        if np.all(c > lo) and np.all(c < hi):
            inside += r['nv']
    return rest_nv > 0 and inside >= 0.9 * rest_nv

OFFSTAGE_DZ = 1.0   # 质心低于舞台平面这么多米即判"台下"(原型停车位), 不作锚、可无条件剔除
LABEL_RE = re.compile(r'^\s*(lbl|label|text|txt|title|caption|sign|tag|note)\b', re.I)

def _thin(o):
    """文字/标签这类很薄的条状件: 选锚时不计数(它们顶点多、件数少, 不代表主体在哪)。
       只算"薄且窄长"(厚 <3%、次长边 <30% 最长边)的件或名字像标签的件; 方形的薄路面/地块
       (sample-model q00398 路网 8x8x0.2 m)是主体, 仍算实体件。"""
    return (o['flat'] < 0.03 and o['mid'] < 0.3) or bool(LABEL_RE.match(_norm_name(o['name'])))

def stage_level(objs, plane_big):
    """舞台高度 = XY 面积最大的那块大平面(影棚地板/展台)的质心 z。无大平面则 None。
       —— 产物常把\"原型件\"停在舞台外或地板下面(gpt6sol q03668 的 SOURCE 花草在 x=25~29
          且 z=-3.5; gemini38 在 z=-50), 再用 geonodes 把它们散布到舞台上。这些原型
          顶点数常与真主体相当甚至更多(gpt6sol: 原型 1010 顶点 vs 舞台草地 1009),
          纯按顶点数选锚就是掷硬币, 一旦选到原型, 相机就飞到地下去拍停车位。
       —— 地板平面给出了\"台面在哪\"这个几何事实, 比名字和顶点数都可靠。"""
    best, z = -1.0, None
    for o in objs:
        if o['name'] not in plane_big:
            continue
        a = float(o['dims'][0]) * float(o['dims'][1])
        if a > best:
            best, z = a, float(o['c'][2])
    return z

def main_cluster(subj, plane_big, stage_z=None):
    """以**台上细节最密的真部件**为锚，丢弃质心离锚过远的离群物体。
       —— 锚的候选 = 非 plane_big(排除地板/土基/天幕平面) 且 **在台上**(质心不低于舞台平面
          OFFSTAGE_DZ 米)，再取顶点数最多者：真正的建模主体顶点密度高于布景平面，而台下
          的原型停车位被 stage_z 排除在锚之外。这样既不会被巨大地板带偏到原点空舞台,
          也不会被埋在地下的 SOURCE 原型把相机拽走。
       阈值绝对值 15m：合法紧凑多部件场景质心离锚 ~≤10m；分散的两组各自成簇, 只保留锚所在簇。
       返回 (保留 objs, 丢弃名字列表)；至少保留锚所在簇。"""
    if len(subj) <= 1:
        return subj, []
    thr = 15.0
    cores = [o for o in subj if o['name'] not in plane_big] or subj
    def _offstage(o):
        return stage_z is not None and float(o['c'][2]) < stage_z - OFFSTAGE_DZ
    onstage = [o for o in cores if not _offstage(o)] or cores
    # 11-24: 按簇选锚, 不按单个物体选。旧版取顶点最多的单件当锚, 零件库/样品区摆在主体几十米外时,
    # 锚常落在零件板的标题文字(opus q01564: LBL 文字 6960 顶点)或与主体同顶点数、碰巧排前的样品件
    # (glm-flash / grok q01564), 再触发 35% 回退 -> 全框, 取景半径 38~49 m、工地缩成一小团。
    # 现在: 台上的"实体件"(不算文字/标签这类很薄的平面件, 不算大平面)按包围盒间隙 <=15 m 单链聚簇
    # (相邻件一个接一个连成串, 长条关卡/街道不会被截断; 用包围盒而非质心, 高火箭/塔架这类大件
    # 上下段质心相距几十米也仍连在一起, glm-5.3 q01889), 取实体件最多的簇, 并列取顶点多者。
    # 其余物体(薄片/大平面/台下件)与簇内任一实体件包围盒间隙 <=15 m 才保留。
    solid = [o for o in onstage if not _thin(o)] or onstage
    LO = np.array([o['pts'].min(0) for o in solid], dtype=np.float64)
    HI = np.array([o['pts'].max(0) for o in solid], dtype=np.float64)
    def _gap(lo, hi, LOs, HIs):   # (m,3)x(n,3) -> (m,n) 包围盒间最短距离
        d = np.maximum(np.maximum(LOs[None, :, :] - hi[:, None, :], lo[:, None, :] - HIs[None, :, :]), 0.0)
        return np.sqrt((d * d).sum(2))
    par = list(range(len(solid)))
    def _f(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    for i0 in range(0, len(solid), 256):
        G = _gap(LO[i0:i0 + 256], HI[i0:i0 + 256], LO, HI)
        for i, j in zip(*np.nonzero(G <= thr)):
            ri, rj = _f(i0 + int(i)), _f(int(j))
            if ri != rj:
                par[ri] = rj
    grp = {}
    for i in range(len(solid)):
        grp.setdefault(_f(i), []).append(i)
    # 簇的分量 = Σ min(件的包围盒对角, 15 m): 件多且件大的簇胜(封顶 15 m, 一整块远山单件压不过一群真部件)。
    # 先看交付相机: 若相机确认了某一簇(见 cam_ok), 选它。产物自己摆的相机拍的是主体, 不拍零件盘/材质球排。
    # 只比件数或件大小时, glm-5.3 q11249 一排 14 个 ~14 m 的材质球(MATLIB_SWATCHES, 在 700 m 外)
    # 会压过地形 + 悬浮体的主场景。无相机 / 相机未确认时只比分量。
    sz = np.minimum(np.linalg.norm(HI - LO, axis=1), thr)
    vis = np.zeros(len(solid))
    sc = bpy.context.scene
    if sc.camera is not None:
        from bpy_extras.object_utils import world_to_camera_view
        for i in range(len(solid)):
            p = world_to_camera_view(sc, sc.camera, Vector((0.5 * (LO[i] + HI[i])).tolist()))
            vis[i] = float(p.z > 0 and 0.0 <= p.x <= 1.0 and 0.0 <= p.y <= 1.0)
    cand_v = max(grp.values(), key=lambda ix: (float((sz[ix] * vis[ix]).sum()), float(sz[ix].sum())))
    v_best = float((sz[cand_v] * vis[cand_v]).sum())
    vis_all = float((sz * vis).sum())
    # 相机确认 = 相机看到的分量 >=80% 落在这一簇, 且这一簇 >=80% 在画面内(整簇入镜)。
    # 只看到一簇的一角(glm-5.3 q00398 相机是街角特写)不算确认, 仍按分量选。
    cam_ok = vis_all > 0 and v_best >= 0.8 * vis_all and v_best >= 0.8 * float(sz[cand_v].sum())
    best = cand_v if cam_ok else max(grp.values(), key=lambda ix: (float(sz[ix].sum()), sum(solid[i]['nv'] for i in ix)))
    KL, KH = LO[best], HI[best]
    if os.environ.get('B3_DBG'):
        print("DBG main_cluster n_solid=%d n_clusters=%d best_n=%d best_w=%.1f cam_ok=%s top_w(vis,all)=%s" % (
              len(solid), len(grp), len(best), float(sz[best].sum()), cam_ok,
              sorted(((round(float((sz[v] * vis[v]).sum()), 1), round(float(sz[v].sum()), 1))
                      for v in grp.values()), reverse=True)[:4]))
    kept, dropped, n_drop = [], [], 0
    for o in subj:
        dmin = float(_gap(o['pts'].min(0)[None, :], o['pts'].max(0)[None, :], KL, KH).min())
        if dmin <= thr:
            kept.append(o)
        else:
            dropped.append(o['name'])
            if not _offstage(o):
                n_drop += 1   # 台下原型不计入回退核算: 它们本就该被剔除
    # 保护(与 tighten 同一思路): 锚选错时丢掉的才是主体。丢掉的**台上**物体超过 35% 就整体回退
    # —— 宁可把陪衬一起框进来(主体略小)也不能把主体整个拍丢(直接产出假图)。
    # 11-24: 按物体数算, 不按顶点数算。零件库物体少、顶点多(文字标签), 按顶点算会误触发回退。
    # 交付相机确认了所选簇(相机里能看到的分量 >=80% 在这一簇)时不回退: 零件盘/材质球排件数多,
    # 丢掉它们本来就会超过 35%(kimi q04605 模块排, opus q04796 LIB 盘, glm-5.3 q11249 材质球)。
    if n_drop > 0.35 * len(subj) and not cam_ok:
        return subj, []
    # 11-24: 被挪出取景的最大一组(>=3 件)记下来, main() 另渲一张 aside_view.png 交给 rubric 判官。
    # 零件托盘/样品陈列常是题目要求看得见的交付(q00398 rubric tray_side / tray_each_module), 4 个主视角
    # 只对准主体后它们不再入镜; 单独补一张, 主体照样拍得大, 托盘也能判。
    # 不设分量下限: 小托盘(sol-sc q00398 托盘分量只有主体 ~3%)同样是交付, 设 10% 下限会让它两头都看不清。
    # 分组用**全部**被挪出的台上物体(含薄底板/标签)重新单链聚簇: 同一陈列的模块彼此相距 >15 m 时,
    # 只靠实体件会裂成几簇, 只拍最大一簇会漏掉其余模块(gpt-6.1 q00398: 模块摆在一块薄的 library slab 上,
    # 实体件裂成 41.5/36/6 几簇, 旧版只拍到色板和路缘卡片, 直道/丁字/十字/弯道模块全漏)。薄底板把它们连成一组。
    # 组的分量只算实体件(Σ min(对角,15)), 须 >=3 个实体件, 取分量最大的一组。
    global ASIDE
    ASIDE = None
    dset = set(dropped)
    cand = [o for o in subj if o['name'] in dset and not _offstage(o)]
    if kept and len(cand) >= 3:
        CL = np.array([o['pts'].min(0) for o in cand], dtype=np.float64)
        CH = np.array([o['pts'].max(0) for o in cand], dtype=np.float64)
        cp = list(range(len(cand)))
        def _cf(i):
            while cp[i] != i:
                cp[i] = cp[cp[i]]; i = cp[i]
            return i
        for i0 in range(0, len(cand), 256):
            G = _gap(CL[i0:i0 + 256], CH[i0:i0 + 256], CL, CH)
            for i, j in zip(*np.nonzero(G <= thr)):
                ri, rj = _cf(i0 + int(i)), _cf(int(j))
                if ri != rj:
                    cp[ri] = rj
        cg = {}
        for i in range(len(cand)):
            cg.setdefault(_cf(i), []).append(i)
        csz = np.minimum(np.linalg.norm(CH - CL, axis=1), thr)
        csol = np.array([not _thin(o) for o in cand])
        groups = [ix for ix in cg.values() if int(csol[ix].sum()) >= 3]
        if groups:
            ag = max(groups, key=lambda ix: float((csz[ix] * csol[ix]).sum()))
            mem = [cand[i] for i in ag]
            ASIDE = {'names': [o['name'] for o in mem], 'pts': {o['name']: o['pts'] for o in mem},
                     'w': round(float((csz[ag] * csol[ag]).sum()), 1), 'w_main': round(float(sz[best].sum()), 1)}
    return (kept or subj), dropped


def _aabb_gap(a, b):
    lo = np.maximum(a['pts'].min(0), b['pts'].min(0)); hi = np.minimum(a['pts'].max(0), b['pts'].max(0))
    return float(np.linalg.norm(np.maximum(lo - hi, 0.0)))


def tighten(core):
    """在主簇内再剔除"远离主体 且 顶点占比极低"的陪衬件(色板/参考样品/标尺)。
       —— main_cluster 的 15m 绝对阈值是为"主体被摆到舞台外/埋到地下"的 case 留的余量,
          但它放过了摆在主体旁 2~4m 的小陪衬。典型: gpt56sol/q02978 的
          `Preview_Swatch_Rank_*`(配色样品板, 各 146 顶点 = 1.9%) 在 3.2m 外, 把取景盒
          从 0.6m 撑到 2.75m、光轴偏离主体 1.2m → 主体缩成画面角落一小团。
       —— 判据用**顶点加权质心的离散度**(RMS)作主体尺度: 陪衬顶点占比低, 对 RMS 影响小,
          故 RMS 稳定代表主体自身尺度。离质心 >3×RMS 且顶点 <5% 者判陪衬。
       —— 保护: 若一次剔掉的顶点超过 20%, 说明判据失准(可能是多部件分散主体), 整体回退。"""
    if len(core) < 2:
        return core, []
    W = np.array([float(o['nv']) for o in core])
    C = np.array([o['c'] for o in core], dtype=np.float64)
    wsum = float(W.sum()) or 1.0
    cen = (C * W[:, None]).sum(0) / wsum
    d = np.linalg.norm(C - cen, axis=1)
    rms = float(np.sqrt((W * d ** 2).sum() / wsum))
    if rms < 1e-6:
        return core, []
    kept, dropped, nv_drop = [], [], 0
    # 11-23: 同名前缀只差尾号的一圈远景件(ernie-flash q01167 的 Distant_Tree_01..26: 围在主体外 45~60 m, 合计 16% 顶点)
    # 自己把 RMS 撑大, 逐件判据放过它们。按组判: 去掉这组后的主体 RMS, 组内**每一件**都在 2.5×RMS 以外才整组剔出取景。
    # 围栏/围墙这类贴着主体边界的一圈总有件落在阈值内, 不受影响。
    grp = {}
    for i, o in enumerate(core):
        grp.setdefault(re.sub(r'([_.\-]?\d+)+$', '', o['name']), []).append(i)
    gdrop = set()
    for k, ix in grp.items():
        if len(ix) < 5 or len(ix) == len(core):
            continue
        m = np.ones(len(core), bool); m[ix] = False
        wr = float(W[m].sum()) or 1.0
        cr = (C[m] * W[m][:, None]).sum(0) / wr
        rr = float(np.sqrt((W[m] * np.linalg.norm(C[m] - cr, axis=1) ** 2).sum() / wr))
        if W[ix].sum() < 0.20 * wsum and rr > 1e-6 and np.linalg.norm(C[ix] - cr, axis=1).min() > 2.5 * rr:
            # 还要"孤立": 每一件与组外任何物体的包围盒间隙都 >0.3×RMS。车轮贴着车身、墙板贴着地板, 不算远景。
            gap = min(_aabb_gap(core[i], core[j]) for i in ix for j in range(len(core)) if m[j])
            print("FRAMING_RING%s %s n=%d nv=%d min_d=%.1f rms_rest=%.1f gap=%.2f" % ('' if gap > 0.3 * rr else '_KEEP',
                  k[:24], len(ix), W[ix].sum(), np.linalg.norm(C[ix] - cr, axis=1).min(), rr, gap))
            if gap > 0.3 * rr:
                gdrop |= set(ix)
    for i, (o, dd) in enumerate(zip(core, d)):
        if i in gdrop or (dd > 3.0 * rms and o['nv'] < 0.05 * wsum):
            dropped.append(o['name']); nv_drop += o['nv']
        else:
            kept.append(o)
    if not kept or nv_drop > 0.20 * wsum:
        return core, []
    return kept, dropped

def scene_bbox():
    """隐藏布景 + 丢弃远离主簇的离群物体 + 剔除低占比陪衬件，再对主体顶点做 2/98 分位包围盒。
       返回 center, radius, hide_names, dropped_names, Pcore(主体世界点云, 供逐视角投影取景)。"""
    objs = _collect()
    ovl = overlay_names()
    if ovl and any(o['name'] not in ovl for o in objs):
        print("FRAMING_OVERLAY n=%d %s" % (len(ovl), sorted("%s:%s" % (v, k[:24]) for k, v in ovl.items())[:12]))
        objs = [o for o in objs if o['name'] not in ovl]
    else:
        ovl = {}
    if not objs:
        return Vector((0, 0, 0)), 1.0, set(), [], np.zeros((1, 3))
    med = ref_scale(objs)
    hide, plane_big = classify_env(objs, med)
    hide = set(hide) | set(ovl)
    # V3.1.7(11-23): 巨型细长条(第二维 <10%、最薄维 <5% 最长维: 轨道/道床/踢脚线/桁架弦杆/远景山脊线/锯缝线)
    # 不是平面, classify_env 抓不到, 却把取景撑到主体的数倍(astra q02010 95m 道床、q03783 36m 锯缝线、
    # q02153 1.6km 远景城市带)。对角 >2× 其余主体稠密范围的才剔出取景(照常渲染); 主体本身是条带时由下面的整簇回退兜住。
    strip_pb = set()
    def _is_strip(o):
        return o['mid'] < 0.1 and o['flat'] < 0.05 and o['diag'] > 6 * med
    free = [o for o in objs if o['name'] not in hide and o['name'] not in plane_big]
    strips = [{'name': o['name'], 'diag': o['diag'], 'members': [o['name']]} for o in free if _is_strip(o)]
    # 11-23: 同名前缀、只差尾号的一串小件(Road_South_Seg_01..25 / Sidewalk_East_00..79)合起来是一条 150 m 的路,
    # 每件只有 2 m, 单件判据抓不到(ernie-flash q01167 取景半径 111 m)。按组合并包围盒, 组整体是细长条时同样剔出取景(照常渲染)。
    sn0 = {s['name'] for s in strips}
    grp = {}
    for o in free:
        if o['name'] not in sn0:
            grp.setdefault(re.sub(r'([_.\-]?\d+)+$', '', o['name']), []).append(o)
    for k, ms in grp.items():
        if len(ms) < 5:
            continue
        B = np.vstack([np.vstack([m['pts'].min(0), m['pts'].max(0)]) for m in ms])
        dims = B.max(0) - B.min(0)
        mx = float(dims.max()) or 1e-6
        ds = np.sort(dims)[::-1]
        g = {'diag': float(np.linalg.norm(dims)), 'flat': float(dims.min()) / mx, 'mid': float(ds[1]) / mx}
        if _is_strip(g) and max(m['diag'] for m in ms) < 0.25 * g['diag']:
            strips.append({'name': k + '*%d' % len(ms), 'diag': g['diag'], 'members': [m['name'] for m in ms]})
    if strips:
        # 参照尺度取两种口径的较小者: 只扣单件条带(原规则口径, 改前能抓到的仍能抓到) / 再扣掉组条带成员
        # (一条路的几十段本身会把"其余主体"的稠密范围撑大, ernie-flash q01167 84.8 m vs 55.4 m)
        sn_all = {n for s in strips for n in s['members']}
        refs = [dense_diag(r) for r in ([o for o in free if o['name'] not in sn0],
                                        [o for o in free if o['name'] not in sn_all]) if r]
        ref0, ref1 = (refs + [0, 0])[:2] if len(refs) == 2 else (refs[0] if refs else 0, 0)
        ref = min(refs) if refs else None
        far = [s for s in strips if ref is not None and s['diag'] > 2.0 * ref]
        if far:
            print("FRAMING_STRIP ref=%.1f/%.1f n=%d %s" % (ref0 or 0, ref1 or 0, len(far), [s['name'][:24] for s in far[:8]]))
            strip_pb = {n for s in far for n in s['members']}
            plane_big |= strip_pb
    # 12-01: 巨大背景天体(见 GIANT_NAME): 立体(非平面, 平面已由 plane_big 处理)、不罩住其余物体、
    # 对角 > GIANT_RATIO x 其余物体稠密范围、其余物体仍有 >=3 件且 >=30% 顶点 -> 剔出取景(照常渲染), 并触发场景相机图。
    global GIANT
    GIANT = set()
    free = [o for o in objs if o['name'] not in hide and o['name'] not in plane_big]
    _tnv = sum(o['nv'] for o in objs) or 1
    for o in sorted(free, key=lambda o: -o['diag'])[:3]:
        if not GIANT_NAME.search(_norm_name(o['name'])) or o['flat'] < 0.1 or o['mid'] < 0.3:
            continue
        rest = [r for r in free if r is not o and r['name'] not in GIANT]
        if len(rest) < 3 or sum(r['nv'] for r in rest) < 0.3 * _tnv:
            continue
        lo, hi = o['pts'].min(0), o['pts'].max(0)
        rnv = sum(r['nv'] for r in rest) or 1
        if sum(r['nv'] for r in rest if np.all(r['c'] > lo) and np.all(r['c'] < hi)) >= 0.9 * rnv:
            continue   # 罩住其余物体的是天穹/房间壳, 交给 classify_env
        ref = dense_diag(rest)
        if ref > 1e-4 and o['diag'] > GIANT_RATIO * ref:
            print("FRAMING_GIANT %s diag=%.1f rest_dense=%.1f nv=%.0f%%" % (o['name'][:28], o['diag'], ref, 100.0 * o['nv'] / _tnv))
            GIANT.add(o['name'])
    plane_big |= GIANT
    # 取景候选 = 去掉布景后的所有渲染物体(**保留大平面**, 它可能就是主体如草地/地形)
    cand = [o for o in objs if o['name'] not in hide] or objs
    cand, dropped = main_cluster(cand, plane_big, stage_level(objs, plane_big - strip_pb))
    # 核心包围盒: 从主簇剔除大平面(地板/地台)以免撑爆取景; 但若剔除后主体顶点所剩无几
    # (<15%, 说明大平面本身就是主体, 如草地/地形), 则退回用整簇, 保证主体完整入框。
    core = [o for o in cand if o['name'] not in plane_big]
    nv_core = sum(o['nv'] for o in core)
    nv_cand = sum(o['nv'] for o in cand) or 1
    # 例外: 吃掉绝大多数顶点的大平面若是"死平"的底座(flat<0.02: 沙盘底/展台/地台, 草地和地形总有起伏),
    # 上面又摆着 ≥2 个独立物体, 则物体才是主体(q05402 14m 沙盘上 0.3m 的玩具), 不退回整簇。
    heavy = [o for o in cand if o['name'] in plane_big and o['nv'] > 0.05 * nv_cand]
    base_only = len(core) >= 2 and bool(heavy) and all(o['flat'] < 0.02 for o in heavy)
    if not core or (nv_core < 0.15 * nv_cand and not base_only):
        core = cand
        # 大平面本身就是主体(草地/地形)时整簇回退, 但簇里常还混着一块远比主体大、顶点却稀疏的
        # 地台/地面(q00588: 1000m 圆盘 2 万顶点 vs 17m 草丛 230 万实例点)。把它算进取景盒,
        # 主体在画面里缩成一个像素点。判据: 对角 >10× 簇内顶点最密物体、且顶点 <5% 的平面, 视为布景剔除。
        if len(core) > 1:
            dens = max(core, key=lambda o: o['nv'])
            nv_all = sum(o['nv'] for o in core) or 1
            keep = [o for o in core
                    if not (o['name'] in plane_big and o is not dens
                            and ((o['diag'] > 10 * dens['diag'] and o['nv'] < 0.05 * nv_all)
                                 or (o['flat'] < 0.01 and o['diag'] > 2 * dens['diag'] and o['nv'] < 0.05 * nv_all)))]
            if keep:
                core = keep
    # V3.1.6: 主体本身被判成"大平面"(gpt-6-astra q00542: 体育场座椅 1.7 万顶点、草皮、看台都是大平面),
    # 取景只剩四周漂浮的文字牌, 体育场缩在画面一角。某个非巨型大平面的顶点数 ≥ 取景内最多顶点物体的 3 倍,
    # 且尺寸不超过当前取景对角 1.5 倍 -> 它就是主体: 取景改为 它 + 尺寸相近的大平面 + 落在它占地范围内的物体。
    if core and cand is not core:
        _cd = float(np.linalg.norm(np.vstack([o['pts'] for o in core]).ptp(0)))
        _mx = max(o['nv'] for o in core)
        # 须是有厚度的立体件(座椅阵列 flat≈0.07); 死平的地板/纸片层/草皮/地形/说明板不算
        _pb = [o for o in cand if o['name'] in plane_big and o['nv'] >= 3 * _mx and o['diag'] <= 1.5 * _cd and o['flat'] >= 0.05]
        if _pb:
            S = max(_pb, key=lambda o: o['nv'])
            slo, shi = S['pts'].min(0), S['pts'].max(0)
            ext = shi - slo
            def _inside(o):
                c_ = o['c']
                return bool(np.all(c_[:2] > slo[:2] - 0.15 * ext[:2]) and np.all(c_[:2] < shi[:2] + 0.15 * ext[:2])
                            and c_[2] < shi[2] + 0.3 * S['diag'])
            new = [o for o in cand if (o['name'] in plane_big and o['diag'] <= 1.2 * S['diag'] and _inside(o)) or
                   (o['name'] not in plane_big and _inside(o))]
            out_ = [o['name'] for o in core if o not in new]
            # 只挪走少量件(大批挪走说明 S 选错了); 一件都不挪说明没有漂浮件撑大取景, 不必改(gpt-6-astra q00810 地形)
            if 1 <= len(out_) <= 0.1 * len(core):
                print("FRAMING_PBSUBJ %s nv=%d flat=%.3f (core max %d) -> core %d objs, %d moved out" % (
                    S['name'][:28], S['nv'], S['flat'], _mx, len(new), len(out_)))
                dropped = list(dropped) + out_
                core = new
    core, chaff = tighten(core)
    dropped = list(dropped) + chaff
    # V3.1.6: 终态帧里个别部件被模拟炸飞/拉长(glm q00081 的珠链对角 66 m, 人物 1.7 m), 质心仍落在主体附近所以
    # main_cluster/tighten 都放过它, 整个取景被撑到 80 m, 人物缩成一个点。对角 >10× 最密部件且顶点数不及它一半的
    # 非大平面物体, 只保留落在最密部件 6 倍对角半径内的点; 剩余不足 20% 则整件剔出取景。
    trimmed = set()
    sheet_out = set()     # 当作布景薄板剔出取景的物体: 和大平面一样进 CUT_POOL, 供剖切/房间判定(见下)
    if len(core) >= 2:
        dens = max(core, key=lambda o: o['nv'])
        small = [o for o in core if o['diag'] <= 10 * dens['diag']]
        if small and dens['diag'] > 1e-3:
            mref = np.median(np.vstack([o['pts'] for o in small]), axis=0)
            lim, newcore, p_drop, p_trim, p_sheet = 6.0 * dens['diag'], [], [], set(), set()
            for o in core:
                if o['flat'] < 0.02 and o['diag'] > 5 * dens['diag'] and o['nv'] < 0.05 * sum(q['nv'] for q in core):
                    print("FRAMING_TRIM %s thin-sheet diag=%.1f (dens %.1f)" % (o['name'][:28], o['diag'], dens['diag']))
                    p_drop.append(o['name'])   # 顶棚带/天幕片之类的大薄板: 不参与取景(超市 q00441 的 22 m Ceiling_Band)
                    p_trim.add(o['name'])
                    p_sheet.add(o['name'])
                    continue
                if o['diag'] > 10 * dens['diag'] and o['name'] not in plane_big and o['nv'] < 0.5 * dens['nv']:
                    ok = np.linalg.norm(o['pts'] - mref, axis=1) <= lim
                    print("FRAMING_TRIM %s diag=%.1f keep=%.0f%%" % (o['name'][:28], o['diag'], 100.0 * ok.mean()))
                    if ok.mean() < 0.2:
                        p_drop.append(o['name'])
                        p_trim.add(o['name'])
                        continue
                    o = dict(o, pts=o['pts'][ok])
                    p_trim.add(o['name'])
                newcore.append(o)
            # 只剔个别离群件(≤3 件且 ≤ 核心物体数的 15%); 成片地散布的地标/标注牌不是"炸飞", 此时"最密部件"选错了参照, 整套作废
            if len(p_trim) <= 3 and len(p_trim) <= 0.15 * len(core):
                core = newcore or core
                dropped.extend(p_drop)
                trimmed |= p_trim
                sheet_out |= p_sheet
            elif p_trim:
                print("FRAMING_TRIM_ABORT %d objects flagged of %d (dens=%s) -> trim cancelled" % (len(p_trim), len(core), dens['name'][:28]))
    # V3.1.6: 留在取景里的超大地面片(glm q00338 的 Ground: 311m、4 个顶点, 没被判成大平面): 死平、顶点 <1%,
    # 对角 > 其余主体包围盒对角 2.5 倍 -> 剔出取景(照常渲染), 否则 80m 的路在画面里只剩一小块
    if len(core) >= 3:
        _tot = sum(o['nv'] for o in core) or 1
        for o in sorted(core, key=lambda o: -o['diag'])[:2]:
            rest = [q for q in core if q is not o]
            R = np.vstack([q['pts'] for q in rest])
            rd = float(np.linalg.norm(R.max(0) - R.min(0)))
            if o['flat'] < 0.01 and o['nv'] < 0.01 * _tot and o['diag'] > 2.5 * rd:
                print("FRAMING_TRIM %s ground-sheet diag=%.1f (rest %.1f)" % (o['name'][:28], o['diag'], rd))
                core = rest
                dropped = list(dropped) + [o['name']]
                trimmed.add(o['name'])
                sheet_out.add(o['name'])
                break
    def _fit(core):
        P = np.vstack([o['pts'] for o in core])
        lo = np.percentile(P, PCTL, axis=0)
        hi = np.percentile(P, 100 - PCTL, axis=0)
        return P, (lo + hi) * 0.5, max(float(np.linalg.norm(hi - lo) * 0.5), 1e-4)
    P, cen, radius = _fit(core)
    if os.environ.get('B3_DBG'):
        cn0 = {o['name'] for o in core}
        for o in sorted(objs, key=lambda o: -o['diag'])[:12]:
            print("DBG", o['name'][:28], "diag=%.2f nv=%d flat=%.3f mid=%.2f" % (o['diag'], o['nv'], o['flat'], o['mid']),
                  "core" if o['name'] in cn0 else "-", "PB" if o['name'] in plane_big else "", "HIDE" if o['name'] in hide else "")
        print("DBG med=%.3f dense=%.3f radius=%.3f ncore=%d nobj=%d" % (med, dense_diag(objs), radius, len(core), len(objs)))
        for o in sorted(objs, key=lambda o: -o['nv'])[:8]:
            print("DBGNV", o['name'][:28], "nv=%d diag=%.1f" % (o['nv'], o['diag']), "core" if o['name'] in cn0 else "-", "PB" if o['name'] in plane_big else "")
        print("DBGNV nv_core=%d nv_all=%d" % (sum(o['nv'] for o in core), sum(o['nv'] for o in objs)))
    # 相机落点自检: 被剔出取景(main_cluster/tighten 当陪衬丢掉)却仍要渲染的**非大平面**物体, 若体积足以让
    # 相机落进它的包围盒内部(q06474: 43m 厚的 Z_Buildings 被当陪衬丢掉, 取景收紧到 12m 后相机埋进楼群 → 全黑),
    # 说明它其实是主体所在场景的一部分, 把它并回取景。大平面(地板/地形)相机总在其上方, 不查。
    cam_d = radius * (1.25 * 50.0 / 18.0 + 1.0) * 1.3
    el = math.radians(ELEV_DEG)
    ring = np.array([[math.cos(el) * math.cos(a), math.cos(el) * math.sin(a), math.sin(el)]
                     for a in np.linspace(0, 2 * math.pi, 16, endpoint=False)])
    for _ in range(3):
        names = {o['name'] for o in core}
        camp = cen + cam_d * ring
        back = [o for o in objs if o['name'] not in names and o['name'] not in hide and o['name'] not in trimmed
                and o['name'] not in plane_big
                and any(np.all(camp[i] > o['pts'].min(0)) and np.all(camp[i] < o['pts'].max(0))
                        for i in range(len(camp)))]
        if not back:
            break
        core = core + back
        dropped = [d for d in dropped if d not in {o['name'] for o in back}]
        P, cen, radius = _fit(core)
        cam_d = radius * (1.25 * 50.0 / 18.0 + 1.0) * 1.3
    center = Vector(cen)
    global CUT_POOL
    cn = {o['name'] for o in core}
    CUT_POOL = [{'name': o['name'], 'lo': o['pts'].min(0), 'hi': o['pts'].max(0), 'flat': o['flat'], 'pool': True}
                for o in objs if (o['name'] in plane_big or o['name'] in sheet_out) and o['name'] not in cn]
    # V3.1.5: 留在取景里的薄板(墙段/天花板, 常因尺寸不够大没被当布景): 仅在 cut_plan 判定为房间后才参与剖切
    global CORE_SHEETS
    CORE_SHEETS = [{'name': o['name'], 'lo': o['pts'].min(0), 'hi': o['pts'].max(0), 'flat': o['flat'], 'pool': False}
                   for o in objs if o['name'] in cn and o['flat'] < 0.12 and o['name'] not in hide]
    # V3.1.6: 被当陪衬剔出取景的细长/薄件(门框、踢脚线、窗框、门楣): 本身不是墙, 但贴在墙上,
    # 墙被剖掉的视角它们会留下来挡住主体(grok q00686 的 DoorJamb 立柱)。view_occluders 里随所贴的墙一起隐藏。
    global ATTACH
    dn = set(dropped)
    ATTACH = [{'name': o['name'], 'lo': o['pts'].min(0), 'hi': o['pts'].max(0)}
              for o in objs if o['name'] in dn and o['name'] not in hide and o['name'] not in plane_big
              and (o['flat'] < 0.12 or float((o['pts'].max(0) - o['pts'].min(0)).min()) <= 0.15)]
    # V3.1.6: 取景内的"多面墙合一"厚壳(opus q00068 的 Walls_Concrete/Corridor_Shell: 一个网格包住整个房间),
    # 无法按物体隐藏; 它们罩住 ≥4 个别的物体时, 渲染阶段把近裁剪面推到内部物体最近点(同池内厚壳的做法)。
    global CORE_SHELLS, SHELL_INNER
    CORE_SHELLS, SHELL_INNER = [], None
    try:
        if len(core) >= 5:
            allp = np.vstack([o['pts'] for o in core])
            elo, ehi = allp.min(0), allp.max(0)
            ee = ehi - elo
            cand_sh = []
            inner_names = set()
            cmm = [(q['pts'].min(0), q['pts'].max(0)) for q in core]
            for o in core:
                olo, ohi = o['pts'].min(0), o['pts'].max(0)
                e = ohi - olo
                if not (e[0] > 1e-6 and e[1] > 1e-6):
                    continue
                # 局部核心范围: 只算中心落在候选外扩 50% 内的物体(场外停放的道具/远处背景不应撑大范围)
                near = [(a, b) for a, b in cmm if np.all((a + b) * 0.5 > olo - 0.5 * e) and np.all((a + b) * 0.5 < ohi + 0.5 * e)]
                if not near:   # 零厚度候选(e[2]==0)的中心不满足严格不等式 -> near 为空, 不是厚壳, 跳过
                    continue
                ee = np.max([b for _, b in near], axis=0) - np.min([a for a, _ in near], axis=0)
                if not np.all(e >= 0.6 * ee):
                    continue
                inner = [q for q in core if q is not o and
                         np.all((q['pts'].min(0) + q['pts'].max(0)) * 0.5 > olo + 0.05 * e) and
                         np.all((q['pts'].min(0) + q['pts'].max(0)) * 0.5 < ohi - 0.05 * e)]
                if len(inner) < 4:
                    continue
                # 中空判定: 墙高中段(20~80%)、水平中央 50% 区域内几乎没有壳的顶点
                pp = o['pts']
                mid = (pp[:, 2] > olo[2] + 0.2 * e[2]) & (pp[:, 2] < ohi[2] - 0.2 * e[2])
                cen = (np.abs(pp[:, 0] - (olo[0] + ohi[0]) / 2) < 0.25 * e[0]) & \
                      (np.abs(pp[:, 1] - (olo[1] + ohi[1]) / 2) < 0.25 * e[1])
                if mid.sum() == 0 or (mid & cen).sum() > 0.1 * mid.sum():
                    continue
                cand_sh.append(o)
                inner_names |= {q['name'] for q in inner}
            if cand_sh:
                nm = {o['name'] for o in cand_sh}
                # 近裁剪面只对齐"罩在壳里的物体"(场外停放的道具离相机更近时不应让壳留在画面里)
                rest = [o for o in core if o['name'] in inner_names and o['name'] not in nm]
                if rest:
                    SHELL_INNER = np.vstack([o['pts'] for o in rest])
                    CORE_SHELLS = [{'name': o['name'], 'lo': o['pts'].min(0), 'hi': o['pts'].max(0)} for o in cand_sh]
    except Exception as ex:
        print("FRAMING_SHELL_ERR", ex)
        CORE_SHELLS, SHELL_INNER = [], None
    global CORE_DENSE
    try:
        _dn = max(core, key=lambda o: o['nv'])
        _de = _dn['pts'].max(0) - _dn['pts'].min(0)
        CORE_DENSE = (float(_de[2]) / max(float(max(_de[0], _de[1])), 1e-6), float(max(_de[0], _de[1])))
    except Exception:
        CORE_DENSE = None
    return center, radius, hide, dropped, P

CUT_POOL = []   # 被排除出取景、但仍渲染的大平面/容器壳(AABB), 供渲染阶段剖切遮挡物使用
SHELL_SAFE_MODS = {'BEVEL', 'WEIGHTED_NORMAL', 'EDGE_SPLIT', 'TRIANGULATE'}
POOL_SHELLS = set()   # CUT_POOL 里按面剖切(cut_shell_view)的多面墙厚壳, 见 main
CORE_SHEETS = []
ATTACH = []
ATTACH_GAP = 0.25   # 附属件与被剖墙 AABB 的最大间隙(米)
CORE_SHELLS = []
SHELL_INNER = None
ROOM = False
ROOM_STRICT = False     # 仅"墙围合"判定为房间(不含 CORE_SHELLS 厚壳): 室内相机视角只在这种场景启用
ROOM_CEIL = False       # 有天花板盖住主体(厚壳房间/商超也算)
CORE_DENSE = None       # (高/宽, 水平尺寸) of 取景内顶点最多的部件, 扁平场景抬俯角时用
INT_BEST = None         # 室内机位搜索选出的最佳 (pos, tgt), int_view.png 复用
INT_NARROW = False      # 2026-11-23: 相机在围合体里的狭长空间(车厢/隧道), 特写门槛按短边算
ASIDE = None            # 11-24: main_cluster 挪出取景的最大一组(托盘/陈列), 见 render_aside

def cut_plan(P):
    """剖切方案(室内/展厅/影棚类场景): 相机在房间外面拍, 天花板、朝向相机的墙会把主体整个挡住或框成一个盒子
       (q00234/q01941/q03519/q06458… 一屋子家具只看到墙外皮)。只处理**已被排除出取景**的大平面/容器壳, 不碰主体:
       · 房间判定: 被排除的竖直薄墙(高度 ≥ 主体高度一半、长度 ≥ 主体水平尺寸一半)分布在主体的 ≥3 个方位
         (±x/±y), 或在 x、y 两个轴上各有墙(转角布景, V3.1.5)才算\"房间\"。载具的仪表盘/面板这类
         **主体自带的薄件**也会被排除出取景, 但凑不出围合, 不会被误剖(gpt56sol/gpt6sol q01690 就是反例)。
       · 天花板 = 最薄轴为 Z 的薄板, 底面不低于主体顶点 95 分位、与主体 XY 范围重叠且盖住占地一半以上
         → 房间内所有视角隐藏(V3.1.5 前要求底面不低于主体最高点);
       · 逐视角: 相机一侧的墙全部隐藏; 把主体罩在里面的厚壳(多面墙合一的网格)无法按物体隐藏,
         改把相机近裁剪面推到主体最近点之前(见 main)。
       返回 (ceilings 名字集合, 主体包围盒, 可剖墙名字集合)。"""
    lo, hi = P.min(0), P.max(0)
    c = (lo + hi) * 0.5
    span = float(max(hi[0] - lo[0], hi[1] - lo[1]))
    H = float(hi[2] - lo[2])
    # V3.1.5: 墙按"方位"累计长度: 一面墙常被拆成门洞/窗洞两侧的几段, 单段都不到主体尺寸一半。
    # 单段需 高度 ≥ 主体一半、长度 ≥ 主体 15%; 同一方位(±x/±y)的各段长度之和 ≥ 主体一半, 该方位才算一面墙。
    # V3.1.6: 单段高度门槛 0.5H -> 0.2H(上下叠放的墙段: 下半墙+上半墙/门楣, 单段都不到一半高)
    side_len, cand = {}, []
    for o in list(CUT_POOL) + list(CORE_SHEETS):
        ext = o['hi'] - o['lo']
        if o['flat'] < 0.12 and int(np.argmin(ext)) != 2 and ext[2] >= 0.2 * H \
                and float(max(ext[0], ext[1])) >= 0.15 * span:
            off = (o['lo'] + o['hi']) * 0.5 - c
            k = 0 if abs(off[0]) >= abs(off[1]) else 1
            cand.append((o, k, off[k] > 0, off[k]))
            side_len[(k, off[k] > 0)] = side_len.get((k, off[k] > 0), 0.0) + float(max(ext[0], ext[1]))
    # 房间判定仍要求该方位至少有一块被排除出取景的大板(保守, 防止主体自带薄件误判);
    # 判定为房间后, 选墙用 sectors_all: 取景内的零厚度墙(Wall_Back/Wall_Front)也一并剖(V3.1.6)
    sectors_all = {s for s, L in side_len.items() if L >= 0.5 * span}
    sectors = {s for s in sectors_all if any(
        o['pool'] for o, kk, sg, _ in cand if (kk, sg) == s)}
    # 天花板 = 薄板(最薄轴 Z), 底面不低于主体顶点 95 分位(吊灯/管道/梁凸出一点不影响), 盖住主体占地一半以上
    zt = float(np.percentile(P[:, 2], 95))
    area = max(float((hi[0] - lo[0]) * (hi[1] - lo[1])), 1e-9)
    ceil = set()
    for o in list(CUT_POOL) + list(CORE_SHEETS):
        ext = o['hi'] - o['lo']
        if o['flat'] < 0.12 and int(np.argmin(ext)) == 2 and o['lo'][2] >= zt - 1e-3 \
                and np.all(o['lo'][:2] < hi[:2]) and np.all(o['hi'][:2] > lo[:2]):
            ov = np.minimum(o['hi'][:2], hi[:2]) - np.maximum(o['lo'][:2], lo[:2])
            if float(ov[0] * ov[1]) >= 0.5 * area:
                ceil.add(o['name'])
    # V3.1.6: 拼块吊顶(opus q00441 Ceiling_Panel_01..N, 单块都盖不到一半占地): 被排除出取景的水平薄板,
    # 底面不低于主体 95 分位, 与主体占地的重叠面积之和 ≥ 一半, 且至少 4 块 -> 也算天花板
    if not ceil:
        pcs, tot = [], 0.0
        for o in list(CUT_POOL) + list(CORE_SHEETS):
            ext = o['hi'] - o['lo']
            if o['flat'] < 0.12 and int(np.argmin(ext)) == 2 and o['lo'][2] >= zt - 1e-3 \
                    and np.all(o['lo'][:2] < hi[:2]) and np.all(o['hi'][:2] > lo[:2]):
                ov = np.minimum(o['hi'][:2], hi[:2]) - np.maximum(o['lo'][:2], lo[:2])
                pcs.append(o['name'])
                tot += float(ov[0] * ov[1])
        if len(pcs) >= 4 and tot >= 0.5 * area:
            ceil = set(pcs)
            print("FRAMING_CEIL_TILES n=%d cover=%.2f" % (len(pcs), tot / area))
    # 房间 = 墙在 ≥3 个方位, 或 x、y 两轴各有墙(转角布景), 或 ≥2 个方位有墙且有天花板,
    # 或(V3.1.6)一面墙 + 天花板、且是房间尺度(开放一侧的店面/布景)
    # 一面墙的规则只认被排除出取景的天花板(主体自带的顶部饰条, 如 gemini q00441 冷柜顶上的 Fascia_WarmOak, 不算)
    pool_names = {o['name'] for o in CUT_POOL}
    ceil_pool = bool(ceil) and all(n in pool_names for n in ceil)
    room = len(sectors) >= 3 or {k for k, _ in sectors} == {0, 1} or (len(sectors) >= 2 and bool(ceil)) \
        or (len(sectors) >= 1 and ceil_pool and 3.5 <= span <= 15.0)
    print("FRAMING_ROOMRULE sectors=%s all=%s ceil=%d ceil_pool=%s span=%.1f room=%s" % (sorted(sectors), sorted(sectors_all), len(ceil), ceil_pool, span, room))
    global ROOM, ROOM_STRICT, ROOM_CEIL
    ROOM = bool(room or CORE_SHELLS)      # 室内视角(int_view.png)只在房间类场景渲
    ROOM_STRICT = bool(room)
    ROOM_CEIL = bool(ceil)
    if not room:
        # V3.1.6: 单面背景墙(摄影棚/庭院的一整面墙): 被排除出取景的大竖板, 长度 ≥ 主体一半、
        # 在薄轴方向完全落在主体包围盒之外 -> 相机在它那一侧时隐藏(q00686 相机正对背景墙)。主体自带面板在包围盒内, 不会命中。
        # 容差 2% 主体跨度: 主体贴墙摆放时(gemini q00441 冷柜背板 y=-0.45000002, 墙 y=-0.45)墙面正好落在包围盒边界上,
        # 严格不等式差一个浮点误差就判成"在盒内", 背面两个视角拍到的全是墙背。
        back, tb = set(), 0.02 * span
        for o in CUT_POOL:
            ext = o['hi'] - o['lo']
            t = int(np.argmin(ext[:2]))
            if o['flat'] < 0.12 and int(np.argmin(ext)) != 2 and ext[2] >= 0.2 * H \
                    and float(max(ext[0], ext[1])) >= 0.5 * span \
                    and (o['lo'][t] >= hi[t] - tb or o['hi'][t] <= lo[t] + tb):
                back.add(o['name'])
        # 2026-11-23: 非房间但有大顶棚(站台/机库/展馆屋面, astra q02010 列车被 164m 车站屋顶整个盖住):
        # 被排除出取景的天花板, 且每块水平尺寸都 ≥ 1.2×主体跨度(明显是罩在主体外的建筑, 不是车棚这类主体自带顶),
        # 所有视角隐藏。
        if ceil_pool:
            byname = {o['name']: o for o in CUT_POOL}
            if all(float(max((byname[n]['hi'] - byname[n]['lo'])[:2])) >= 1.2 * span for n in ceil):
                print("FRAMING_ROOF", sorted(ceil))
                return ceil, (lo, hi), back
        return set(), (lo, hi), back
    walls = set()
    for o, k, sg, offk in cand:
        if (k, sg) not in sectors_all:
            continue
        # 主体内部的隔断(靠近中心)不剖, 只剖贴近外沿的墙
        if o['pool'] or abs(offk) >= 0.3 * 0.5 * float(hi[k] - lo[k]):
            walls.add(o['name'])
    return ceil, (lo, hi), walls

def view_occluders(cam_pos, target, box, ceil, walls_ok, c, hdir):
    """该视角下的遮挡物: (需隐藏的竖直薄墙名字列表, 是否有罩住主体的厚壳)。
       竖直薄墙: 位于相机一侧(墙中心相对主体中心在相机水平方向 hdir 上的投影 >0)的全部墙都剖掉 ——
       相机斜向 45° 时近侧有两面墙, 只剖\"连线穿过\"的那一面会留下另一面把画面挡一半。"""
    lo, hi = box
    d = target - cam_pos
    def hit(a, b):
        t0, t1 = 0.0, 1.0
        for k in range(3):
            if abs(d[k]) < 1e-9:
                if cam_pos[k] < a[k] or cam_pos[k] > b[k]:
                    return False
            else:
                ta, tb = (a[k] - cam_pos[k]) / d[k], (b[k] - cam_pos[k]) / d[k]
                t0, t1 = max(t0, min(ta, tb)), min(t1, max(ta, tb))
                if t0 > t1:
                    return False
        return True
    walls, shell = [], False
    for o in list(CUT_POOL) + list(CORE_SHEETS):
        if o['name'] in ceil:
            continue
        ext = o['hi'] - o['lo']
        if o['flat'] < 0.12:
            if o['name'] in walls_ok:
                wc = (o['lo'] + o['hi']) * 0.5
                if float(np.dot(wc[:2] - c[:2], hdir)) > 0.0:
                    walls.append(o['name'])
        elif o['name'] not in POOL_SHELLS and hit(o['lo'], o['hi']):   # 已按面剖的布景厚壳不再推近裁剪面
            inside = bool(np.all(o['lo'][:2] < lo[:2]) and np.all(o['hi'][:2] > hi[:2]))
            outside = not bool(np.all(cam_pos > o['lo']) and np.all(cam_pos < o['hi']))
            if inside and outside:
                shell = True
    # V3.1.6: 贴在被剖墙上的附属薄件(门框/踢脚线/窗框)随墙隐藏
    if walls and ATTACH:
        wb = [(o['lo'] - ATTACH_GAP, o['hi'] + ATTACH_GAP) for o in list(CUT_POOL) + list(CORE_SHEETS)
              if o['name'] in walls]
        for a in ATTACH:
            if a['name'] not in walls and any(bool(np.all(a['lo'] <= bh) and np.all(a['hi'] >= bl)) for bl, bh in wb):
                walls.append(a['name'])
    for o in CORE_SHELLS:
        # V3.1.6: 取景内的厚壳(整个房间一个网格): 光线穿过它且相机在壳外 -> 近裁剪面推到内部物体最近点
        if hit(o['lo'], o['hi']) and not bool(np.all(cam_pos > o['lo']) and np.all(cam_pos < o['hi'])):
            shell = shell or 'core'
    return walls, shell

def _pure_volume(ob):
    """材质只接 Volume 不接 Surface 的物体 = 体积雾/大气盒(q06474 Z_Fog 92m 雾盒)。
       取景收紧到主体后相机会落进雾盒内部, Cycles 里整帧被体积吞成纯黑(空帧)。"""
    for slot in ob.material_slots:
        m = slot.material
        if not m or not m.use_nodes or not m.node_tree:
            continue
        for n in m.node_tree.nodes:
            if n.type == 'OUTPUT_MATERIAL' and n.is_active_output:
                if n.inputs['Volume'].is_linked and not n.inputs['Surface'].is_linked:
                    return True
    return False

def volume_hide(radius):
    """比取景主体(直径 2*radius)大 1.5 倍以上的纯体积物体: 相机会处在其内部, 隐藏出渲染。"""
    out = set()
    for ob in bpy.context.scene.objects:
        if ob.type != 'MESH' or not ob.visible_get() or not _pure_volume(ob):
            continue
        cs = np.array([ob.matrix_world @ Vector(c) for c in ob.bound_box])
        if float(np.linalg.norm(cs.max(0) - cs.min(0))) > 3.0 * radius:
            out.add(ob.name)
    return out

def make_camera(center, radius):
    cam_data = bpy.data.cameras.new("EVAL_CAM")
    cam_data.lens = 50
    cam = bpy.data.objects.new("EVAL_CAM", cam_data)
    bpy.context.scene.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    # 相机到中心的距离：让半径填充约 0.8 视野
    fov = 2 * math.atan(cam_data.sensor_width / (2 * cam_data.lens))
    dist = radius / math.tan(fov / 2) * 1.25 + radius
    return cam, dist

def point_at(obj, target):
    d = (obj.location - target)
    obj.rotation_euler = d.to_track_quat('Z', 'Y').to_euler()

def _cam_project(cam, P, lens, sensor):
    """把世界点 P 投到相机 NDC(u,v)，u/v ∈ [-1,1] 对应画幅边缘(方形画幅)。
       只返回相机前方(view 空间 z<0)的点。"""
    M = np.array(cam.matrix_world.inverted())
    hp = np.c_[P, np.ones(len(P))] @ M.T
    X, Y, Z = hp[:, 0], hp[:, 1], hp[:, 2]
    m = Z < -1e-6
    if not m.any():
        return None, None
    k = lens / (sensor * 0.5)
    return (X[m] / -Z[m]) * k, (Y[m] / -Z[m]) * k

def fit_view(cam, P, c0, dir_v, dist0, lens, sensor):
    """逐视角投影取景：把主体点云投到画幅，迭代(a)平移 look-at 点使投影中点归零(居中)，
       (b)按投影半幅/TARGET_FILL 缩放距离(占满画幅)。
       —— 为什么不用 3D 包围盒中心 + 对角半径：radius 是**3D 对角半长**，对瘦高主体
          (如 ARC 士兵 0.6×0.3×1.7)严重高估所需取景范围 → 主体缩成小团；且 4 个方位角
          共用一个 center/dist，非对称主体在部分视角天然偏心。投影取景按**当前视角实际
          投影**纠偏，每个视角各自居中、各自占满。
       —— 平移 look-at 点(而非用 camera shift_x/y)：保持光轴穿过主体投影中心，避免
          Blender shift 符号/宽高比歧义。
       —— 两段式：先按 FIT_PCTL 近全幅分位迭代到 TARGET_FILL，再用**全量 min/max**
          复核一遍, 只要有点越过 SAFE_FILL 就按越界比例拉远并重新居中(只放大不缩小),
          确保整个主体完整入框。"""
    c = Vector(c0)
    dist = float(dist0)
    for _ in range(FIT_ITERS):
        cam.location = c + dir_v * dist
        point_at(cam, c)
        bpy.context.view_layer.update()
        u, v = _cam_project(cam, P, lens, sensor)
        if u is None or len(u) < 8:
            break
        ulo, uhi = np.percentile(u, FIT_PCTL), np.percentile(u, 100 - FIT_PCTL)
        vlo, vhi = np.percentile(v, FIT_PCTL), np.percentile(v, 100 - FIT_PCTL)
        half = max(uhi - ulo, vhi - vlo) * 0.5
        umid, vmid = (ulo + uhi) * 0.5, (vlo + vhi) * 0.5
        R = cam.matrix_world.to_3x3()
        s = dist * (sensor * 0.5) / lens      # u=1 对应的世界横向尺度
        c = c + (R @ Vector((1, 0, 0))) * (umid * s) \
              + (R @ Vector((0, 1, 0))) * (vmid * s)
        if half > 1e-6:
            dist = max(dist * (half / TARGET_FILL), 1e-3)
    # 安全复核：全量 min/max，不做任何分位裁剪
    worst = 0.0
    for _ in range(SAFE_ITERS):
        cam.location = c + dir_v * dist
        point_at(cam, c)
        bpy.context.view_layer.update()
        u, v = _cam_project(cam, P, lens, sensor)
        if u is None or len(u) < 8:
            break
        ulo, uhi, vlo, vhi = u.min(), u.max(), v.min(), v.max()
        worst = max(abs(ulo), abs(uhi), abs(vlo), abs(vhi))
        if worst <= SAFE_FILL:
            break
        R = cam.matrix_world.to_3x3()
        s = dist * (sensor * 0.5) / lens
        umid, vmid = (ulo + uhi) * 0.5, (vlo + vhi) * 0.5
        c = c + (R @ Vector((1, 0, 0))) * (umid * s) \
              + (R @ Vector((0, 1, 0))) * (vmid * s)
        dist = dist * (worst / TARGET_FILL)
    cam.location = c + dir_v * dist
    point_at(cam, c)
    bpy.context.view_layer.update()
    u, v = _cam_project(cam, P, lens, sensor)   # 最终复测, 使日志 fill 反映实际成图
    if u is not None and len(u):
        worst = max(abs(u.min()), abs(u.max()), abs(v.min()), abs(v.max()))
    return c, dist, worst

def fit_view_guarded(cam, P, c0, dir_v, dist0, lens, sensor):
    """V3.1.6: fit_view 在大而扁的场景(q00338 106×91×8 m 的路面)上会发散: look-at 滑到地下 246 m、
       距离涨到 8 倍, 成图近乎空白。结果落在主体包围盒(外扩 25%)之外或距离 >3×dist0 时, 退回固定中心 c0,
       只按全量投影放大距离到整体入框。"""
    c, dist, worst = fit_view(cam, P, c0, dir_v, dist0, lens, sensor)
    lo, hi = P.min(0), P.max(0)
    pad = 0.25 * (hi - lo)
    cp = np.array([c.x, c.y, c.z])
    if bool(np.all(cp >= lo - pad) and np.all(cp <= hi + pad)) and dist <= 3.0 * dist0:
        return c, dist, worst
    print("FRAMING_GUARD az-dir=%s fit diverged look=(%.1f,%.1f,%.1f) dist=%.1f -> fallback centre dist0=%.1f"
          % (tuple(round(float(x), 2) for x in dir_v), c.x, c.y, c.z, dist, dist0))
    c = Vector(c0)
    dist = float(dist0)
    for _ in range(12):   # V3.1.6: 回退时双向收敛(旧版只放大: dist0 偏远时成图主体只占 30%, minimax q00338)
        cam.location = c + dir_v * dist
        point_at(cam, c)
        bpy.context.view_layer.update()
        u, v = _cam_project(cam, P, lens, sensor)
        if u is None or len(u) < 8:
            break
        worst = max(abs(u.min()), abs(u.max()), abs(v.min()), abs(v.max()))
        if SAFE_FILL * 0.85 <= worst <= SAFE_FILL:
            break
        dist = dist * (worst / (SAFE_FILL * 0.92))
    cam.location = c + dir_v * dist
    point_at(cam, c)
    bpy.context.view_layer.update()
    return c, dist, worst

def setup_lights(center, radius):
    # 三点光 + 中性世界，保证跨 case 一致
    world = bpy.data.worlds.new("EVAL_WORLD")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.05, 0.05, 0.05, 1)
        bg.inputs[1].default_value = 1.0
    bpy.context.scene.world = world
    specs = [("Key", 3.0, Vector(( 1, -1, 1))),
             ("Fill", 1.2, Vector((-1, -0.5, 0.5))),
             ("Rim", 2.0, Vector((0, 1, 1)))]
    for name, energy, dirv in specs:
        ld = bpy.data.lights.new(name, 'SUN')
        ld.energy = energy
        lo = bpy.data.objects.new(name, ld)
        bpy.context.scene.collection.objects.link(lo)
        lo.location = center + dirv.normalized() * radius * 4
        point_at(lo, center)

def _roof_cover(ob, blo, bhi):
    """ob 上高于主体顶(留 5% 主体高度余量)的近水平面, 与主体 XY 占地的重叠面积之和 / 占地面积(上限 1)。
       用面的 AABB 求重叠: 粗模屋面一块面就几百米, 顶点根本不落在主体占地里, 不能按顶点数。"""
    mw = ob.matrix_world
    rot = mw.to_3x3()
    zt = float(bhi[2] + 0.05 * (bhi[2] - blo[2]))
    area = max(float((bhi[0] - blo[0]) * (bhi[1] - blo[1])), 1e-9)
    vs = np.array([tuple(mw @ v.co) for v in ob.data.vertices])
    tot = 0.0
    for p in ob.data.polygons:
        if abs(float((rot @ p.normal).normalized()[2])) < 0.7:
            continue
        q = vs[list(p.vertices)]
        if float(q[:, 2].min()) <= zt:
            continue
        ov = np.minimum(q[:, :2].max(0), bhi[:2]) - np.maximum(q[:, :2].min(0), blo[:2])
        if ov[0] > 0 and ov[1] > 0:
            tot += float(ov[0] * ov[1])
    return min(tot / area, 1.0)

def cut_shell_view(ob, orig, hdir, both=False):
    """V3.1.6: 把房间合成一个厚壳网格(opus q00068 的 Walls_Concrete)时无法按物体隐藏, 近裁剪面又被贴墙的窗框/水渍顶住。
       按面剖: 逐视角删掉壳上朝向相机一侧的竖直面(中心在相机水平方向 hdir 上的投影 > 25% 半径)和顶面; hdir=None 只删顶面。"""
    import bmesh
    mw = ob.matrix_world
    rot = mw.to_3x3()
    arr = np.array([tuple(mw @ v.co) for v in orig.vertices])
    lo, hi = arr.min(0), arr.max(0)
    cen, half = (lo + hi) * 0.5, (hi - lo) * 0.5
    hr = max(float(np.hypot(half[0], half[1])), 1e-6)
    bm = bmesh.new()
    bm.from_mesh(orig)
    kill = []
    for f in bm.faces:
        off = np.array(tuple(mw @ f.calc_center_median())) - cen
        nz = float((rot @ f.normal).normalized()[2])
        # 2026-11-23: 布景壳(both=True)的顶板下表面(法线朝下)也删, 否则从上方仍拍到它的背面(q02010); 主体壳保持原口径
        top = (abs(nz) if both else nz) > 0.7 and off[2] > 0.7 * half[2]
        side = hdir is not None and abs(nz) < 0.7 and float(off[0] * hdir[0] + off[1] * hdir[1]) / hr > 0.25
        if top or side:
            kill.append(f)
    bmesh.ops.delete(bm, geom=kill, context="FACES")
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.update()
    return len(kill)

def render_interior(sc, cam, Pcore, box, out_dir):
    """V3.1.6: 房间类场景额外出一张室内视角 int_view.png(文件名不匹配 view_*, 只给 dim_judge, 其余 4 视角消费者不受影响)。
       相机放在房间中心偏一角、人眼高度、24mm 广角, 朝对角看; 四个角里挑画面内主体点数最多的。
       顶棚在调用前已隐藏; 世界光临时抬到中灰做环境补光(日光会被墙挡成暗角)。"""
    lo, hi = box
    cen = (lo + hi) * 0.5
    half = (hi - lo) * 0.5
    H = float(hi[2] - lo[2])
    ez = float(lo[2] + min(1.6, 0.5 * H))
    cam.data.lens = 24.0
    cam.data.clip_start = 0.02
    sensor = cam.data.sensor_width
    best, bestn = None, -1
    for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        pos = Vector((cen[0] + 0.35 * half[0] * sx, cen[1] + 0.35 * half[1] * sy, ez))
        tgt = Vector((cen[0] - 0.35 * half[0] * sx, cen[1] - 0.35 * half[1] * sy, ez - 0.1 * H))
        cam.location = pos
        point_at(cam, tgt)
        bpy.context.view_layer.update()
        u, v = _cam_project(cam, Pcore, 24.0, sensor)
        n = 0 if u is None else int(((np.abs(u) <= 1) & (np.abs(v) <= 1)).sum())
        if n > bestn:
            best, bestn = (pos, tgt), n
    if INT_BEST is not None:          # V3.1.6: 室内机位搜索已选出的最佳机位(实测地面高度、视线不被挡)
        best = INT_BEST
        cam.location = best[0]
        point_at(cam, best[1])
        bpy.context.view_layer.update()
        u, v = _cam_project(cam, Pcore, 24.0, sensor)
        bestn = 0 if u is None else int(((np.abs(u) <= 1) & (np.abs(v) <= 1)).sum())
    cam.location = best[0]
    point_at(cam, best[1])
    cam.data.clip_end = max(cam.data.clip_end, float(np.linalg.norm(hi - lo)) * 4.0)
    wbg = sc.world.node_tree.nodes.get("Background") if sc.world and sc.world.node_tree else None
    if wbg:
        wbg.inputs[0].default_value = (0.5, 0.5, 0.5, 1)
    sc.render.resolution_x = sc.render.resolution_y = 768
    fp = f"{out_dir}/int_view.png"
    sc.render.filepath = fp
    bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(fp); im.pixels[0]
    a = np.asarray(im.pixels[:], dtype=np.float32).reshape(-1, 4)
    std = float(a[:, :3].mean(1).std() * 255)
    mean = float(a[:, :3].mean() * 255)
    bpy.data.images.remove(im)
    print("FRAMING_INTERIOR pos=(%.2f,%.2f,%.2f) pts_in_frame=%d std=%.1f mean=%.1f" % (
        best[0][0], best[0][1], best[0][2], bestn, std, mean))
    if std < 12.0 or mean < 35.0 or mean > 225.0 or bestn < 0.3 * len(Pcore):   # 空帧/洗白/过暗/主体不在画面内 -> 不交给判官
        os.remove(fp)
        return None
    return fp

def _ray(sc, o, d, dist=1e4, skip_hidden=True):
    """scene.ray_cast; skip_hidden 时穿过 hide_render 的物体(模型藏起的切割体、已隐藏的天花板不挡视线)。返回 (hit, loc)。"""
    dg = bpy.context.view_layer.depsgraph
    o, d = Vector(o), Vector(d).normalized()
    left = float(dist)
    for _ in range(8):
        h, loc, _n, _i, ob, _m = sc.ray_cast(dg, o, d, distance=left)
        if not h:
            return False, None
        if not (skip_hidden and ob is not None and ob.hide_render):
            return True, loc
        left -= (loc - o).length + 1e-3
        if left <= 0:
            return False, None
        o = loc + d * 1e-3
    return False, None

def _column(sc, x, y, z0, z1):
    """(x,y) 处从 z1 往下穿透到 z0, 返回沿途所有表面高度(升序, 含隐藏物体: 天花板此时已 hide_render)。"""
    zs, o = [], Vector((x, y, z1))
    dg = bpy.context.view_layer.depsgraph
    for _ in range(40):
        h, loc = sc.ray_cast(dg, o, Vector((0, 0, -1)), distance=float(o[2] - z0))[:2]
        if not h:
            break
        zs.append(float(loc[2]))
        o = Vector((x, y, loc[2] - 1e-3))
    return sorted(zs)

def _walk_level(zs, head=1.9):
    """一列表面里最低的"可站立"高度: 其上方 head 米内没有别的表面。返回 (地面, 其上第一个表面 or None)。"""
    for i, z in enumerate(zs):
        up = [w for w in zs[i + 1:] if w > z + 0.02]
        if not up:
            return z, None
        if up[0] - z >= head:
            return z, up[0]
    return None, None

def _room_levels(sc, lo, hi):
    """V3.1.6: 实测地面/顶棚高度。包围盒 Z 常被地基、天井、街对面立面撑大
       (minimax q00068 地基到 -1.6m, 相机落到地板下; opus q00452 盒高 12m, 实际层高约 3m)。
       盒内 7x7 网格逐列穿透, 取每列最低的可站立面(上方 ≥1.9m 净空)及其上第一个表面, 再取中位数。"""
    cen, half = (lo + hi) * 0.5, (hi - lo) * 0.5
    fl, ce = [], []
    for i in range(7):
        for j in range(7):
            x = float(cen[0] + (i / 3.0 - 1) * 0.8 * half[0])
            y = float(cen[1] + (j / 3.0 - 1) * 0.8 * half[1])
            f, c = _walk_level(_column(sc, x, y, float(lo[2]) - 0.5, float(hi[2]) + 0.5))
            if f is not None:
                fl.append(f)
                if c is not None:
                    ce.append(c - f)
    if len(fl) < 10:
        return None, None, 0.0
    f = float(np.median(fl))
    cov = len(ce) / 49.0
    c = f + float(np.median(ce)) if ce else None
    print("FRAMING_LEVELS floor=%.2f ceil=%s cols=%d/49 covered=%.2f" % (f, "%.2f" % c if c is not None else None, len(fl), cov))
    return f, c, cov

def _enclosed(sc, lo, hi, fz=None):
    """房间中心的人眼高度处: 8 个水平方向都在 span 内撞到东西、且头顶也撞到东西 -> 视为被围合(厚壳房间 opus q00068 这类)。"""
    cen = (lo + hi) * 0.5
    z0 = float(lo[2]) if fz is None else float(fz)
    H = float(hi[2] - z0)
    span = float(max(hi[0] - lo[0], hi[1] - lo[1]))
    o = Vector((float(cen[0]), float(cen[1]), z0 + min(1.6, 0.5 * H)))
    dg = bpy.context.view_layer.depsgraph
    n = 0
    for k in range(8):
        a = k * math.pi / 4
        h = sc.ray_cast(dg, o, Vector((math.cos(a), math.sin(a), 0.0)), distance=span)[0]
        n += 1 if h else 0
    up = sc.ray_cast(dg, o, Vector((0.0, 0.0, 1.0)), distance=2.0 * H)[0]
    print("FRAMING_ENCLOSED rays=%d/8 up=%s" % (n, up))
    return n >= 5 and bool(up)     # 剖切/半开放的房间(三面墙+顶)也算; 车辆/机械没有头顶遮盖

def _cam_enclosed(sc, p, lo, hi):
    """2026-11-23: 模型自己的相机是否在围合体里(地铁车厢/机舱/隧道这类超出房间尺度的室内题, q01487 车厢 18m 进不了房间门槛,
       4 张外景只拍到一个封闭盒子)。相机须在主体包围盒内, 水平 8 向至少 6 向、头顶、脚下都在主体尺度内撞到东西。"""
    span = float(np.linalg.norm(hi - lo))
    m = 0.01 * span
    if p is None or not (np.all(p > lo + m) and np.all(p < hi - m)):
        return False
    o = Vector(tuple(float(v) for v in p))
    n = sum(1 for k in range(8) if _ray(sc, o, Vector((math.cos(k * math.pi / 4), math.sin(k * math.pi / 4), 0.0)), dist=span)[0])
    up = _ray(sc, o, Vector((0.0, 0.0, 1.0)), dist=span)[0]
    dn = _ray(sc, o, Vector((0.0, 0.0, -1.0)), dist=span)[0]
    print("FRAMING_CAMINSIDE pos=(%.2f,%.2f,%.2f) rays=%d/8 up=%s down=%s" % (p[0], p[1], p[2], n, up, dn))
    return n >= 6 and bool(up) and bool(dn)

INNER_VIS_MAX = 0.12      # 12-01: 外景 45/225 看得见的围合内物体顶点比例低于此值 -> 4 个视角全换室内机位

def _enclosed_objs(sc, skip, ceil_names=()):
    """12-01 (q01487 地铁车厢): 主体里被围住的物体。物体包围盒中心(自身隐藏)水平 8 向 + 上下 10 向里
       至少 9 向在场景尺度内撞到东西 = 被围住; 尺寸超过场景 40% 的(外壳/地板/大墙)不算。
       每个物体抽 <=20 个世界坐标顶点返回, 供 _inner_visible 逐视角用。天花板临时取消隐藏。"""
    cobs = [bpy.data.objects[n] for n in ceil_names if bpy.data.objects.get(n)]
    for o in cobs:
        o.hide_render = False
    out = []
    try:
        dg = bpy.context.evaluated_depsgraph_get()
        C = []
        for ob in sc.objects:
            if ob.type != 'MESH' or ob.hide_render or ob.name in skip:
                continue
            mw = ob.evaluated_get(dg).matrix_world
            bb = np.array([tuple(mw @ Vector(c)) for c in ob.bound_box])
            if np.isfinite(bb).all():
                C.append((ob, bb.mean(0), float(np.ptp(bb, 0).max())))
        if not C:
            return out
        allc = np.array([c for _, c, _ in C])
        span = float(np.linalg.norm(np.ptp(allc, 0))) + 1.0
        big = 0.4 * float(np.ptp(allc, 0).max())
        C = [x for x in C if x[2] < big]
        rng = np.random.default_rng(5)
        if len(C) > 1500:
            C = [C[i] for i in sorted(rng.choice(len(C), 1500, replace=False))]
        dirs = [Vector((math.cos(k * math.pi / 4), math.sin(k * math.pi / 4), 0.0)) for k in range(8)] \
            + [Vector((0.0, 0.0, 1.0)), Vector((0.0, 0.0, -1.0))]
        for ob, c, _e in C:
            o = Vector(tuple(float(v) for v in c))
            ob.hide_render = True                      # 自身不算遮挡
            h = sum(1 for d in dirs if _ray(sc, o, d, dist=span)[0])
            ob.hide_render = False
            if h < 9:
                continue
            obe = ob.evaluated_get(dg)
            me, mw = obe.data, obe.matrix_world
            n = len(me.vertices)
            if n == 0:
                continue
            idx = rng.choice(n, min(20, n), replace=False)
            out.append((ob.name, [mw @ me.vertices[int(i)].co for i in idx]))
    finally:
        for o in cobs:
            o.hide_render = True
    return out

def _inner_visible(sc, enc, cam_pos, dir_v, clip_s):
    """当前外景机位(本视角的墙/顶已隐藏、壳已剖)下, 围合内物体抽样顶点里能被相机直接看到的比例。
       连线上 hide_render 的物体和近裁剪面之前的遮挡都不算。"""
    dg = bpy.context.view_layer.depsgraph
    C = Vector(tuple(float(v) for v in cam_pos))
    D = Vector(tuple(dir_v))
    nv = tv = 0
    for name, pts in enc:
        ob0 = bpy.data.objects.get(name)
        if ob0 is None or ob0.hide_render:
            continue
        for p in pts:
            v = C - p
            L = v.length
            if L < 1e-6:
                continue
            d = v / L
            o, left, ok = p + d * 1e-4 * max(L, 1.0), L, True
            for _ in range(12):
                h, loc, _n, _i, ob, _m = sc.ray_cast(dg, o, d, distance=left)
                if not h:
                    break
                if (ob is not None and ob.hide_render) or (C - loc).dot(D) < clip_s:
                    left -= (loc - o).length + 1e-4
                    o = loc + d * 1e-4
                    if left <= 0:
                        break
                    continue
                ok = False
                break
            tv += 1
            nv += ok
    return nv / max(tv, 1)

def _int_cands(sc, cam, Pcore, box, levels):
    """V3.1.6: 室内机位网格搜索。盒内 9x9 网格、实测地面上人眼高度; 本列地面须与房间地面同高且头顶有净空
       (站在家具里/柜子里/墙里的点不要)。每个点朝 主体中位点/房间中心/对角 三个方向, 按画面打分:
       · 画面 6x6 射线: 0.8m 内撞到东西的 > 25% 或 中位深度 < dmin -> 贴墙/贴家具特写, 不要;
       · vis = 主体抽样点里 在画面内且视线不被挡 的比例(旧版只数"在画面内", 被墙挡住也算)。"""
    lo, hi = box
    fz, cz, _cov = levels
    cen, half = (lo + hi) * 0.5, (hi - lo) * 0.5
    span = float(max(2 * half[0], 2 * half[1]))
    room_h = (cz - fz) if cz is not None else float(hi[2] - fz)
    ez = fz + min(1.6, 0.55 * room_h)
    dmin = max(1.2, 0.2 * span)
    cam.data.lens = 24.0
    tw = cam.data.sensor_width * 0.5 / 24.0
    rng = np.random.default_rng(0)
    S = Pcore[rng.choice(len(Pcore), min(300, len(Pcore)), replace=False)]
    sub = np.median(Pcore, axis=0)
    out = []
    nnear = 0
    grid = []
    for i in range(9):
        for j in range(9):
            x = float(cen[0] + (i / 4.0 - 1) * 0.85 * half[0])
            y = float(cen[1] + (j / 4.0 - 1) * 0.85 * half[1])
            f, c = _walk_level(_column(sc, x, y, fz - 0.5, ez + 0.3), head=min(1.9, ez - fz + 0.2))
            if f is not None and abs(f - fz) <= 0.25:
                grid.append((x, y))
    npos = len(grid)
    if grid:
        # 包围盒常被零散小件撑大(gpt-5.6-sol q00452 盒宽 12m, 厨房只占一角): 特写门槛按实测地面范围算
        g = np.array(grid)
        fsp = float((g.max(0) - g.min(0)).max()) + 0.425 * float(max(half[0], half[1]))
        dmin = max(1.2, 0.2 * min(span, fsp))
    if INT_NARROW:
        # 车厢宽 3m、长 18m: 0.2×长边 = 3.6m 比站中间看两侧墙还远, 所有机位都被当成贴墙特写(q01487 n=0)
        # 包围盒短边常含车外站台/轨道(gpt-5.6-sol 短边 5.5m), 不能按它算; 固定 1.5m, 贴墙程度交给 score 里的 near15 扣
        dmin = 1.5
    for x, y in grid:
            pos = Vector((x, y, ez))
            for kind, t in (("sub", Vector((sub[0], sub[1], min(max(sub[2], fz + 0.3), ez)))),
                            ("cen", Vector((cen[0], cen[1], ez - 0.25 * (ez - fz)))),
                            ("opp", Vector((2 * cen[0] - x, 2 * cen[1] - y, ez - 0.25 * (ez - fz)))),
                            # 朝四个墙角看: 狭长房间(gpt-5.6-sol q00452 进深 3.4m)只有顺着长边看才不是贴墙特写
                            *[("cor", Vector((float(cen[0] + sx * half[0]), float(cen[1] + sy * half[1]), ez - 0.25 * (ez - fz))))
                              for sx in (-1, 1) for sy in (-1, 1)]):
                if (Vector((t[0] - x, t[1] - y, 0))).length < 0.8:
                    continue
                cam.location = pos
                point_at(cam, t)
                bpy.context.view_layer.update()
                R = cam.matrix_world.to_3x3()
                ds = []
                for u in (-0.75, -0.45, -0.15, 0.15, 0.45, 0.75):
                    for v in (-0.75, -0.45, -0.15, 0.15, 0.45, 0.75):
                        h, loc = _ray(sc, pos, R @ Vector((u * tw, v * tw, -1.0)), dist=4 * span)
                        ds.append((loc - pos).length if h else 4 * span)
                ds = np.array(ds)
                near, dmed = float((ds < 0.8).mean()), float(np.median(ds))
                # 画面里有多少是 1.5m 内的墙面/台面; 狭长车厢按 1.5m 算(gpt-5.6-sol q01487 跨度 21m, 0.15×跨度=3.2m 比车厢半宽还大)
                near15 = float((ds < (1.5 if INT_NARROW else max(1.5, 0.15 * span))).mean())
                if near > 0.25 or dmed < dmin:
                    nnear += 1
                    continue
                M = np.array(cam.matrix_world.inverted())
                hp = np.c_[S, np.ones(len(S))] @ M.T
                zc = -hp[:, 2]
                ok = zc > 0.05
                uu = np.where(ok, hp[:, 0] / np.maximum(zc, 1e-6) / tw, 9)
                vv = np.where(ok, hp[:, 1] / np.maximum(zc, 1e-6) / tw, 9)
                inf = (np.abs(uu) <= 1) & (np.abs(vv) <= 1)
                nvis, dvis = 0, 1e9
                for p in S[inf]:
                    pv = Vector(tuple(float(q) for q in p))
                    dd = (pv - pos).length
                    h, loc = _ray(sc, pos, pv - pos, dist=dd + 0.05)
                    if (not h) or (loc - pos).length >= dd - max(0.05, 0.03 * dd):
                        nvis += 1
                        dvis = min(dvis, dd)
                # 离看得见的主体太近(minimax q00441 站在冷柜排尽头, 半幅画面是柜子侧板): 按最近可见主体点距离扣分
                fclose = min(1.0, dvis / max(0.6, 0.2 * min(span, fsp))) if nvis else 0.0
                out.append({"pos": pos.copy(), "tgt": t.copy(), "kind": kind, "vis": nvis / len(S),
                            "inf": float(inf.mean()), "near": near, "dmed": dmed,
                            "score": (nvis / len(S)) * (1.0 - near15), "dvis": dvis})
    top = sorted(out, key=lambda c: -c["score"])[:3]
    print("FRAMING_INTCANDS pos=%d closeup=%d n=%d eye=%.2f room_h=%.2f dmin=%.2f top=%s" % (
        npos, nnear, len(out), ez, room_h, dmin, ["%.2f/%.2f" % (c["vis"], c["inf"]) for c in top]))
    return out

def render_interior_set(sc, cam, Pcore, box, out_dir, azimuths, levels, ceil_names=()):
    """V3.1.6: 房间类场景的 4 个主视角改在室内取(人眼高度, 24mm): 机位来自 _int_cands 网格搜索,
       每个方位优先用站在该方位一侧、主体可见比例最高的机位(vis ≥ 0.25, 画面内 ≥ 0.45, 扣掉 1.5m 内墙面/台面占比后的 score ≥ 0.25; 同象限机位得分不到全局最高的 0.6 就不优先), 机位间距 ≥ 房间跨度 1/5。
       覆盖 view_{az}.png(外景原图挪到 ext/ 备查); 没有合格机位或成图空帧/过暗/洗白则把外景放回。"""
    lo, hi = box
    cen = (lo + hi) * 0.5
    half = (hi - lo) * 0.5
    span = float(max(2 * half[0], 2 * half[1]))
    cam.data.clip_start = 0.02
    cam.data.clip_end = max(cam.data.clip_end, float(np.linalg.norm(hi - lo)) * 4.0)
    wbg = sc.world.node_tree.nodes.get("Background") if sc.world and sc.world.node_tree else None
    if wbg:
        wbg.inputs[0].default_value = (0.5, 0.5, 0.5, 1)
    os.makedirs(f"{out_dir}/ext", exist_ok=True)
    # 室内照片应当看得到天花板(q00068 题面要求"脏暖灰天花板"): 外景剖切时隐藏的天花板在室内视角重新显示,
    # 外面的三盏太阳光被顶棚挡住, 在顶棚下补一盏朝下的面光(不入镜)。int_view.png 沿用同样设置。
    for n in ceil_names:
        if bpy.data.objects.get(n):
            bpy.data.objects[n].hide_render = False
    fz, cz, _cov = levels
    if cz is None and ceil_names:
        # 射线没测到顶棚(glm q00068: 天花板高出主体包围盒), 用天花板物体包围盒底面
        dgc = bpy.context.evaluated_depsgraph_get()
        zz = [min((o.evaluated_get(dgc).matrix_world @ Vector(cc))[2] for cc in o.bound_box)
              for o in (bpy.data.objects.get(n) for n in ceil_names) if o is not None]
        cz = float(min(zz)) if zz else None
    if cz is not None:
        ld = bpy.data.lights.new("EVAL_INTFILL", 'AREA')
        ld.shape = 'RECTANGLE'
        ld.size, ld.size_y = float(1.4 * half[0]), float(1.4 * half[1])
        ld.energy = float(12.0 * ld.size * ld.size_y)
        lo_ = bpy.data.objects.new("EVAL_INTFILL", ld)
        sc.collection.objects.link(lo_)
        lo_.location = Vector((float(cen[0]), float(cen[1]), float(cz) - 0.08))
        lo_.rotation_euler = (0.0, 0.0, 0.0)          # 面光默认朝 -Z
        lo_.visible_camera = False
        print("FRAMING_INTFILL z=%.2f size=%.1fx%.1f W=%.0f" % (cz - 0.08, ld.size, ld.size_y, ld.energy))
    C = [c for c in _int_cands(sc, cam, Pcore, box, levels) if c["vis"] >= 0.25 and c["inf"] >= 0.45 and c["score"] >= 0.25]
    global INT_BEST
    if C:
        b = max(C, key=lambda c: c["score"])
        INT_BEST = (b["pos"], b["tgt"])
    kept = 0
    used_pos = []
    for az in azimuths:
        a = math.radians(az)
        hd = Vector((math.cos(a), math.sin(a), 0.0))
        # 先选站在 az 所在象限的机位(和外景主视角同一个角, 4 张图从四个角往里看), 再按可见度从高到低
        _best = max((c["score"] for c in C), default=0.0)
        order = sorted(C, key=lambda c: (0 if ((c["pos"][0] - cen[0]) * hd[0] > 0 and (c["pos"][1] - cen[1]) * hd[1] > 0
                                               and c["score"] >= 0.6 * _best) else 1, -c["score"]))
        fp, ext = f"{out_dir}/view_{az:03d}.png", f"{out_dir}/ext/view_{az:03d}.png"
        if os.path.exists(fp):
            os.replace(fp, ext)
        done, tried = False, 0
        # 机位要拉开(≥ 跨度 1/5), 否则几张图几乎一样; 拉开后没有可用机位时放宽到 1/10
        order = [(0.2, c) for c in order] + [(0.1, c) for c in order]
        for sp_k, cd in order:
            pos, tgt = cd["pos"], cd["tgt"]
            if done or any((pos - q).length < sp_k * span for q in used_pos):
                continue
            if tried >= 3:
                break
            tried += 1
            cam.location = pos
            point_at(cam, tgt)
            bpy.context.view_layer.update()
            sc.render.filepath = fp
            bpy.ops.render.render(write_still=True)
            im = bpy.data.images.load(fp); im.pixels[0]
            px = np.asarray(im.pixels[:], dtype=np.float32).reshape(-1, 4)
            std, mean = float(px[:, :3].mean(1).std() * 255), float(px[:, :3].mean() * 255)
            bpy.data.images.remove(im)
            ok = not (std < 12.0 or mean < 35.0 or mean > 225.0)
            print("FRAMING_INTVIEW az=%d pos=(%.2f,%.2f,%.2f) %s score=%.2f vis=%.2f inf=%.2f near=%.2f dmed=%.1f std=%.1f mean=%.1f %s" % (
                az, pos[0], pos[1], pos[2], cd["kind"], cd["score"], cd["vis"], cd["inf"], cd["near"], cd["dmed"], std, mean, "USED" if ok else "REJECT"))
            if ok:
                kept += 1
                done = True
                used_pos.append(pos)
                break
        if not done and os.path.exists(ext):
            os.replace(ext, fp)
            print("FRAMING_INTVIEW az=%d -> exterior kept" % az)
    return kept

def render_aside(sc, cam, center, elev, out_dir, dropped):
    """11-24: 给 main_cluster 挪出取景的最大一组(零件托盘/样品陈列)单独渲一张 aside_view.png。
       相机放在这组远离主体的一侧、朝主体方向看, 主体不会挡在相机和这组之间; 俯角至少 35°, 平铺的托盘看得清。
       文件名不匹配 view_*, 4 视角的其他消费者不受影响; 只有 rubric 图像判官(eval_pipeline)会读。"""
    dn = set(dropped)
    names = [n for n in ASIDE['names'] if n in dn and bpy.data.objects.get(n) is not None
             and not bpy.data.objects[n].hide_render]
    if len(names) < 3:
        return None
    P = np.concatenate([ASIDE['pts'][n] for n in names])
    P = P[np.isfinite(P).all(1)]
    lo, hi = P.min(0), P.max(0)
    c0 = Vector(tuple(float(v) for v in (lo + hi) / 2.0))
    rad = float(max(np.linalg.norm(hi - lo) / 2.0, 1e-3))
    fov = 2 * math.atan(cam.data.sensor_width / (2 * cam.data.lens))
    dist0 = rad / math.tan(fov / 2) * 1.25 + rad
    h = np.array([c0.x - center.x, c0.y - center.y])
    h = h / np.linalg.norm(h) if np.linalg.norm(h) > 1e-6 else np.array([math.cos(math.radians(45)), math.sin(math.radians(45))])
    e = max(elev, math.radians(35.0))
    dir_v = Vector((math.cos(e) * float(h[0]), math.cos(e) * float(h[1]), math.sin(e)))
    c, d, worst = fit_view_guarded(cam, P, c0, dir_v, dist0, cam.data.lens, cam.data.sensor_width)
    clip_end0 = cam.data.clip_end
    cam.data.clip_end = max(clip_end0, d * 4.0)
    sc.render.filepath = f"{out_dir}/aside_view.png"
    bpy.ops.render.render(write_still=True)
    cam.data.clip_end = clip_end0
    info = {"n": len(names), "w": ASIDE['w'], "w_main": ASIDE['w_main'], "radius": round(rad, 2),
            "names": sorted(names)[:40]}
    print("FRAMING_ASIDE n=%d w=%.1f w_main=%.1f r=%.2f look=(%.2f,%.2f,%.2f) dist=%.2f fill=%.3f %s" % (
        len(names), ASIDE['w'], ASIDE['w_main'], rad, c[0], c[1], c[2], d, worst, sorted(names)[:8]))
    return info

SUBJ_RATIO = 0.4        # 11-25: 角色包围盒对角线 < 取景主体对角线的 40% 才补主体特写


def _char_groups(sc):
    """带骨架的角色: {骨架名: [网格物体]}。网格挂 ARMATURE 修改器, 或父级是骨架(含骨骼父级)。"""
    g = {}
    for ob in sc.objects:
        if ob.type != 'MESH' or ob.hide_render:
            continue
        arm = next((m.object for m in ob.modifiers if m.type == 'ARMATURE' and m.object is not None), None)
        if arm is None and ob.parent is not None and ob.parent.type == 'ARMATURE':
            arm = ob.parent
        if arm is not None:
            g.setdefault(arm.name, []).append(ob)
    return g


def render_subject(sc, cam, Pcore, out_dir):
    """11-25: 角色在大场景里显得很小时(长跑道上的消防员、大地台上的小人), 4 视角为了框住整个场景把角色拍成几十个像素,
       判官看不清姿态/手/脸, 做得好的角色和做坏的角色一样被判"看不清"。另渲一张 subject_view.png 专拍角色:
       取点最多的骨架组, 当前帧的形变后顶点; 相机在角色正面(骨架 -Y 朝向)偏 30° 的 3/4 位置, 俯角 15°。
       触发条件确定: 角色对角线 < SUBJ_RATIO × 取景主体对角线。文件名不匹配 view_*, 只有 rubric 图像判官和可用性判官会读。"""
    groups = _char_groups(sc)
    if not groups or len(Pcore) < 10:
        return None
    dg = bpy.context.evaluated_depsgraph_get()
    best = None
    for an, obs in groups.items():
        pp = [p for p in (_obj_world_pts(o.evaluated_get(dg)) for o in obs) if p is not None]
        if pp:
            P = np.concatenate(pp)
            if best is None or len(P) > len(best[1]):
                best = (an, P, len(obs))
    if best is None:
        return None
    an, P, nob = best
    lo, hi = P.min(0), P.max(0)
    ds = float(np.linalg.norm(hi - lo))
    dc = float(np.linalg.norm(Pcore.max(0) - Pcore.min(0)))
    ratio = ds / max(dc, 1e-6)
    print("FRAMING_SUBJCHK arm=%s n_obj=%d diag=%.2f core=%.2f ratio=%.3f" % (an, nob, ds, dc, ratio))
    if ratio >= SUBJ_RATIO or ds < 1e-3:
        return None
    arm = bpy.data.objects[an]
    fwd = arm.matrix_world.to_3x3() @ Vector((0.0, -1.0, 0.0))
    h = np.array([fwd.x, fwd.y])
    if np.linalg.norm(h) < 1e-3:
        h = np.array([math.cos(math.radians(45)), math.sin(math.radians(45))])
    h = h / np.linalg.norm(h)
    t = math.radians(30.0)
    h = np.array([h[0] * math.cos(t) - h[1] * math.sin(t), h[0] * math.sin(t) + h[1] * math.cos(t)])
    e = math.radians(15.0)
    dir_v = Vector((math.cos(e) * float(h[0]), math.cos(e) * float(h[1]), math.sin(e)))
    c0 = Vector(tuple(float(v) for v in (lo + hi) / 2.0))
    rad = max(ds / 2.0, 1e-3)
    fov = 2 * math.atan(cam.data.sensor_width / (2 * cam.data.lens))
    dist0 = rad / math.tan(fov / 2) * 1.25 + rad
    c, d, worst = fit_view_guarded(cam, P, c0, dir_v, dist0, cam.data.lens, cam.data.sensor_width)
    clip0, clip_end0 = cam.data.clip_start, cam.data.clip_end
    cam.data.clip_start = min(clip0, d * 0.02)
    cam.data.clip_end = max(clip_end0, d * 4.0)
    sc.render.filepath = f"{out_dir}/subject_view.png"
    try:
        bpy.ops.render.render(write_still=True)
    finally:
        cam.data.clip_start, cam.data.clip_end = clip0, clip_end0
    print("FRAMING_SUBJECT arm=%s ratio=%.3f look=(%.2f,%.2f,%.2f) dist=%.2f fill=%.3f" % (an, ratio, c[0], c[1], c[2], d, worst))
    return {"armature": an, "n_obj": nob, "ratio": round(ratio, 3), "fill": round(float(worst), 3)}

def _flat_elev(Pcore):
    """V3.1.6 扁平场景判定(道路/广场/体育场/地形): 返回 (flat, occ, 俯角)。俯角 != ELEV_DEG 即"铺开的扁平地形"。"""
    _z = np.percentile(Pcore[:, 2], [10, 90])
    _h = np.percentile(Pcore[:, :2], [2, 98], axis=0)
    _fr = float(_z[1] - _z[0]) / max(float((_h[1] - _h[0]).max()), 1e-6)
    # 还要求主体在水平面上铺得开(10x10 网格里有点的格子 ≥ 30%): 大地面上站着的人物/停着的车, 点都挤在一两格里, 不抬高
    _g = np.floor((Pcore[:, :2] - _h[0]) / np.maximum(_h[1] - _h[0], 1e-6) * 10).clip(0, 9).astype(int)
    _occ = len(np.unique(_g[:, 0] * 10 + _g[:, 1])) / 100.0
    _ed = 45.0 if _fr < 0.06 else (35.0 if _fr < 0.12 else ELEV_DEG)
    if _occ < 0.3:
        _ed = ELEV_DEG
    # 顶点最多的部件是紧凑的立体件(车身/人物: 高/宽 ≥ 0.2, 尺寸不到整体 30%), 说明是"大地面上放着一个物体", 不抬高
    _cs = globals().get('CORE_DENSE')
    if _cs is not None and _cs[0] >= 0.2 and _cs[1] < 0.3 * float((_h[1] - _h[0]).max()):
        _ed = ELEV_DEG
    return _fr, _occ, _ed

def render_scenecam(sc, out_dir, mres):
    """11-25: 大地形场景(扁平地形判定命中, 且取景隐藏/挪出了天空球、远山这类布景)另渲一张 scenecam_view.png:
       模型自己的场景相机 + 模型自己的灯光/世界, 画幅按模型设置的长宽比, 长边 RES。
       必须在 4 视角隐藏布景、换评测灯光之前渲。kimi q09393 / ernie q04776: 4 视角只剩一块平的贴图方板,
       判官看不到草、远山和天空, 可用性判 broken; 场景相机画面里这些都在。
       文件名不匹配 view_*, 只有 rubric 图像判官和可用性判官会读。"""
    cam = sc.camera
    rx, ry = max(int(mres[0]), 1), max(int(mres[1]), 1)
    k = RES / float(max(rx, ry))
    w, h = max(int(round(rx * k)), 16), max(int(round(ry * k)), 16)
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.render.filepath = f"{out_dir}/scenecam_view.png"
    try:
        bpy.ops.render.render(write_still=True)
    finally:
        sc.render.resolution_x = RES
        sc.render.resolution_y = RES
    print("FRAMING_SCENECAM cam=%s res=%dx%d" % (cam.name, w, h))
    return {"camera": cam.name, "res": [w, h]}

def main():
    argv = sys.argv[sys.argv.index('--') + 1:]
    out_dir = argv[0]
    samples = int(argv[1]) if len(argv) > 1 else 32
    import os; os.makedirs(out_dir, exist_ok=True)
    for _f in ("aside_view.png", "scenecam_view.png", "subject_view.png"):      # 重渲时不留上一次的旁置图/场景相机图
        if os.path.exists(f"{out_dir}/{_f}"):
            os.remove(f"{out_dir}/{_f}")

    sc = bpy.context.scene
    _mres = (sc.render.resolution_x * sc.render.pixel_aspect_x, sc.render.resolution_y * sc.render.pixel_aspect_y)
    # 清除 timeline markers：marker 绑定的相机会在渲染时覆盖 scene.camera，
    # 导致 4 个 azimuth 退化为同一固定相机（4 张相同图 → DINO 自一致=1.0 假满分）。
    for mk in list(sc.timeline_markers):
        mk.camera = None
    sc.timeline_markers.clear()
    # 打开所有集合图层：被 exclude(视图层勾掉)或 hide_viewport(眼睛关掉)的集合/物体会被
    # visible_get()==False 整个漏掉 → 取景时主体部件缺失、甚至空帧。渲染前把 exclude 全解除、
    # 清掉 viewport 隐藏，使 _collect() 的可见判定与实际渲染一致、主体建模全部纳入取景。
    # **不动 hide_render**：模型刻意 hide_render 的布尔切割体/geonode 源件该留在渲染外，强开会糊成实体块。
    for vl in sc.view_layers:
        def _enable(lc):
            lc.exclude = False
            if lc.collection:
                lc.collection.hide_viewport = False
            for ch in lc.children:
                _enable(ch)
        _enable(vl.layer_collection)
    for ob in sc.objects:
        ob.hide_viewport = False
        ob.hide_set(False)
    import engine_pick                        # V3.1.7: EEVEE-only 材质的 EEVEE 场景保留 EEVEE
    ENGINE = engine_pick.apply(sc, samples, tune=False)
    # Blender 5.0 合成器默认 GPU 设备; 题目自带 compositing 节点组(Glare/Blur 等)时, 无 GPU/EGL 的
    # 评测机上 bpy.ops.render.render 会 SIGABRT(exit 134), 4 视角一张不出。改 CPU 合成器:
    # 节点效果保留、输出一致, 仅执行设备不同; 无节点组的场景不受影响。
    sc.render.compositor_device = 'CPU'
    # Grease Pencil(标注/测量线之类)在 Blender 5.0 的 Cycles 路径下需要 GL 上下文, 无 GPU 机器上同样
    # SIGABRT。Cycles 本来就不渲染 GP(≤4.x 直接忽略), 所以排除出渲染不改变成像口径。
    for _o in bpy.data.objects:
        if _o.type == 'GREASEPENCIL':
            _o.hide_render = True
    if render_rungs.RUNG == 2:
        samples = render_rungs.apply_safe_settings(sc, samples)
    sc.cycles.samples = samples
    if ENGINE == 'EEVEE':
        sc.eevee.taa_render_samples = max(16, samples)
    sc.render.resolution_x = RES
    sc.render.resolution_y = RES
    sc.render.film_transparent = False
    # Blender 5: 场景输出若是视频(FFMPEG), file_format 只接受视频格式, 先切回 IMAGE
    if hasattr(sc.render.image_settings, "media_type"):
        sc.render.image_settings.media_type = "IMAGE"
    sc.render.image_settings.file_format = 'PNG'

    if render_rungs.RUNG >= 1:
        # rung 1+: 不做环境件分类/离群点剔除, 用所有可渲染 mesh 的包围盒角点取景
        # rung 3: 尺寸离群的单个物体(最大边 > 第 90 分位物体的 10 倍)不进取景框, 仍渲染(见 render_rungs)
        boxes = []
        dgx = bpy.context.evaluated_depsgraph_get()
        for ob in sc.objects:
            if ob.type == 'MESH' and not ob.hide_render:
                mw = ob.evaluated_get(dgx).matrix_world
                bb = [tuple(mw @ Vector(c)) for c in ob.bound_box]
                if np.isfinite(np.array(bb)).all():      # NaN 包围盒不进取景(见 _obj_world_pts)
                    boxes.append((ob.name, bb))
        if render_rungs.RUNG == 3 and len(boxes) >= 5:
            ext = [float(np.ptp(np.array(b), axis=0).max()) for _, b in boxes]
            lim = 10.0 * max(float(np.percentile(ext, 90)), 1e-6)
            if any(e > lim for e in ext) and not all(e > lim for e in ext):
                print("RUNG3_DROP lim=%.3f" % lim, sorted(n for (n, _), e in zip(boxes, ext) if e > lim))
                boxes = [b for b, e in zip(boxes, ext) if e <= lim]
        pts = [p for _, b in boxes for p in b]
        if pts:
            Pcore = np.array(pts, dtype=np.float64)
            lo, hi = Pcore.min(0), Pcore.max(0)
            center = Vector(tuple(float(v) for v in (lo + hi) / 2.0))
            radius = float(max(np.linalg.norm(hi - lo) / 2.0, 1e-3))
            hide_names, dropped = set(), set()
            print("RUNG%d_BBOX center=%s radius=%.3f" % (render_rungs.RUNG, tuple(round(v, 3) for v in center), radius))
        else:
            center, radius, hide_names, dropped, Pcore = scene_bbox()
    else:
        center, radius, hide_names, dropped, Pcore = scene_bbox()
    # 11-25: 大地形场景补一张场景相机图(见 render_scenecam)。条件全是确定性的: rung 0、模型设了场景相机、
    # 扁平地形判定命中(与下面抬高俯角同一判定)、取景隐藏或挪出了布景。必须在隐藏布景/换灯之前渲。
    scenecam_info = None
    # 12-01: 取景剔除了巨大背景天体(GIANT)时同样补场景相机图: 模型自己的镜头才看得到"主体+地球"的本意构图
    if render_rungs.RUNG == 0 and len(Pcore) > 10 and not os.environ.get('B3_NO_SCENECAM') \
            and sc.camera is not None and sc.camera.type == 'CAMERA' \
            and (GIANT or ((hide_names or dropped) and _flat_elev(Pcore)[2] != ELEV_DEG)):
        if os.environ.get('B3_PLANONLY'):
            print("FRAMING_SCENECAM planonly cam=%s" % sc.camera.name)
        else:
            try:
                scenecam_info = render_scenecam(sc, out_dir, _mres)
            except Exception as ex:
                print("FRAMING_SCENECAM_ERR", ex)
    # 隐藏竖直天幕/背景墙，使背景干净中性(水平地板保留，用于承托与投影)。
    for ob in bpy.context.scene.objects:
        if ob.name in hide_names:
            ob.hide_render = True
    vol = (volume_hide(radius) - set(hide_names)) if render_rungs.RUNG == 0 else set()
    for ob in bpy.context.scene.objects:
        if ob.name in vol:
            ob.hide_render = True
    if vol:
        print("FRAMING_HIDE_VOL", sorted(vol))
    if hide_names:
        print("FRAMING_HIDE", sorted(hide_names))
    if dropped:
        print("FRAMING_DROP", sorted(dropped))
    # 2026-11-23: 记下模型自己的场景相机位置(make_camera 会换掉 scene.camera), 用于"相机在围合体里"判定
    _mc = sc.camera if (sc.camera is not None and sc.camera.type == 'CAMERA') else None
    model_cam_pos = np.array(_mc.matrix_world.translation, dtype=np.float64) if _mc is not None else None
    setup_lights(center, radius)
    cam, dist0 = make_camera(center, radius)
    lens = cam.data.lens
    sensor = cam.data.sensor_width
    elev = math.radians(ELEV_DEG)
    # V3.1.6: 扁平场景(道路/广场/体育场/地形)抬高俯角: 20° 平视下 70m 长、7m 宽的路在侧向视角里压成一根细线
    # (判官: "路细如发丝, 几乎拍丢")。用主体点高度 10~90 分位跨度 / 水平跨度判扁平, 路灯/旗杆这类少量高点不影响。
    if render_rungs.RUNG == 0 and len(Pcore) > 10:
        _fr, _occ, _ed = _flat_elev(Pcore)
        print("FRAMING_ELEVCHK flat=%.3f occ=%.2f -> %.0f deg" % (_fr, _occ, _ed))
        if _ed != ELEV_DEG:
            elev = math.radians(_ed)
            print("FRAMING_ELEV flat=%.3f occ=%.2f -> %.0f deg" % (_fr, _occ, _ed))

    ceil, cbox, walls_ok = cut_plan(Pcore) if render_rungs.RUNG == 0 else ([], None, False)
    for n in ceil:
        if bpy.data.objects.get(n):
            bpy.data.objects[n].hide_render = True
    if ceil:
        print("FRAMING_CUT_CEIL", sorted(ceil))
    clip0 = cam.data.clip_start
    # V3.1.6: 被排除出取景、但仍渲染的物体(墙垛/花箱/围栏), 其包围盒可能把某个视角的相机整个包住, 渲出一张纯黑帧
    # (gemini q00686 的 az=135 相机落在 Architectural_Wall 内部)。逐视角检查, 包住相机的物体该视角隐藏。
    dgc = bpy.context.evaluated_depsgraph_get()
    drop_box = []
    for n in sorted(dropped):
        ob = bpy.data.objects.get(n)
        if ob is None or ob.type != 'MESH' or ob.hide_render:
            continue
        mw = ob.evaluated_get(dgc).matrix_world
        pp = np.array([tuple(mw @ Vector(cc)) for cc in ob.bound_box])
        drop_box.append((n, pp.min(0), pp.max(0)))
    shell_obs = []
    if render_rungs.RUNG == 0:
        for s in CORE_SHELLS:
            ob = bpy.data.objects.get(s['name'])
            if ob is not None and ob.type == 'MESH' and not ob.modifiers:
                shell_obs.append((ob, ob.data.copy()))
        # V3.1.6: 布景里"多面墙合一"的厚壳(minimax q00063 的 Walls_Plaster: 背墙 + 侧墙一个网格, 被排除出取景)。
        # 旧做法是相机在壳的包围盒外时把近裁剪面推到主体最近点: 斜 45° 时裁剪面把墙斜着切开, 画面里留一条黑色墙芯;
        # 相机落进 L 形墙的包围盒(其实在侧墙外面)时干脆不剖, 整张拍到侧墙。改成和取景内厚壳一样逐视角删掉朝相机一侧的墙面。
        if cbox is not None:
            _blo, _bhi = cbox
            _H = float(_bhi[2] - _blo[2])
            for o in CUT_POOL:
                ext = o['hi'] - o['lo']
                if os.environ.get("B3_DBG"):
                    _ob = bpy.data.objects.get(o['name'])
                    print("DBGSHELL %s ext=%s H=%.2f flat=%.3f env=%s roof=%.2f" % (o['name'][:30], np.round(ext, 1), _H, o['flat'],
                          bool(np.all(o['lo'][:2] < _blo[:2]) and np.all(o['hi'][:2] > _bhi[:2])),
                          _roof_cover(_ob, _blo, _bhi) if _ob is not None and _ob.type == 'MESH' else -1))
                if o['name'] in ceil or float(ext[2]) < 0.5 * _H:
                    continue
                if not (np.all(o['lo'][:2] < _blo[:2]) and np.all(o['hi'][:2] > _bhi[:2])):
                    continue
                if o['flat'] < 0.12:
                    # 2026-11-23: 扁长的建筑外壳(astra q02010 158×100×14m 展厅把 97m 列车整个罩住, 最短轴/最长轴 0.09)
                    # 按尺寸比例算"薄板", 以前直接跳过, 四个视角拍到的全是展厅屋面。只在它**在主体正上方有顶**时按壳剖:
                    # 高于主体顶的水平面盖住主体占地 ≥ 30%。起伏地形/草地在主体头顶没有东西, 不会命中。
                    _ob = bpy.data.objects.get(o['name'])
                    if _ob is None or _ob.type != 'MESH' or _roof_cover(_ob, _blo, _bhi) < 0.3:
                        continue
                ob = bpy.data.objects.get(o['name'])
                # 倒角/加权法线这类只修饰已有面的修改器不影响按面剖(q02010 展厅壳带 BEVEL+WEIGHTED_NORMAL)
                if ob is not None and ob.type == 'MESH' and all(m.type in SHELL_SAFE_MODS for m in ob.modifiers) \
                        and ob.data.users == 1 and not _pure_volume(ob):
                    shell_obs.append((ob, ob.data.copy()))
                    POOL_SHELLS.add(o['name'])
                    if o['flat'] < 0.12 or ob.modifiers:
                        print("FRAMING_POOLSHELL_NEW %s flat=%.3f mods=%s" % (o['name'], o['flat'], [m.type for m in ob.modifiers]))
            if POOL_SHELLS:
                print("FRAMING_POOLSHELL", sorted(POOL_SHELLS))
    if shell_obs:
        print("FRAMING_SHELLS", sorted(ob.name for ob, _ in shell_obs))
    if os.environ.get('B3_PLANONLY'):      # 调试: 只看取景主体组成与剖切方案, 不渲染
        print("RENDER_DONE planonly")
        return

    enc_objs, inner_vis = [], {}
    if render_rungs.RUNG == 0 and model_cam_pos is not None and cbox is not None:
        try:
            enc_objs = _enclosed_objs(sc, set(hide_names) | set(dropped), ceil)
            print("FRAMING_ENCOBJS n=%d" % len(enc_objs))
        except Exception as ex:
            print("FRAMING_ENCOBJS_ERR", ex)
    for az in AZIMUTHS:
        a = math.radians(az)
        dir_v = Vector((math.cos(elev) * math.cos(a),
                        math.cos(elev) * math.sin(a),
                        math.sin(elev)))
        c, d, worst = fit_view_guarded(cam, Pcore, center, dir_v, dist0, lens, sensor)
        # 相机默认远裁剪面只有 100m: 取景到大场景(千米级地台/地形)时 d 远超它, 主体整个被裁掉,
        # 渲出一张纯底色空帧(4 视角逐字节相同), 下游判官会把"我们的相机没拍到"判成"模型没建出东西"。
        # 只放大不缩小, 故距离 <100m 的场景成像不变。
        cam.data.clip_end = max(cam.data.clip_end, d * (4.0 if render_rungs.RUNG == 0 else 10.0))
        if render_rungs.RUNG >= 1:
            cam.data.clip_start = min(cam.data.clip_start, 0.001)
        # 室内/展厅类: 剖掉挡在相机与主体之间的墙(见 cut_plan)
        cam_pos = np.array(cam.location)
        if render_rungs.RUNG == 0:
            walls, shell = view_occluders(cam_pos, np.array(c) + np.array(dir_v) * 0.6 * radius, cbox, ceil, walls_ok,
                                          np.array(c), np.array([math.cos(a), math.sin(a)]))
        else:
            walls, shell = [], False
        walls = list(walls)
        for ob_s, orig_s in shell_obs:
            k = cut_shell_view(ob_s, orig_s, (math.cos(a), math.sin(a)), both=ob_s.name in POOL_SHELLS)
            print("FRAMING_SHELLCUT az=%d %s faces=%d" % (az, ob_s.name, k))
        for n, blo, bhi in drop_box:
            if n not in walls and bool(np.all(cam_pos > blo - 0.05) and np.all(cam_pos < bhi + 0.05)):
                walls.append(n)
                print("FRAMING_CAMIN az=%d %s" % (az, n))
        for n in walls:
            if bpy.data.objects.get(n):
                bpy.data.objects[n].hide_render = True
        if shell:
            Pm = SHELL_INNER if (shell == 'core' and SHELL_INNER is not None) else Pcore
            dmin = float(((cam_pos - Pm) @ np.array(dir_v)).min())
            cam.data.clip_start = min(max(clip0, dmin - 0.05 * radius), cam.data.clip_end * 0.5)
        if walls or shell:
            print("FRAMING_CUT az=%d walls=%s shell_clip=%s" % (az, sorted(walls), shell))
        print("FRAMING_VIEW az=%d look=(%.3f,%.3f,%.3f) dist=%.3f fill=%.3f%s" % (
            az, c[0], c[1], c[2], d, worst, "" if worst <= 1.0 else "  OVERFLOW"))
        if enc_objs and az in (45, 225):
            try:
                inner_vis[az] = _inner_visible(sc, enc_objs, cam_pos, dir_v, cam.data.clip_start)
                print("FRAMING_INNERVIS az=%d vis=%.3f" % (az, inner_vis[az]))
            except Exception as ex:
                print("FRAMING_INNERVIS_ERR", ex)
        sc.render.filepath = f"{out_dir}/view_{az:03d}.png"
        bpy.ops.render.render(write_still=True)
        print("RENDERED", sc.render.filepath)
        for n in walls:
            if bpy.data.objects.get(n):
                bpy.data.objects[n].hide_render = False
        cam.data.clip_start = clip0
    aside_info = None
    if render_rungs.RUNG == 0 and ASIDE and not os.environ.get('B3_NO_ASIDE'):
        try:
            aside_info = render_aside(sc, cam, center, elev, out_dir, dropped)
        except Exception as ex:
            print("FRAMING_ASIDE_ERR", ex)
    subject_info = None
    if render_rungs.RUNG == 0 and not os.environ.get('B3_NO_SUBJECT'):
        try:
            subject_info = render_subject(sc, cam, Pcore, out_dir)
        except Exception as ex:
            print("FRAMING_SUBJECT_ERR", ex)
    cam_in = False
    if render_rungs.RUNG == 0 and cbox is not None and model_cam_pos is not None:
        _cobs = [bpy.data.objects[n] for n in ceil if bpy.data.objects.get(n)]
        for o in _cobs:
            o.hide_render = False          # 外景剖掉的天花板也算头顶遮盖
        cam_in = _cam_enclosed(sc, model_cam_pos, cbox[0], cbox[1])
        for o in _cobs:
            o.hide_render = True
    if render_rungs.RUNG == 0 and (ROOM or cam_in) and cbox is not None:
        try:
            for ob_s, orig_s in shell_obs:
                cut_shell_view(ob_s, orig_s, None, both=ob_s.name in POOL_SHELLS)
            _sp = float(max(cbox[1][0] - cbox[0][0], cbox[1][1] - cbox[0][1]))
            _lv = _room_levels(sc, cbox[0], cbox[1])
            # V3.1.6: 层高用实测(地面到其上第一层顶棚); 没有顶棚或测不出时退回包围盒高度
            _hh = float(_lv[1] - _lv[0]) if (_lv[1] is not None and _lv[2] >= 0.5) else float(cbox[1][2] - (_lv[0] if _lv[0] is not None else cbox[0][2]))
            _ok = (ROOM_STRICT or ROOM_CEIL) and 3.5 <= _sp <= 15.0 and 2.2 <= _hh <= 8.0 and _lv[0] is not None   # 须有墙围合或天花板(厚壳), 且是房间尺度: 人物/载具/机械臂/空间站/道路不进
            if not _ok and CORE_SHELLS and 8.0 <= _sp <= 15.0 and 2.2 <= _hh <= 8.0 and _lv[0] is not None:      # 整体厚壳房间(无独立墙/天花板): 实测围合才算
                _ok = _enclosed(sc, cbox[0], cbox[1], _lv[0])
            # 2026-11-23: 模型相机在围合体里(车厢/机舱/隧道): 跨度不设上限, 135/315 换成室内机位, 45/225 保留外景
            _azs = AZIMUTHS
            if not _ok and cam_in and 2.0 <= _hh <= 8.0 and _lv[0] is not None:
                _ok, _azs = True, [a for a in AZIMUTHS if a in (135, 315)]
                # 12-01: 外景 45/225 几乎看不到围合内的东西(q01487 车厢只剩一个封闭盒子) -> 4 个视角全用室内机位
                if len(inner_vis) == 2 and float(np.mean(list(inner_vis.values()))) < INNER_VIS_MAX:
                    _azs = list(AZIMUTHS)
                    print("FRAMING_INNERVIS mean=%.3f < %.2f -> all interior" % (float(np.mean(list(inner_vis.values()))), INNER_VIS_MAX))
                global INT_NARROW
                INT_NARROW = True
            print("FRAMING_INTGATE strict=%s ceil=%s caminside=%s span=%.1f H=%.1f -> %s" % (
                ROOM_STRICT, ROOM_CEIL, cam_in, _sp, _hh, ("interior set %s" % _azs) if _ok else "exterior kept"))
            if _ok and not os.environ.get('B3_NO_INTSET'):
                nk = render_interior_set(sc, cam, Pcore, cbox, out_dir, _azs, _lv, ceil)
                print("FRAMING_INTSET used=%d/%d" % (nk, len(_azs)))
            render_interior(sc, cam, Pcore, cbox, out_dir)
        except Exception as ex:
            print("FRAMING_INTERIOR_ERR", ex)
    # 渲后自检(Blender 自带 numpy, 宿主 python 不必有): 4 张逐字节相同 或 全部灰度标准差 < 2 = 空帧
    rows, hashes = [], set()
    for az in AZIMUTHS:
        fp = f"{out_dir}/view_{az:03d}.png"
        if not os.path.exists(fp):
            rows.append({"az": az, "exists": False}); continue
        hashes.add(hashlib.md5(open(fp, "rb").read()).hexdigest())
        im = bpy.data.images.load(fp); im.pixels[0]
        a = np.asarray(im.pixels[:], dtype=np.float32).reshape(-1, 4)
        rows.append({"az": az, "exists": True, "std": round(float(a[:, :3].mean(1).std() * 255), 2)})
        bpy.data.images.remove(im)
    ex = [r for r in rows if r["exists"]]
    blank = (len(ex) == 4 and len(hashes) == 1) or (bool(ex) and max(r["std"] for r in ex) < 2.0)
    json.dump({"rung": render_rungs.RUNG, "engine": ENGINE, "views": rows, "n_views": len(ex), "blank": bool(blank),
               "aside": aside_info, "scenecam": scenecam_info, "subject": subject_info},
              open(f"{out_dir}/render_report.json", "w"), ensure_ascii=False)
    print("RENDER_DONE", out_dir, "blank=%s" % blank)

main()
