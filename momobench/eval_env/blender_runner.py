import bpy, sys, os, traceback

# 执行模型生成的 bpy 脚本并保存 .blend。
# 用法: run_blender --background --python blender_runner.py -- <script.py> <out.blend> <log.txt>
argv = sys.argv[sys.argv.index('--') + 1:]
script_path, out_blend, log_path = argv[0], argv[1], argv[2]

# 工厂空场景
try:
    bpy.ops.wm.read_factory_settings(use_empty=True)
except Exception:
    pass

status = "OK"
err = ""
code = open(script_path).read()
g = {"__name__": "__main__", "bpy": bpy}
try:
    exec(compile(code, script_path, "exec"), g)
except SystemExit:
    pass
except Exception:
    status = "EXEC_ERROR"
    err = traceback.format_exc()

# 不管脚本内部是否已保存，这里统一另存到评测路径
saved = False
try:
    os.makedirs(os.path.dirname(out_blend), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=out_blend)
    saved = os.path.exists(out_blend)
except Exception:
    err += "\n[SAVE_ERROR]\n" + traceback.format_exc()
    status = status if status != "OK" else "SAVE_ERROR"

# 统计 mesh 物体/面数，便于判断是否生成了实体
nmesh = sum(1 for o in bpy.data.objects if o.type == 'MESH')
nfaces = sum(len(o.data.polygons) for o in bpy.data.objects if o.type == 'MESH' and o.data)
with open(log_path, "w") as f:
    f.write(f"STATUS={status}\nSAVED={saved}\nMESH_OBJS={nmesh}\nFACES={nfaces}\n")
    if err:
        f.write("\n==== ERROR ====\n" + err)
print(f"RUNNER_DONE status={status} saved={saved} mesh={nmesh} faces={nfaces}")
