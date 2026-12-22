export BL_SYSROOT=/opt/b3bench/sysroot
export BL_BIN=/opt/b3bench/eval_env/blender-5.0.1-linux-x64/blender
run_blender(){ LD_LIBRARY_PATH="$BL_SYSROOT:$LD_LIBRARY_PATH" "$BL_BIN" "$@"; }
