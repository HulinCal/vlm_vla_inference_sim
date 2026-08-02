#!/usr/bin/env bash
# 启动脚本：解决 conda 旧版 libstdc++ (GLIBCXX_3.4.29) 与 llama_cpp CUDA 库
# (需要 GLIBCXX_3.4.30+) 的冲突 —— 强制预加载系统的新版 libstdc++.so.6。
set -e
cd "$(dirname "$0")"

# 系统库路径（Ubuntu/Debian 标准）；若不存在则尝试自动探测。
SYS_LIB="/usr/lib/x86_64-linux-gnu/libstdc++.so.6"
if [ ! -f "$SYS_LIB" ]; then
    SYS_LIB="$(gcc -print-file-name=libstdc++.so.6 2>/dev/null || true)"
fi

if [ -n "$SYS_LIB" ] && [ -f "$SYS_LIB" ]; then
    export LD_PRELOAD="$SYS_LIB${LD_PRELOAD:+:$LD_PRELOAD}"
    echo "[run.sh] LD_PRELOAD=$SYS_LIB"
else
    echo "[run.sh] 警告：未找到系统 libstdc++.so.6，跳过预加载。"
fi

exec python3 app.py "$@"
