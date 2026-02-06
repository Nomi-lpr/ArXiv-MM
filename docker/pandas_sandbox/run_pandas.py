# docker/pandas_sandbox/run_pandas.py
import sys

if len(sys.argv) < 2:
    print("Usage: python run_pandas.py /app/snippet.py")
    sys.exit(1)

script_path = sys.argv[1]

# 把代码文件当作主脚本执行
with open(script_path, "r", encoding="utf-8") as f:
    code = f.read()

# 提前在这里准备好全局命名空间（容器里已经有 pandas 依赖）
globals_dict = {}
try:
    exec(compile(code, script_path, "exec"), globals_dict)
except Exception as e:
    # 让错误直接打印到 stdout/stderr，宿主那边会看到
    print(f"Error in user code: {e}")
    sys.exit(1)