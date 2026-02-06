# docker/pandas_sandbox/Dockerfile
FROM python:3.11-slim

# 基本依赖
RUN pip install --no-cache-dir pandas numpy pyarrow

# 创建工作目录
WORKDIR /app

# 拷贝执行脚本
COPY run_pandas.py /app/run_pandas.py

# 默认命令（实际会在 docker run 里覆盖）
CMD ["python", "/app/run_pandas.py"]