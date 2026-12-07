# CPU image for inspection and tests only; no training/CUDA.
FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[dev]"
COPY configs ./configs
COPY tests ./tests
COPY scripts ./scripts
CMD ["python", "-m", "pytest", "-q"]
