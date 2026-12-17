# CPU image for inspection and tests only; no training/CUDA.
# EXTRAS picks the optional dependencies: "dev" (default) runs the torch-free tests and
# skips the rest; "model,dev" also installs CPU PyTorch, as CI does.
#   docker build -t petct .
#   docker build --build-arg EXTRAS=model,dev -t petct-model .
FROM python:3.11-slim
ARG EXTRAS=dev
RUN useradd --create-home --uid 1000 petct
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN case ",${EXTRAS}," in \
      *,model,*) pip install --no-cache-dir "torch<2.16" --index-url https://download.pytorch.org/whl/cpu ;; \
    esac \
    && pip install --no-cache-dir -e ".[${EXTRAS}]"
COPY configs ./configs
COPY tests ./tests
COPY scripts ./scripts
RUN chown -R petct:petct /app
USER petct
CMD ["python", "-m", "pytest", "-q"]
