# Stage 1: Build Rayon-parallel Rust native kernel (.so)
FROM rust:1.85-slim AS rust-builder
WORKDIR /build/native/reconciler_native
COPY native/reconciler_native/Cargo.toml ./Cargo.toml
COPY native/reconciler_native/src ./src
RUN cargo build --release

# Stage 2: Minimal Python runtime serving CLI & Streamlit explorer
FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# libgomp1 is required by LightGBM at runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY app ./app
COPY configs ./configs
COPY reports ./reports
COPY figures ./figures
COPY scripts ./scripts
COPY --from=rust-builder /build/native/reconciler_native/target/release/libreconciler_native.so \
    /app/native/reconciler_native/target/release/libreconciler_native.so

RUN pip install --upgrade pip \
    && pip install . \
    && useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app

USER appuser
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl --fail http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "app/simulator.py", "--server.address=0.0.0.0", "--server.port=8501"]
