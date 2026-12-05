FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# Create non-root user and owner-writable output/cache directories
RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /out /tmp/matplotlib \
    && chown -R appuser:appuser /out /tmp/matplotlib \
    && chmod 0755 /out \
    && chmod 1777 /tmp/matplotlib

# Install strictly hash-pinned dependencies (including setuptools for --no-build-isolation)
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --require-hashes -r /app/requirements.txt

COPY pyproject.toml README.md SUBMISSION.md /app/
COPY data/ /app/data/
COPY src/ /app/src/
COPY tests/ /app/tests/

# Install package without build isolation so zero unpinned network fetches occur; keep /app read-only to appuser
RUN pip install --no-cache-dir --no-build-isolation --no-deps -e /app \
    && chmod -R a+rX /app

USER appuser

ENTRYPOINT ["yubi-val"]
CMD ["run", "--output-dir", "/out"]
