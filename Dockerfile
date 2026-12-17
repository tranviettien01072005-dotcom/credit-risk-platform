# ----- Stage 1: build the Vite dashboard -------------------------------------------------------
FROM node:22-alpine AS web
WORKDIR /web
COPY dashboard/package*.json ./
RUN npm ci || npm install
COPY dashboard/ ./
RUN npm run build

# ----- Stage 2: runtime image with API + dashboard + pipeline code ----------------------------
FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CRIP_DATA_SOURCE=auto
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY docs ./docs
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir . \
    && useradd --create-home --shell /bin/bash crip

# built SPA is served by FastAPI at /app when dashboard/dist exists
COPY --from=web /web/dist ./dashboard/dist
# generated artifacts/reports/data are mounted or produced by the pipeline at runtime
RUN mkdir -p data/raw data/processed artifacts reports && chown -R crip:crip /app
USER crip

EXPOSE 8000
# First run: docker run --rm -v crip_data:/app/data -v crip_art:/app/artifacts -v crip_rep:/app/reports IMAGE \
#   python -m crip audit && python -m crip train && python -m crip analyze
# Then:      docker run -p 8000:8000 -v ... IMAGE
CMD ["python", "-m", "crip", "serve", "--host", "0.0.0.0", "--port", "8000"]
