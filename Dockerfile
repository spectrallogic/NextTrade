FROM node:22-alpine AS ui
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm install
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
RUN useradd --create-home --uid 10001 nexttrade
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.txt
COPY backend /app/backend
COPY --from=ui /ui/dist /app/frontend/dist
COPY README.md /app/README.md
COPY docs /app/docs
ENV PYTHONPATH=/app/backend \
    NEXTTRADE_MODE=demo \
    NEXTTRADE_LIVE_TRADING_ENABLED=false
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"
USER nexttrade
CMD ["uvicorn", "nexttrade.main:app", "--host", "0.0.0.0", "--port", "8000"]
