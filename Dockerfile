FROM python:3.11-slim

WORKDIR /app
ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8080

COPY requirements-app.txt .
RUN pip install -r requirements-app.txt

COPY src ./src
# Only the precomputed files build_app_data.py writes (never data/raw).
COPY app_data/themes.json app_data/insights.csv app_data/clusters.csv app_data/eval.json ./app_data/
# Extraction prompts, used by the "Try a ticket" tab.
COPY prompts/extract_*.txt ./prompts/

EXPOSE 8080
CMD ["sh", "-c", "exec streamlit run src/sti/app.py --server.port=${PORT:-8080} --server.address=0.0.0.0 --server.headless=true --browser.gatherUsageStats=false"]
