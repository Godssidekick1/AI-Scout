# AI Scout backend for a free Hugging Face Docker Space.
# deploy/upload_space.py stages this file at the Space's root next to the code and data/.
FROM python:3.12-slim

RUN useradd -m -u 1000 user
WORKDIR /app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .
USER user

# Secrets (GOOGLE_API_KEY, optional SERPER_API_KEY) are set in the Space's settings, never here.
ENV HOME=/home/user \
    PYTHONUNBUFFERED=1 \
    CACHE_DIR=data \
    GEMINI_MODEL=gemini-2.5-flash \
    ENABLE_API_FOOTBALL=false \
    ENABLE_UNDERSTAT=true \
    ENABLE_TRANSFERMARKT=true \
    ENABLE_EA_FC=true \
    ENABLE_NEWS_SEARCH=true

EXPOSE 7860
CMD ["python", "-m", "api.server", "--host", "0.0.0.0", "--port", "7860"]
