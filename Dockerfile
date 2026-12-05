# The API (src/api/app.py) for the cloud deploy (step 17). The chunks come from Postgres
# (DATABASE_URL); the image holds no secrets, no data files and no policy PDFs.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
RUN useradd --create-home app
USER app

EXPOSE 8000
CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
