# The API and the demo frontend in one container.
#   docker build -t engine-health .
#   docker run -p 8000:8000 engine-health        then open http://127.0.0.1:8000
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# CPU-only torch first: the default Linux wheel brings several GB of GPU libraries
COPY requirements.txt ./requirements.txt
COPY api/requirements.txt ./api/requirements.txt
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt -r api/requirements.txt

COPY . .

RUN useradd --create-home app
USER app

# Hosts set PORT; locally it is 8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
