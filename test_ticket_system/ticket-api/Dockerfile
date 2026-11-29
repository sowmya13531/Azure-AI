# ---------------------------------------------------------------------------
# Dockerfile for ticket-api
#
# Same shape as system-check/Dockerfile. Two containers, two jobs:
#   ticket-api    the front door people call
#   system-check  the diagnostics the workflow calls
# ---------------------------------------------------------------------------

FROM python:3.12-slim

WORKDIR /app

# Requirements first so the slow pip layer stays cached when only code changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .

EXPOSE 8001

# Inside Docker, localhost means "this container". To reach the Durable app
# running on your machine, override this at run time:
#   docker run -e DURABLE_APP_URL=http://host.docker.internal:7071 ...
ENV DURABLE_APP_URL=http://localhost:7071

# --host 0.0.0.0 is REQUIRED, or "docker run -p" appears broken.
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8001"]
