# ---------------------------------------------------------------------------
# Dockerfile for system-check-service
#
# WHAT DOCKER DOES
# A Dockerfile is a recipe. "docker build" follows the recipe and produces an
# image: a frozen filesystem containing Python, our dependencies, and our code.
# "docker run" starts a container from that image: an isolated process with its
# own filesystem and its own network port.
#
# Why this matters here: the exact same image runs on your laptop and on Azure
# Container Apps. Nothing about the code changes between the two.
# ---------------------------------------------------------------------------

# Start from a small official Python image. "slim" means no build toolchain.
FROM python:3.12-slim

# Every command below runs inside /app in the image.
WORKDIR /app

# Copy requirements FIRST, install them, THEN copy the code.
# Docker caches each step. If only app.py changes later, the slow pip install
# layer is reused from cache and the rebuild takes about a second.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .

# Documentation only. This does NOT publish the port; "docker run -p" does.
EXPOSE 8000

# Which mock scenario to serve when the caller does not specify one.
ENV DEFAULT_SCENARIO=vpn_down

# The command that runs when the container starts.
# --host 0.0.0.0 is REQUIRED. The uvicorn default of 127.0.0.1 would only
# accept connections from inside the container, and "docker run -p" would
# appear to be broken.
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
