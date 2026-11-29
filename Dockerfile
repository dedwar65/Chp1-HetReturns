FROM python:3.10-slim

WORKDIR /app

# Pinned dependencies first, so the layer is cached when only code changes
COPY binder/requirements.txt binder/requirements.txt
RUN pip install --no-cache-dir -r binder/requirements.txt

COPY . /app
RUN chmod +x reproduce.sh reproduce_min.sh

# Full reproduction by default; use `docker run ... ./reproduce_min.sh` for the quick check
CMD ["bash", "reproduce.sh"]
