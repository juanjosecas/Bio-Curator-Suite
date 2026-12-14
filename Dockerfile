FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir '.[singlecell]'
USER 65534:65534
ENTRYPOINT ["bio-curate"]
