FROM python:3.11.14-slim-bookworm
WORKDIR /app
ENV PYTHONUNBUFFERED=1 MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY src src
COPY algorithms algorithms
COPY run.py .
COPY docs/results/manifest.json docs/results/manifest.json
ARG GIT_COMMIT
ARG IMAGE_TAG=residual-statarb:1
ENV STATARB_COMMIT=$GIT_COMMIT STATARB_IMAGE=$IMAGE_TAG
ENTRYPOINT ["python", "run.py"]
CMD ["demo"]
