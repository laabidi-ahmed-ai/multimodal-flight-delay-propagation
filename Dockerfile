# syntax=docker/dockerfile:1

# The API in a container: its code, its packages (CPU only) and the frozen models.
#
#     docker build -t aeroguard-api .
#     docker run --rm -p 8000:8000 aeroguard-api      (then open http://127.0.0.1:8000/docs)
#
# The build downloads the packages and the models; the container itself needs no internet. Only
# POST /predict?llm=true calls it, with the key of a file that never enters the image:
#
#     docker run --rm -p 8000:8000 --env-file .env aeroguard-api      (see .env.example)

# ---- the models: one file of the GitHub Release models-v1 ----------------------------------------
FROM python:3.12-slim AS models
# The build stops if the file is not the one with this SHA-256
ADD --checksum=sha256:854f1c0dadf17fab84e891111e04b9aa76f22697412c3ca4301a1ec7b1df99eb \
    https://github.com/laabidi-ahmed-ai/multimodal-flight-delay-propagation/releases/download/models-v1/aeroguard-models-v1.tar.gz \
    /models.tar.gz
# The archive was made on Windows, where every file is marked as writable by everyone: not kept
RUN mkdir /models && tar -xzf /models.tar.gz -C /models --no-same-permissions

# ---- the service ---------------------------------------------------------------------------------
FROM python:3.12-slim
WORKDIR /app

# The packages come before the code: a change in the code does not install them again.
# - PyTorch first, from the index of its CPU builds: on Linux the usual index gives the GPU build
#   (several GB). pip then keeps it when it reads the whole list.
# - xgboost-cpu is the same version of XGBoost without its GPU library (207 MB).
COPY requirements-api.txt .
RUN grep -E '^torch(vision)?==' requirements-api.txt > /tmp/torch.txt \
    && sed 's/^xgboost==/xgboost-cpu==/' requirements-api.txt > /tmp/packages.txt \
    && pip install --no-cache-dir -r /tmp/torch.txt --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r /tmp/packages.txt \
    && rm /tmp/torch.txt /tmp/packages.txt

COPY --from=models /models /models
COPY src src
COPY sql sql

# Not root: the service can read the code and the models, not change them. The only file it writes
# is matplotlib's list of fonts.
RUN useradd --create-home aeroguard
USER aeroguard
ENV AEROGUARD_BUNDLE=/models/serving MPLCONFIGDIR=/tmp/matplotlib

EXPOSE 8000
# "healthy" = the models are loaded and the service answers
HEALTHCHECK --start-period=60s --interval=30s --timeout=5s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"]
CMD ["python", "-m", "uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
