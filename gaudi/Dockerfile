# ESMFold2 on Intel Gaudi (HPU), from the esmfold2-gaudi fork.
# Build from the repo root:
#   docker build -f gaudi/Dockerfile -t ghcr.io/kuiper69/esmfold2-gaudi:<tag> .
# Model weights are not baked in: they download to $HF_HOME at run time.
ARG BASE_IMAGE=intel/gaudi-pytorch-installer:1.24.2-481-ptfork-2.13.0-ubuntu24.04
FROM ${BASE_IMAGE}
LABEL org.opencontainers.image.source="https://github.com/kuiper69/esmfold2-gaudi"

# Habana's torch build and plugins come from the base image. Pin every torch/habana
# package at its installed version so pip can never replace them.
RUN python3 -m pip list --format=freeze \
      | grep -iE '^[^=]*(torch|habana)[^=]*==' > /opt/habana-constraints.txt \
 && cat /opt/habana-constraints.txt

# Same layout as the verified pod setup: a venv that sees the system (Habana) packages.
RUN apt-get update && apt-get install -y --no-install-recommends python3.12-venv git \
 && rm -rf /var/lib/apt/lists/* \
 && python3 -m venv --system-site-packages /opt/venv
ENV PATH=/opt/venv/bin:$PATH


# Editable install, so esm.__file__ points into the repo and the wrapper can record the git commit.
COPY . /opt/esmfold2-gaudi
RUN pip install --no-cache-dir -c /opt/habana-constraints.txt -e /opt/esmfold2-gaudi \
 && python -c "import torch, esm.models.esmfold2; print('torch', torch.__version__)"

WORKDIR /opt/esmfold2-gaudi
CMD ["bash"]
