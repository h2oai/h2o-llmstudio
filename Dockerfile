FROM 353750902984.dkr.ecr.us-east-1.amazonaws.com/thirdparty-chainguard-python312:latest-fips-dev

ARG DEBIAN_FRONTEND=noninteractive
ARG CUDA_MAJOR_VERSION=13
ARG CUDA_MINOR_VERSION=0

ENV NVIDIA_DRIVER_CAPABILITIES="compute,utility"
ENV NVIDIA_VISIBLE_DEVICES="all"

USER root

RUN apk update \
    && apk add wget \
    && wget -O /etc/apk/keys/chainguard-extras.rsa.pub https://packages.cgr.dev/extras/chainguard-extras.rsa.pub \
    && echo "https://packages.cgr.dev/extras" | tee -a /etc/apk/repositories \
    && apk update \
    && apk add --no-cache \
    nvidia-cuda-cudart-${CUDA_MAJOR_VERSION}.${CUDA_MINOR_VERSION} \
    nvidia-cuda-nvcc-${CUDA_MAJOR_VERSION}.${CUDA_MINOR_VERSION} \
    make \
    curl \
    git \
    patch

# The -dev base's system pip is unused; scanners read its vendored SBOM
# (pip/_vendor/bom.cdx.json) as installed setuptools 70.3.0. py3-pip-wheel stays for ensurepip.
RUN apk del py3.12-pip py3.12-pip-base

WORKDIR /workspace

ENV CUDA_HOME=/usr/local/cuda-${CUDA_MAJOR_VERSION}.${CUDA_MINOR_VERSION}
ENV PATH=$CUDA_HOME/bin:$PATH
ENV LD_LIBRARY_PATH=$CUDA_HOME/lib64

# Install uv and python dependencies. Unused native libraries are removed:
# pyarrow Flight bundles gRPC, OpenSSL and a hardcoded certificate, Pillow's
# FreeType font support bundles a vulnerable Brotli decoder, and Pillow's ImageMath
# can crash the process.
RUN curl -LsSf https://astral.sh/uv/0.13.7/install.sh | sh
RUN --mount=type=bind,src=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,src=uv.lock,target=uv.lock \
    /root/.local/bin/uv sync --frozen --no-cache --no-dev \
    && cd /workspace/.venv/lib/python3.12/site-packages \
    && rm pyarrow/*flight*.so* \
    PIL/_imagingft*.so \
    PIL/_imagingmath*.so \
    pillow.libs/libfreetype-*.so* \
    pillow.libs/libharfbuzz-*.so* \
    pillow.libs/libbrotli*.so*

# Apply source patches to installed third-party packages. See patches/ for why
# each one exists; they are removed once the fix is released upstream.
RUN --mount=type=bind,src=patches,target=/tmp/patches \
    SITE_PACKAGES=$(/workspace/.venv/bin/python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])") \
    && for p in /tmp/patches/*.patch; do \
        [ -e "$p" ] || continue; \
        echo "Applying $(basename "$p") ..."; \
        patch -d "$SITE_PACKAGES" -p1 --forward -r - < "$p" \
            || { [ $? -eq 1 ] && echo "  (already applied, skipping)"; }; \
    done

# Add the venv to the PATH
ENV PATH=/workspace/.venv/bin:$PATH

# We need to create a mount point for the user to mount their volume
# All persistent data lives in /mount
RUN mkdir -p /mount && chown -R nonroot:nonroot /mount
ENV H2O_LLM_STUDIO_WORKDIR=/mount

# Download the demo datasets and place in the /workspace/demo directory
# Set the environment variable for the demo datasets
ENV H2O_LLM_STUDIO_DEMO_DATASETS=/workspace/demo
COPY --chown=nonroot:nonroot ./llm_studio/download_default_datasets.py /workspace/
RUN python download_default_datasets.py

COPY --chown=nonroot:nonroot ./llm_studio /workspace/llm_studio
COPY --chown=nonroot:nonroot ./prompts /workspace/prompts
COPY --chown=nonroot:nonroot ./model_cards /workspace/model_cards
COPY --chown=nonroot:nonroot ./LICENSE /workspace/LICENSE
COPY --chown=nonroot:nonroot ./entrypoint.sh /workspace/entrypoint.sh
COPY --chown=nonroot:nonroot ./pyproject.toml /workspace/pyproject.toml

ENV HF_HOME=/mount/huggingface
ENV TRITON_CACHE_DIR=/mount/.triton/cache
ENV H2O_WAVE_DATA_DIR=/mount/wave_data
ENV HF_HUB_DISABLE_TELEMETRY=1
ENV DO_NOT_TRACK=1

# Set the environment variables for the wave server
ENV H2O_WAVE_APP_ADDRESS=http://127.0.0.1:8756
ENV H2O_WAVE_MAX_REQUEST_SIZE=25MB
ENV H2O_WAVE_NO_LOG=true
ENV H2O_WAVE_PRIVATE_DIR="/download/@/mount/output/download"

# Make the entrypoint.sh script executable
RUN chmod 755 /workspace/entrypoint.sh

EXPOSE 10101

USER nonroot

ENTRYPOINT [ "/workspace/entrypoint.sh" ]
