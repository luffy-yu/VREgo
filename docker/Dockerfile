# VREgo image: preprocessing, training and the simulated evaluation.
#
# Runs setup.sh inside the conda env it expects, then pins what drifted and adds MuJoCo and the
# simulated arm.
#
# Build context is the repo root:
#   docker build -f docker/Dockerfile -t vrego:latest .
#
# Only requirements.txt and setup.sh are copied in. The source tree is bind-mounted at run
# time (see docker/run.sh), so editing code never invalidates the ~15 min install layer.

FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1

# git/curl/unzip: setup.sh pip-installs from GitHub, and AriaCam.py shells out to
#                 `curl` + `unzip` to fetch Aria devignetting masks on first run.
# ffmpeg, libgl1, libglib2.0-0: OpenCV / imageio video I/O.
# libegl1, libosmesa6*, libglfw3: headless OpenGL for the MuJoCo simulation. Docker Desktop
#                 on WSL2 exposes CUDA but not NVIDIA EGL, so software GL must be available.
RUN apt-get update && apt-get install -y --no-install-recommends \
        git curl wget unzip ca-certificates build-essential cmake \
        ffmpeg libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
        libegl1 libgles2 libgl1-mesa-dri libosmesa6 libosmesa6-dev libglfw3 \
    && rm -rf /var/lib/apt/lists/*

# --- conda env `vrego` (python 3.11) -------------------------------------------------------
RUN curl -fsSL -o /tmp/miniforge.sh \
        https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh \
    && bash /tmp/miniforge.sh -b -p /opt/conda \
    && rm /tmp/miniforge.sh \
    && /opt/conda/bin/conda create -n vrego python=3.11 -y \
    && /opt/conda/bin/conda clean -afy

# Make the env the default interpreter. setup.sh refuses to run unless CONDA_DEFAULT_ENV is
# set to a non-base env, and it locates python/pip with `which`, so PATH order matters.
ENV CONDA_DEFAULT_ENV=vrego \
    CONDA_PREFIX=/opt/conda/envs/vrego \
    PATH=/opt/conda/envs/vrego/bin:/opt/conda/bin:$PATH

# --- installer ---------------------------------------------------------------------------
# Its final check reports torch (CUDA) as failed during `docker build` (no GPU at build time).
# That is expected; docker/verify.sh repeats the checks at run time.
WORKDIR /opt/vrego-install
COPY requirements.txt setup.sh ./
# Strip carriage returns defensively. On a Windows checkout with core.autocrlf=true these
# two files can arrive with CRLF endings, and bash then dies on "$'\r': command not found".
# .gitattributes pins them to LF, but the build should not depend on the host's git
# configuration. (tr, not sed: no backslash escapes to get wrong.)
RUN for f in setup.sh requirements.txt; do tr -d '\015' < "$f" > "$f.lf" && mv "$f.lf" "$f"; done \
    && bash setup.sh

# --- pins that matter, repeated after the installer in case a dependency moved them ---------
# OpenCV 5 treats a 1-D numpy array as a 1xN ROW where 4.x treated it as an Nx1 COLUMN. The
# pipeline depends on the old behavior: AriaPhasesOps.close_binary_mask() closes a 1-D stop
# mask with an (k, 1) kernel. Under 5.0 that
#   (a) crashes phase segmentation outright:
#         _remove_short_true_runs -> "The truth value of an array with more than one
#         element is ambiguous"   (the mask comes back with shape (1, N), not (N, 1));
#   (b) and, where it does not crash, silently does nothing -- a vertical kernel on a
#       one-row image closes no gaps.
# 4.11.0.86 is the last 4.x release that accepts NumPy 2.4 (4.12 requires numpy < 2.3).
RUN pip install "opencv-python==4.11.0.86"

# onnxruntime-gpu 1.31's CUDA provider links against CUDA 13 (libcublas.so.13, libcudart.so.13);
# everything else here is CUDA 12 (torch 2.5.1+cu121 and its nvidia-*-cu12 wheels). The provider
# then fails to load and LaMa inpainting (preprocess/Lama.py) falls back to the CPU provider with
# nothing but a warning in the log -- the pipeline still "works", 27x slower: measured 2.2-3.3
# s/frame on CPU against 0.12 s/frame on an RTX 3090. 1.23.2 links against libcublas.so.12 /
# libcudnn.so.9, which Lama.py's setup_cuda_paths() finds in the nvidia-*-cu12 wheels.
# docker/verify.sh checks that the provider RUNS, not that it is listed.
RUN pip install "onnxruntime-gpu==1.23.2"

# --- PICO episodes and the simulator -----------------------------------------------------
# h5py   : read EgoKit episodes (headset_data.hdf5).
# mujoco : the simulated robot (a Trossen WidowX AI) the policies are evaluated on.
RUN pip install "h5py==3.16.0" "mujoco==3.15.0"

# MuJoCo Menagerie's trossen_wxai (follower gripper). Sparse checkout: the full repo is >1 GB of
# meshes for 70+ unrelated robots. Fetched at a fixed commit so the simulated arm (joint
# limits, actuator gains) cannot change under a rebuild.
ARG MENAGERIE_COMMIT=0059d4335f8156206f63a35662313385f7ad6d74
RUN git init -q /opt/mujoco_menagerie && cd /opt/mujoco_menagerie \
    && git remote add origin https://github.com/google-deepmind/mujoco_menagerie.git \
    && git sparse-checkout set trossen_wxai \
    && git fetch -q --depth 1 --filter=blob:none origin "$MENAGERIE_COMMIT" \
    && git checkout -q FETCH_HEAD \
    && git log -1 --format='menagerie commit %H %cd' > /opt/mujoco_menagerie/COMMIT.txt

ENV MUJOCO_MENAGERIE=/opt/mujoco_menagerie \
    MUJOCO_GL=osmesa \
    PYOPENGL_PLATFORM=osmesa \
    HF_HOME=/root/.cache/huggingface \
    TORCH_HOME=/root/.cache/torch

# The source tree is bind-mounted, possibly from a Windows drive, so it is owned by another uid.
RUN git config --global --add safe.directory '*'

WORKDIR /workspace/VREgo
CMD ["bash"]
