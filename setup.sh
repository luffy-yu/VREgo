#!/usr/bin/env bash
# ==============================================================================
# VREgo — environment setup
# ==============================================================================
#
# docker/Dockerfile runs this inside the conda env it creates; that image is the supported
# environment. To install into a conda env of your own instead:
#   conda create -n vrego python=3.11 -y
#   conda activate vrego
#   bash setup.sh
#
# What this script does:
#   [1] Verify a conda environment is active
#   [2] Install numpy first, then Project Aria's tools (--no-deps: its pinned dependencies
#       conflict with the rest), then requirements.txt. pip then reports that rerun-sdk is
#       not installed: Project Aria's viewer, which nothing here uses.
#   [3] Install CoTracker from GitHub, at the commit the reported results were produced with
#   [4] Verify the imports
#
# ==============================================================================

set -euo pipefail

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'
info()  { echo -e "${GREEN}[INFO]${NC} $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC} $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }
_SETUP_T0=$(date +%s); _STEP_T0=""
step()  {
    if [ -n "$_STEP_T0" ]; then echo -e "${GREEN}   ✓ previous step done in $(( $(date +%s) - _STEP_T0 ))s${NC}"; fi
    echo -e "\n${BLUE}══════════════════════════════════════════${NC}"; echo -e "${BLUE} $*${NC}"; echo -e "${BLUE}══════════════════════════════════════════${NC}"
    _STEP_T0=$(date +%s)
}

PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_ROOT"
COTRACKER_COMMIT=82e02e8029753ad4ef13cf06be7f4fc5facdda4d

step "[1/4] Verifying conda environment"
if [ -z "${CONDA_DEFAULT_ENV:-}" ] || [ "$CONDA_DEFAULT_ENV" = "base" ]; then
    error "No conda environment is active (or you're in 'base').
Please run:
  conda create -n vrego python=3.11 -y
  conda activate vrego
  bash setup.sh"
fi
PYTHON="$(which python)"
PIP="$(which pip)"
info "Active conda env: $CONDA_DEFAULT_ENV"
info "Python: $($PYTHON --version) at $PYTHON"

step "[2/4] Installing numpy, Project Aria's tools and requirements.txt"
$PIP install "$(grep -E '^numpy==' requirements.txt)"
$PIP install --no-deps "$(grep -E '^projectaria-tools==' requirements.txt)"
grep -v -E "^projectaria-tools" requirements.txt > /tmp/requirements_filtered.txt
$PIP install -r /tmp/requirements_filtered.txt
rm /tmp/requirements_filtered.txt
info "NumPy: $($PYTHON -c 'import numpy; print(numpy.__version__)')"

step "[3/4] Installing CoTracker"
$PIP install "cotracker @ git+https://github.com/facebookresearch/co-tracker.git@${COTRACKER_COMMIT}"

step "[4/4] Verifying installation"
VERIFY_OK=true
check_import() {
    local name="$1"
    local code="$2"
    if $PYTHON -c "$code" 2>/dev/null; then
        echo -e "  ${GREEN}✓${NC} $name"
    else
        echo -e "  ${RED}✗${NC} $name"
        VERIFY_OK=false
    fi
}
# torch (CUDA) fails during `docker build`, which has no GPU; docker/verify.sh checks it at run time.
check_import "torch (CUDA)"          "import torch; assert torch.cuda.is_available(), 'no CUDA'"
for m in torchvision numpy scipy cv2 open3d PIL imageio transformers sam2 timm onnxruntime xformers \
         huggingface_hub cotracker projectaria_tools omegaconf hydra yaml box tqdm rich matplotlib; do
    check_import "$m" "import $m"
done

echo ""
if [ "$VERIFY_OK" = true ]; then
    step "✓ Setup complete in $(( ($(date +%s) - _SETUP_T0) / 60 )) min"
else
    warn "Some imports failed (✗ above). Without a GPU, torch (CUDA) is expected to; then run docker/verify.sh."
fi
