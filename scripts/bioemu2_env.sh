# Shared setup for BioEmu2 Slurm sampling jobs.
set -eo pipefail
module load mamba/24.3.0
source ~/.mycondainit-mamba-24.3.0
conda activate /pub/ynkim4/conda/envs/bioemu2
set -u

cd "${SLURM_SUBMIT_DIR:?}"
export BIOEMU_REPO=/data/homezvol2/ynkim4/bioemu2
export BIOEMU_REVISION=8d4a2b7238716a94543ceaf411dfe32f99c1ae7c
test "$(git -C "$BIOEMU_REPO" rev-parse HEAD)" = "$BIOEMU_REVISION"
export PYTHONPATH="$BIOEMU_REPO/src"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
export XDG_CACHE_HOME="${TMPDIR:?}/cache" BIOEMU2_TEMPLATE_CACHE="$TMPDIR/templates"
export BIOEMU2_CCD_CACHE="$TMPDIR/ccd" TORCH_HOME="$TMPDIR/torch"
export HF_HOME=/pub/ynkim4/bioemu2_cache/huggingface
export WEIGHTS_REVISION=dd4b0c1b69984b68edcb6200a544213be4d75242
export SIMPLEFOLD_ARTIFACT_DIR=/pub/ynkim4/ml-simplefold/artifacts
export STUDY_REVISION="$(git rev-parse HEAD)"
hostname
date -u
nvidia-smi -L
