#!/bin/bash -l
#SBATCH --job-name=be2-ecd
#SBATCH --partition=gpu
#SBATCH --account=eehui_lab_gpu
#SBATCH --qos=normal
#SBATCH --array=0-6%2
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=36G
#SBATCH --time=00:45:00
#SBATCH --output=/pub/ynkim4/ml-simplefold/artifacts/analysis/ecd-scoring-study/be2-%A_%a.log
set -e
source "${SLURM_SUBMIT_DIR:?}/scripts/bioemu2_env.sh"
exec python scripts/run_bioemu2_ecd.py "$@"
