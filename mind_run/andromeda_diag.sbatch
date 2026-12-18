#!/bin/bash
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-gpu=64G
#SBATCH --output=/mnt/polished-lake/home/%u/ant_mind/mind_run/slurm-diag-%x-%j.out
# Plain-text diagnostic, block A, one model per job.
# Submit: sbatch --wckey=moral-patienthood --time=00:40:00 --job-name=mmd-<name> --export=ALL,MODEL=<model>[,EXTRA="--stage <key>"] andromeda_diag.sbatch
set -euo pipefail
export HF_HUB_CACHE=/mnt/polished-lake/cache/huggingface/hub
export HF_HUB_OFFLINE=1
PY=${PY:-/home/theo/venvs/esr-em/bin/python}
cd /mnt/polished-lake/home/$USER/ant_mind/mind_run
"$PY" diag_base.py --model "$MODEL" --device cuda --local ${EXTRA:-}
