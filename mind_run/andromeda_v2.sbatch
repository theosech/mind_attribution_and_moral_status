#!/bin/bash
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-gpu=96G
#SBATCH --output=/mnt/polished-lake/home/%u/ant_mind/mind_run/slurm-v2-%x-%j.out
# Prompt set v2, one model per job, logit readout. Evaluation runs on the laptop afterwards.
# Submit: sbatch --wckey=moral-patienthood --time=<limit> --job-name=mm2-<model> --export=ALL,MODEL=<model>[,PY=<python>][,EXTRA="--limit 200"] andromeda_v2.sbatch
set -euo pipefail
export HF_HUB_CACHE=/mnt/polished-lake/cache/huggingface/hub
export HF_HUB_OFFLINE=1
PY=${PY:-/home/theo/venvs/esr-em/bin/python}
cd /mnt/polished-lake/home/$USER/ant_mind/mind_run
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$PY" -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, 'cuda', torch.cuda.is_available())"
"$PY" run_logit_v2.py --model "$MODEL" --device cuda --local ${EXTRA:-}
