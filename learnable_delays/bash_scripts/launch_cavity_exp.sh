#!/bin/bash
#SBATCH -J cavity_exp
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH -t 7-0
#SBATCH --output=out%j.out              # nom du fichier de sortie
#SBATCH --error=out%j.err               # nom du fichier d'erreur (ici commun avec la sortie)
set -x


SCRIPT_DIR="/home/tau/tmonsel/learnable_delays/learnable_delays/bash_scripts"
DATASET_SAVE_DIR="${SCRIPT_DIR}/../../dataset_folder/cavity/"
# Set current date and time
NOW=$(date +"%m_%d_%Y_%H:%M:%S")

# Set default directory
if [ -z "$1" ]; then
    TRAIN_SAVE_DIR="${SCRIPT_DIR}/../../meta_data/cavity/${NOW}"
else
    TRAIN_SAVE_DIR="${SCRIPT_DIR}/../../meta_data/cavity/$1/${NOW}"
fi 

echo "Script dir: ${SCRIPT_DIR}"
echo "Dataset save dir: ${DATASET_SAVE_DIR}"
echo "Train save dir: ${TRAIN_SAVE_DIR}"

# Set variables
INIT_TS_LENGTH=338
PATIENCE=6000
LR=0.001 
DELAYS=1
MODEL="dde"
FIXED_DELAYS="true" # either true or false
SEED=$((RANDOM % 10000 + 1))


# Launch Brusselator system experiment
python "${SCRIPT_DIR}/../cavity.py" \
    --train_saving_path="${TRAIN_SAVE_DIR}" \
    --dataset_saving_path="${DATASET_SAVE_DIR}" \
    --fixed_delays="${FIXED_DELAYS}" \
    --model="$MODEL" \
    --delays="$DELAYS" \
    --lr="$LR" \
    --init_ts_length="$INIT_TS_LENGTH" \
    --patience="$PATIENCE" \
    --seed="$SEED"

{
mv "${SCRIPT_DIR}/out${SLURM_JOB_ID}.out" "${TRAIN_SAVE_DIR}/"
mv "${SCRIPT_DIR}/out${SLURM_JOB_ID}.err" "${TRAIN_SAVE_DIR}/"
} || {
echo "Running locally"
}

