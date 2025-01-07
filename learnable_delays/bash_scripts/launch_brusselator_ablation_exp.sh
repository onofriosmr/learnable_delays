#!/bin/bash
#SBATCH -J opt_delay
#SBATCH --gres=gpu:1
#SBATCH --partition=besteffort
#SBATCH --nodes=1
#SBATCH -t 5-0
#SBATCH --array=0-35%12
#SBATCH --output=out_%A_%a.out
#SBATCH --error=out_%A_%a.err
set -x

nvidia-smi

# Get the directory of the current script
try() {
    SCRIPT_FILE=$(scontrol show job $SLURM_JOB_ID | grep Command= | cut -d'=' -f2)
    SCRIPT_DIR=$(cd "$(dirname "$SCRIPT_FILE")" && pwd)
}

catch() {
    echo "Failed to get script file path. Using fallback method."
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"
}

try
if [ "${SCRIPT_DIR: -3}" == ".sh" ]; then
    catch
fi

DATASET_SAVE_DIR="${SCRIPT_DIR}/../../dataset_folder/brusselator/"
# Set current date and time
NOW=$(date +"%m_%d_%Y_%H:%M:%S")

# Set default directory
if [ -z "$2" ]; then
    TRAIN_SAVE_DIR="${SCRIPT_DIR}/../../meta_data/brusselator_ablation/${NOW}"
else
    TRAIN_SAVE_DIR="${SCRIPT_DIR}/../../meta_data/brusselator_ablation/$2/${NOW}"
fi 

echo "Script dir: ${SCRIPT_DIR}"
echo "Dataset save dir: ${DATASET_SAVE_DIR}"
echo "Train save dir: ${TRAIN_SAVE_DIR}"

# Set variables
SEED_TRAIN_TEST_SPLIT=1
INIT_TS_LENGTH=120
PATIENCE=20
LR=0.001
DELAYS=2
MODEL="dde"
FIXED_DELAYS=$1 # either true or false
SEED=$((RANDOM % 10000 + 1))

export SLURM_ARRAY_TASK_ID

# Moving out files into meta_data folder
echo $SLURM_JOB_ID
echo $SLURM_ARRAY_TASK_ID

slurm_filename=`expr $SLURM_JOB_ID - $SLURM_ARRAY_TASK_ID - 1`
slurm_filename+=_${SLURM_ARRAY_TASK_ID}
echo $slurm_filename

# Launch Brusselator system ablation 
python "${SCRIPT_DIR}/../brusselator_ablation.py" \
    --train_saving_path="${TRAIN_SAVE_DIR}" \
    --dataset_saving_path="${DATASET_SAVE_DIR}" \
    --seed_train_test_split="${SEED_TRAIN_TEST_SPLIT}" \
    --fixed_delays="${FIXED_DELAYS}" \
    --delays="$DELAYS" \
    --lr="$LR" \
    --init_ts_length="$INIT_TS_LENGTH" \
    --patience="$PATIENCE" \
    --seed="$SEED"


{
mv "${SCRIPT_DIR}/out_${SLURM_FILENAME}.out" "${TRAIN_SAVE_DIR}/"
mv "${SCRIPT_DIR}/out_${SLURM_FILENAME}.err" "${TRAIN_SAVE_DIR}/"
} || {
mv "${SCRIPT_DIR}/out_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out" "${TRAIN_SAVE_DIR}/"
mv "${SCRIPT_DIR}/out_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err" "${TRAIN_SAVE_DIR}/"
}


