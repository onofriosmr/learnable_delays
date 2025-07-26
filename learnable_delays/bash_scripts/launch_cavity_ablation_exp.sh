#!/bin/bash
#SBATCH -J cavity_ablation_exp
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH -t 5-0
#SBATCH --array=0-8%2
#SBATCH --output=out_%A_%a.out
#SBATCH --error=out_%A_%a.err
set -x

SCRIPT_DIR="/home/tau/tmonsel/learnable_delays/learnable_delays/bash_scripts"
DATASET_SAVE_DIR="${SCRIPT_DIR}/../../dataset_folder/cavity/"
# Set current date and time
NOW=$(date +"%m_%d_%Y_%H:%M:%S")


# Set default directory
if [ -z "$2" ]; then
    TRAIN_SAVE_DIR="${SCRIPT_DIR}/../../meta_data/cavity_ablation/${NOW}"
else
    TRAIN_SAVE_DIR="${SCRIPT_DIR}/../../meta_data/cavity_ablation/$2/${NOW}"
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
FIXED_DELAYS=$1 # either true or false
SEED=12567

export SLURM_ARRAY_TASK_ID

# Moving out files into meta_data folder
echo $SLURM_JOB_ID
echo $SLURM_ARRAY_TASK_ID

slurm_filename=`expr $SLURM_JOB_ID - $SLURM_ARRAY_TASK_ID - 1`
slurm_filename+=_${SLURM_ARRAY_TASK_ID}
echo $slurm_filename

# Launch Brusselator system ablation 
python "${SCRIPT_DIR}/../cavity_ablation.py" \
    --train_saving_path="${TRAIN_SAVE_DIR}" \
    --dataset_saving_path="${DATASET_SAVE_DIR}" \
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


