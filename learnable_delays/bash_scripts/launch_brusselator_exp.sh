#!/bin/bash
#SBATCH -J dde_solver
#SBATCH --gres=gpu:1
#SBATCH --partition=besteffort
#SBATCH --nodes=1
#SBATCH -t 7-0
#SBATCH --output=out%j.out              # nom du fichier de sortie
#SBATCH --error=out%j.err               # nom du fichier d'erreur (ici commun avec la sortie)
set -x

# Get the directory of the current script

if [ -n $SLURM_JOB_ID ];  then
    # check the original location through scontrol and $SLURM_JOB_ID
    SCRIPT_PATH=$(scontrol show job $SLURM_JOBID | awk -F= '/Command=/{print $2}')
else
    # otherwise: started with bash. Get the real location.
    SCRIPT_PATH=$(realpath $0)
fi
SCRIPT_DIR=$(dirname "$(dirname "${THEPATH}")")


# SCRIPT_DIR="${SLURM_SUBMIT_DIR}"
echo "Script file path: ${SCRIPT_DIR}"

catch() {
    echo "Failed to get script file path. Using fallback method."
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"
    echo "Script file path inside catch: ${SCRIPT_FILE}"
}

try
if [ "${SCRIPT_DIR: -3}" != ".sh" ]; then
    catch
fi

DATASET_SAVE_DIR="${SCRIPT_DIR}/../../dataset_folder/brusselator/"
# Set current date and time
NOW=$(date +"%m_%d_%Y_%H:%M:%S")

# Set default directory
if [ -z "$2" ]; then
    TRAIN_SAVE_DIR="${SCRIPT_DIR}/../../meta_data/brusselator/${NOW}"
else
    TRAIN_SAVE_DIR="${SCRIPT_DIR}/../../meta_data/brusselator/$2/${NOW}"
fi 

echo "Script dir: ${SCRIPT_DIR}"
echo "Dataset save dir: ${DATASET_SAVE_DIR}"
echo "Train save dir: ${TRAIN_SAVE_DIR}"

# Set variables
SEED_TRAIN_TEST_SPLIT=$1
INIT_TS_LENGTH=120
PATIENCE=20
LR=0.001
DELAYS=2
MODEL="latent_ode"
FIXED_DELAYS="false" # either true or false
SEED=$((RANDOM % 10000 + 1))


# Launch Brusselator system experiment
python "${SCRIPT_DIR}/../brusselator.py" \
    --train_saving_path="${TRAIN_SAVE_DIR}" \
    --dataset_saving_path="${DATASET_SAVE_DIR}" \
    --seed_train_test_split="${SEED_TRAIN_TEST_SPLIT}" \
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

