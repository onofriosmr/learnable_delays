#!/bin/bash
#SBATCH -J processing_ks_exp
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH -t 7-0
#SBATCH --output=out%j.out              # nom du fichier de sortie
#SBATCH --error=out%j.err               # nom du fichier d'erreur (ici commun avec la sortie)
set -x


RELATIVE_DATASET_DIR="../../dataset_folder"
RELATIVE_MODEL_BASE_DIR="../../meta_data/ks/"
RELATIVE_PYTHON_SCRIPT="../results_processing/ks.py"


SCRIPT_DIR="/home/tau/tmonsel/learnable_delays/learnable_delays/bash_scripts"

PYTHON_SCRIPT_PATH="${SCRIPT_DIR}/${RELATIVE_PYTHON_SCRIPT}"
DATASET_SAVE_DIR="${SCRIPT_DIR}/${RELATIVE_DATASET_DIR}"
MODEL_BASE_DIR="${SCRIPT_DIR}/${RELATIVE_MODEL_BASE_DIR}"

# Check if the Python script exists
if [[ ! -f "$PYTHON_SCRIPT_PATH" ]]; then
    echo "Error: Python script not found at: ${PYTHON_SCRIPT_PATH}" >&2
    exit 1
fi


NDDE_SAVE_MODEL_PATH="${MODEL_BASE_DIR}/dde_10k_lr_005_dopri5_low_tol_silu_2"
NDDE_SAVE_MODEL_PATH_FIXED="${MODEL_BASE_DIR}/dde_10k_lr_005_dopri5_low_tol_silu_fixed"
NODE_SAVE_MODEL_PATH="${MODEL_BASE_DIR}/ode_10k_lr_005_dopri5_low_tol_silu"
ANODE_SAVE_MODEL_PATH="${MODEL_BASE_DIR}/anode_10k_lr_005_dopri5_low_tol_silu_aug_dim_adjusted"
LSTM_SAVE_MODEL_PATH="${MODEL_BASE_DIR}/lstm_10k_lr_005_dopri5_low_tol_silu"

echo "Starting data generation using Python script..."
echo "Python Script: ${PYTHON_SCRIPT_PATH}"
echo "Dataset Save Dir: ${DATASET_SAVE_DIR}"

python "${PYTHON_SCRIPT_PATH}" \
    --dataset_saving_path="${DATASET_SAVE_DIR}" \
    --ndde_saved_model_path="${NDDE_SAVE_MODEL_PATH}" \
    --ndde_fixed_saved_model_path="${NDDE_SAVE_MODEL_PATH_FIXED}" \
    --node_saved_model_path="${NODE_SAVE_MODEL_PATH}" \
    --anode_saved_model_path="${ANODE_SAVE_MODEL_PATH}" \
    --lstm_saved_model_path="${LSTM_SAVE_MODEL_PATH}"

echo "Script finished successfully."

exit 0