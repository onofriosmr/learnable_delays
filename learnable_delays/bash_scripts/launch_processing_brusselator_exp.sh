#!/bin/bash
#SBATCH -J processing_brusselator_exp
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH -t 7-0
#SBATCH --output=out%j.out              # nom du fichier de sortie
#SBATCH --error=out%j.err               # nom du fichier d'erreur (ici commun avec la sortie)
set -x

# --- Configuration ---
RELATIVE_DATASET_DIR="../../margaret/dataset_folder"
RELATIVE_MODEL_BASE_DIR="../../margaret/meta_data/brusselator/final_launch"
RELATIVE_PYTHON_SCRIPT="../results_processing/brusselator.py"


get_script_dir() {
    local script_path
    local script_dir_temp

    # Get the path of the currently executing script
    script_path="${BASH_SOURCE[0]}"
    if [[ -z "$script_path" ]]; then
        echo "Error: Could not determine script path using BASH_SOURCE[0]." >&2
        return 1
    fi

    # Try readlink first (resolves symlinks, makes absolute)
    # Use command substitution and handle potential errors
    if ! script_dir_temp=$(dirname "$(readlink -f "$script_path")"); then
        echo "Warning: readlink -f failed for '${script_path}', attempting fallback." >&2
        script_dir_temp="" # Reset variable
    fi

    # Fallback: If readlink failed or path isn't suitable for dirname/readlink (e.g., sourced)
    if [[ -z "$script_dir_temp" || ! -d "$script_dir_temp" ]]; then
         # Use cd and pwd for robustness, allow errors to show
         if ! script_dir_temp="$(cd "$(dirname "$script_path")" && pwd)"; then
             echo "Error: Fallback method (cd/pwd) failed for '${script_path}'." >&2
             return 1
         fi
    fi

    # Final check
    if [[ -z "$script_dir_temp" || ! -d "$script_dir_temp" ]]; then
        echo "Error: Failed to determine a valid script directory for '${script_path}'." >&2
        return 1
    fi

    # Set the variable in the caller's scope
    SCRIPT_DIR="$script_dir_temp"
    # echo "Debug: Script directory set to: ${SCRIPT_DIR}" # Uncomment for debugging
    return 0
}


echo "Initializing script..."

if ! get_script_dir; then
    echo "Error: Script directory detection failed. Exiting." >&2
    exit 1
fi
echo "Script directory: ${SCRIPT_DIR}"

# Define absolute paths based on script directory and relative configurations
PYTHON_SCRIPT_PATH="${SCRIPT_DIR}/${RELATIVE_PYTHON_SCRIPT}"
DATASET_SAVE_DIR="${SCRIPT_DIR}/${RELATIVE_DATASET_DIR}"
MODEL_BASE_DIR="${SCRIPT_DIR}/${RELATIVE_MODEL_BASE_DIR}"

# Check if the Python script exists
if [[ ! -f "$PYTHON_SCRIPT_PATH" ]]; then
    echo "Error: Python script not found at: ${PYTHON_SCRIPT_PATH}" >&2
    exit 1
fi

# Define specific model paths using the base model directory
NDDE_SAVE_MODEL_PATH="${MODEL_BASE_DIR}/dde_10k_lr_005_dopri"
NDDE_SAVE_MODEL_PATH_FIXED="${MODEL_BASE_DIR}/dde_10k_lr_005_dopri_fixed"
NODE_SAVE_MODEL_PATH="${MODEL_BASE_DIR}/node_10k_lr_005_dopri5"
ANODE_SAVE_MODEL_PATH="${MODEL_BASE_DIR}/anode_10k_lr_005_dopri"
LSTM_SAVE_MODEL_PATH="${MODEL_BASE_DIR}/lstm_10k_lr_005"

echo "Starting data generation using Python script..."
echo "  Python Script: ${PYTHON_SCRIPT_PATH}"
echo "  Dataset Save Dir: ${DATASET_SAVE_DIR}"

# Execute the Python script for data generation
python "${PYTHON_SCRIPT_PATH}" \
    --dataset_saving_path="${DATASET_SAVE_DIR}" \
    --ndde_saved_model_path="${NDDE_SAVE_MODEL_PATH}" \
    --ndde_fixed_saved_model_path="${NDDE_SAVE_MODEL_PATH_FIXED}" \
    --node_saved_model_path="${NODE_SAVE_MODEL_PATH}" \
    --anode_saved_model_path="${ANODE_SAVE_MODEL_PATH}" \
    --lstm_saved_model_path="${LSTM_SAVE_MODEL_PATH}"

echo "Script finished successfully."

exit 0