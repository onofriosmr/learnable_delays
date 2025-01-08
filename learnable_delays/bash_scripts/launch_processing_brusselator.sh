#!/bin/bash
set -x

try() {
    SCRIPT_FILE=$(scontrol show job $SLURM_JOB_ID | grep Command= | cut -d'=' -f2)
    SCRIPT_DIR=$(cd "$(dirname "$SCRIPT_FILE")" && pwd)
}

catch() {
    echo "Failed to get script file path. Using fallback method."
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"}

try
if [ "${?: -3}" != ".sh" ]; then
    catch
fi
echo "Script dir: ${SCRIPT_DIR}"

DATASET_SAVE_DIR="${SCRIPT_DIR}/../../dataset_folder/brusselator/"
MODELS_ROOT_PATH="TODO"


# Launch Processing Brusselator experiment results
python "${SCRIPT_DIR}/../results_processing/brusselator.py" \
    --models_root_path="${MODELS_ROOT_PATH}" \
    --dataset_save_dir="${DATASET_SAVE_DIR}" \


