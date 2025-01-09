#!/bin/bash

# Get the directory of the current script
get_script_dir() {
    if [ -n "$SLURM_JOB_ID" ]; then
        SCRIPT_FILE=$(scontrol show job $SLURM_JOB_ID | grep Command= | cut -d'=' -f2)
        SCRIPT_DIR=$(cd "$(dirname "$SCRIPT_FILE")" && pwd)
    else
        SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"
    fi

    if [ -z "$SCRIPT_DIR" ]; then
        echo "Failed to get script directory. Exiting." >&2
        exit 1
    fi

    echo "Script dir: ${SCRIPT_DIR}"
}

get_script_dir

DATASET_SAVE_DIR="${SCRIPT_DIR}/../../dataset_folder/"
echo "Saving dataset to ${DATASET_SAVE_DIR}"
mkdir -p "${DATASET_SAVE_DIR}"

# Generate Brusselator system dataset
python "${SCRIPT_DIR}/../data_generation/data_generator.py" \
    --dataset_saving_path="${DATASET_SAVE_DIR}" \
    --dataset="brusselator"

# Generate KS dataset
python "${SCRIPT_DIR}/../data_generation/data_generator.py" \
    --dataset_saving_path="${DATASET_SAVE_DIR}" \
    --dataset="ks"

# Generate Cavity system dataset
python "${SCRIPT_DIR}/../data_generation/data_generator.py" \
    --dataset_saving_path="${DATASET_SAVE_DIR}" \
    --dataset="cavity"
