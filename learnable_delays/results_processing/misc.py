import json
import math
import os
import random
import numpy as np
import torch
from pathlib import Path
from typing import List, Tuple, Optional
from torchdde import Dopri5
import jax
import jax.numpy as jnp
import jax.random as jr
from learnable_delays.trainer.anode_trainer import ANODETrainer
from learnable_delays.trainer.dde_trainer import DDETrainer
from learnable_delays.trainer.lstm_trainer import LSTMTrainer
from learnable_delays.trainer.ode_trainer import ODETrainer

from learnable_delays.models import ANODE, NDDE, NODE, GRUModel
from learnable_delays.models.latent_ode import LatentODE


def load_test_data(dataset_name, base_path):
    base_dir = Path(base_path)
    dataset_dir = base_dir / dataset_name 

    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    ys_path = dataset_dir / "ys.pt"
    ts_path = dataset_dir / "ts.pt"
    indices_path = dataset_dir / "train_indices.npy"

    ys_full = torch.load(ys_path, weights_only=True)
    ts_full = torch.load(ts_path, weights_only=True)

    test_indices = torch.from_numpy(np.load(indices_path))
    ys_test = ys_full[test_indices]

    return ts_full, ys_test

def get_confidence_interval(*args):
    tmp = []
    for elmt in args:
        elmt = torch.tensor([item for item in elmt if not (math.isnan(item)) == True])
        tmp.append((torch.mean(elmt), torch.std(elmt)))
    return [f"$ {elmt[0]} pm {elmt[1]} $" for elmt in tmp]


def get_number_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def evaluate_test_set(ndde, ndde_fixed, node, anode, gru, ts, ys, history_given):
    lstm_trainer = LSTMTrainer(gru, 1.0, 1.0, ".",  create_dir=False)
    dde_trainer = DDETrainer(ndde, 1.0, 1.0, ".", solver=Dopri5(), create_dir=False)
    dde_trainer_fixed = DDETrainer(ndde_fixed, 1.0, 1.0, ".", solver=Dopri5(), create_dir=False)
    ode_trainer = ODETrainer(node, 1.0, 1.0, ".", solver=Dopri5(), create_dir=False)
    anode_trainer = ANODETrainer(anode, 1.0, 1.0, ".", solver=Dopri5(), create_dir=False)

    dde_ys_pred = dde_trainer.evaluate(
        ts,
        ys,
        ts.shape[0],
    )
    dde_ys_pred_fixed = dde_trainer_fixed.evaluate(
        ts,
        ys,
        ts.shape[0],
    )
    ode_ys_pred = ode_trainer.evaluate(ts, ys, ts.shape[0])
    lstm_ys_pred = lstm_trainer.evaluate(ts, ys, ts.shape[0], history_given)

    anode_ys_pred = anode_trainer.evaluate(ts, ys, ts.shape[0])

    # ys_jnp = jnp.array(ys.numpy())
    # ts_jnp = jnp.stack([jnp.array(ts.numpy()) for i in range(ys_jnp.shape[0])])
    # sample_keys = jr.split(sample_key, ts_jnp.shape[0])
    # ys_pred = jax.vmap(latent_ode.sample_determistic)(ts_jnp, ys_jnp, key=sample_keys)

    return (
        dde_ys_pred,
        dde_ys_pred_fixed,
        ode_ys_pred,
        anode_ys_pred,
        lstm_ys_pred,
        # (
        #     torch.tensor(np.array(ts)),
        #     torch.tensor(np.array(ys_pred)),
        #     torch.tensor(np.array(ys)),
        # ),
    )


def load_all_tested_model(
    ndde_saved_model_path,
    ndde_fixed_saved_model_path,
    node_saved_model_path,
    anode_saved_model_path,
    lstm_saved_model_path,
    list_delays,
    in_size,
    out_size,
    width_size,
    depth,
    lstm_hidden_size,
    lstm_num_layer,
    device="cpu",
):
    
    node_dir = os.listdir(node_saved_model_path)
    random.shuffle(node_dir)

    node = NODE(in_size, out_size, width_size, depth)
    node = node.to(device)
    node.load_state_dict(
            torch.load(
                os.path.join(
                    node_saved_model_path, node_dir[0] + "/ode/saved_data/best_model.pt",
                ),
                weights_only=True,
                map_location=torch.device("cpu"),
            )
        )
    node.eval()

    anode_dir = os.listdir(anode_saved_model_path)
    random.shuffle(anode_dir)

    anode = ANODE(len(list_delays), in_size, out_size, width_size, depth)
    anode = anode.to(device)
    anode.load_state_dict(
            torch.load(
                os.path.join(
                    anode_saved_model_path,
                    anode_dir[0] + "/anode/saved_data/best_model.pt",

                ),
                weights_only=True,
                map_location=torch.device("cpu"),
            )
        )
    
    anode.eval()

    lstm_dir = os.listdir(lstm_saved_model_path)
    random.shuffle(lstm_dir)

    gru = GRUModel(in_size, lstm_hidden_size, lstm_num_layer)
    gru = gru.to(device)
    gru.load_state_dict(
                torch.load(
                    os.path.join(
                        lstm_saved_model_path,
                        lstm_dir[0] + "/lstm/saved_data/best_model.pt",
                    ),
                    weights_only=True,
                    map_location=torch.device("cpu"),
                )
            )
    gru.eval()
    
 
    ndde_dir = os.listdir(ndde_saved_model_path)
    random.shuffle(ndde_dir)

    ndde = NDDE(list_delays, in_size, out_size, width_size, depth)
    ndde = ndde.to(device)
    ndde.load_state_dict(
            torch.load(
                os.path.join(
                    ndde_saved_model_path,
                    ndde_dir[0] + "/dde/saved_data/best_model.pt",
                ),
                weights_only=True,
                map_location=torch.device("cpu"),
            )
        )
    ndde.eval()

    ndde_fixed_dir = os.listdir(ndde_fixed_saved_model_path)
    ndde_fixed_dir.remove("04_25_2025_12:07:47")
    random.shuffle(ndde_fixed_dir)

    ndde_fixed = NDDE(list_delays, in_size, out_size, width_size, depth)
    ndde_fixed = ndde_fixed.to(device)
    ndde_fixed.load_state_dict(
            torch.load(
                os.path.join(
                    ndde_fixed_saved_model_path,
                    ndde_fixed_dir[0] + "/dde/saved_data/best_model.pt",
                ),
                weights_only=True,
                map_location=torch.device("cpu"),
            )
        )
    ndde_fixed.eval()

    return ndde, ndde_fixed, anode, node, gru


def table_testset_error(
    datasetname: str,
    dataset_saving_path: str,
    ndde_saved_model_path: str,
    ndde_fixed_saved_model_path: str,
    node_saved_model_path: str,
    anode_saved_model_path: str,
    lstm_saved_model_path: str,
    in_size: int,
    out_size: int,
    width_size: int,
    depth: int,
    history_given: int,
    loss_function = torch.nn.MSELoss(),
    list_delays: Optional[torch.Tensor] = torch.tensor([1.0, 1.0]),
    device: str ="cpu",
    lstm_hidden_size: int = 5,
    lstm_num_layers: int = 10,
) -> Tuple[List[float], List[float], List[float], List[float]]:
    
    test_loss_ode, test_loss_anode, test_loss_dde, test_loss_dde_fixed, test_loss_lstm = [], [], [], [], []

    # Use a consistent device object
    eval_device = torch.device(device)
    print(f"Evaluation device set to: {eval_device}")

    # --- 1. Load Test Data ---
    print(f"\n--- Loading Test Data ---")
    print(f"Dataset: '{datasetname}', Base Path: '{dataset_saving_path}'")
    try:
        ts, ys = load_test_data(datasetname, dataset_saving_path)
        # Move data to the target device *once*
        ts, ys = ts.to(eval_device), ys.to(eval_device)
        print(f"Test data loaded. ts shape: {ts.shape}, ys shape: {ys.shape}")
    except FileNotFoundError as e:
        print(f"ERROR: Failed to load test data. {e}")
        raise
    except Exception as e:
        print(f"ERROR: An unexpected error occurred during data loading: {e}")
        raise


    # --- Helper Function for Processing a Model Type ---
    def process_model_runs(
        model_type_name: str,
        base_model_path: str,
        model_class,
        trainer_class,
        checkpoint_rel_path: str, # e.g., "ode/saved_data/best_model.pt"
        model_args: list, # Arguments for model constructor
        trainer_args: list, # Arguments for trainer constructor
        evaluate_args: list, # Extra arguments for evaluate method besides ts, ys
        results_list: list,
    ):
        print(f"\n--- Processing {model_type_name} Models ---")
        base_dir = Path(base_model_path).resolve() # Resolve to absolute path
        print(f"Base directory: {base_dir}")

        if not base_dir.is_dir():
            print(f"Warning: {model_type_name} base directory not found or is not a directory: {base_dir}. Skipping.")
            return # Skip this model type if base path is invalid

        # Define the full relative path from run_dir to checkpoint
        checkpoint_path_parts = Path(checkpoint_rel_path).parts

        for item in base_dir.iterdir():
            if item.is_dir(): # Process only subdirectories (each assumed to be a run)
                run_dir = item
                # Construct potential checkpoint path using pathlib
                potential_checkpoint_path = run_dir.joinpath(*checkpoint_path_parts)
                print(f"Checking Run: {run_dir.name}")

                if potential_checkpoint_path.is_file():
                    print(f"Found checkpoint: {potential_checkpoint_path}")
                    try:
                        # Instantiate model and move to device
                        model = model_class(*model_args)
                        model = model.to(eval_device)

                        # Load state dict onto the correct device
                        state_dict = torch.load(potential_checkpoint_path, map_location=eval_device, weights_only=True)
                        model.load_state_dict(state_dict)
                        model.eval() # Set to evaluation mode

                        # Instantiate trainer
                        if trainer_class != LSTMTrainer: 
                            trainer = trainer_class(model, *trainer_args, create_dir=False, solver=Dopri5())

                        else :
                            trainer = trainer_class(model, *trainer_args, create_dir=False)

                        pred_results = trainer.evaluate(ts, ys, *evaluate_args)

                        if len(pred_results) < 3:
                                print(f"ERROR: Trainer evaluate method for {model_type_name} did not return enough values for loss calculation.")
                                continue

                        y_pred_for_loss = pred_results[1]
                        y_true_for_loss = pred_results[2]
                        print(f"y_pred shape: {y_pred_for_loss.shape}, y_true shape: {y_true_for_loss.shape}")
                        # Ensure shapes match for loss calculation if needed
                        # (Example check, might need adjustment based on your data/models)
                        if y_pred_for_loss.shape != y_true_for_loss.shape:
                            print(f"WARNING: Shape mismatch for loss calculation in {run_dir.name}. "
                                    f"Pred: {y_pred_for_loss.shape}, True: {y_true_for_loss.shape}. Skipping loss calc.")
                            continue

                        loss = loss_function(y_pred_for_loss, y_true_for_loss).item() # Get scalar float
                        results_list.append(loss)
                        print(f"{model_type_name} model evaluated. Loss: {loss:.6f}")

                    except FileNotFoundError:
                         print(f"ERROR: Checkpoint file disappeared unexpectedly: {potential_checkpoint_path}")
                    except Exception as e:
                        print(f"ERROR processing {model_type_name} model in {run_dir.name}: {e}")
                        # Consider adding more specific error handling if needed
                else:
                    print(f"Checkpoint not found at expected location: {potential_checkpoint_path}. Skipping run.")


    # --- 2. Process NODE Models ---
    process_model_runs(
        model_type_name="NODE",
        base_model_path=node_saved_model_path,
        model_class=NODE,
        trainer_class=ODETrainer,
        checkpoint_rel_path="ode/saved_data/best_model.pt", 
        model_args=[in_size, out_size, width_size, depth],
        trainer_args=[1.0, 1.0, "."], # Args for ODETrainer(model, ...)
        evaluate_args=[ts.shape[0]], # Extra args for evaluate(ts, ys, ...)
        results_list=test_loss_ode,
    )

    # --- 3. Process ANODE Models ---
    process_model_runs(
        model_type_name="ANODE",
        base_model_path=anode_saved_model_path,
        model_class=ANODE,
        trainer_class=ANODETrainer,
        checkpoint_rel_path="anode/saved_data/best_model.pt",
        model_args=[len(list_delays) if list_delays is not None else 0, in_size, out_size, width_size, depth],
        trainer_args=[1.0, 1.0, "."],
        evaluate_args=[ts.shape[0]],
        results_list=test_loss_anode,
    )

    # --- 4. Process NDDE Models ---   
    process_model_runs(
        model_type_name="NDDE",
        base_model_path=ndde_saved_model_path,
        model_class=NDDE,
        trainer_class=DDETrainer,
        checkpoint_rel_path="dde/saved_data/best_model.pt",
        model_args=[list_delays.to(eval_device), in_size, out_size, width_size, depth], # Pass delays tensor
        trainer_args=[1.0, 1.0, "."],
        evaluate_args=[ts.shape[0]],
        results_list=test_loss_dde,
    )

    # --- 4. Process NDDE Models Fixed delays ---   
    process_model_runs(
        model_type_name="NDDE_FIXED",
        base_model_path=ndde_fixed_saved_model_path,
        model_class=NDDE,
        trainer_class=DDETrainer,
        checkpoint_rel_path="dde/saved_data/best_model.pt",
        model_args=[list_delays.to(eval_device), in_size, out_size, width_size, depth], # Pass delays tensor
        trainer_args=[1.0, 1.0, "."],
        evaluate_args=[ts.shape[0]],
        results_list=test_loss_dde_fixed,
    )

    # --- 5. Process LSTM/GRU Models ---
    process_model_runs(
        model_type_name="LSTM/GRU",
        base_model_path=lstm_saved_model_path,
        model_class=GRUModel,
        trainer_class=LSTMTrainer,
        checkpoint_rel_path="lstm/saved_data/best_model.pt",
        model_args=[in_size, lstm_hidden_size, lstm_num_layers], # Adjust if GRUModel takes different args
        trainer_args=[1.0, 1.0, "."],
        evaluate_args=[ts.shape[0], history_given],
        results_list=test_loss_lstm,
    )


    print("\n--- Evaluation Summary ---")
    print(f"NODE losses ({len(test_loss_ode)} runs): {test_loss_ode}")
    print(f"ANODE losses ({len(test_loss_anode)} runs): {test_loss_anode}")
    print(f"NDDE losses ({len(test_loss_dde)} runs): {test_loss_dde}")
    print(f"NDDE FIXED losses ({len(test_loss_dde_fixed)} runs): {test_loss_dde_fixed}")
    print(f"LSTM/GRU losses ({len(test_loss_lstm)} runs): {test_loss_lstm}")

    return test_loss_ode, test_loss_anode, test_loss_dde, test_loss_dde_fixed, test_loss_lstm