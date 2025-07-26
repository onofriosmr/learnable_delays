import json
import math
import os
import random
import numpy as np
import torch
from pathlib import Path
from typing import List, Tuple, Optional, Type, Dict 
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
    indices_path = dataset_dir / "test_indices.npy"

    ys_full = torch.load(ys_path, weights_only=True, map_location=torch.device('cpu'))
    ts_full = torch.load(ts_path, weights_only=True, map_location=torch.device('cpu'))

    test_indices = torch.from_numpy(np.load(indices_path))
    ys_test = ys_full[test_indices]
    ys_test, ts_full = ys_test.to(torch.float32), ts_full.to(torch.float32)

    return ts_full, ys_test

def get_confidence_interval(*args):
    tmp = []
    for elmt in args:
        elmt = torch.tensor([item for item in elmt if not (math.isnan(item)) == True])
        tmp.append((torch.mean(elmt), torch.std(elmt)))
    return [f"$ {elmt[0]} pm {elmt[1]} $" for elmt in tmp]

def get_number_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_model_from_run(
    model_base_path: str,
    model_class: Type[torch.nn.Module],
    model_args: list,
    checkpoint_rel_path: str,  
    device: torch.device,
) -> Optional[torch.nn.Module]:
    """
    Loads a model checkpoint. If run_identifier is specified, loads from that
    exact run. If run_identifier is None, finds all valid runs (containing the
    checkpoint) and loads from a RANDOMLY selected one.

    Args:
        model_base_path: Base directory containing different run subdirectories.
        model_class: The class of the model to instantiate (e.g., NODE).
        model_args: Arguments needed to instantiate the model class.
        checkpoint_rel_path: Relative path from the run directory to the checkpoint file.
        device: The torch device to load the model onto.
        run_identifier: If provided, load from the subdirectory with this exact name.
                        If None, attempts to load from a randomly selected valid run directory.

    Returns:
        The loaded model instance (in eval mode) or None if loading fails.
    """
    print(f"\n--- Loading Model: {model_class.__name__} ---")
    base_dir = Path(model_base_path).resolve()
    print(f"Base directory: {base_dir}")

    if not base_dir.is_dir():
        print(f"ERROR: Base directory not found or is not a directory: {base_dir}")
        return None

    target_run_dir = None
    potential_checkpoint_path = None
    checkpoint_path_parts = Path(checkpoint_rel_path).parts

    # --- Find and Load Random Run ---
    print(f"Attempting to load a random valid run...")
    valid_run_dirs = []
    for item in base_dir.iterdir():
        if item.is_dir():
            run_dir = item
            chkpt_path = run_dir.joinpath(*checkpoint_path_parts)
            if chkpt_path.is_file():
                valid_run_dirs.append(
                    run_dir
                )  # Store the Path object of the valid run dir

    if not valid_run_dirs:
        print(
            f"ERROR: No valid run directories with checkpoint '{checkpoint_rel_path}' found in {base_dir}"
        )
        return None

    # Randomly select one of the valid run directories
    target_run_dir = random.choice(valid_run_dirs)
    potential_checkpoint_path = target_run_dir.joinpath(*checkpoint_path_parts)
    print(f"Randomly selected valid run: {target_run_dir.name}")

    # --- Load the model from the identified run (specific or random) ---
    if target_run_dir and potential_checkpoint_path:
        print(f"Loading checkpoint: {potential_checkpoint_path}")
        try:
            # Instantiate model and move to device *before* loading state_dict
            model = model_class(*model_args).to(device)

            # Load state dict onto the correct device
            state_dict = torch.load(
                potential_checkpoint_path, map_location=device, weights_only=True
            )
            model.load_state_dict(state_dict)
            model.eval()  # Set to evaluation mode
            print(
                f"Successfully loaded {model_class.__name__} from run {target_run_dir.name}"
            )
            return model

        except FileNotFoundError:
            # This might happen in a race condition, though less likely after is_file() check
            print(
                f"ERROR: Checkpoint file disappeared unexpectedly: {potential_checkpoint_path}"
            )
        except Exception as e:
            print(f"ERROR loading model from {target_run_dir.name}: {e}")

    return None  # Return None if loading failed

def process_model_runs(
    model_type_name: str,
    base_model_path: str,
    model_class,
    trainer_class,
    checkpoint_rel_path: str,
    model_args: list,
    trainer_args: list,
    evaluate_args: list,
    loss_results_list: list,
    prediction_samples_dict: dict, 
    ts: torch.Tensor, 
    ys: torch.Tensor,
    loss_function,
    eval_device: torch.device 
):
    print(f"\n--- Processing {model_type_name} Models ---")
    base_dir = Path(base_model_path).resolve()
    print(f"Base directory: {base_dir}")

    if not base_dir.is_dir():
        print(f"Warning: {model_type_name} base directory not found: {base_dir}. Skipping.")
        return

    checkpoint_path_parts = Path(checkpoint_rel_path).parts

    valid_run_dirs = []
    for item in base_dir.iterdir():
        if item.is_dir():
            run_dir = item
            print(run_dir)
            potential_checkpoint_path = run_dir.joinpath(*checkpoint_path_parts)
            print("potential_checkpoint_path", potential_checkpoint_path)
            if potential_checkpoint_path.is_file():
                valid_run_dirs.append(run_dir)

    if not valid_run_dirs:
        print(f"Warning: No valid runs with checkpoints found for {model_type_name} in {base_dir}")
        prediction_samples_dict[model_type_name] = None 
        return

    chosen_run_index = random.randrange(len(valid_run_dirs)) # 0 to len-1
    chosen_run_dir = valid_run_dirs[chosen_run_index]
    print(f"Will attempt to store predictions from run: {chosen_run_dir.name} (Index {chosen_run_index}) for {model_type_name}")
    prediction_sample_for_this_type = None 

    for i, run_dir in enumerate(valid_run_dirs):
        potential_checkpoint_path = run_dir.joinpath(*checkpoint_path_parts)
        print(f"Processing Run: {run_dir.name} (Index {i})")

        try:
            
            current_model_args = list(model_args) 
            if model_class is NDDE and isinstance(current_model_args[0], torch.Tensor):
                 current_model_args[0] = current_model_args[0].to(eval_device)

            model = model_class(*current_model_args) 
            model = model.to(eval_device)
            state_dict = torch.load(
                potential_checkpoint_path,
                map_location=eval_device,
                weights_only=True,
            )
            model.load_state_dict(state_dict)
            model.eval()

            try : 
                print("model delays", model.delays)
            except :
                print("model delays not available")
                
            if trainer_class != LSTMTrainer:
                trainer = trainer_class(
                    model, *trainer_args, create_dir=False, solver=Dopri5()
                )
            else:
                trainer = trainer_class(
                    model, *trainer_args, create_dir=False
                )

            ts_eval, ys_eval = ts.to(eval_device), ys.to(eval_device)
            pred_results: Tuple = trainer.evaluate(ts_eval, ys_eval, *evaluate_args)

            if len(pred_results) < 3:
                print(f"ERROR: Trainer evaluate for {model_type_name} in run {run_dir.name} returned insufficient values.")
                if i == chosen_run_index:
                    print(f"WARNING: Failed to get valid predictions from the chosen run {run_dir.name}. No sample will be stored.")
                continue 

            y_pred_for_loss = pred_results[1]
            y_true_for_loss = pred_results[2]

            if y_pred_for_loss.shape != y_true_for_loss.shape:
                print(f"WARNING: Shape mismatch in {run_dir.name}. Skipping loss calc.")
                if i == chosen_run_index:
                     print(f"WARNING: Shape mismatch in chosen run {run_dir.name}. No sample will be stored.")
                continue

            loss = loss_function(
                y_pred_for_loss, y_true_for_loss
            ).item()
            loss_results_list.append(loss) 
            print(f"{model_type_name} loss from {run_dir.name}: {loss:.6f}")

            if i == chosen_run_index:
                prediction_sample_for_this_type = tuple(p.detach().clone() for p in pred_results)
                print(f"Successfully stored predictions from chosen run {run_dir.name}")


        except FileNotFoundError:
            print(f"ERROR: Checkpoint disappeared unexpectedly: {potential_checkpoint_path}")
        except Exception as e:
            print(f"ERROR processing {model_type_name} in {run_dir.name}: {e}")
            import traceback
            traceback.print_exc() 
            if i == chosen_run_index:
                print(f"WARNING: Error occurred while processing chosen run {run_dir.name}. No sample will be stored.")


    prediction_samples_dict[model_type_name] = prediction_sample_for_this_type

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
    loss_function=torch.nn.MSELoss(),
    list_delays: Optional[torch.Tensor] = torch.tensor([1.0, 1.0]),
    device: str = "cpu",
    lstm_hidden_size: int = 5,
    lstm_num_layers: int = 10,
    activation = torch.nn.ReLU,
    ts = None,
    ys = None,
) -> Tuple[
    Tuple[List[float], List[float], List[float], List[float], List[float]],
    Tuple[Optional[Tuple], Optional[Tuple], Optional[Tuple], Optional[Tuple], Optional[Tuple]]
]:
    (
        test_loss_ode,
        test_loss_anode,
        test_loss_dde,
        test_loss_dde_fixed,
        test_loss_lstm,
    ) = ([], [], [], [], [])

    prediction_samples: Dict[str, Optional[Tuple]] = {
        "NODE": None, "ANODE": None, "NDDE": None, "NDDE_FIXED": None, "LSTM/GRU": None,
    }

    eval_device = torch.device(device)
    print(f"Evaluation device set to: {eval_device}")

    print(f"\n--- Loading Test Data ---")
    print(f"Dataset: '{datasetname}', Base Path: '{dataset_saving_path}'")
    try:
        if ts is None or ys is None:
            # Load data only if not provided
            ts, ys = load_test_data(datasetname, dataset_saving_path)
        
        print(f"Test data loaded. ts shape: {ts.shape}, ys shape: {ys.shape}")
    except FileNotFoundError as e:
        print(f"ERROR: Failed to load test data. {e}")
        raise
    except Exception as e:
        print(f"ERROR: An unexpected error occurred during data loading: {e}")
        raise
    
   
    process_model_runs(
        model_type_name="NODE",
        base_model_path=node_saved_model_path,
        model_class=NODE,
        trainer_class=ODETrainer,
        checkpoint_rel_path="ode/saved_data/best_model.pt",
        model_args=[in_size, out_size, width_size, depth, activation],
        trainer_args=[1.0, 1.0, "."],
        evaluate_args=[ts.shape[0]],
        loss_results_list=test_loss_ode,
        prediction_samples_dict=prediction_samples,
        ts=ts, ys=ys, loss_function=loss_function, eval_device=eval_device 
    )

    process_model_runs(
        model_type_name="ANODE",
        base_model_path=anode_saved_model_path,
        model_class=ANODE,
        trainer_class=ANODETrainer,
        checkpoint_rel_path="anode/saved_data/best_model.pt",
        model_args=[(len(list_delays) -1) * in_size if list_delays is not None else 0, in_size, out_size, width_size, depth, activation],
        trainer_args=[1.0, 1.0, "."],
        evaluate_args=[ts.shape[0]],
        loss_results_list=test_loss_anode,
        prediction_samples_dict=prediction_samples,
        ts=ts, ys=ys, loss_function=loss_function, eval_device=eval_device 
    )

    ndde_model_args = [list_delays, in_size, out_size, width_size, depth, activation]

    process_model_runs(
        model_type_name="NDDE",
        base_model_path=ndde_saved_model_path,
        model_class=NDDE,
        trainer_class=DDETrainer,
        checkpoint_rel_path="dde/saved_data/best_model.pt",
        model_args=ndde_model_args, 
        trainer_args=[1.0, 1.0, "."],
        evaluate_args=[ts.shape[0]],
        loss_results_list=test_loss_dde,
        prediction_samples_dict=prediction_samples,
        ts=ts, ys=ys, loss_function=loss_function, eval_device=eval_device 
    )

    process_model_runs(
        model_type_name="NDDE_FIXED",
        base_model_path=ndde_fixed_saved_model_path,
        model_class=NDDE,
        trainer_class=DDETrainer,
        checkpoint_rel_path="dde/saved_data/best_model.pt",
        model_args=ndde_model_args, 
        trainer_args=[1.0, 1.0, "."],
        evaluate_args=[ts.shape[0]],
        loss_results_list=test_loss_dde_fixed,
        prediction_samples_dict=prediction_samples,
        ts=ts, ys=ys, loss_function=loss_function, eval_device=eval_device 
    )

    process_model_runs(
        model_type_name="LSTM/GRU",
        base_model_path=lstm_saved_model_path,
        model_class=GRUModel,
        trainer_class=LSTMTrainer,
        checkpoint_rel_path="lstm/saved_data/best_model.pt",
        model_args=[in_size, lstm_hidden_size, lstm_num_layers],
        trainer_args=[1.0, 1.0, "."],
        evaluate_args=[ts.shape[0], history_given],
        loss_results_list=test_loss_lstm,
        prediction_samples_dict=prediction_samples,
        ts=ts, ys=ys, loss_function=loss_function, eval_device=eval_device 
    )


    print("\n--- Evaluation Summary ---")
    print(f"NODE losses ({len(test_loss_ode)} runs): {test_loss_ode}")
    print(f"ANODE losses ({len(test_loss_anode)} runs): {test_loss_anode}")
    print(f"NDDE losses ({len(test_loss_dde)} runs): {test_loss_dde}")
    print(f"NDDE FIXED losses ({len(test_loss_dde_fixed)} runs): {test_loss_dde_fixed}")
    print(f"LSTM/GRU losses ({len(test_loss_lstm)} runs): {test_loss_lstm}")
    

    loss_tuple = (test_loss_ode, test_loss_anode, test_loss_dde, test_loss_dde_fixed, test_loss_lstm)
    samples_tuple = (
        prediction_samples.get("NODE"),
        prediction_samples.get("ANODE"),
        prediction_samples.get("NDDE"),
        prediction_samples.get("NDDE_FIXED"),
        prediction_samples.get("LSTM/GRU")
    )

    return loss_tuple, samples_tuple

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
    r_idx = random.randint(0, len(node_dir) - 1)

    node = NODE(in_size, out_size, width_size, depth)
    node = node.to(device)
    node.load_state_dict(
            torch.load(
                os.path.join(
                    node_saved_model_path, node_dir[r_idx] + "/ode/saved_data/best_model.pt",
                ),
                weights_only=True,
                map_location=torch.device("cpu"),
            )
        )
    node.eval()

    anode_dir = os.listdir(anode_saved_model_path)
    r_idx = random.randint(0, len(anode_dir) - 1)

    anode = ANODE(in_size * (len(list_delays)-1), in_size, out_size, width_size, depth)
    anode = anode.to(device)
    anode.load_state_dict(
            torch.load(
                os.path.join(
                    anode_saved_model_path,
                    anode_dir[r_idx] + "/anode/saved_data/best_model.pt",

                ),
                weights_only=True,
                map_location=torch.device("cpu"),
            )
        )
    
    anode.eval()

    lstm_dir = os.listdir(lstm_saved_model_path)
    r_idx = random.randint(0, len(lstm_dir) - 1)

    gru = GRUModel(in_size, lstm_hidden_size, lstm_num_layer)
    gru = gru.to(device)
    gru.load_state_dict(
                torch.load(
                    os.path.join(
                        lstm_saved_model_path,
                        lstm_dir[r_idx] + "/lstm/saved_data/best_model.pt",
                    ),
                    weights_only=True,
                    map_location=torch.device("cpu"),
                )
            )
    gru.eval()
    
 
    ndde_dir = os.listdir(ndde_saved_model_path)
    r_idx = random.randint(0, len(ndde_dir) - 1)

    ndde = NDDE(list_delays, in_size, out_size, width_size, depth)
    ndde = ndde.to(device)
    ndde.load_state_dict(
            torch.load(
                os.path.join(
                    ndde_saved_model_path,
                    ndde_dir[r_idx] + "/dde/saved_data/best_model.pt",
                ),
                weights_only=True,
                map_location=torch.device("cpu"),
            )
        )
    ndde.eval()

    ndde_fixed_dir = os.listdir(ndde_fixed_saved_model_path)
    r_idx = random.randint(0, len(ndde_fixed_dir) - 1)

    ndde_fixed = NDDE(list_delays, in_size, out_size, width_size, depth)
    ndde_fixed = ndde_fixed.to(device)
    ndde_fixed.load_state_dict(
            torch.load(
                os.path.join(
                    ndde_fixed_saved_model_path,
                    ndde_fixed_dir[r_idx] + "/dde/saved_data/best_model.pt",
                ),
                weights_only=True,
                map_location=torch.device("cpu"),
            )
        )
    ndde_fixed.eval()
    return ndde, ndde_fixed, node, anode, gru