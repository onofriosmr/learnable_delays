import os
import matplotlib.pyplot as plt
import numpy as np
import torch
import argparse

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from typing import Tuple

from learnable_delays.results_processing.misc import (
    load_test_data,
    table_testset_error,
    get_confidence_interval,
    load_all_tested_model,
    get_number_params,
)

def plot_random_samples(
    prediction_samples_tuple,
    nb_subplots,
    model_names):
    
    font = {"size": 25} 
    plt.rc("font", **font)

    node_pred, anode_pred, dde_pred, dde_pred_fixed, lstm_pred = prediction_samples_tuple

    first_valid_sample = None
    for sample in prediction_samples_tuple:
        if sample is not None:
            first_valid_sample = sample
            break

    if first_valid_sample is None:
        print("WARNING: No valid prediction samples found in the input tuple. Cannot plot.")
        return

    batch_size = node_pred[1].shape[0]

    if batch_size == 0:
        print("WARNING: The sample batch size is 0. Cannot plot.")
        return

    fig, axes = plt.subplots(figsize=(12, 6), nrows=1, ncols=nb_subplots)
    axes = axes.flatten() 

    plotted_labels = set()
    for i in range(nb_subplots):
        if i >= len(axes):
             break

        ax = axes[i]

        idx = np.random.randint(0, batch_size)
        print(f"Plotting sample index: {idx} on subplot {i}")

        ax.plot(
            node_pred[0].cpu().numpy(), 
            node_pred[2][idx].cpu().detach().numpy(),
            label="Truth",
            linewidth=5.0,
            color='black' 
        )
        plotted_labels.add("Truth")

        samples_to_plot = [
            (node_pred, model_names[0], "--"),
            (anode_pred, model_names[1], "--"),
            (dde_pred, model_names[2], "--",),
            (dde_pred_fixed, model_names[3], "--"),
            (lstm_pred, model_names[4], "--",),
        ]

        for sample_tuple, name, linestyle in samples_to_plot:
            if sample_tuple is not None:
                ax.plot(
                    sample_tuple[0].cpu().numpy(), 
                    sample_tuple[1][idx].cpu().detach().numpy(),
                    linestyle=linestyle,
                    label=name,
                    linewidth=5.0,
                )
                plotted_labels.add(name)

            else:
                print(f"No prediction sample available for {name}.")

        ax.set_xlabel("t")
        if i == 0:
            ax.set_ylabel("y(t)")

    plt.subplots_adjust(hspace=-3.0)
    handles, labels = axes[i].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), prop={"size": 22})
    plt.tight_layout()
    plt.show()
   

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Running node experiments")
    parser.add_argument("--ndde_saved_model_path", type=str)
    parser.add_argument("--ndde_fixed_saved_model_path", type=str)
    parser.add_argument("--node_saved_model_path", type=str)
    parser.add_argument("--anode_saved_model_path", type=str)
    parser.add_argument("--lstm_saved_model_path", type=str)
    parser.add_argument("--dataset_saving_path", type=str)
    args = parser.parse_args()

    device = "cpu"
    dataset_saving_path = args.dataset_saving_path
    ndde_saved_model_path = args.ndde_saved_model_path
    ndde_fixed_saved_model_path = args.ndde_fixed_saved_model_path
    node_saved_model_path = args.node_saved_model_path
    anode_saved_model_path = args.anode_saved_model_path
    lstm_saved_model_path = args.lstm_saved_model_path

    ########################################################
    ############## HYPERPARAMETER FOR MODELS ###############
    ########################################################

    ts_test, ys_test = load_test_data("brusselator", dataset_saving_path)
    ts_test, ys_test = ts_test.to(device), ys_test.to(device)
    in_size, out_size, width_size, depth, list_delays, history_given = (
        ys_test.shape[-1],
        ys_test.shape[-1],
        32,
        4,
        torch.tensor([1.0, 1.0]),
        2,
    )
    lstm_hidden_size, lstm_num_layers = 4, 10

    # latent_width_size, latent_depth = 16, 3
    # hidden_size, latent_size = 16, 16
    # key = jr.PRNGKey(np.random.randint(0, 100))
    # data_key, model_key, loader_key, train_key, sample_key = jr.split(key, 5)

    ########################################################
    ############## TEST MSE LOSS FOR MODELS ################
    ########################################################

    loss_tuple, samples_tuple = (
        table_testset_error(
            "brusselator",
            dataset_saving_path,
            ndde_saved_model_path,
            ndde_fixed_saved_model_path,
            node_saved_model_path,
            anode_saved_model_path,
            lstm_saved_model_path,
            in_size,
            out_size,
            width_size,
            depth,
            history_given,
            list_delays=list_delays,
            lstm_hidden_size=lstm_hidden_size,
            lstm_num_layers=lstm_num_layers
        )
    )
    

    print("Confidence interval for test loss ...")
    for name, interval in zip(["NODE", "ANODE", "NDDE", "NDDE_FIXED", "LSTM"], get_confidence_interval(
        *loss_tuple
    )):
        print(f"{name} : {interval}")

      
    ########################################################
    ################ PLOTTING TESTSET SAMPLES ##############
    ########################################################
  
    for i in range(5):
        plot_random_samples(prediction_samples_tuple=samples_tuple, nb_subplots=2, model_names=("NODE", "ANODE", "NDDE", "NDDE_FIXED", "LSTM/GRU"))

    ########################################################
    ########### NUMBER OF PARAMS FOR EACH MODEL ############
    ########################################################
    
    ndde, ndde_fixed, node, anode, gru = load_all_tested_model(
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
        lstm_num_layers,
    )

    # latent_ode = LatentODE(
    #     data_size=in_size,
    #     hidden_size=hidden_size,
    #     latent_size=latent_size,
    #     width_size=latent_width_size,
    #     depth=latent_depth,
    #     key=model_key,
    # )
    # dir_list = next(os.walk(models_root_path + "/latent_ode/"))[1]
    # np.random.shuffle(dir_list)
    # latent_ode = eqx.tree_deserialise_leaves(
    #     models_root_path
    #     + "/latent_ode/"
    #     + dir_list[0]
    #     + "/latent_ode/saved_data/best_model.eqx",
    #     latent_ode,
    # )
    print("NDDE params : ", get_number_params(ndde))
    print("ANODE params : ", get_number_params(anode))
    print("NODE params : ", get_number_params(node))
    print("LSTM params : ", get_number_params(gru))
    del ndde, anode, node, gru
    # print(
    #     "LATENT ODE #params",
    #     sum(
    #         x.size
    #         for x in jax.tree_util.tree_leaves(eqx.filter(latent_ode, eqx.is_array))
    #     ),
    # )
   
    ########################################################
    ################ LONG TERM PREDICTIONS #################
    ########################################################
    
    ndde_model_args = [list_delays, in_size, out_size, width_size, depth]

    from learnable_delays.data_generation.dynamical_systems import brusellator

    idx = torch.randint(high=ys_test.shape[0], low=0, size=(1,)).item()
    y0 = ys_test[idx, 0].detach().cpu().numpy()
    y0 = np.hstack([y0, np.zeros_like(y0)])[None, ...]

    t0, t1, dt = 0, 4*19, (ts_test[1] - ts_test[0]).item()
    ts_long = np.linspace(t0, t1, int((t1 - t0) / dt))
    ys_long = brusellator(y0, ts_long, args=(1.0, 3.0))
    ys_long = ys_long[..., 0][..., None]
    ys_long = ys_long.to(torch.float32)
    ts_long = torch.tensor(ts_long, dtype=torch.float32)

    _, long_range_samples_tuple = (
        table_testset_error(
            "brusselator",
            dataset_saving_path,
            ndde_saved_model_path,
            ndde_fixed_saved_model_path,
            node_saved_model_path,
            anode_saved_model_path,
            lstm_saved_model_path,
            in_size,
            out_size,
            width_size,
            depth,
            history_given,
            lstm_hidden_size=lstm_hidden_size,
            lstm_num_layers=lstm_num_layers,
            ts=ts_long,
            ys=ys_long,
        )
    )

    ode_pred, anode_pred, dde_pred, dde_pred_fixed, lstm_pred  = long_range_samples_tuple

    plt.plot(
        ts_long, ys_long[0].detach().numpy(), label="TRUTH",  color='black'
    )
    plt.plot(ode_pred[0], ode_pred[1][0].detach().numpy(), label="NODE")
    plt.plot(
        anode_pred[0], anode_pred[1][0].detach().numpy(), label="ANODE"
    )
    plt.plot(dde_pred[0], dde_pred[1][0].detach().numpy(), label="NDDE")
    plt.plot(
        dde_pred_fixed[0], dde_pred_fixed[1][0].detach().numpy(), label="NDDE_FIXED"
    )
    
    plt.plot(
        lstm_pred[0], lstm_pred[1][0].detach().numpy(), label="LSTM/GRU"
    )
    plt.ylim(-4.0, 4)
    plt.legend()
    plt.xlabel("t")
    plt.ylabel("y(t)")
    plt.savefig("tmlr_images/long_predictions.png")
    plt.close()


    plt.plot(
        ts_long, ys_long[0].detach().numpy(), label="TRUTH",  color='black'
    )
    
    plt.plot(dde_pred[0], dde_pred[1][0].detach().numpy(), label="NDDE")
    plt.plot(
        dde_pred_fixed[0], dde_pred_fixed[1][0].detach().numpy(), label="NDDE_FIXED"
    )
    plt.legend()
    plt.xlim(0.0, 30)
    plt.xlabel("t")
    plt.ylabel("y(t)")
    plt.savefig("tmlr_images/long_predictions_dde.png")
    plt.close()

    grad_dde_pred = torch.gradient(dde_pred[1][0], dim=0)[0].detach().numpy()
    grad_dde_pred_fixed = torch.gradient(dde_pred_fixed[1][0], dim=0)[0].detach().numpy()
    grad_ode_pred = torch.gradient(ode_pred[1][0], dim=0)[0].detach().numpy()
    grad_anode_pred = torch.gradient(anode_pred[1][0], dim=0)[0].detach().numpy()
    grad_lstm_pred = torch.gradient(lstm_pred[1][0], dim=0)[0].detach().numpy()
    # grad_latent_ode_pred = (
    #     torch.gradient(latent_ode_pred[1][0], dim=0)[0].detach().numpy()
    # )
    grad_ys_long = torch.gradient(ys_long[0], dim=0)[0].detach().numpy()

    font = {"size": 25}
    plt.rc("font", **font)

    plt.figure(figsize=(15, 10))
    plt.plot(grad_ys_long, ys_long[0], label="TRUTH", linewidth=5.0, color='black')
    plt.plot(
        grad_ode_pred,
        ode_pred[1][0].detach().numpy(),
        "--",
        label="NODE",
        linewidth=5.0,
    )
    plt.plot(
        grad_anode_pred,
        anode_pred[1][0].detach().numpy(),
        "--",
        label="ANODE",
        linewidth=5.0,
    )
    plt.plot(
        grad_dde_pred,
        dde_pred[1][0].detach().numpy(),
        "--",
        label="NDDE",
        linewidth=5.0,
    )
    plt.plot(
        grad_dde_pred_fixed,
        dde_pred_fixed[1][0].detach().numpy(),
        "--",
        label="NDDE_FIXED",
        linewidth=5.0,
    )
    plt.plot(
        grad_lstm_pred,
        lstm_pred[1][0].detach().numpy(),
        "--",
        label="LSTM/GRU",
        linewidth=5.0,
    )
    # plt.plot(
    #     grad_latent_ode_pred,
    #     latent_ode_pred[1][0].detach().numpy(),
    #     "--",
    #     label="LATENT_ODE",
    #     linewidth=5.0,
    # )
    plt.legend()
    plt.xlim(-0.2, 0.5)
    plt.ylim(0.0, 4.0)
    plt.xlabel("y(t)")
    plt.ylabel("y'(t)")
    plt.tight_layout()
    plt.savefig("tmlr_images/phase_space_long_predictions.png")
    plt.close()
