# import os
import matplotlib.pyplot as plt
import numpy as np
import torch
import argparse

# import equinox as eqx
# import jax
# import jax.numpy as jnp
# import jax.random as jr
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
        3,
        torch.tensor([1.0]),
        1,
    )
    lstm_hidden_size, lstm_num_layers = 7,7
    # latent_width_size, latent_depth = 16, 3
    # hidden_size, latent_size = 16, 16
    # key = jr.PRNGKey(np.random.randint(0, 100))
    # data_key, model_key, loader_key, train_key, sample_key = jr.split(key, 5)

    ########################################################
    ############## TEST MSE LOSS FOR MODELS ################
    ########################################################

    loss_tuple, samples_tuple = (
        table_testset_error(
            "cavity",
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
            activation=torch.nn.SiLU,
            lstm_hidden_size=lstm_hidden_size,
            lstm_num_layers=lstm_num_layers,
            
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
   
