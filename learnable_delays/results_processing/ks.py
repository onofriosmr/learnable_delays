# import os
import matplotlib.pyplot as plt
import numpy as np
import torch
import argparse
import seaborn as sns
import math
# import equinox as eqx
# import jax
# import jax.numpy as jnp
# import jax.random as jr
from typing import Tuple
from nolitsa.lyapunov import mle

from learnable_delays.results_processing.misc import (
    load_test_data,
    table_testset_error,
    get_confidence_interval,
    load_all_tested_model,
    get_number_params,
)

def compute_mle(data, window=50):
    return mle(data.cpu().detach().numpy().astype(np.float64), window=window)

def plot_mle(x, y, label, color):
    plt.plot(x, np.mean(y, axis=0), label=label, color=color)
    plt.fill_between(
        x,
        np.mean(y, axis=0) - np.std(y, axis=0),
        np.mean(y, axis=0) + np.std(y, axis=0),
        alpha=0.2,
        color=color
    )
   
def plot_features_in_subplots_two_rows(
    prediction_samples_tuple,
    model_names
):
    
    font = {"size": 25}
    plt.rc("font", **font)

    first_valid_sample = None
    for sample in prediction_samples_tuple:
        if sample and sample[1] is not None:
            first_valid_sample = sample
            break

    if first_valid_sample is None:
        print("WARNING: No valid prediction samples found. Cannot plot.")
        return

    predictions_tensor = first_valid_sample[1]
    batch_size = predictions_tensor.shape[0]
    num_features = predictions_tensor.shape[2]

    if batch_size == 0:
        print("WARNING: The sample batch size is 0. Cannot plot.")
        return

    ncols = math.ceil(num_features / 2)
    nrows = 2

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(9 * ncols, 12),  
        sharex=True,
        squeeze=False  
    )
    axes = axes.flatten()

    idx = np.random.randint(0, batch_size)
    print(f"Plotting sample index: {idx} across {num_features} features.")

    truth_provider = prediction_samples_tuple[0]

    for feature_idx in range(num_features):
        ax = axes[feature_idx]

        ax.plot(
            truth_provider[0].cpu().numpy(),
            truth_provider[2][idx, :, feature_idx].cpu().detach().numpy(),
            label="Truth",
            linewidth=5.0,
            color='black'
        )

        for sample_tuple, name in zip(prediction_samples_tuple, model_names):
            if sample_tuple and sample_tuple[1] is not None:
                ax.plot(
                    sample_tuple[0].cpu().numpy(),
                    sample_tuple[1][idx, :, feature_idx].cpu().detach().numpy(),
                    linestyle="--",
                    label=name,
                    linewidth=4.0,
                )

        ax.set_ylabel(f"Feature {feature_idx + 1}")
        ax.grid(True, linestyle='--', alpha=0.6)

    for i in range(num_features, len(axes)):
        axes[i].set_visible(False)

    for i in range(ncols):
      if num_features > ncols: 
          if axes[i+ncols].get_visible():
            axes[i+ncols].set_xlabel("t")
      else: 
          if axes[i].get_visible():
            axes[i].set_xlabel("t")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.05), 
        ncol=len(labels),
        prop={"size": 22}
    )

    plt.tight_layout(rect=[0, 0.03, 1, 1])
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Running node experiments")
    parser.add_argument("--ndde_saved_model_path", type=str)
    parser.add_argument("--ndde_fixed_saved_model_path", type=str)
    parser.add_argument("--node_saved_model_path", type=str)
    parser.add_argument("--anode_saved_model_path", type=str)
    parser.add_argument("--lstm_saved_model_path", type=str)
    parser.add_argument("--dataset_saving_path", type=str)
    parser.add_argument("--nb_features", type=int, default=5)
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

    ts_test, ys_test = load_test_data("ks", dataset_saving_path)
    ts_test, ys_test = ts_test.to(device), ys_test.to(device)
    ys_test = ys_test.to(torch.float32)

    feat_idx = torch.arange(args.nb_features) * (ys_test.shape[-1] // args.nb_features)
    feat_idx = feat_idx % ys_test.shape[-1]
    ys_test = ys_test[..., feat_idx]


    in_size, out_size, width_size, depth, list_delays, history_given = (
        ys_test.shape[-1],
        ys_test.shape[-1],
        64,
        3,
        torch.ones((5,)),
        5,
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
            "ks",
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
            ts=ts_test,
            ys=ys_test
            
        )
    )

    labels = ["NODE", "ANODE", "NDDE", "NDDE_FIXED", "LSTM/GRU"]
    print("Confidence interval for test loss ...")
    for name, interval in zip(labels, get_confidence_interval(
        *loss_tuple
    )):
        print(f"{name} : {interval}")

      
    ########################################################
    ################ PLOTTING TESTSET SAMPLES ##############
    ########################################################
  
    for i in range(5):
        plot_features_in_subplots_two_rows(prediction_samples_tuple=samples_tuple, model_names=("NODE", "ANODE", "NDDE", "NDDE_FIXED", "LSTM/GRU"))
        plt.savefig("ks_testset_" + str(i) + ".png", bbox_inches="tight")
        plt.close()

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
    print("NDDE_FIXED params : ", get_number_params(ndde_fixed))
    print("ANODE params : ", get_number_params(anode))
    print("NODE params : ", get_number_params(node))
    print("LSTM params : ", get_number_params(gru))
    del ndde, ndde_fixed, anode, node, gru
    # print(
    #     "LATENT ODE #params",
    #     sum(
    #         x.size
    #         for x in jax.tree_util.tree_leaves(eqx.filter(latent_ode, eqx.is_array))
    #     ),
    # )
    
    ########################################################
    ########### CHECKING OUT TESTSET STATISTICS ############
    ########################################################

    columns, rows = 3, 2
    fig, axes = plt.subplots(rows, columns, figsize=(20, 12)) 
    font_settings = {"size": 10}
    plt.rc("font", **font_settings)
    sns.set_style(style='white')

    axes = axes.flatten()

    for i in range(1, 6):
        ax = axes[i-1] 
        
        ax.set_ylim(top=1.0, bottom=0.) 
        sns.kdeplot(
            data=ys_test[... , i - 1].cpu().detach().numpy().flatten(),
            ax=ax,
            label="Truth",
            color='black',
            linewidth=5.0,
        )
        
        sns.kdeplot(
            data=samples_tuple[0][1][... , i - 1].cpu().detach().numpy().flatten(),
            label=labels[0],
            ax=ax,
            linewidth=3.0,
            linestyle="--",
        )
        sns.kdeplot(
            data=samples_tuple[1][1][... , i - 1].cpu().detach().numpy().flatten(),
            label=labels[1],
            ax=ax,
            linewidth=3.0,
            linestyle="--",
        )
        sns.kdeplot(
            data=samples_tuple[2][1][... , i - 1].cpu().detach().numpy().flatten(),
            label=labels[2],
            ax=ax,
            linestyle="--",
            linewidth=3.0,
        )
        sns.kdeplot(
            data=samples_tuple[3][1][... , i - 1].cpu().detach().numpy().flatten(),
            label=labels[3],
            ax=ax,
            linestyle="--",
            linewidth=3.0,
        )
        
        sns.kdeplot(
            data=samples_tuple[4][1][... , i - 1].cpu().detach().numpy().flatten(),
            label=labels[4],
            ax=ax,
            linestyle="--",
            linewidth=3.0,
        )
        
        ax.set_xlabel('x')
        
        if i not in [1, 4]:
            ax.set_ylabel("")

    handles, labels_from_plot = axes[4].get_legend_handles_labels()
    axes[5].axis('off')

    font_legend = {"size": 25}
    legend = axes[5].legend(
        handles, 
        labels_from_plot, 
        loc="center", 
        fontsize=font_legend["size"],
        frameon=True, 
        title="Models"
    )
    legend.get_title().set_fontsize(str(font_legend["size"])) 

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(f"ks_test_density_updated.png", bbox_inches='tight')
    plt.show()
    plt.close()

    ########################################################
    ################ COMPUTING TESTSET MLE #################
    ########################################################

    list_truth_mle, list_dde_mle, list_dde_mle_fixed, list_anode_mle, list_ode_mle, list_latent_mle, list_lstm_mle = [], [], [], [], [], [], []
    for i in range(40):
        list_truth_mle.append(compute_mle(samples_tuple[0][2][i]))
        list_ode_mle.append(compute_mle(samples_tuple[0][1][i]))
        list_anode_mle.append(compute_mle(samples_tuple[1][1][i]))
        list_dde_mle.append(compute_mle(samples_tuple[2][1][i]))
        list_dde_mle_fixed.append(compute_mle(samples_tuple[3][1][i]))
        list_lstm_mle.append(compute_mle(samples_tuple[3][1][i]))

    dt = float(ts_test[1] - ts_test[0])

    time_truth = np.arange(len(list_truth_mle[0])) * dt
    time_ode = np.arange(len(list_ode_mle[0])) * dt
    time_anode = np.arange(len(list_anode_mle[0])) * dt
    time_dde = np.arange(len(list_dde_mle[0])) * dt
    time_dde_fixed = np.arange(len(list_dde_mle_fixed[0])) * dt
    time_lstm = np.arange(len(list_lstm_mle[0])) * dt
  
    plot_mle(time_truth, list_truth_mle, "TRUTH", "black")
    plot_mle(time_ode, list_ode_mle, "ODE", "green")
    plot_mle(time_anode, list_anode_mle, "ANODE", "orange")
    plot_mle(time_dde, list_dde_mle, "DDE", "red")
    plot_mle(time_dde_fixed, list_dde_mle_fixed, "DDE_FIXED", "pink")
    plot_mle(time_lstm, list_lstm_mle, "LSTM/GRU", "purple")

    plt.xlabel('Time')
    plt.ylabel('Maximum Lyapunov Exponent')
    plt.title('Comparison of Maximum Lyapunov Exponents')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig("ks_mle_comparison.png", bbox_inches='tight')
    plt.close()

    idx = 40 # idx needs to be adjusted to get the slope of the MLE
    a_truth, _ = np.polyfit(time_truth[10:idx], np.mean([i[10:idx] for i in list_truth_mle], axis=0), 1)
    a_ode, _ = np.polyfit(time_ode[10:idx], np.mean([i[10:idx] for i in list_ode_mle], axis=0), 1)
    a_anode, _ = np.polyfit(time_anode[10:idx], np.mean([i[10:idx] for i in list_anode_mle], axis=0), 1)
    a_dde, _ = np.polyfit(time_dde[10:idx], np.mean([i[10:idx] for i in list_dde_mle], axis=0), 1)
    a_dde_fixed, _ = np.polyfit(time_dde_fixed[10:idx], np.mean([i[10:idx] for i in list_dde_mle_fixed], axis=0), 1)
    a_lstm, _ = np.polyfit(time_lstm[10:idx], np.mean([i[10:idx] for i in list_lstm_mle], axis=0), 1)

    print("Truth", a_truth, np.exp(a_truth))
    print("ODE", a_ode, np.exp(a_ode))
    print("ANODE", a_anode, np.exp(a_anode))
    print("DDE", a_dde, np.exp(a_dde))
    print("DDE_FIXED", a_dde_fixed, np.exp(a_dde_fixed))
    print("LSTM/GRU", a_lstm, np.exp(a_lstm))
    