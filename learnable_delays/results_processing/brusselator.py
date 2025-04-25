import os
import matplotlib.pyplot as plt
import numpy as np
import torch
import argparse

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

from learnable_delays.models.latent_ode import LatentODE
from learnable_delays.results_processing.misc import (
    load_test_data,
    evaluate_test_set,
    table_testset_error,
    get_confidence_interval,
    load_all_tested_model,
    get_number_params,
)


def plot_random_samples(
    dde_pred=None,
    dde_pred_fixed=None,
    ode_pred=None,
    lstm_pred=None,
    anode_pred=None,
    nb_subplots=2,
):
    font = {"size": 25}
    plt.rc("font", **font)
    labels = ["truth", "anode", "dde", "dde_fixed", "ode", "lstm"]

    fig, axes = plt.subplots(figsize=(12, 6), nrows=1, ncols=nb_subplots)
    for i in range(nb_subplots):
        idx = np.random.randint(0, dde_pred[1].shape[0])

        axes[i].plot(
            ode_pred[0],
            ode_pred[2][idx].cpu().detach().numpy(),
            label="Truth",
            linewidth=5.0,
        )
        axes[i].plot(
            anode_pred[0],
            anode_pred[1][idx].cpu().detach().numpy(),
            "--",
            label="ANODE",
            linewidth=5.0,
        )
        axes[i].plot(
            dde_pred[0],
            dde_pred[1][idx].cpu().detach().numpy(),
            "--",
            label="DDE",
            linewidth=5.0,
        )
        axes[i].plot(
            dde_pred_fixed[0],
            dde_pred_fixed[1][idx].cpu().detach().numpy(),
            "--",
            label="DDE_FIXED",
            linewidth=5.0,
        )
        axes[i].plot(
            ode_pred[0],
            ode_pred[1][idx].cpu().detach().numpy(),
            "--",
            label="ODE",
            linewidth=5.0,
        )
        axes[i].plot(
            lstm_pred[0],
            lstm_pred[1][idx].cpu().detach().numpy(),
            "--",
            label="LSTM",
            linewidth=5.0,
        )
        # axes[i].plot(
        #     latent_ode_pred[0],
        #     latent_ode_pred[1][idx],
        #     "--",
        #     label="Latent ODE",
        #     linewidth=5.0,
        # )
        axes[i].set_xlabel("t")
        axes[0].set_ylabel("y(t)")
        # axes.set_aspect("equal", adjustable="box")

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

    ts, ys = load_test_data(
        "brusselator", dataset_saving_path
    )
    ts, ys = ts.to(device), ys.to(device)

    in_size, out_size, width_size, depth, list_delays, history_given = (
        ys.shape[-1],
        ys.shape[-1],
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
    test_loss_ode, test_loss_anode, test_loss_dde, test_loss_dde_fixed, test_loss_lstm = (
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
        )
    )

    
    print("Confidence interval for test loss ...")
    for name, interval in zip(["NODE", "ANODE", "NDDE", "NDDE_FIXED", "LSTM"], get_confidence_interval(
        test_loss_ode, test_loss_anode, test_loss_dde, test_loss_dde_fixed, test_loss_lstm
    )):
        print(f"{name} : {interval}")
   
    ########################################################
    ######## LOADING MODELS FOR SAMPLING PREDICTION ########
    ########################################################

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
    #     + "/latent_ode/saved_data/last_model.eqx",
    #     latent_ode,
    # )
 
    
    ndde, ndde_fixed, anode, node, gru = load_all_tested_model(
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

    print("NDDE #params", get_number_params(ndde))
    print("ANODE #params", get_number_params(anode))
    print("NODE #params", get_number_params(node))
    print("LSTM #params", get_number_params(gru))
    # print(
    #     "LATENT ODE #params",
    #     sum(
    #         x.size
    #         for x in jax.tree_util.tree_leaves(eqx.filter(latent_ode, eqx.is_array))
    #     ),
    # )

    ########################################################
    ################## EVALUATING TESTSET ##################
    ########################################################

    dde_pred, dde_pred_fixed, ode_pred, anode_pred, lstm_pred = evaluate_test_set(
        ndde, ndde_fixed, node, anode, gru, ts, ys, history_given
    )

    for i in range(5):
        plt.plot(dde_pred_fixed[0], dde_pred_fixed[1][i].cpu().detach().numpy(), label="DDE_FIXED")
        plt.plot(dde_pred_fixed[0], dde_pred_fixed[2][i].cpu().detach().numpy(), label="gt")

        plt.plot(dde_pred[0], dde_pred[1][i].cpu().detach().numpy(), "--", label="DDE")
        plt.plot(dde_pred[0], dde_pred[2][i].cpu().detach().numpy(),  "--", label="gt")

        plt.legend()
        plt.show()
    ########################################################
    ################ PLOTTING TESTSET SAMPLES ##############
    ########################################################

    for i in range(5):
        plot_random_samples(dde_pred, dde_pred_fixed, ode_pred, lstm_pred, anode_pred)

    ########################################################
    ################ LONG TERM PREDICTIONS #################
    ########################################################

    # with torch.no_grad():
    #     from learnable_delays.data_generation.dynamical_systems import brusellator

    #     rdx_idx = np.random.randint(0, ys.shape[0])
    #     y0 = ys[rdx_idx, 0]
    #     y0 = torch.hstack([y0, torch.zeros_like(y0)])[None, ...]

    #     ## Long term predictions for brusselator
    #     t0, t1, dt = 0, 5*19, ts[1] - ts[0]
    #     ts_long = torch.linspace(t0, t1, int((t1 - t0) / dt))
    #     ys_long = brusellator(y0, ts_long, args=(1.0, 3.0))
    #     ys_long = ys_long.to(torch.float32)
    #     ys_long = ys_long[..., 0][..., None]

    #     dde_pred, dde_pred_fixed, ode_pred, anode_pred, lstm_pred = evaluate_test_set(
    #         ndde, ndde_fixed, node, anode, gru, ts_long, ys_long, history_given
    #     )

    #     plot_random_samples(
    #         dde_pred,
    #         dde_pred_fixed,
    #         ode_pred,
    #         lstm_pred,
    #         anode_pred,
    #         nb_subplots=2,
    #     )

    #     grad_dde_pred = torch.gradient(dde_pred[1][0], dim=0)[0].detach().numpy()
    #     grad_dde_pred_fixed = torch.gradient(dde_pred_fixed[1][0], dim=0)[0].detach().numpy()
    #     grad_ode_pred = torch.gradient(ode_pred[1][0], dim=0)[0].detach().numpy()
    #     grad_anode_pred = torch.gradient(anode_pred[1][0], dim=0)[0].detach().numpy()
    #     grad_lstm_pred = torch.gradient(lstm_pred[1][0], dim=0)[0].detach().numpy()
    #     # grad_latent_ode_pred = (
    #     #     torch.gradient(latent_ode_pred[1][0], dim=0)[0].detach().numpy()
    #     # )
    #     grad_ys_long = torch.gradient(ys_long[0], dim=0)[0].detach().numpy()

    #     font = {"size": 25}
    #     plt.rc("font", **font)

    #     # Create a large figure
    #     plt.figure(figsize=(15, 10))
    #     plt.plot(grad_ys_long, ys_long[0], label="TRUTH", linewidth=5.0)
    #     plt.plot(
    #         grad_anode_pred,
    #         anode_pred[1][0].detach().numpy(),
    #         "--",
    #         label="ANODE",
    #         linewidth=5.0,
    #     )
    #     plt.plot(
    #         grad_dde_pred,
    #         dde_pred[1][0].detach().numpy(),
    #         "--",
    #         label="DDE",
    #         linewidth=5.0,
    #     )
    #     plt.plot(
    #         grad_dde_pred_fixed,
    #         dde_pred_fixed[1][0].detach().numpy(),
    #         "--",
    #         label="DDE_FIXED",
    #         linewidth=5.0,
    #     )
    #     plt.plot(
    #         grad_ode_pred,
    #         ode_pred[1][0].detach().numpy(),
    #         "--",
    #         label="ODE",
    #         linewidth=5.0,
    #     )
    #     plt.plot(
    #         grad_lstm_pred,
    #         lstm_pred[1][0].detach().numpy(),
    #         "--",
    #         label="LSTM",
    #         linewidth=5.0,
    #     )
    #     # plt.plot(
    #     #     grad_latent_ode_pred,
    #     #     latent_ode_pred[1][0].detach().numpy(),
    #     #     "--",
    #     #     label="LATENT_ODE",
    #     #     linewidth=5.0,
    #     # )
    #     plt.legend()
    #     plt.xlim(-0.2, 0.5)  
    #     plt.ylim(0.0, 4.0)  
    #     plt.xlabel("y(t)")
    #     plt.ylabel("y'(t)")
    #     plt.tight_layout()
    #     plt.savefig("phase_space_brusselator_long_predictions.png")
    #     plt.close()

        