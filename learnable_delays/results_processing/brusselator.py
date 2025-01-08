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
    get_number_params
)


def plot_random_samples(
    dde_pred=None,
    ode_pred=None,
    lstm_pred=None,
    anode_pred=None,
    latent_ode_pred=None,
    nb_subplots=2,
):
    font = {"size": 25}
    plt.rc("font", **font)
    labels = ["truth", "anode", "dde", "ode", "lstm", "latent_ode"]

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
            label="ANODE ",
            linewidth=5.0,
        )
        axes[i].plot(
            dde_pred[0],
            dde_pred[1][idx].cpu().detach().numpy(),
            "--",
            label="DDE ",
            linewidth=5.0,
        )
        axes[i].plot(
            ode_pred[0],
            ode_pred[1][idx].cpu().detach().numpy(),
            "--",
            label="ODE ",
            linewidth=5.0,
        )
        axes[i].plot(
            lstm_pred[0],
            lstm_pred[1][idx].cpu().detach().numpy(),
            "--",
            label="LSTM ",
            linewidth=5.0,
        )
        axes[i].plot(
            latent_ode_pred[0],
            latent_ode_pred[1][idx],
            "--",
            label="Latent ODE",
            linewidth=5.0,
        )
        axes[i].set_xlabel("t")
        axes[0].set_ylabel("y(t)")
        # axes.set_aspect("equal", adjustable="box")

    plt.subplots_adjust(hspace=-3.0)
    handles, labels = axes[i].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), prop={"size": 22})
    plt.tight_layout()
    plt.show()

    # lstm_diff = torch.abs(
    #     lstm_pred[1][idx].cpu().detach() - lstm_pred[2][idx].cpu().detach()
    # )
    # dde_diff = torch.abs(
    #     dde_pred[1][idx].cpu().detach() - dde_pred[2][idx].cpu().detach()
    # )

    # plt.plot(
    #     lstm_pred[0],
    #     torch.cumsum(lstm_diff, dim=0),
    #     label="LSTM diff abs cumsum",
    #     linewidth=5.0,
    # )

    # plt.plot(
    #     dde_pred[0],
    #     torch.cumsum(dde_diff, dim=0),
    #     label="DDE diff abs",
    #     linewidth=5.0,
    # )
    # plt.legend()
    # plt.show()
    # plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Running node experiments")
    parser.add_argument("--models_root_path", type=str)
    parser.add_argument("--dataset_saving_path", type=str)
    args = parser.parse_args()

    device = "cpu"
    models_root_path = args.models_root_path
    dataset_saving_path = args.dataset_saving_path

    ########################################################
    ############## HYPERPARAMETER FOR MODELS ###############
    ########################################################

    seed_train_test_split = torch.randint(1, 5, (1,)).item()
    ts, ys = load_test_data("brusselator", dataset_saving_path, seed_train_test_split=seed_train_test_split)
    ts, ys = ts.to(device), ys.to(device)

    in_size, out_size, width_size, depth, list_delays, history_given = (
        ys.shape[-1],
        ys.shape[-1],
        32,
        4,
        torch.tensor([1.0, 1.0]),
        2,
    )
    lstm_hidden_size, lstm_num_layer = 5, 10

    latent_width_size, latent_depth = 16, 3
    hidden_size, latent_size = 16, 16
    key = jr.PRNGKey(np.random.randint(0, 100))
    data_key, model_key, loader_key, train_key, sample_key = jr.split(key, 5)

    ########################################################
    ############## TEST MSE LOSS FOR MODELS ################
    ########################################################

    test_loss_ode, test_loss_anode, test_loss_dde, test_loss_lstm, latent_ode_pred = (
        table_testset_error(
            "brusselator",
            models_root_path,
            dataset_saving_path,
            in_size,
            out_size,
            width_size,
            depth,
            history_given,
            nb_runs=5,
        )
    )

    a, b, c, d, e = get_confidence_interval(
        test_loss_ode, test_loss_anode, test_loss_dde, test_loss_lstm, latent_ode_pred
    )

    print(
        test_loss_ode, test_loss_anode, test_loss_dde, test_loss_lstm, latent_ode_pred
    )
    print("Test LOSS...")
    print(
        " lstm {}, \n ode {} ,\n anode : {}, \n dde : {} , \n latent_ode {} \n".format(
            d, a, b, c, e
        )
    )

    ########################################################
    ######## LOADING MODELS FOR SAMPLING PREDICTION ########
    ########################################################

    latent_ode = LatentODE(
        data_size=in_size,
        hidden_size=hidden_size,
        latent_size=latent_size,
        width_size=latent_width_size,
        depth=latent_depth,
        key=model_key,
    )
    dir_list = next(os.walk(models_root_path + "/latent_ode/"))[1]
    np.random.shuffle(dir_list)
    latent_ode = eqx.tree_deserialise_leaves(
        models_root_path
        + "/latent_ode/"
        + dir_list[0]
        + "/latent_ode/saved_data/last_model.eqx",
        latent_ode,
    )

    ndde, anode, node, gru = load_all_tested_model(
        models_root_path,
        list_delays,
        in_size,
        out_size,
        width_size,
        depth,
        lstm_hidden_size,
        lstm_num_layer,
        seed_train_test_split,
    )

    print("NDDE #params", get_number_params(ndde))
    print("ANODE #params", get_number_params(anode))
    print("NODE #params", get_number_params(node))
    print("LSTM #params", get_number_params(gru))
    print(
            "LATENT ODE #params",
            sum(
                x.size
                for x in jax.tree_util.tree_leaves(eqx.filter(latent_ode, eqx.is_array))
            ),
        )
    
    ########################################################
    ################## EVALUATING TESTSET ##################
    ########################################################

    dde_pred, ode_pred, anode_pred, lstm_pred, latent_ode_pred = evaluate_test_set(
        ndde, node, anode, gru, latent_ode, ts, ys, history_given
    )

    ########################################################
    ################ PLOTTING TESTSET SAMPLES ##############
    ########################################################

    for i in range(10):
        plot_random_samples(dde_pred, ode_pred, lstm_pred, anode_pred, latent_ode_pred)

    ########################################################
    ################ LONG TERM PREDICTIONS #################
    ########################################################

    with torch.no_grad():
        from learnable_delays.data_generation.dynamical_systems import brusellator

        y0 = np.random.uniform(0.0, 2.0, (1, 2))
        y0[:, 1] = 0.0
        y0 = torch.tensor(y0)

        ## Long term predictions for brusselator
        t0, t1, dt = 0, 75, ts[1] - ts[0]
        ts_long = torch.linspace(t0, t1, int((t1 - t0) / dt))
        ys_long = brusellator(y0, ts_long, args=(1.0, 3.0))
        ys_long = ys_long.to(torch.float32)

        dde_pred, ode_pred, anode_pred, lstm_pred, latent_ode_pred = evaluate_test_set(
            ndde, node, anode, gru, latent_ode, ts_long, ys_long, history_given
        )

        grad_dde_pred = torch.gradient(dde_pred[1][0], dim=0)[0].detach().numpy()
        grad_ode_pred = torch.gradient(ode_pred[1][0], dim=0)[0].detach().numpy()
        grad_anode_pred = torch.gradient(anode_pred[1][0], dim=0)[0].detach().numpy()
        grad_lstm_pred = torch.gradient(lstm_pred[1][0], dim=0)[0].detach().numpy()
        grad_latent_ode_pred = (
            torch.gradient(latent_ode_pred[1][0], dim=0)[0].detach().numpy()
        )
        grad_ys_long = torch.gradient(ys_long[0], dim=0)[0].detach().numpy()

        font = {"size": 25}
        plt.rc("font", **font)

        # Create a large figure
        plt.figure(figsize=(15, 10))
        labels = ["truth", "anode", "dde", "ode", "lstm", "latent_ode"]
        plt.plot(grad_ys_long, ys_long[0], label="TRUTH", linewidth=5.0)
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
            label="DDE",
            linewidth=5.0,
        )
        plt.plot(
            grad_ode_pred,
            ode_pred[1][0].detach().numpy(),
            "--",
            label="ODE",
            linewidth=5.0,
        )
        plt.plot(
            grad_lstm_pred,
            lstm_pred[1][0].detach().numpy(),
            "--",
            label="LSTM",
            linewidth=5.0,
        )
        plt.plot(
            grad_latent_ode_pred,
            latent_ode_pred[1][0].detach().numpy(),
            "--",
            label="LATENT_ODE",
            linewidth=5.0,
        )
        plt.legend()
        # Set x and y limits based on the data
        plt.xlim(-0.2, 0.5)  # Set x-limits using ys_long
        plt.ylim(0.0, 4.0)  # Set y-limits using ys_gradient
        plt.xlabel("y(t)")
        plt.ylabel("y'(t)")
        plt.tight_layout()
        plt.savefig("phase_space_brusselator_long_predictions.png")
        plt.close()
