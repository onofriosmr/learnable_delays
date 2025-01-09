import json
import math
import os
import random
import numpy as np
import torch

import jax
import jax.numpy as jnp
import jax.random as jr
from learnable_delays.trainer.anode_trainer import ANODETrainer
from learnable_delays.trainer.dde_trainer import DDETrainer
from learnable_delays.trainer.lstm_trainer import LSTMTrainer
from learnable_delays.trainer.ode_trainer import ODETrainer

from learnable_delays.models import ANODE, NDDE, NODE, GRUModel
from learnable_delays.models.latent_ode import LatentODE


def load_test_data(dataset, path, seed_train_test_split=1):
    dir_path = path + dataset
    ys, ts = torch.load(os.path.join(dir_path, "ys.pt")), torch.load(
        os.path.join(dir_path, "ts.pt")
    )
    test_idx = torch.load(dir_path + f"/test_indices_{seed_train_test_split}.pt")
    ys = ys[test_idx]
    return ts, ys


def get_confidence_interval(*args):
    tmp = []
    for elmt in args:
        elmt = torch.tensor([item for item in elmt if not (math.isnan(item)) == True])
        tmp.append((torch.mean(elmt), torch.std(elmt)))
    return [f"$ {elmt[0]} pm {elmt[1]} $" for elmt in tmp]


def get_number_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def associate_split_idx_with_path(PATH, max_seed_train_test_split=5):
    ode_list = []
    subdir = os.listdir(PATH + "/ode/")
    for i in range(max_seed_train_test_split):
        f = open(os.path.join(PATH + "ode/", subdir[i] + "/ode/hyper_parameters.json"))
        data = json.load(f)[0]["metadata"]["seed_train_test_split"]
        ode_list.append(int(data))
    ode_mapping = dict(zip(ode_list, subdir))

    anode_list = []
    subdir = os.listdir(PATH + "/anode/")
    for i in range(max_seed_train_test_split):
        f = open(
            os.path.join(PATH + "anode/", subdir[i] + "/anode/hyper_parameters.json")
        )
        data = json.load(f)[0]["metadata"]["seed_train_test_split"]
        anode_list.append(int(data))
    anode_mapping = dict(zip(anode_list, subdir))

    dde_list = []
    subdir = os.listdir(PATH + "/dde/")
    for i in range(max_seed_train_test_split):
        f = open(os.path.join(PATH + "dde/", subdir[i] + "/dde/hyper_parameters.json"))
        data = json.load(f)[0]["metadata"]["seed_train_test_split"]
        dde_list.append(int(data))
    dde_mapping = dict(zip(dde_list, subdir))

    lstm_list = []
    subdir = os.listdir(PATH + "/lstm/")
    for i in range(max_seed_train_test_split):
        f = open(
            os.path.join(PATH + "lstm/", subdir[i] + "/lstm/hyper_parameters.json")
        )
        data = json.load(f)[0]["metadata"]["seed_train_test_split"]
        lstm_list.append(int(data))
    lstm_mapping = dict(zip(lstm_list, subdir))

    return ode_mapping, anode_mapping, dde_mapping, lstm_mapping


def evaluate_test_set(ndde, node, anode, gru, latent_ode, ts, ys, history_given):
    lstm_trainer = LSTMTrainer(gru, 1.0, 1.0, ".", create_dir=False)
    dde_trainer = DDETrainer(ndde, 1.0, 1.0, ".", create_dir=False)
    ode_trainer = ODETrainer(node, 1.0, 1.0, ".", create_dir=False)
    anode_trainer = ANODETrainer(anode, 1.0, 1.0, ".", create_dir=False)

    dde_ys_pred = dde_trainer.evaluate(
        ts,
        ys,
        ts.shape[0],
        True,
    )
    ode_ys_pred = ode_trainer.evaluate(ts, ys, ts.shape[0], True)
    lstm_ys_pred = lstm_trainer.evaluate(ts, ys, ts.shape[0], history_given)

    anode_ys_pred = anode_trainer.evaluate(ts, ys, ts.shape[0], True)

    ys_jnp = jnp.array(ys.numpy())
    ts_jnp = jnp.stack([jnp.array(ts.numpy()) for i in range(ys_jnp.shape[0])])
    sample_keys = jr.split(sample_key, ts_jnp.shape[0])
    ys_pred = jax.vmap(latent_ode.sample_determistic)(ts_jnp, ys_jnp, key=sample_keys)

    return (
        dde_ys_pred,
        ode_ys_pred,
        anode_ys_pred,
        lstm_ys_pred,
        (
            torch.tensor(np.array(ts)),
            torch.tensor(np.array(ys_pred)),
            torch.tensor(np.array(ys)),
        ),
    )


def load_all_tested_model(
    PATH,
    list_delays,
    in_size,
    out_size,
    width_size,
    depth,
    lstm_hidden_size,
    lstm_num_layer,
    seed_train_test_split=1,
    device="cpu",
):
    (
        ode_mapping,
        anode_mapping,
        dde_mapping,
        lstm_mapping,
    ) = associate_split_idx_with_path(PATH)
    subdir = os.listdir(PATH + "/ode/")
    random.shuffle(subdir)

    node = NODE(in_size, out_size, width_size, depth)
    node = node.to(device)
    node.load_state_dict(
        torch.load(
            os.path.join(PATH + "/ode/", ode_mapping[seed_train_test_split])
            + "/ode/saved_data/last_model.pt",
            map_location=torch.device("cpu"),
        )
    )
    node.eval()

    subdir = os.listdir(PATH + "/anode/")
    random.shuffle(subdir)

    anode = ANODE(len(list_delays), in_size, out_size, width_size, depth)
    anode = anode.to(device)
    anode.load_state_dict(
        torch.load(
            os.path.join(PATH + "/anode/", anode_mapping[seed_train_test_split])
            + "/anode/saved_data/last_model.pt",
            map_location=torch.device("cpu"),
        )
    )

    anode.eval()

    subdir = os.listdir(PATH + "/lstm/")
    random.shuffle(subdir)

    gru = GRUModel(in_size, lstm_hidden_size, lstm_num_layer)
    gru = gru.to(device)
    gru.load_state_dict(
        torch.load(
            os.path.join(PATH + "/lstm/", lstm_mapping[seed_train_test_split])
            + "/lstm/saved_data/last_model.pt",
            map_location=torch.device("cpu"),
        )
    )
    subdir = os.listdir(PATH + "/dde/")
    random.shuffle(subdir)

    ndde = NDDE(list_delays, in_size, out_size, width_size, depth)

    ndde = ndde.to(device)
    print(
        torch.load(
            os.path.join(PATH + "/dde/", dde_mapping[seed_train_test_split])
            + "/dde/saved_data/last_model.pt",
            map_location=torch.device("cpu"),
        ).keys()
    )
    ndde.load_state_dict(
        torch.load(
            os.path.join(PATH + "/dde/", dde_mapping[seed_train_test_split])
            + "/dde/saved_data/last_model.pt",
            map_location=torch.device("cpu"),
        )
    )

    return ndde, anode, node, gru


def table_testset_error(
    datasetname,
    dataset_saving_path,
    PATH,
    in_size,
    out_size,
    width_size,
    depth,
    history_given,
    nb_runs,
    list_delays=torch.tensor([1.0, 1.0]),
    device="cpu",
):
    ode_map, anode_map, dde_map, lstm_map = associate_split_idx_with_path(
        PATH, max_seed_train_test_split=5
    )

    test_loss_ode, test_loss_anode, test_loss_dde, test_loss_lstm, test_loss_latent = (
        [],
        [],
        [],
        [],
        [],
    )
    for i in range(1, nb_runs + 1):
        ts, ys = load_test_data(
            datasetname, dataset_saving_path, seed_train_test_split=i
        )

        node = NODE(in_size, out_size, width_size, depth)
        node = node.to(device)
        node.load_state_dict(
            torch.load(
                os.path.join(
                    PATH + "ode/", ode_map[i] + "/ode/saved_data/last_model.pt"
                ),
                map_location=torch.device("cpu"),
            )
        )
        node.eval()

        anode = ANODE(len(list_delays), in_size, out_size, width_size, depth)
        anode = anode.to(device)
        anode.load_state_dict(
            torch.load(
                os.path.join(
                    PATH + "anode/", anode_map[i] + "/anode/saved_data/last_model.pt"
                ),
                map_location=torch.device("cpu"),
            )
        )
        anode.eval()

        gru = GRUModel(in_size, 5, 10)  # brusselator
        gru = gru.to(device)
        gru.load_state_dict(
            torch.load(
                os.path.join(
                    PATH + "lstm/", lstm_map[i] + "/lstm/saved_data/last_model.pt"
                ),
                map_location=torch.device("cpu"),
            )
        )

        ndde = NDDE(list_delays, in_size, out_size, width_size, depth)
        ndde = ndde.to(device)
        ndde.load_state_dict(
            torch.load(
                os.path.join(
                    PATH + "dde/", dde_map[i] + "/dde/saved_data/last_model.pt"
                ),
                map_location=torch.device("cpu"),
            )
        )

        dde_ys_pred, ode_ys_pred, anode_ys_pred, lstm_ys_pred, latent_ode_pred = (
            evaluate_test_set(ndde, node, anode, gru, latent_ode, ts, ys, history_given)
        )

        t0 = max(
            ode_ys_pred[0][0],
            dde_ys_pred[0][0],
            lstm_ys_pred[0][0],
            anode_ys_pred[0][0],
            latent_ode_pred[0][0],
        )
        tf = min(
            ode_ys_pred[0][-1],
            dde_ys_pred[0][-1],
            lstm_ys_pred[0][-1],
            anode_ys_pred[0][-1],
            latent_ode_pred[0][-1],
        )

        ode_t0 = torch.where(ode_ys_pred[0] == t0)[0][0]
        ode_tf = torch.where(ode_ys_pred[0] == tf)[0][0]
        test_loss_ode.append(
            torch.mean(
                (ode_ys_pred[1][ode_t0:ode_tf] - ode_ys_pred[2][ode_t0:ode_tf]) ** 2
            ).item()
        )
        dde_t0 = torch.where(dde_ys_pred[0] == t0)[0][0]
        dde_tf = torch.where(dde_ys_pred[0] == tf)[0][0]
        test_loss_dde.append(
            torch.mean(
                (dde_ys_pred[1][dde_t0:dde_tf] - dde_ys_pred[2][dde_t0:dde_tf]) ** 2
            ).item()
        )
        lstm_t0 = torch.where(lstm_ys_pred[0] == t0)[0][0]
        lstm_tf = torch.where(lstm_ys_pred[0] == tf)[0][0]
        test_loss_lstm.append(
            torch.mean(
                (lstm_ys_pred[1][lstm_t0:lstm_tf] - lstm_ys_pred[2][lstm_t0:lstm_tf])
                ** 2
            ).item()
        )
        anode_t0 = torch.where(anode_ys_pred[0] == t0)[0][0]
        anode_tf = torch.where(anode_ys_pred[0] == tf)[0][0]
        test_loss_anode.append(
            torch.mean(
                (
                    anode_ys_pred[1][anode_t0:anode_tf]
                    - anode_ys_pred[2][anode_t0:anode_tf]
                )
                ** 2
            ).item()
        )
        latent_t0 = torch.where(latent_ode_pred[0] == t0)[0][0]
        latent_tf = torch.where(latent_ode_pred[0] == tf)[0][0]
        test_loss_latent.append(
            torch.mean(
                (
                    latent_ode_pred[1][latent_t0:latent_tf]
                    - latent_ode_pred[2][latent_t0:latent_tf]
                )
                ** 2
            ).item()
        )
        ###classique mse
        # test_loss_ode.append(torch.mean((ode_ys_pred[1] - ode_ys_pred[2]) ** 2).item())
        # test_loss_dde.append(torch.mean((dde_ys_pred[1] - dde_ys_pred[2]) ** 2).item())
        # test_loss_lstm.append(
        #     torch.mean((lstm_ys_pred[1] - lstm_ys_pred[2]) ** 2).item()
        # )
        # test_loss_anode.append(
        #     torch.mean((anode_ys_pred[1] - anode_ys_pred[2]) ** 2).item()
        # )
        # test_loss_ode.append(
        #     torch.mean((ode_ys_pred[1] - ode_ys_pred[2]) ** 2).item()
        #     / (ode_ys_pred[0].shape[0])
        # )
        # test_loss_dde.append(
        #     torch.mean((dde_ys_pred[1] - dde_ys_pred[2]) ** 2).item()
        #     / (dde_ys_pred[0].shape[0])
        # )
        # test_loss_lstm.append(
        #     torch.mean((lstm_ys_pred[1] - lstm_ys_pred[2]) ** 2).item()
        #     / (lstm_ys_pred[0].shape[0])
        # )
        # test_loss_anode.append(
        #     torch.mean((anode_ys_pred[1] - anode_ys_pred[2]) ** 2).item()
        #     / (anode_ys_pred[0].shape[0])
        # )
    return (
        test_loss_ode,
        test_loss_anode,
        test_loss_dde,
        test_loss_lstm,
        test_loss_latent,
    )
