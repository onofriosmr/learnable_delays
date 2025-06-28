import argparse
import json
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchdde import RK4, Dopri5
import diffrax

import jax.random as jr
import jax.numpy as jnp

from learnable_delays.models.models import (
    ANODE,
    NDDE,
    NODE,
    GRUModel,
)
from learnable_delays.models.latent_ode import LatentODE
from learnable_delays.trainer.anode_trainer import ANODETrainer
from learnable_delays.trainer.dde_trainer import DDETrainer
from learnable_delays.trainer.lstm_trainer import LSTMTrainer
from learnable_delays.trainer.ode_trainer import ODETrainer
from learnable_delays.trainer.latent_ode_trainer import LatentODETrainer

if __name__ == "__main__":
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description="Running node experiments")
    parser.add_argument("--seed", type=int, default=np.random.randint(0, 1000))
    parser.add_argument("--discretize_then_optimize", default=True, type=bool)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--init_ts_length", type=int)
    parser.add_argument("--dataset_saving_path", type=str)
    parser.add_argument("--train_saving_path", type=str)
    parser.add_argument("--fixed_delays", type=str, default="false")
    parser.add_argument("--delays", type=int, default=1)
    parser.add_argument("--nb_features", type=int, required=True)
    parser.add_argument(
        "--model",
        default="all",
        choices=["latent_ode", "dde", "ode", "lstm", "anode"],
    )
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    dataset_saving_path = args.dataset_saving_path

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ##### LOADING DATA ######
    print("dataset_saving_path", args.dataset_saving_path)
    ys, ts = torch.load(
        args.dataset_saving_path + "/ys.pt", weights_only=True
    ), torch.load(args.dataset_saving_path + "/ts.pt", weights_only=True)

    feat_idx = torch.arange(args.nb_features) * (ys.shape[-1] // args.nb_features)
    feat_idx = feat_idx % ys.shape[-1]
    ys = ys[:, :, feat_idx]
    
    ys = ys.to(torch.float32)
    ys, ts = ys.to(device), ts.to(device)
    
    print("ys.shape, ts.shape", ys.shape, ts.shape)

    train_idx, val_idx, test_idx = (
        np.load(
            args.dataset_saving_path + f"/train_indices.npy"
        ),
        np.load(args.dataset_saving_path + f"/val_indices.npy"),
        np.load(
            args.dataset_saving_path + f"/test_indices.npy"
        ),
    )

    train_loader = DataLoader(ys[train_idx], batch_size=1024, shuffle=True)
    val_loader = DataLoader(ys[val_idx], batch_size=1024, shuffle=True)
    test_loader = DataLoader(ys[test_idx], batch_size=1024, shuffle=False)

    discretize_then_optimize = args.discretize_then_optimize
    lr, init_ts_length, max_epochs, validate_every, patience = (
        args.lr,
        args.init_ts_length,
        args.patience,
        1,
        args.patience,
    )    
    in_size, out_size, width_size, depth = ys.shape[-1], ys.shape[-1], 64, 3
    lr_init, lr_final, solver, weight_decay = lr, lr / 10, Dopri5(), 1e-5
    activation = torch.nn.SiLU
    save_every = 500
    try :
        solver.to(device)
    except :
        pass

    print("Training start...")
    if args.model == "dde":
        print("TRAINNING DDE")
        nb_delay, fixed_delays = args.delays, args.fixed_delays
        
        r1, r2 = torch.tensor(0.3, device=device), torch.tensor(1.5, device=device) 
        list_delays = (r1 - r2) * torch.rand((nb_delay,), device=device) + r2
        list_delays = torch.nn.Parameter(list_delays)

        print("Initial delays", list_delays)
        list_delays = list_delays.to(device)

        model = NDDE(list_delays, in_size, out_size, width_size, depth, activation=activation)
        model = model.to(device)

        trainer = DDETrainer(
            model,
            lr_init=lr_init,
            lr_final=lr_final,
            saving_path=args.train_saving_path,
            solver=solver,
            discretize_then_optimize=discretize_then_optimize,
            wd=weight_decay
        )

        dic_data = {
            "metadata": {
                "seed": args.seed,
                "input_shape": ys.shape,
                "dataset_size": ys.shape[0],
                "batch_size ": train_loader.batch_size,
                "nb_delays": args.delays,
                "delays_init": list([l.item() for l in list_delays.cpu()]),
                "init_ts_length": init_ts_length,
                "validate_every": validate_every,
                "patience": patience,
                "lr_init": trainer.lr_init,
                "lr_final": trainer.lr_final,
                "max_epochs": max_epochs,
                "nb_parameters ": sum(p.numel() for p in model.parameters()),
                "dde_model_name": model.__class__.__name__,
                "dde_model_structure": str(model).split("\n"),
                "optimizer_state_dict": trainer.optimizers.state_dict(),
                "discretize_then_optimize": discretize_then_optimize,
                "solver": trainer.solver.__class__.__name__,
            }
        }

        with open(args.train_saving_path + "/dde/hyper_parameters.json", "w") as file:
            json.dump([dic_data], file)

        for i in range(ys.shape[0]):
            plt.plot(ys[i].cpu().detach().numpy(), label="Truth")
        plt.savefig(
            args.train_saving_path + "/dde/training_data.png",
            bbox_inches="tight",
            dpi=100,
        )
        plt.close()

        trainer.train(
            ts,
            train_loader,
            val_loader,
            init_ts_length=init_ts_length,
            fixed_delays=fixed_delays,
            max_epochs=max_epochs,
            validate_every=validate_every,
            patience=patience,
            save_figure_every=save_every,
        )

    if args.model == "anode":
        print("TRAINNING ANODE")

        model = ANODE(args.delays, in_size, out_size, width_size, depth, activation=activation)
        model = model.to(device)

        print(
            "ANODE params",
            sum(p.numel() for p in model.parameters() if p.requires_grad),
        )
        trainer = ANODETrainer(
            model,
            lr_init=lr_init,
            lr_final=lr_final,
            saving_path=args.train_saving_path,
            solver=solver,
            discretize_then_optimize=discretize_then_optimize,
            wd=weight_decay
        )

        dic_data = {
            "metadata": {
                "seed": args.seed,
                "input_shape": ys.shape,
                "dataset_size": ys.shape[0],
                "batch_size ": train_loader.batch_size,
                "init_ts_length": init_ts_length,
                "validate_every": validate_every,
                "patience": patience,
                "lr_init": trainer.lr_init,
                "lr_final": trainer.lr_final,
                "max_epochs": max_epochs,
                "ode_model_name": model.__class__.__name__,
                "nb_parameters ": sum(p.numel() for p in model.parameters()),
                "ode_model_structure": str(model).split("\n"),
                "optimizer_state_dict": trainer.optimizers.state_dict(),
            }
        }

        with open(args.train_saving_path + "/anode/hyper_parameters.json", "w") as file:
            json.dump([dic_data], file)

        for i in range(ys.shape[0]):
            plt.plot(ys[i].cpu().detach().numpy(), label="Truth")
        plt.savefig(
            args.train_saving_path + "/anode/training_data.png",
            bbox_inches="tight",
            dpi=100,
        )
        plt.close()

        trainer.train(
            ts,
            train_loader,
            val_loader,
            init_ts_length=init_ts_length,
            max_epochs=max_epochs,
            validate_every=validate_every,
            patience=patience,
            save_figure_every=save_every,
        )

    if args.model == "lstm":
        print("TRAINNING LSTM")
        history_given = 2
        model = GRUModel(in_size, 4, 10)
        model = model.to(device)

        trainer = LSTMTrainer(
            model, lr_init=lr_init, lr_final=lr_final, saving_path=args.train_saving_path,             wd=weight_decay
        )

        dic_data = {
            "metadata": {
                "seed": args.seed,
                "input_shape": ys.shape,
                "history_given": history_given,
                "dataset_size": ys.shape[0],
                "batch_size ": train_loader.batch_size,
                "init_ts_length": init_ts_length,
                "validate_every": validate_every,
                "patience": patience,
                "lr_init": trainer.lr_init,
                "lr_final": trainer.lr_final,
                "max_epochs": max_epochs,
                "ode_model_name": model.__class__.__name__,
                "nb_parameters ": sum(p.numel() for p in model.parameters()),
                "ode_model_structure": str(model).split("\n"),
                "optimizer_state_dict": trainer.optimizers.state_dict(),
            }
        }

        with open(args.train_saving_path + "/lstm/hyper_parameters.json", "w") as file:
            json.dump([dic_data], file)

        for i in range(ys.shape[0]):
            plt.plot(ys[i].cpu().detach().numpy(), label="Truth")
        plt.savefig(
            args.train_saving_path + "/lstm/training_data.png",
            bbox_inches="tight",
            dpi=100,
        )
        plt.close()

        trainer.train(
            ts,
            train_loader,
            val_loader,
            history_given=history_given,
            init_ts_length=init_ts_length,
            max_epochs=max_epochs,
            validate_every=validate_every,
            patience=patience,
            save_figure_every=save_every,
        )

    if args.model == "ode":
        print("TRAINNING ODE")

        model = NODE(in_size, out_size, width_size, depth, activation=activation)
        model = model.to(device)

        trainer = ODETrainer(
            model,
            lr_init=lr_init,
            lr_final=lr_final,
            saving_path=args.train_saving_path,
            discretize_then_optimize=discretize_then_optimize,
            solver=solver,
            wd=weight_decay
        )

        dic_data = {
            "metadata": {
                "seed": args.seed,
                "input_shape": ys.shape,
                "dataset_size": ys.shape[0],
                "batch_size ": train_loader.batch_size,
                "init_ts_length": init_ts_length,
                "validate_every": validate_every,
                "patience": patience,
                "lr_init": trainer.lr_init,
                "lr_final": trainer.lr_final,
                "max_epochs": max_epochs,
                "ode_model_name": model.__class__.__name__,
                "nb_parameters ": sum(p.numel() for p in model.parameters()),
                "ode_model_structure": str(model).split("\n"),
                "optimizer_state_dict": trainer.optimizers.state_dict(),
            }
        }

        with open(args.train_saving_path + "/ode/hyper_parameters.json", "w") as file:
            json.dump([dic_data], file)

        for i in range(ys.shape[0]):
            plt.plot(ys[i].cpu().detach().numpy(), label="Truth")
        plt.savefig(
            args.train_saving_path + "/ode/training_data.png",
            bbox_inches="tight",
            dpi=100,
        )
        plt.close()

        trainer.train(
            ts,
            train_loader,
            val_loader,
            init_ts_length=init_ts_length,
            max_epochs=max_epochs,
            validate_every=validate_every,
            patience=patience,
            save_figure_every=save_every,
        )

    if args.model == "latent_ode":
        print("TRAINNING LATENT ODE")
        
        ys_jnp = jnp.array(ys.cpu().numpy())
        ts_jnp = jnp.stack([jnp.array(ts.cpu().numpy()) for i in range(ys_jnp.shape[0])])

        ts = ts_jnp[train_idx]
        ts_test = ts[test_idx]
        ys = ys_jnp[train_idx]
        ys_test = ys_jnp[test_idx]


        key = jr.PRNGKey(args.seed)
        data_key, model_key, loader_key, train_key, sample_key = jr.split(key, 5)
        
        in_size, out_size, width_size, depth = ys.shape[-1], ys.shape[-1], 16, 3
        hidden_size, latent_size = 16, 16
        
        model = LatentODE(
            data_size=in_size,
            hidden_size=hidden_size,
            latent_size=latent_size,
            width_size=width_size,
            depth=depth,
            key=model_key,
        )

        trainer = LatentODETrainer(
            model, lr_init=lr_init, lr_final=lr_final, solver=diffrax.Dopri5(), saving_path=args.train_saving_path
        )

        dic_data = {
            "metadata": {
                "seed": args.seed,
                "input_shape": ys.shape,
                "dataset_size": ys.shape[0],
                "batch_size ": train_loader.batch_size,
                "init_ts_length": init_ts_length,
                "validate_every": validate_every,
                "patience": patience,
                "lr_init": trainer.lr_init,
                "lr_final": trainer.lr_final,
                "max_epochs": max_epochs,
                "ode_model_name": model.__class__.__name__,
                "ode_model_structure": str(model).split("\n"),
            }
        }

        with open(
            args.train_saving_path + "/latent_ode/hyper_parameters.json", "w"
        ) as file:
            json.dump([dic_data], file)

        for i in range(ys.shape[0]):
            plt.plot(ys[i], label="Truth")
        plt.savefig(
            args.train_saving_path + "/latent_ode/training_data.png",
            bbox_inches="tight",
            dpi=100,
        )
        plt.close()

        trainer.train(
            ts,
            ts_test,
            ys,
            ys_test,
            train_key,
            init_ts_length=init_ts_length,
            max_epochs=max_epochs,
            validate_every=validate_every,
            patience=patience,
            save_figure_every=save_every,
        )
