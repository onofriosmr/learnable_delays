import argparse
import json
import os
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchdde import RK4

from learnable_delays.models.models import NDDE

from learnable_delays.trainer.dde_trainer import DDETrainer


if __name__ == "__main__":
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description="Running node experiments")
    parser.add_argument("--seed", type=int, default=np.random.randint(0, 1000))
    parser.add_argument("--discretize_then_optimize", default=True, type=bool)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--init_ts_length", type=int)
    parser.add_argument("--seed_train_test_split", type=int)
    parser.add_argument("--dataset_saving_path", type=str)
    parser.add_argument("--train_saving_path", type=str)
    parser.add_argument("--fixed_delays", type=str, default="false")
    parser.add_argument("--delays", type=int, default=1)

    args = parser.parse_args()
    torch.manual_seed(args.seed)
    dataset_saving_path = args.dataset_saving_path
    seed_train_test_split = args.seed_train_test_split

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ##### LOADING DATA ######
    print("dataset_saving_path", args.dataset_saving_path)
    ys, ts = torch.load(
        args.dataset_saving_path + "/ys.pt", weights_only=True
    ), torch.load(args.dataset_saving_path + "/ts.pt", weights_only=True)
    ys = ys.to(torch.float32)
    ys, ts = ys.to(device), ts.to(device)
    print("ys.shape, ts.shape", ys.shape, ts.shape)

    train_idx, val_idx, test_idx = (
        np.load(
            args.dataset_saving_path + f"/train_indices_{seed_train_test_split}.npy"
        ),
        np.load(args.dataset_saving_path + f"/val_indices_{seed_train_test_split}.npy"),
        np.load(
            args.dataset_saving_path + f"/test_indices_{seed_train_test_split}.npy"
        ),
    )

    train_loader = DataLoader(ys[train_idx], batch_size=1024, shuffle=True)
    val_loader = DataLoader(ys[val_idx], batch_size=1024, shuffle=True)
    test_loader = DataLoader(ys[test_idx], batch_size=1024, shuffle=False)

    discretize_then_optimize = args.discretize_then_optimize
    lr, init_ts_length, max_epochs, validate_every, patience = (
        args.lr,
        args.init_ts_length,
        1000000,
        1,
        args.patience,
    )
    in_size, out_size, width_size, depth = ys.shape[-1], ys.shape[-1], 32, 4
    lr_init, lr_final, solver = lr, lr / 10, RK4()
    save_every = 500

    print("TRAINNING DDE")
    nb_delay, fixed_delays = args.delays, args.fixed_delays
    array_id = int(os.environ["SLURM_ARRAY_TASK_ID"])

    range_delays = torch.linspace(0.5, 1.0, 6)
    x, y = np.meshgrid(range_delays, range_delays)
    possible_delays = torch.from_numpy(
        np.concatenate([x.reshape(1, -1), y.reshape(1, -1)], axis=0).T
    ).float()
    list_delays = possible_delays[array_id]

    list_delays = list_delays.to(device)
    print("init delays", list_delays)
    list_delays = torch.nn.Parameter(list_delays)

    model = NDDE(list_delays, in_size, out_size, width_size, depth)
    model = model.to(device)

    trainer = DDETrainer(
        model,
        lr_init=lr_init,
        lr_final=lr_final,
        saving_path=args.train_saving_path,
        solver=solver,
        discretize_then_optimize=discretize_then_optimize,
    )

    dic_data = {
        "metadata": {
            "seed_train_test_split": seed_train_test_split,
            "seed": args.seed,
            "input_shape": ys.shape,
            "dataset_size": ys.shape[0],
            "batch_size ": train_loader.batch_size,
            "fixed_delays": fixed_delays,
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
        args.train_saving_path + "/dde/training_data.png", bbox_inches="tight", dpi=100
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
