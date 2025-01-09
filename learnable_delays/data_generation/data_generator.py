from learnable_delays.data_generation.dynamical_systems import brusellator, ks
import numpy as np
import argparse
import torch
import scipy
import json
import os


def check_split_indices(ys, saving_path, nb_split_indices):
    for i in range(1, nb_split_indices + 1):
        if not os.path.exists(saving_path + f"/train_indices_{i}.npy"):
            train_len, val_len = int(ys.shape[0] * 0.7), int(ys.shape[0] * 0.8)
            indices = np.arange(ys.shape[0])
            np.random.shuffle(indices)
            train_indices, val_indices, test_indices = (
                indices[:train_len],
                indices[train_len:val_len],
                indices[val_len:],
            )
            np.save(saving_path + f"/train_indices_{i}.npy", train_indices)
            np.save(saving_path + f"/val_indices_{i}.npy", val_indices)
            np.save(saving_path + f"/test_indices_{i}.npy", test_indices)
        else:
            print(f"Already exist file : saving_path" + f"/train_indices_{i}.npy")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generating dataset")
    parser.add_argument("--data_seed", type=int, default=np.random.randint(0, 1000))
    parser.add_argument("--nb_split_indices", type=int, default=5)
    parser.add_argument(
        "--dataset",
        choices=["brusselator", "cavity", "ks"],
    )
    parser.add_argument("--dataset_saving_path")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saving_path = args.dataset_saving_path + args.dataset
    os.makedirs(saving_path, exist_ok=True)

    if args.dataset == "brusselator":
        if any(file.endswith("ys.pt") for file in os.listdir(saving_path)):
            print(f"Already exist file : {saving_path}" + "/ys.pt")
            pass
        else:
            dataset_size = 1024
            ts = torch.linspace(0, 25, 501)
            y0 = np.random.uniform(0.0, 2.0, (dataset_size, 2))
            y0[:, 1] = 0.0

            ys = brusellator(y0, ts, args=(1.0, 3.0))
            ys = ys[:, :, 0][..., None]
            ys = ys.to(torch.float32)
            ys, ts = ys.to(device), ts.to(device)

            dic_data = {
                "data_seed": args.data_seed,
                "input_shape": ys.shape[1:],
                "dataset_size": dataset_size,
                "t0": float(ts[0]),
                "t1": float(ts[-1]),
                "ts_shape": ts.shape,
            }

            torch.save(ys, saving_path + "/ys.pt")
            torch.save(ts, saving_path + "/ts.pt")

            with open(
                saving_path + "/data_generation_hyper_parameters.json", "w"
            ) as file:
                json.dump([dic_data], file)

        ys = torch.load(saving_path + "/ys.pt", weights_only=True)
        check_split_indices(ys, saving_path, args.nb_split_indices)
        print(f"Finished generating Brusselator dataset with {args.nb_split_indices}")

    if args.dataset == "ks":
        if any(file.endswith("ys.pt") for file in os.listdir(saving_path)):
            print(f"Already exist file : {saving_path}" + "/ys.pt")
            pass
        else:
            dataset_size = 2048
            ts = torch.linspace(0, 70, 701)
            ys = ks(dataset_size, ts)
            ys = ys.to(torch.float32)
            ys, ts = ys.to(device), ts.to(device)
            ys, ts = ys[:, 300:], ts[:-300]
            ys = ys.to(torch.float32)
            ys, ts = ys.to(device), ts.to(device)

            dic_data = {
                "data_seed": args.data_seed,
                "input_shape": ys.shape[1:],
                "dataset_size": dataset_size,
                "t0": float(ts[0]),
                "t1": float(ts[-1]),
                "ts_shape": ts.shape,
            }

            torch.save(ys, saving_path + "/ys.pt")
            torch.save(ts, saving_path + "/ts.pt")

            with open(
                saving_path + "/data_generation_hyper_parameters.json", "w"
            ) as file:
                json.dump([dic_data], file)

        ys = torch.load(saving_path + "/ys.pt", weights_only=True)
        check_split_indices(ys, saving_path, args.nb_split_indices)
        print(f"Finished generating KS dataset with {args.nb_split_indices}")

    if args.dataset == "cavity":
        if any(file.endswith("ys.pt") for file in os.listdir(saving_path)):
            print(f"Already exist file : {saving_path}" + "/ys.pt")
            pass
        else:
            filename = "series_U1.379.mat"
            load_path = (
                args.dataset_saving_path + "../learnable_delays/data_generation/"
            )
            saving_path = args.dataset_saving_path + args.dataset
            mat = scipy.io.loadmat(load_path + "cavity_data/" + filename)
            velocity = mat["vv"][0]
            ts = mat["tt"][0]
            idx = np.where(ts > 0.2)[0][0]
            data = [
                velocity[idx * i + 1 : idx * i + idx + 1]
                for i in range(int(velocity.shape[0] / idx))
            ]

            data = np.stack(data, axis=0)
            data = data[..., None]

            ts = np.linspace(0, 33.8, 338)
            assert ts.shape[0] == data.shape[1]
            ts, ys = torch.from_numpy(ts), torch.from_numpy(data)

            ys = ys.to(torch.float32)
            ys, ts = ys.to(device), ts.to(device)

            torch.save(ys, saving_path + "/ys.pt")
            torch.save(ts, saving_path + "/ts.pt")

            dic_data = {
                "data_seed": args.data_seed,
                "input_shape": ys.shape[1:],
                "dataset_size": ys.shape[0],
                "t0": float(ts[0]),
                "t1": float(ts[-1]),
                "ts_shape": ts.shape,
            }

        ys = torch.load(saving_path + "/ys.pt", weights_only=True)
        check_split_indices(ys, saving_path, args.nb_split_indices)
        print(f"Finished processing cavity dataset with {args.nb_split_indices}")
