import os
import time
import warnings
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from torchdde import Euler, integrate
from .base_trainer import BaseTrainer


class ANODETrainer(BaseTrainer):
    def __init__(
        self, model, lr_init, lr_final, saving_path, solver=Euler(), create_dir=True
    ):
        super().__init__(model, lr_init, lr_final, saving_path)
        self.saving_path = saving_path + "/anode"
        self.solver = solver
        self.optimizers = torch.optim.Adam(
            self.model.parameters(), lr=lr_init, weight_decay=10e-5
        )
        if create_dir:
            self.create_directories()

    def create_directories(self):
        os.makedirs(self.saving_path, exist_ok=True)
        os.makedirs(self.saving_path + "/training")
        os.makedirs(self.saving_path + "/saved_data")

    def train(
        self,
        ts,
        train_loader,
        val_loader,
        init_ts_length=5,
        loss_func=nn.MSELoss(),
        max_epochs=5000,
        patience=10,
        validate_every=1,
        save_figure_every=50,
        discretize_then_optimize=False,
    ):
        if discretize_then_optimize:
            print("Your are using discretize then optimize.")
        lr_multiplier = torch.exp(
            torch.log(torch.tensor(self.lr_final / self.lr_init))
            / (ts.shape[0] + 1 - init_ts_length)
        )
        losses, eval_losses, length_traj = (
            [],
            torch.Tensor(),
            [],
        )
        best_val_counter = 0
        best_val_loss = torch.inf
        for epoch in range(1, max_epochs + 1):
            self.model.train()
            tmp_loss = []
            for p, data in enumerate(train_loader):
                self.optimizers.zero_grad()
                t = time.time()
                _, ret, ys = self.evaluate(
                    ts,
                    data,
                    init_ts_length,
                    discretize_then_optimize,
                )
                loss = loss_func(ret, ys)
                loss.backward()
                self.optimizers.step()
                if epoch % save_figure_every == 0 or epoch == max_epochs - 1:
                    print(
                        "Epoch : {}, Step {}/{}, Length {}, Loss : {:.3e}, Time {}".format(
                            epoch,
                            p,
                            len(train_loader),
                            init_ts_length,
                            loss.item(),
                            time.time() - t,
                        )
                    )
                tmp_loss.append(loss.item())
                ### Visualization ###
                if epoch % save_figure_every == 0 or epoch == max_epochs - 1:
                    k = np.random.randint(0, data.shape[0])

                    training_prediction_example_path = (
                        self.saving_path + f"/training/epoch_{epoch}.png"
                    )
                    loss_path = self.saving_path + "/loss.png"

                    self.plot_training_prediction_example(
                        ys[k], ret[k], training_prediction_example_path
                    )
                    self.plot_loss(losses, eval_losses, length_traj, loss_path)

                    torch.save(
                        losses,
                        self.saving_path + "/saved_data/last_training_loss.pt",
                    )
                    torch.save(
                        eval_losses,
                        self.saving_path + "/saved_data/last_eval_loss.pt",
                    )
                    torch.save(
                        self.model.state_dict(),
                        self.saving_path + "/saved_data/last_model.pt",
                    )

            losses.append(mean(tmp_loss))
            length_traj.append(init_ts_length)
            if epoch % validate_every == 0:
                tmp_eval_loss = self.validate(
                    ts,
                    val_loader,
                    init_ts_length,
                    discretize_then_optimize,
                    epoch % save_figure_every == 0,
                    loss_func,
                )
                mean_tmp_eval_loss = torch.mean(tmp_eval_loss)
                eval_losses = torch.cat([eval_losses, mean_tmp_eval_loss.unsqueeze(0)])
                if mean_tmp_eval_loss.item() < best_val_loss:
                    best_val_loss = mean_tmp_eval_loss
                    best_val_counter = 0
                    torch.save(
                        self.model.state_dict(),
                        self.saving_path + "/saved_data/best_model.pt",
                    )
                else:
                    best_val_counter += 1

            if best_val_counter > patience:
                init_ts_length += 1
                best_val_counter = 0
                best_val_loss = torch.inf
                for g in self.optimizers.param_groups:
                    g["lr"] -= (1 - lr_multiplier) * g["lr"]

                torch.save(
                    losses,
                    self.saving_path + "/saved_data/last_training_loss.pt",
                )
                torch.save(
                    self.model.state_dict(),
                    self.saving_path + "/saved_data/last_model.pt",
                )

                if init_ts_length >= ts.shape[0] + 1:
                    print("Finished training, exiting")
                    return

    def evaluate(self, ts, data, init_ts_length, discretize_then_optimize):
        ts_train = ts[:init_ts_length]
        ys_train = data[:, :init_ts_length]
        if self.model.augmented_dim > 0:
            y0_aug = torch.cat(
                [
                    ys_train[:, 0],
                    torch.zeros(
                        (ys_train.shape[0], self.model.augmented_dim),
                        device=ys_train.device,
                    ),
                ],
                dim=-1,
            )
            ret = integrate(
                self.model,
                self.solver,
                ts_train[0],
                ts_train[-1],
                ts_train,
                y0_aug,
                None,
                dto=ts_train[1] - ts_train[0],
                delays=None,
                discretize_then_optimize=self.discretize_then_optimize,
            )

        if self.model.augmented_dim > 0:
            return ts_train, ret[..., : -self.model.augmented_dim], ys_train
        else:
            return ts_train, ret, ys_train

    def validate(
        self,
        ts,
        val_loader,
        init_ts_length,
        discretize_then_optimize,
        plot_last_test_batch,
        loss_func=nn.MSELoss(),
    ):
        eval_losses = []
        self.model.eval()
        for i, eval_data in enumerate(val_loader):
            _, ret, ys = self.evaluate(
                ts, eval_data, init_ts_length, discretize_then_optimize
            )

            loss = loss_func(ret, ys)
            eval_losses.append(loss.item())
            if plot_last_test_batch:
                k = torch.randint(high=ys.shape[0], size=())
                saving_path = self.saving_path + f"/last_test_pred_batch{i}.png"
                self.plot_training_prediction_example(ys[k], ret[k], saving_path)
        return torch.tensor(eval_losses)
