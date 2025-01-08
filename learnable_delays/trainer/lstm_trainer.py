import os
import time
from statistics import mean

import numpy as np
import torch
import torch.nn as nn

from .base_trainer import BaseTrainer


class LSTMTrainer(BaseTrainer):
    def __init__(self, model, lr_init, lr_final, saving_path, create_dir=True, wd=10e-7):
        super().__init__(model, lr_init, lr_final, saving_path)
        self.saving_path = saving_path + "/lstm"
        self.optimizers = torch.optim.Adam(
            self.model.parameters(), lr=lr_init, weight_decay=wd, fused=True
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
        history_given=10,
        loss_func=nn.MSELoss(),
        max_epochs=5000,
        patience=10,
        validate_every=1,
        save_figure_every=50,
    ):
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
                _, ret, ys = self.evaluate(ts, data, init_ts_length, history_given)
                loss = loss_func(ret, ys)
                loss.backward()
                self.optimizers.step()
                if epoch % save_figure_every == 0 or epoch == max_epochs - 1:
                    print(
                        "Epoch : {}, Step {}/{}, Length {}, Loss : {:.3e}, Time {} ".format(
                            epoch,
                            p + 1,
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
                    history_given,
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

    def evaluate(self, ts, data, init_ts_length, history_given):
        y, h0 = self.model(data[:, :history_given, :])
        y = data[:, history_given, :][:, None, ...]
        pred = [y]
        for i in range(init_ts_length - history_given - 2):
            y, h0 = self.model(y, h0)
            y = y[:, -1:, :]
            pred.append(y)
        return (
            ts[history_given : init_ts_length - 1],
            torch.vstack(pred)
            .reshape(init_ts_length - history_given - 1, data.shape[0], -1)
            .permute(1, 0, 2),
            data[:, history_given : init_ts_length - 1, :],
        )

    def validate(
        self,
        ts,
        val_loader,
        init_ts_length,
        history_given,
        plot_last_test_batch,
        loss_func=nn.MSELoss(),
    ):
        eval_losses = []
        self.model.eval()
        for i, eval_data in enumerate(val_loader):
            _, ret, ys = self.evaluate(ts, eval_data, init_ts_length, history_given)
            loss = loss_func(ret, ys)
            eval_losses.append(loss.item())
            if plot_last_test_batch:
                k = torch.randint(high=ys.shape[0], size=())

                saving_path = self.saving_path + f"/last_test_pred_batch{i}.png"
                self.plot_training_prediction_example(ys[k], ret[k], saving_path)

        return torch.tensor(eval_losses)
