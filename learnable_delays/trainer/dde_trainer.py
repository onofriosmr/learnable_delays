import os
import time
import warnings
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from torchdde import integrate, Euler, TorchLinearInterpolator, AdaptiveStepSizeController
from .base_trainer import BaseTrainer

class DDETrainer(BaseTrainer):
    def __init__(
        self,
        model,
        lr_init,
        lr_final,
        saving_path,
        discretize_then_optimize=True,
        loss_func=nn.MSELoss(),
        solver=Euler(),
        create_dir=True,
        wd=10e-7,
    ):
        super().__init__(
            model, lr_init, lr_final, discretize_then_optimize, saving_path, loss_func
        )
        self.saving_path = saving_path + "/dde"
        delay_params = list(
            filter(lambda kv: kv[0] in ["delays"], self.model.named_parameters())
        )
        nn_params = list(
            filter(lambda kv: kv[0] not in ["delays"], self.model.named_parameters())
        )
        self.optimizers = torch.optim.Adam(
            [
                {
                    "params": [temp[1] for temp in nn_params],
                },
                {
                    "params": [temp[1] for temp in delay_params],
                    "lr": lr_init,
                    "weight_decay": 0.0,
                },
            ],
            lr=lr_init,
            weight_decay=wd,
            fused=True,
        )
        self.solver = solver
        self.lr_init = lr_init

        if create_dir:
            self.create_directories()

    def create_directories(self):
        os.makedirs(self.saving_path, exist_ok=True)
        os.makedirs(self.saving_path + "/training")
        os.makedirs(self.saving_path + "/delays_evolution")
        os.makedirs(self.saving_path + "/saved_data")


    def train(
        self,
        ts,
        train_loader,
        val_loader,
        fixed_delays="false",
        init_ts_length=5,
        max_epochs=5000,
        patience=10,
        validate_every=1,
        save_figure_every=50,
    ):
        # lr_multiplier = torch.exp(
        #     torch.log(torch.tensor(self.lr_final / self.lr_init))
        #     / (ts.shape[0] + 1 - init_ts_length)
        # )
        # scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(self.optimizers, T_0=max_epochs//3, eta_min=self.lr_init/20)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(self.optimizers, self.lr_init, epochs=max_epochs, steps_per_epoch=len(train_loader))
        losses, eval_losses, delay_values, length_traj, lr_evol = (
            [],
            torch.Tensor(),
            [],
            [],
            [],
        )
        best_val_counter = 0
        best_val_loss = torch.inf
        if fixed_delays == "true":
            self.model.delays.requires_grad = False
            print("Delays are fixed since `fixed_delays` is set to true")

        for epoch in range(1, max_epochs + 1):
            self.model.train()
            tmp_loss = []
            for p, data in enumerate(train_loader):
                self.optimizers.zero_grad()
                t = time.time()
                _, ret, ys = self.evaluate(ts, data, init_ts_length)

                loss = self.loss_func(ret, ys)
                loss.backward()
                if fixed_delays == "false" :
                    pass
                    # delay_params = [p for name, p in self.model.named_parameters() if 'delay' in name]
                    # torch.nn.utils.clip_grad_norm_(delay_params, 0.01)
                    # torch.nn.utils.clip_grad_value_(delay_params, 1.0 / (len(train_loader)))
                # scheduler.step(epoch + p / len(train_loader))
                self.optimizers.step()
                scheduler.step()
                try:
                    self.clamp_delays(ts)
                except:
                    pass

                if epoch % save_figure_every == 0 or epoch == max_epochs - 1:
                    print(
                        "Epoch : {}, Step {}/{}, Length {}, Loss : {:.3e}, Tau {}, Time {}, lr {}".format(
                            epoch,
                            p,
                            len(train_loader),
                            init_ts_length,
                            loss.item(),
                            [d.item() for d in self.model.delays],
                            time.time() - t,
                            scheduler.get_last_lr(),
                        )
                    )
                tmp_loss.append(loss.item())
                delay_values.append(self.model.delays.clone().detach())
                lr_evol.append(scheduler.get_last_lr())
                # lr_evol.append(
                #     self.optimizers.param_groups[-1]["lr"].item()
                #     if type(self.optimizers.param_groups[-1]["lr"]) == torch.Tensor
                #     else self.optimizers.param_groups[-1]["lr"]
                # )
                ### Visualization ###
                if epoch % save_figure_every == 0 or epoch == max_epochs - 1:
                    k = np.random.randint(0, data.shape[0])

                    training_prediction_example_path = (
                        self.saving_path + f"/training/epoch_{epoch}.png"
                    )
                    loss_path = self.saving_path + "/loss.png"
                    delay_saving_path = self.saving_path + f"/delays_evolution/"
                    lr_saving_path = self.saving_path + "/evol_lr.png"

                    self.plot_training_prediction_example(
                        ys[k], ret[k], training_prediction_example_path
                    )
                    self.plot_loss(losses, eval_losses, length_traj, loss_path)
                    self.plot_delay_evolution(delay_values, delay_saving_path)
                    self.plot_lr_evol(lr_evol, lr_saving_path)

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
                    torch.save(
                        delay_values,
                        self.saving_path + "/saved_data/last_delay_values.pt",
                    )
                    torch.save(
                        lr_evol,
                        self.saving_path + "/saved_data/lr_evol.pt",
                    )

            if epoch % validate_every == 0:
                tmp_eval_loss = self.validate(
                    ts,
                    val_loader,
                    init_ts_length,
                    epoch % save_figure_every == 0,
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
                # for g in self.optimizers.param_groups:
                #     g["lr"] -= (1 - lr_multiplier) * g["lr"]

                torch.save(
                    losses,
                    self.saving_path + "/saved_data/last_training_loss.pt",
                )
                torch.save(
                    self.model.state_dict(),
                    self.saving_path + "/saved_data/last_model.pt",
                )
                torch.save(
                    delay_values,
                    self.saving_path + "/saved_data/last_delay_values.pt",
                )

                idx = (ts >= max(self.model.delays)).nonzero().flatten()[0]
                if idx + init_ts_length >= ts.shape[0] + 1:
                    print("Finished training, exiting")
                    return

            losses.append(mean(tmp_loss))
            length_traj.append(init_ts_length)

    def clamp_delays(self, ts):
        exceeded_delays = self.model.delays.clone().detach() >= ts[-1]
        if torch.any(exceeded_delays):
            self.model.delays = torch.nn.Parameter(
                torch.where(
                    exceeded_delays,
                    ts[-2],
                    self.model.delays,
                )
            )
            print(
                "Gradient descent wants to increase the delay to the value ts[-1] which is impossible, exiting training"
            )
            warnings.warn(
                "Gradient descent wants to increase the delay to the value ts[-1] which is impossible, exiting training"
            )
            exit()
        exceeded_delays2 = self.model.delays.clone().detach() < ts[1] - ts[0]
        if torch.any(exceeded_delays2):
            self.model.delays = torch.nn.Parameter(
                torch.where(
                    exceeded_delays2,
                    ts[1] - ts[0],
                    self.model.delays,
                )
            )
            print(
                "Gradient descent wants to descrease the delay to its min limit ie dt, we set it to dt"
            )
            warnings.warn(
                "Gradient descent wants to descrease the delay to its min limit ie dt, we set it to dt"
            )
            exit()

    def evaluate(self, ts, data, init_ts_length):
        idx = (ts > max(self.model.delays) + (ts[1] - ts[0])).nonzero().flatten()[0] + 1
        ts_history_train, ts_train = (
            ts[:idx],
            ts[idx - 1 : idx + init_ts_length],
        )
        ys_history, ys = (
            data[:, :idx],
            data[:, idx - 1 : idx + init_ts_length],
        )
        history_interpolator = TorchLinearInterpolator(ts_history_train, ys_history)
        history_function = lambda t: history_interpolator(t)
        # this is controller used for brusselator problem
        # controller = AdaptiveStepSizeController(rtol=1e-7, atol=1e-9)
        # this is the one used for cavity and ks
        controller = AdaptiveStepSizeController(rtol=1e-3, atol=1e-6)
        ret = integrate(
            self.model,
            self.solver,
            ts_train[0],
            ts_train[-1],
            ts_train,
            history_function,
            None,
            dt0=ts_train[1] - ts_train[0],
            delays=self.model.delays,
            stepsize_controller=controller,
            discretize_then_optimize=self.discretize_then_optimize,
            max_steps=2**15
        )
        return ts_train, ret, ys

    def validate(
        self,
        ts,
        val_loader,
        init_ts_length,
        plot_last_test_batch,
        loss_func=nn.MSELoss(),
    ):
        eval_losses = []
        self.model.eval()
        for i, eval_data in enumerate(val_loader):
            _, ret, ys = self.evaluate(ts, eval_data, init_ts_length)

            loss = loss_func(ret, ys)
            eval_losses.append(loss.item())
            if plot_last_test_batch:
                k = torch.randint(high=ys.shape[0], size=())
                saving_path = self.saving_path + f"/last_test_pred_batch{i}.png"
                self.plot_training_prediction_example(ys[k], ret[k], saving_path)
        return torch.tensor(eval_losses)

    @staticmethod
    def plot_delay_evolution(delays, saving_path):
        tmp_delays = torch.stack(delays)
        for i in range(tmp_delays.shape[1]):
            plt.plot(
                range(tmp_delays.shape[0]),
                tmp_delays[:, i].cpu().detach().numpy(),
            )
            plt.xlabel("steps")
            plt.ylabel(f"Delay #{i} ")
            plt.savefig(saving_path + f"delays_{i}.png", bbox_inches="tight", dpi=100)
            plt.close()
