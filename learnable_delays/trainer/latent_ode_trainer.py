import os
import time

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
import diffrax

from learnable_delays.trainer.base_trainer import BaseTrainer
from learnable_delays.models.latent_ode import dataloader


@eqx.filter_value_and_grad
def loss(model, ts_i, ys_i, key_i):
    batch_size, _ = ts_i.shape
    key_i = jr.split(key_i, batch_size)
    loss = jax.vmap(model.train)(ts_i, ys_i, key=key_i)
    return jnp.mean(loss)


@eqx.filter_jit
def make_step(model, opt_state, ts_i, ys_i, key_i, optim):
    value, grads = loss(model, ts_i, ys_i, key_i)
    key_i = jr.split(key_i, 1)[0]
    updates, opt_state = optim.update(grads, opt_state)
    model = eqx.apply_updates(model, updates)
    return value, model, opt_state, key_i


class LatentODETrainer(BaseTrainer):
    def __init__(
        self,
        model,
        lr_init,
        lr_final,
        saving_path,
        solver=diffrax.Euler(),
        create_dir=True,
    ):
        super().__init__(model, lr_init, lr_final, True, saving_path, jnp.mean)
        self.saving_path = saving_path + "/latent_ode"
        self.solver = solver
        self.current_lr = lr_init
        self.lr_init = lr_init
        self.optim = optax.adabelief(lr_init)
        self.opt_state = self.optim.init(eqx.filter(model, eqx.is_inexact_array))
        if create_dir:
            self.create_directories()

    def create_directories(self):
        os.makedirs(self.saving_path, exist_ok=True)
        os.makedirs(self.saving_path + "/training")
        os.makedirs(self.saving_path + "/saved_data")

    def evaluate(self):
        pass

    def validate(self):
        pass

    def train(
        self,
        ts,
        ts_test,
        ys,
        ys_test,
        key,
        batch_size=256,
        init_ts_length=5,
        max_epochs=5000,
        patience=10,
        validate_every=1,
        save_figure_every=50,
    ):

        loader_key, train_key, sample_key = jr.split(key, 3)

        lr_multiplier = jnp.exp(
            jnp.log(self.lr_final / self.lr_init) / (ts.shape[0] + 1 - init_ts_length)
        )
        losses, eval_losses, length_traj = (
            [],
            [],
            [],
        )
        best_val_counter = 0
        best_val_loss = jnp.inf
        for epoch in range(1, max_epochs + 1):
            ts_ = ts[:, :init_ts_length]
            ys_ = ys[:, :init_ts_length]
            tmp_loss = []
            for step, (
                ts_i,
                ys_i,
            ) in zip(
                range(max_epochs),
                dataloader(
                    (
                        ts_,
                        ys_,
                    ),
                    batch_size,
                    key=loader_key,
                ),
            ):
                start = time.time()
                value, model, opt_state, train_key = make_step(
                    self.model, self.opt_state, ts_i, ys_i, train_key, self.optim
                )
                self.opt_state = opt_state
                self.model = model
                tmp_loss.append(value)
                end = time.time()
                print(
                    f"Epochs: {epoch}, step : {step}, Loss: {value}, Computation time: {end - start}, length : {init_ts_length}, patience : {best_val_counter}/{patience}"
                )
                ### Visualization ###
                if epoch % save_figure_every == 0 or epoch == max_epochs - 1:

                    sample_keys = jr.split(sample_key, ts_i.shape[0])
                    ret = jax.vmap(self.model.sample_determistic)(
                        ts_i, ys_i, key=sample_keys
                    )

                    training_prediction_example_path = (
                        self.saving_path
                        + f"/training/epoch_{epoch}_{init_ts_length}.png"
                    )
                    loss_path = self.saving_path + "/loss.png"

                    self.plot_training_prediction_example(
                        ys_[0], ret[0], training_prediction_example_path
                    )
                    self.plot_loss(losses, eval_losses, length_traj, loss_path)

                    jnp.save(
                        self.saving_path + "/saved_data/last_training_loss.npy",
                        losses,
                    )
                    jnp.save(
                        self.saving_path + "/saved_data/last_eval_loss.npy",
                        eval_losses,
                    )
                    jnp.save(
                        self.saving_path + "/saved_data/last_traj_length.npy",
                        length_traj,
                    )
                    eqx.tree_serialise_leaves(
                        self.saving_path + "/saved_data/last_model.eqx", model
                    )
            losses.append(jnp.mean(jnp.array(tmp_loss)))
            length_traj.append(init_ts_length)

            if epoch % validate_every == 0:
                start = time.time()
                value, model, opt_state, train_key = make_step(
                    self.model,
                    self.opt_state,
                    ts_test[:, :init_ts_length],
                    ys_test[:, :init_ts_length],
                    train_key,
                    self.optim,
                )
                mean_tmp_eval_loss = jnp.mean(value)
                eval_losses.append(mean_tmp_eval_loss)

                if mean_tmp_eval_loss.item() < best_val_loss:
                    best_val_loss = mean_tmp_eval_loss
                    best_val_counter = 0
                    eqx.tree_serialise_leaves(
                        self.saving_path + "/saved_data/best_model.eqx", model
                    )
                else:
                    best_val_counter += 1

            if best_val_counter > patience:
                init_ts_length += 1
                best_val_counter = 0
                best_val_loss = jnp.inf

                # updating LR
                new_lr = lr_multiplier * self.current_lr
                self.lr_init = new_lr
                self.optim = optax.adabelief(new_lr)
                self.opt_state = self.optim.init(
                    eqx.filter(model, eqx.is_inexact_array)
                )
                self.current_lr = new_lr

                jnp.save(
                    self.saving_path + "/saved_data/last_training_loss.npy",
                    jnp.asarray(losses),
                )

                eqx.tree_serialise_leaves(
                    self.saving_path + "/saved_data/last_model.eqx", model
                )

            if init_ts_length > ts.shape[-1] + 1:
                print("Finished training, exiting")
                return
