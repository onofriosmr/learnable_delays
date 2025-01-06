from scipy.integrate import solve_ivp
import numpy as np
import scipy
import torch


def brusellator(y0, ts, args):
    a, b = args

    def vector_field(t, x):
        x1, x2 = x
        dxdt = a - (1 + b) * x1 + x1**2 * x2
        dydt = b * x1 - x1**2 * x2
        return np.stack(
            [
                dxdt,
                dydt,
            ],
            axis=-1,
        )

    sol = np.empty((len(y0), len(ts), 2))
    for i, y0_ in enumerate(y0):
        sol[i] = solve_ivp(vector_field, (ts[0], ts[-1]), y0_, t_eval=ts).y.T
    return torch.from_numpy(sol)

def ks(dataset_size, ts, L=22, N=128, nu=1, u0=None):
    k = 2 * np.pi * np.fft.rfftfreq(N, d=L / N)
    if u0 is None :
        u0_val = np.zeros(
            (
                dataset_size,
                N // 2 + 1,
            )
        )
        u0_val[:, :4] = np.random.uniform(
            low=-1.0,
            high=1.0,
            size=(
                dataset_size,
                4,
            ),
        )
        u0_val = np.fft.irfft(u0_val, axis=-1)

    def vector_field(t, u):
        u_hat = np.fft.rfft(u)
        rhs_freq = (k**2 - nu * k**4) * u_hat - 1 / 2 * 1j * k * np.fft.rfft(u**2)
        return np.fft.irfft(rhs_freq)

    sol = np.empty((dataset_size, len(ts), u0_val.shape[-1]))
    for i, y0_ in enumerate(u0_val):
        sol[i] = solve_ivp(
            vector_field, (ts[0], ts[-1]), y0_, t_eval=ts, method="Radau"
        ).y.T
    return torch.from_numpy(sol)

