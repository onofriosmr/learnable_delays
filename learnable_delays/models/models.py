import torch
import torch.nn as nn
from torchvision.ops import MLP


class GRUModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size, hidden_size, num_layers=num_layers, batch_first=True
        )
        self.linear = nn.Linear(hidden_size, input_size)

    def forward(self, xt, ht=None):
        out, ht = self.gru(xt, ht)
        return self.linear(out), ht


class NODE(nn.Module):
    def __init__(
        self,
        in_size,
        out_size,
        width_size,
        depth,
        activation=nn.ReLU,
    ):
        super().__init__()
        self.mlp = MLP(
            in_size,
            hidden_channels=depth * [width_size] + [out_size],
            activation_layer=activation,
        )
        self.final_activation = final_activation()

    def forward(self, t, z, args):
        return self.final_activation(self.mlp(z))


class ANODE(nn.Module):
    def __init__(
        self, augmented_dim, in_size, out_size, width_size, depth, activation=nn.ReLU
    ):
        super().__init__()
        self.mlp = MLP(
            in_size + augmented_dim,
            hidden_channels=depth * [width_size] + [out_size + augmented_dim],
            activation_layer=activation,
        )
        self.augmented_dim = augmented_dim

    def forward(self, t, z, args):
        return self.mlp(z)


class NDDE(nn.Module):
    def __init__(
        self,
        delays,
        in_size,
        out_size,
        width_size,
        depth,
        activation=nn.ReLU,
        dropout=0,
    ):
        super().__init__()
        self.in_dim = in_size * (1 + len(delays))
        self.delays = torch.nn.Parameter(delays)
        self.mlp = MLP(
            self.in_dim,
            hidden_channels=depth * [width_size] + [out_size],
            activation_layer=activation,
            dropout=dropout,
        )

    def forward(self, t, z, args, *, history):
        inp = torch.cat([z, *history], dim=-1)
        return self.mlp(inp)
