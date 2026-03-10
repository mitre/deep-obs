# (C) 2026 The MITRE Corporation. All Rights Reserved.

import torch.nn as nn
import torch


def count_parameters(model, verbose=False):
    if verbose:
        for name, p in model.named_parameters():
            if p.requires_grad:
                print(name, p.numel())
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def check_model_device(model):
    for p in model.parameters():
        print(p.device)


class H_MLP(nn.Module):
    """
    Module that takes a state x at a given point and predicts observations y
    at that same point. A multi-layer perceptron with a user-defined number 
    of hidden layers and hidden neurons.
    """
    def __init__(self,
                input_dim: int = 310,
                output_dim: int = 22,
                n_hidden: int = [384, 512, 64],
                batch_norm: bool = True,
                dropout: float = 0.0
                ):
        """
        Initializes an H_MLP instance.

        Args:
        input_dim (int): Number of input features
        output_dim (int): Number of output features
        n_hidden (List[int]): Number of features in each hidden layer
        """
        super(H_MLP, self).__init__()
        layers = []
        for i in range(len(n_hidden)):
            if i == 0:
                n_in = input_dim
            else:
                n_in = n_hidden[i-1]
            layers.append(nn.Linear(n_in, n_hidden[i]))
            if batch_norm:
                layers.append(nn.BatchNorm1d(n_hidden[i]))
            if dropout:
                layers.append(nn.Dropout(dropout))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(n_hidden[-1], output_dim))
        self.layers = nn.ModuleList(layers)


    def forward(self, x) -> torch.Tensor:
        """
        Predicts observations y for a given state x.

        Args:
            x (torch.tensor): input features for a point
        
        Returns:
            y (torch.tensor): predicted observation at the point
        """

        for layer in self.layers:
            x = layer(x)
        return x


class ResidualMLPBlock(nn.Module):
    """
    A residual block for a MLP model
    """
    def __init__(
        self,
        hidden_dim: int = 128,
        n_layers_per_block: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        if n_layers_per_block < 1:
            raise ValueError("layers_per_block must be >= 1")
        self.hidden_dim = hidden_dim
        self.n_layers_per_block = n_layers_per_block

        self.linears = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(n_layers_per_block)])
        self.activation = nn.ReLU()
        self.drop = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()

        self.reset_parameters()

    def reset_parameters(self):
        # Xavier initialization and smaller last layer init can help stability
        for i, lin in enumerate(self.linears):
            nn.init.xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)
        # Optionally scale last linear to near-zero to start as identity
        with torch.no_grad():
            self.linears[-1].weight.mul_(0.1)
            self.linears[-1].bias.mul_(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for i in range(self.n_layers_per_block):
            h = self.activation(h)
            h = self.drop(h)
            h = self.linears[i](h)
        return x + h


class H_ResidualMLP(nn.Module):
    """
    Module that takes a state x at a given point and predicts observations y
    at that same point. A multi-layer perceptron with residual connections 
    with a user-defined number of blocks, layers per block, and neurons per layer.
    """
    def __init__(self, 
                input_dim: int = 310, 
                output_dim: int = 22, 
                hidden_dim: int = 128,   
                n_blocks: int = 3, 
                n_layers_per_block: int = 2,
                dropout: float = 0.0
                ):
        super(H_ResidualMLP, self).__init__()

        self.in_proj = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.ModuleList([
                    ResidualMLPBlock(
                        hidden_dim=hidden_dim,
                        n_layers_per_block=n_layers_per_block,
                        dropout=dropout,
                    )
                    for _ in range(n_blocks)
                ])
        self.out_proj = nn.Linear(hidden_dim, output_dim)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        y = self.out_proj(h)
        return y
