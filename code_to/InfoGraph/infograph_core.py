import os
import random

import numpy as np
import torch
import torch.nn as nn

from gin import Encoder
from losses import local_global_loss_
from model import FF, PriorDiscriminator


def set_seed(seed=32):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class InfoGraph(nn.Module):
    def __init__(
        self,
        num_features,
        hidden_dim,
        num_gc_layers,
        prior=False,
        gamma=0.1
    ):
        super().__init__()

        self.gamma = gamma
        self.prior = prior
        self.embedding_dim = hidden_dim * num_gc_layers

        self.encoder = Encoder(
            num_features,
            hidden_dim,
            num_gc_layers
        )

        self.local_d = FF(self.embedding_dim)
        self.global_d = FF(self.embedding_dim)

        if self.prior:
            self.prior_d = PriorDiscriminator(
                self.embedding_dim
            )

        self.init_emb()

    def init_emb(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(
                    module.weight.data
                )
                if module.bias is not None:
                    module.bias.data.fill_(0.0)

    def forward(
        self,
        x,
        edge_index,
        batch,
        num_graphs
    ):
        if num_graphs <= 1:
            raise ValueError(
                " "
            )

        y, M = self.encoder(
            x,
            edge_index,
            batch
        )

        g_enc = self.global_d(y)
        l_enc = self.local_d(M)

        local_global_loss = local_global_loss_(
            l_enc,
            g_enc,
            edge_index,
            batch,
            "JSD"
        )

        if self.prior:
            prior = torch.rand_like(y)

            term_a = torch.log(
                self.prior_d(prior) + 1e-8
            ).mean()

            term_b = torch.log(
                1.0 - self.prior_d(y) + 1e-8
            ).mean()

            prior_loss = -(
                term_a + term_b
            ) * self.gamma
        else:
            prior_loss = 0.0

        return local_global_loss + prior_loss
