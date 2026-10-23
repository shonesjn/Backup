import torch
import torch.nn as nn


class DQN(nn.Module):

    def __init__(self):

        super().__init__()

        self.net = nn.Sequential(

            nn.Linear(18, 128),

            nn.ReLU(),

            nn.Linear(128, 128),

            nn.ReLU(),

            nn.Linear(128, 3)

        )

    def forward(
        self,
        x
    ):

        return self.net(x)