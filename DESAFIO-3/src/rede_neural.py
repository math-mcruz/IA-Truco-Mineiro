"""1 de 3: Actor-Critic com duas camadas compartilhadas."""
from torch import nn


class RedeNeural(nn.Module):
    def __init__(self, entradas=127, acoes=9, neuronios=128):
        super().__init__()
        self.base = nn.Sequential(
            nn.Linear(entradas, neuronios), nn.ReLU(),
            nn.Linear(neuronios, neuronios), nn.ReLU(),
        )
        self.actor = nn.Linear(neuronios, acoes)
        self.critic = nn.Linear(neuronios, 1)

    def forward(self, estado):
        x = self.base(estado)
        return self.actor(x), self.critic(x).squeeze(-1)
