import torch
import torch.nn as nn
import torch.nn.functional as F

class QNetwork(nn.Module):
    """
    Architecture Dueling pour DQN.
    Deux branches : V(s) et A(s,a), recombinées en Q(s,a).
    """
    def __init__(self, state_dim, action_dim, hidden_dims=[128, 128]):
        super(QNetwork, self).__init__()
        
        # Tronc commun (feature extractor)
        layers = []
        input_dim = state_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim
        self.feature_layer = nn.Sequential(*layers)
        
        # Tête V(s) : état → valeur scalaire
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dims[-1], 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
        # Tête A(s,a) : état → avantage par action
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dims[-1], 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )
        
    def forward(self, state):
        features = self.feature_layer(state)
        
        value = self.value_stream(features)               # (batch, 1)
        advantage = self.advantage_stream(features)       # (batch, action_dim)
        
        # Q(s,a) = V(s) + A(s,a) - mean(A(s,:))
        q_values = value + advantage - advantage.mean(dim=1, keepdim=True)
        
        return q_values