import torch
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import random
from qnetwork import QNetwork
from replay_buffer import PrioritizedReplayBuffer

class DQNAgent:
    def __init__(self, state_dim, action_dim, config=None):
        # Configuration par défaut
        self.config = {
            "lr": 3e-4,
            "gamma": 0.99,
            "epsilon_start": 1.0,
            "epsilon_end": 0.05,
            "epsilon_decay": 1000,
            "batch_size": 64,
            "buffer_capacity": 100000,
            "target_update": 100,  # Fréquence de mise à jour du réseau cible
            "hidden_dims": [128, 128],
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "warmup_steps": 1000,  # Nombre de pas avant de commencer l'apprentissage
        }
        if config:
            self.config.update(config)
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = self.config["device"]
        
        # Réseaux Q
        self.q_network = QNetwork(state_dim, action_dim, self.config["hidden_dims"]).to(self.device)
        self.target_network = QNetwork(state_dim, action_dim, self.config["hidden_dims"]).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()
        
        # Optimiseur
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.config["lr"])
        
        # Buffer
        self.buffer = PrioritizedReplayBuffer(self.config["buffer_capacity"])
        
        # Compteurs
        self.steps_done = 0
        
    def select_action(self, state, eval_mode=False):
        """Sélectionne une action avec epsilon-greedy."""
        epsilon = self.config["epsilon_end"]
        if not eval_mode:
            epsilon = self.config["epsilon_end"] + \
                      (self.config["epsilon_start"] - self.config["epsilon_end"]) * \
                      np.exp(-self.steps_done / self.config["epsilon_decay"])
        
        if eval_mode or random.random() > epsilon:
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_values = self.q_network(state_tensor)
                return q_values.argmax(dim=1).item()
        else:
            return random.randrange(self.action_dim)
    
    def train_step(self):
        """Une itération d'apprentissage."""
        if len(self.buffer) < self.config["batch_size"]:
            return None
        
        # Échantillonner le buffer
        states, actions, rewards, next_states, dones, indices, weights = self.buffer.sample(self.config["batch_size"])
        
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)
        weights = weights.unsqueeze(1).to(self.device)
        
        # Q-valeurs actuelles
        current_q = self.q_network(states).gather(1, actions)
        
        # Q-valeurs cibles (Double DQN)
        with torch.no_grad():
            next_actions = self.q_network(next_states).argmax(dim=1, keepdim=True)
            next_q = self.target_network(next_states).gather(1, next_actions)
            target_q = rewards + self.config["gamma"] * next_q * (1 - dones)
                    
        td_errors = (target_q - current_q).detach().cpu().numpy().flatten()

        # Loss
        loss = (weights * F.mse_loss(current_q, target_q, reduction='none')).mean()
        
        # Backprop
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping pour stabilité
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        self.buffer.update_priorities(indices, td_errors)

        return loss.item()
    
    def update_target(self):
        """Copie les poids du réseau Q vers le réseau cible."""
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def save(self, path):
        torch.save({
            'q_network': self.q_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
        }, path)
    
    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.target_network.load_state_dict(checkpoint['target_network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])