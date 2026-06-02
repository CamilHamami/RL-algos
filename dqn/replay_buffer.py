import numpy as np
import random
from collections import deque
import torch

class ReplayBuffer:
    """
    Buffer d'expérience circulaire.
    Plus tard tu pourras le remplacer par ton DAS buffer.
    """
    def __init__(self, capacity=100000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32)
        )
    
    def __len__(self):
        return len(self.buffer)
    
    def clear(self):
        self.buffer.clear()
    
class PrioritizedReplayBuffer:
    def __init__(self, capacity, alpha=0.6, beta=0.4, beta_increment=0.001):
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        
        self.buffer = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.pos = 0  # Position d'insertion circulaire
        self.max_priority = 1.0  # Priorité max actuelle
    
    def push(self, state, action, reward, next_state, done):
        """Ajoute une transition avec priorité maximale."""
        transition = (state, action, reward, next_state, done)
        
        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
        else:
            self.buffer[self.pos] = transition
        
        # Nouvelle transition → priorité maximale
        self.priorities[self.pos] = self.max_priority
        
        self.pos = (self.pos + 1) % self.capacity
    
    def sample(self, batch_size):
        """Échantillonne avec probabilité ∝ priorité^alpha."""
        if len(self.buffer) < self.capacity:
            priorities = self.priorities[:len(self.buffer)]
        else:
            priorities = self.priorities
        
        # Probabilités d'échantillonnage
        probs = priorities ** self.alpha
        probs /= probs.sum()
        
        # Tirage des indices
        indices = np.random.choice(len(self.buffer), batch_size, p=probs)
        
        # Poids d'importance sampling
        total = len(self.buffer)
        weights = (total * probs[indices]) ** (-self.beta)
        weights /= weights.max()  # Normalisation
        
        # Incrémenter beta
        self.beta = min(1.0, self.beta + self.beta_increment)
        
        # Construire le batch
        batch = [self.buffer[i] for i in indices]
        states, actions, rewards, next_states, dones = zip(*batch)
        
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
            indices,      # ← Important : indices des transitions échantillonnées
            torch.FloatTensor(weights)  # ← Poids IS
        )
    
    def update_priorities(self, indices, td_errors):
        """Met à jour les priorités après avoir calculé les TD-errors."""
        for idx, td_error in zip(indices, td_errors):
            self.priorities[idx] = abs(td_error) + 1e-6  # ε = 1e-6
            self.max_priority = max(self.max_priority, self.priorities[idx])
    
    def __len__(self):
        return len(self.buffer)