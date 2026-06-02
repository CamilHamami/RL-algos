import torch
import torch.nn as nn
import numpy as np


class MLP(nn.Module):
    """Multi-layer perceptron neural network."""
    
    def __init__(self, input_size, hidden_sizes, output_size, activation=nn.ReLU()):
        super().__init__()
        
        layers = []
        prev_size = input_size
        
        # Hidden layers
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(activation)
            prev_size = hidden_size
        
        # Output layer
        layers.append(nn.Linear(prev_size, output_size))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        """Forward pass through the network."""
        return self.network(x)
    
class PPOAgent:
    """Agent utilisant l'algorithme PPO (Proximal Policy Optimization) avec GAE."""
    
    def __init__(self, env, state_dim, action_dim, hidden_sizes=[64, 64], lr=3e-4):
        self.env = env
        
        # MODIFICATION: Hidden sizes plus petits pour CartPole (64 au lieu de 128)
        self.policy = MLP(state_dim, hidden_sizes, action_dim)
        self.critic = MLP(state_dim, hidden_sizes, 1)
        
        # MODIFICATION: Learning rate plus petit (3e-4 au lieu de 1e-3)
        self.policy_optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr)
        
        self.gamma = 0.99          # Discount factor
        
        # MODIFICATION: Batch size plus grand (20 au lieu de 5)
        self.batch_size = 20        # Nombre d'épisodes avant une mise à jour
        self.training_step = 1000   # Nombre de batchs d'entraînement
        
        # MODIFICATION: Paramètres PPO optimisés pour CartPole
        self.eps = 0.2              # Clipping parameter
        self.ppo_epochs = 10        # Plus d'epochs (10 au lieu de 4)
        self.lam = 0.95             # GAE parameter
        
        # MODIFICATION: Normalisation des avantages
        self.norm_adv = True
        
    def select_action(self, state):
        """Sélectionne une action basée sur la politique actuelle."""
        state = torch.FloatTensor(state).unsqueeze(0)
        logits = self.policy(state)
        action_probs = torch.softmax(logits, dim=-1)
        action_dist = torch.distributions.Categorical(action_probs)
        action = action_dist.sample()
        return action.item(), action_dist.log_prob(action)
    
    def sample_episode(self):
        """Échantillonne un épisode complet en suivant la politique actuelle."""
        states, actions, rewards, log_probs = [], [], [], []
        dones = []  # MODIFICATION: Ajout des dones pour GAE
        state = self.env.reset()
        done = False
        truncated = False
        
        while not (done or truncated):
            action, log_prob = self.select_action(state)
            next_state, reward, done, truncated, info = self.env.step(action)
                
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            log_probs.append(log_prob)
            dones.append(done or truncated)  # Flag de fin d'épisode
                
            state = next_state
      
        return states, actions, rewards, log_probs, dones
    
    def compute_gae(self, rewards, states, dones):
        """
        Calcule l'avantage avec GAE (Generalized Advantage Estimation)
        A_t = δ_t + (γλ)δ_{t+1} + (γλ)²δ_{t+2} + ...
        où δ_t = r_t + γV(s_{t+1}) - V(s_t)
        """
        states_tensor = torch.FloatTensor(states)
        
        # Calculer V(s) pour tous les états
        with torch.no_grad():  # On détache pour l'avantage
            values = self.critic(states_tensor).squeeze().numpy()
        
        # Ajouter une valeur pour l'état terminal (0)
        values = np.append(values, 0)
        
        advantages = []
        gae = 0
        
        # Calculer GAE en remontant le temps
        for t in reversed(range(len(rewards))):
            # TD error: δ_t = r_t + γV(s_{t+1}) - V(s_t)
            delta = rewards[t] + self.gamma * values[t+1] * (1 - dones[t]) - values[t]
            
            # GAE: gae = δ_t + γλ * gae_next
            gae = delta + self.gamma * self.lam * (1 - dones[t]) * gae
            advantages.insert(0, gae)
        
        advantages = torch.FloatTensor(advantages)
        
        # MODIFICATION: Normalisation des avantages
        if self.norm_adv and len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        return advantages
    
    def compute_returns(self, rewards, dones, values):
        """
        Calcule les returns G_t pour le critic loss (avec GAE)
        Returns = advantages + values
        """
        # Calculer GAE pour avoir les avantages
        advantages = self.compute_gae(rewards, dones, values)  # Note: serait récursif
        # Mieux: calculer les returns directement
        
        returns = []
        cumulative_return = 0
        for t in reversed(range(len(rewards))):
            cumulative_return = rewards[t] + self.gamma * cumulative_return * (1 - dones[t])
            returns.insert(0, cumulative_return)
        
        return torch.FloatTensor(returns)
    
    def train_agent(self):
        for step in range(self.training_step):
            total_policy_loss = 0
            total_critic_loss = 0
            total_reward = 0
            episode_lengths = 0
            
            # Collection des épisodes
            episodes_states = []
            episodes_actions = []
            episodes_rewards = []
            episodes_old_log_probs = []
            episodes_dones = []  # MODIFICATION: Stocker les dones
            
            for _ in range(self.batch_size):
                states, actions, rewards, old_log_probs, dones = self.sample_episode()
                episodes_states.append(states)
                episodes_actions.append(actions)
                episodes_rewards.append(rewards)
                episodes_old_log_probs.append(old_log_probs)
                episodes_dones.append(dones)
                
                total_reward += sum(rewards)
                episode_lengths += len(rewards)
            
            # MODIFICATION: Plusieurs passes PPO
            for _ in range(self.ppo_epochs):
                batch_policy_loss = 0
                batch_critic_loss = 0
                
                for i in range(self.batch_size):
                    states = episodes_states[i]
                    actions = episodes_actions[i]
                    rewards = episodes_rewards[i]
                    old_log_probs_list = episodes_old_log_probs[i]
                    dones = episodes_dones[i]
                    
                    # Conversion en tensors
                    states_tensor = torch.FloatTensor(states)
                    actions_tensor = torch.LongTensor(actions)
                    old_log_probs_tensor = torch.stack(old_log_probs_list).detach()
                    
                    # MODIFICATION: Calcul des valeurs V(s) sans gradient
                    with torch.no_grad():
                        values = self.critic(states_tensor).squeeze().numpy()
                    
                    # MODIFICATION: Calcul des avantages avec GAE
                    advantages = self.compute_gae(rewards, states, dones)
                    
                    # Recalcul des log_probs avec la politique actuelle
                    logits = self.policy(states_tensor)
                    action_probs = torch.softmax(logits, dim=-1)
                    action_dist = torch.distributions.Categorical(action_probs)
                    new_log_probs = action_dist.log_prob(actions_tensor)
                    
                    # Ratio PPO
                    ratio = torch.exp(new_log_probs - old_log_probs_tensor)
                    
                    # Surrogate loss avec clipping
                    surr1 = ratio * advantages
                    surr2 = torch.clamp(ratio, 1 - self.eps, 1 + self.eps) * advantages
                    policy_loss = -torch.min(surr1, surr2).mean()
                    
                    # Critic loss
                    values_tensor = torch.FloatTensor(values)
                    returns = torch.FloatTensor([
                        sum(rewards[t:] * (self.gamma ** np.arange(len(rewards)-t))) 
                        for t in range(len(rewards))
                    ])
                    critic_loss = (returns - self.critic(states_tensor).squeeze()).pow(2).mean()
                    
                    batch_policy_loss += policy_loss
                    batch_critic_loss += critic_loss
                
                # Mise à jour
                avg_policy_loss = batch_policy_loss / self.batch_size
                self.policy_optimizer.zero_grad()
                avg_policy_loss.backward()
                # MODIFICATION: Gradient clipping pour stabilité
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                self.policy_optimizer.step()
                
                avg_critic_loss = batch_critic_loss / self.batch_size
                self.critic_optimizer.zero_grad()
                avg_critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                self.critic_optimizer.step()
            
            # Logging
            avg_reward = total_reward / self.batch_size
            avg_length = episode_lengths / self.batch_size
            
            if step % 10 == 0:
                print(f"Step {step:4d} | Policy Loss: {avg_policy_loss.item():.4f} | "
                      f"Critic Loss: {avg_critic_loss.item():.4f} | "
                      f"Avg Reward: {avg_reward:.2f} | Avg Length: {avg_length:.1f}")
                
    def test_agent(self, render=True, nb_episodes=5):
        """Teste l'agent entraîné avec affichage."""
        if render:
            self.env.enable_rendering()
        
        test_rewards = []
        for episode in range(nb_episodes):
            state = self.env.reset()
            done = False
            truncated = False
            total_reward = 0
            
            while not (done or truncated):
                action, _ = self.select_action(state)
                state, reward, done, truncated, info = self.env.step(action)
                total_reward += reward
            
            test_rewards.append(total_reward)
            print(f"Épisode test {episode + 1} | Reward: {total_reward}")
        
        print(f"\nMoyenne sur {nb_episodes} tests: {np.mean(test_rewards):.2f}")
        self.env.close()