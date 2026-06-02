import torch
import torch.nn as nn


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
    
class ReinforceAgent:
    """Agent utilisant l'algorithme REINFORCE pour l'apprentissage de la politique."""
    
    def __init__(self, env, state_dim, action_dim, hidden_sizes=[128, 128], lr=1e-3):
        self.env = env
        self.policy = MLP(state_dim, hidden_sizes, action_dim)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.gamma = 0.99  # Discount factor
        self.TDn = 1  # Nombre de pas pour le TD(n)
        self.batch_size = 5  # Nombre d'épisodes avant une mise à jour de la politique
        self.training_step = 1000
        #no baseline for now, we can add it later if needed 
    
    def select_action(self, state):
        """Sélectionne une action basée sur la politique actuelle."""
        state = torch.FloatTensor(state).unsqueeze(0)  # Ajouter une dimension batch
        logits = self.policy(state)
        action_probs = torch.softmax(logits, dim=-1)
        action_dist = torch.distributions.Categorical(action_probs)
        action = action_dist.sample()
        return action.item(), action_dist.log_prob(action)
    
    def sample_episode(self):
        """Échantillonne un épisode complet en suivant la politique actuelle."""
        states, actions, rewards, log_probs = [], [], [], []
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
                
            state = next_state
      
        return states, actions, rewards, log_probs
    
    def compute_advantage(self, rewards):
        """Calcule l'avantage à partir des récompenses d'un épisode."""
        discounted_rewards = []
        cumulative_reward = 0
        for reward in reversed(rewards):
            cumulative_reward = reward + self.gamma * cumulative_reward
            discounted_rewards.insert(0, cumulative_reward)
        
        discounted_rewards = torch.FloatTensor(discounted_rewards)
        return discounted_rewards
    
    def train_agent(self):
        for step in range(self.training_step):
            total_loss = 0
            total_reward = 0
            episode_lengths = 0
            
            for _ in range(self.batch_size):
                states, actions, rewards, log_probs = self.sample_episode()
                advantage = self.compute_advantage(rewards)
            
                surrogate_loss = -torch.stack(log_probs) * advantage
                total_loss += surrogate_loss.sum()
                
                total_reward += sum(rewards)
                episode_lengths += len(rewards)

            loss = total_loss / self.batch_size
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # Logging
            avg_reward = total_reward / self.batch_size
            avg_length = episode_lengths / self.batch_size
            
            if step % 10 == 0:  # Tous les 10 épisodes
                print(f"Step {step:4d} | Loss: {loss.item():.4f} | "
                    f"Avg Reward: {avg_reward:.2f} | Avg Length: {avg_length:.1f}")
                
    def test_agent(self, render=True, nb_episodes=3):
        """Teste l'agent entraîné avec affichage."""
        if render:
            self.env.enable_rendering()
        
        for episode in range(nb_episodes):
            state = self.env.reset()
            done = False
            truncated = False
            total_reward = 0
            
            while not (done or truncated):
                action, _ = self.select_action(state)  # Pas besoin du log_prob ici
                state, reward, done, truncated, info = self.env.step(action)
                total_reward += reward
            
            print(f"Épisode test {episode + 1} | Reward: {total_reward}")
        
        self.env.close()
