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
    
class TDACAgent:
    """Agent utilisant l'algorithme REINFORCE pour l'apprentissage de la politique."""
    
    def __init__(self, env, state_dim, action_dim, hidden_sizes=[128, 128], lr=1e-3):
        self.env = env
        self.policy = MLP(state_dim, hidden_sizes, action_dim)
        self.critic = MLP(state_dim, hidden_sizes, 1)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr/100)
        self.gamma = 0.99  # Discount factor
        self.TDn = 1  # Nombre de pas pour le TD(n)
        self.batch_size = 5  # Nombre d'épisodes avant une mise à jour de la politique
        self.training_step = 100000
        #no baseline for now, we can add it later if needed 
    
    def select_action(self, state):
        """Sélectionne une action basée sur la politique actuelle."""
        state = torch.FloatTensor(state).unsqueeze(0)  # Ajouter une dimension batch
        logits = self.policy(state)
        action_probs = torch.softmax(logits, dim=-1)
        action_dist = torch.distributions.Categorical(action_probs)
        action = action_dist.sample()
        return action.item(), action_dist.log_prob(action)
    
    def compute_advantage(self, reward, state, next_state):
        """Calcule l'avantage à partir des récompenses d'un épisode."""
        state = torch.FloatTensor(state).unsqueeze(0)
        next_state = torch.FloatTensor(next_state).unsqueeze(0)
        return reward + self.gamma*self.critic(next_state)-self.critic(state)
    
    def train_agent(self):
        state = self.env.reset()
        episode_reward = 0
        episode_length = 0
        episode_rewards = []
        episodes_completed = 0
        
        for step in range(self.training_step):
            total_policy_loss = 0
            total_critic_loss = 0
            total_reward = 0
            episode_lengths = 0
            
            for _ in range(self.batch_size):
                action, log_prob = self.select_action(state)
                next_state, reward, done, truncated, info = self.env.step(action)
                advantage = self.compute_advantage(reward, state, next_state)
            
                surrogate_policy_loss = -log_prob * advantage.detach()
                total_policy_loss += surrogate_policy_loss
                total_critic_loss += advantage * advantage
                
                total_reward += reward
                episode_lengths += 1
                
                # Suivi des épisodes
                episode_reward += reward
                episode_length += 1

                if done or truncated:
                    episodes_completed += 1
                    episode_rewards.append(episode_reward)
                    if len(episode_rewards) > 10:
                        episode_rewards.pop(0)
                    
                    if episodes_completed % 100 == 0:
                        avg_reward_last_10 = sum(episode_rewards) / len(episode_rewards)
                        print(f"Episode {episodes_completed} | Reward: {episode_reward:.2f} | Length: {episode_length} | Avg(10): {avg_reward_last_10:.2f}")
                    
                    episode_reward = 0
                    episode_length = 0
                    state = self.env.reset()
                else:
                    state = next_state

            policy_loss = total_policy_loss / self.batch_size
            self.optimizer.zero_grad()
            policy_loss.backward()
            self.optimizer.step()

            critic_loss = total_critic_loss / self.batch_size
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            self.critic_optimizer.step()
            
            # Logging des losses tous les 1000 steps
            if step % 1000 == 0:
                print(f"Step {step} / {self.training_step} | Policy Loss: {policy_loss.item():.4f} | Critic Loss: {critic_loss.item():.4f}")
                    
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
