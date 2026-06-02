import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import time

from dqn.env import make_env, get_env_info
from dqn.dqn import DQNAgent
from reinforceagent import ReinforceAgent

def train_dqn(env_name="LunarLander-v2", num_episodes=500, render_every=50):
    """
    Boucle d'entraînement DQN complète.
    
    Args:
        env_name: Environnement Gymnasium
        num_episodes: Nombre d'épisodes d'entraînement
        render_every: Fréquence d'affichage (tous les N épisodes)
    """
    # Créer l'environnement
    env = make_env(env_name)
    env_info = get_env_info(env)
    
    print(f"Environnement : {env_name}")
    print(f"State dim : {env_info['state_dim']}, Action dim : {env_info['action_dim']}")
    print(f"Device : {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print("-" * 50)
    
    # Initialiser l'agent
    agent = DQNAgent(env_info['state_dim'], env_info['action_dim'])
    
    # Métriques
    episode_rewards = []
    episode_losses = []
    reward_window = deque(maxlen=100)  # Pour la moyenne glissante
    
    for episode in range(1, num_episodes + 1):
        state, _ = env.reset()
        episode_reward = 0
        episode_loss = []
        
        while True:
            # Sélectionner une action
            action = agent.select_action(state)
            
            # Exécuter l'action
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # Stocker la transition
            agent.buffer.push(state, action, reward, next_state, done)
            
            # Apprentissage
            if agent.steps_done > agent.config["warmup_steps"]:
                loss = agent.train_step()
                if loss is not None:
                    episode_loss.append(loss)
            
            state = next_state
            episode_reward += reward
            agent.steps_done += 1
            
            if done:
                break
        
        # Mise à jour du réseau cible
        if episode % agent.config["target_update"] == 0:
            agent.update_target()
        
        # Logging
        episode_rewards.append(episode_reward)
        reward_window.append(episode_reward)
        avg_loss = np.mean(episode_loss) if episode_loss else 0
        episode_losses.append(avg_loss)
        
        avg_reward = np.mean(reward_window)
        
        if episode % 20 == 0 or episode == 1:
            print(f"Episode {episode:4d} | "
                  f"Reward: {episode_reward:6.1f} | "
                  f"Avg (100): {avg_reward:6.1f} | "
                  f"Loss: {avg_loss:.4f} | "
                  f"Epsilon: {agent.config['epsilon_end'] + (agent.config['epsilon_start'] - agent.config['epsilon_end']) * np.exp(-agent.steps_done / agent.config['epsilon_decay']):.3f} | "
                  f"Buffer: {len(agent.buffer)}")
        
        # Critère d'arrêt (résolu)
        if avg_reward >= 195 and len(reward_window) == 100:
            print(f"\nEnvironnement résolu en {episode} épisodes !")
            break
    
    # Sauvegarder le modèle
    agent.save(f"dqn_{env_name}.pth")
    
    # Plot des résultats
    plot_results(episode_rewards, env_name)
    
    env.close()
    return agent, episode_rewards


def plot_results(rewards, env_name):
    """Affiche la courbe d'apprentissage."""
    plt.figure(figsize=(10, 5))
    plt.plot(rewards, alpha=0.3, color='blue', label='Récompense par épisode')
    
    # Moyenne glissante
    if len(rewards) >= 20:
        moving_avg = np.convolve(rewards, np.ones(20)/20, mode='valid')
        plt.plot(range(19, len(rewards)), moving_avg, color='red', linewidth=2, label='Moyenne glissante (20)')
    
    plt.xlabel('Épisode')
    plt.ylabel('Récompense')
    plt.title(f'DQN sur {env_name}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f'dqn_{env_name}_learning_curve.png', dpi=150)
    plt.show()

def demo_agent(env_name, agent, num_episodes=3):
    """
    Joue quelques épisodes avec l'agent entraîné en mode rendu visuel.
    """
    print("\n" + "=" * 50)
    print("DÉMONSTRATION DE L'AGENT ENTRAÎNÉ")
    print("=" * 50)
    
    env = make_env(env_name, render_mode="human")
    
    for ep in range(1, num_episodes + 1):
        state, _ = env.reset()
        total_reward = 0
        done = False
        step = 0
        
        while not done:
            action = agent.select_action(state, eval_mode=True)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward
            step += 1
            time.sleep(0.02)
        
        print(f"Épisode {ep} : {total_reward:6.1f} points en {step} étapes")
    
    env.close()

if __name__ == "__main__":
    import torch
    
    # Tu peux changer l'environnement ici :
    # "CartPole-v1" -> simple, test rapide
    # "LunarLander-v2" -> plus complexe, pour ta thèse
    # "highway-v0" -> après avoir installé highway-env
    
    ENV_NAME = "LunarLander-v3"
    
    agent, rewards = train_reinforce(ENV_NAME, num_episodes=500)

    demo_agent(ENV_NAME, agent, num_episodes=3)