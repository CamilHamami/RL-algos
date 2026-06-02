import gymnasium as gym
import numpy as np

def make_env(env_name="LunarLander-v2", render_mode=None):
    """
    Crée et retourne un environnement Gymnasium.
    
    Args:
        env_name: Nom de l'environnement ('CartPole-v1', 'LunarLander-v2', etc.)
        render_mode: 'human' pour afficher, None pour l'entraînement rapide
    """
    env = gym.make(env_name, render_mode=render_mode)
    return env

def get_env_info(env):
    """Retourne les dimensions de l'environnement."""
    state_dim = env.observation_space.shape[0]
    
    # Gestion des actions discrètes (DQN) vs continues
    if isinstance(env.action_space, gym.spaces.Discrete):
        action_dim = env.action_space.n
        is_continuous = False
    else:
        action_dim = env.action_space.shape[0]
        is_continuous = True
        
    return {
        "state_dim": state_dim,
        "action_dim": action_dim,
        "is_continuous": is_continuous
    }