import gymnasium as gym
from typing import Tuple, Any, Dict


class Environment:
    """Wrapper simple autour de l'environnement Gymnasium"""
    
    def __init__(self, env_name: str = "CartPole-v1", render_mode: str = None):
        """
        Initialise l'environnement.
        
        Args:
            env_name: Nom de l'environnement Gymnasium
            render_mode: 'human' pour afficher, None pour ne pas afficher, 'rgb_array' pour rendu array
        """
        self.env_name = env_name
        self.render_mode = render_mode
        self.env = gym.make(env_name, render_mode=render_mode)
        self.state_dim = self.env.observation_space.shape[0]
        self.action_dim = self.env.action_space.n
        
        print(f"Environnement: {env_name}")
        print(f"Dimension de l'état: {self.state_dim}")
        print(f"Nombre d'actions: {self.action_dim}")
        print(f"Mode d'affichage: {render_mode}")
    
    def reset(self):
        state, _ = self.env.reset()
        return state
    
    def step(self, action: int):
        """
        Exécute une action dans l'environnement.
        
        Args:
            action: L'action à exécuter
            
        Returns:
            next_state: Le nouvel état
            reward: La récompense
            done: True si l'épisode est terminé
            truncated: True si l'épisode est tronqué
            info: Informations supplémentaires
        """
        return self.env.step(action)
    
    def render(self):
        """Affiche l'environnement (si render_mode n'est pas None)"""
        return self.env.render()
    
    def enable_rendering(self):
        """
        Active l'affichage en recréant l'environnement avec render_mode='human'.
        Utile pour visualiser un agent entraîné.
        """
        self.env.close()
        self.render_mode = 'human'
        self.env = gym.make(self.env_name, render_mode='human')
        print("Affichage activé (render_mode='human')")
    
    def close(self):
        """Ferme l'environnement"""
        self.env.close()


# Test rapide avec affichage
if __name__ == "__main__":
    import time
    
    # Test sans affichage (entraînement)
    print("=== Test sans affichage ===")
    env = Environment(render_mode=None)
    state = env.reset()
    print(f"État initial: {state}")
    
    # Test d'un step
    next_state, reward, done, truncated, info = env.step(1)
    print(f"Action: 1, Reward: {reward}, Done: {done}")
    env.close()
    
    # Test avec affichage (visualisation)
    print("\n=== Test avec affichage ===")
    env = Environment(render_mode='human')
    state = env.reset()
    
    for i in range(100):
        action = env.env.action_space.sample()  # Action aléatoire
        next_state, reward, done, truncated, info = env.step(action)
        
        if done:
            print(f"Épisode terminé après {i+1} étapes")
            break
    
    env.close()
    print("Fermeture de l'environnement")