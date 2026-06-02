from env import Environment
from reinforce import ReinforceAgent
from TDAC import TDACAgent
from PPO import PPOAgent

if __name__ == "__main__":
    # Entraînement sans affichage
    env = Environment(render_mode=None)
    agent = PPOAgent(env, state_dim=env.state_dim, action_dim=env.action_dim)
    agent.train_agent()
    env.close()
    
    # Test avec affichage
    print("\n=== Test de l'agent entraîné ===")
    test_env = Environment(render_mode=None)  # On crée un nouvel env
    agent.env = test_env  # On le donne à l'agent
    agent.test_agent(render=True, nb_episodes=5)