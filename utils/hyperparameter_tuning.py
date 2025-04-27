import numpy as np
import logging
from typing import Dict, List, Tuple
import itertools
from config import Config
from agents.ddpg_agent import DDPGAgent
from env.energy_env import EnergyEnv

class HyperparameterTuner:
    """Class for hyperparameter tuning using grid search."""
    
    def __init__(self, config: Config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Define search space
        self.search_space = {
            'actor_lr': [1e-4, 1e-3, 1e-2],
            'critic_lr': [1e-3, 1e-2, 1e-1],
            'gamma': [0.9, 0.95, 0.99],
            'tau': [0.001, 0.005, 0.01],
            'hidden_dim': [128, 256, 512]
        }
    
    def generate_combinations(self) -> List[Dict]:
        """Generate all combinations of hyperparameters."""
        keys = self.search_space.keys()
        values = self.search_space.values()
        combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]
        return combinations
    
    def train_and_evaluate(
        self,
        env: EnergyEnv,
        agent: DDPGAgent,
        num_episodes: int = 100
    ) -> float:
        """Train and evaluate an agent with given hyperparameters."""
        rewards = []
        
        for episode in range(num_episodes):
            state = env.reset()
            episode_reward = 0
            
            for _ in range(self.config.MAX_STEPS):
                action = agent.select_action(state)
                next_state, reward, done, _ = env.step(action)
                
                agent.store_experience(state, action, reward, next_state, done)
                if len(agent.replay_buffer) > self.config.BATCH_SIZE:
                    agent.train()
                
                episode_reward += reward
                state = next_state
                
                if done:
                    break
            
            rewards.append(episode_reward)
        
        return np.mean(rewards)
    
    def run_tuning(self, num_episodes: int = 100) -> Tuple[Dict, float]:
        """Run hyperparameter tuning."""
        best_params = None
        best_reward = float('-inf')
        
        combinations = self.generate_combinations()
        self.logger.info(f"Starting hyperparameter tuning with {len(combinations)} combinations")
        
        for i, params in enumerate(combinations):
            self.logger.info(f"Testing combination {i + 1}/{len(combinations)}")
            self.logger.info(f"Parameters: {params}")
            
            # Initialize environment and agent with current parameters
            env = EnergyEnv(self.config)
            agent = DDPGAgent(
                state_dim=self.config.OBSERVATION_SPACE_DIM,
                action_dim=self.config.ACTION_SPACE_DIM,
                hidden_dim=params['hidden_dim'],
                actor_lr=params['actor_lr'],
                critic_lr=params['critic_lr'],
                gamma=params['gamma'],
                tau=params['tau'],
                buffer_size=self.config.BUFFER_SIZE,
                batch_size=self.config.BATCH_SIZE
            )
            
            # Train and evaluate
            avg_reward = self.train_and_evaluate(env, agent, num_episodes)
            
            self.logger.info(f"Average reward: {avg_reward:.2f}")
            
            if avg_reward > best_reward:
                best_reward = avg_reward
                best_params = params
                self.logger.info(f"New best parameters found with reward: {best_reward:.2f}")
        
        self.logger.info(f"Best parameters: {best_params}")
        self.logger.info(f"Best reward: {best_reward:.2f}")
        
        return best_params, best_reward
    
    def _evaluate(self, agent: DDPGAgent, env: EnergyEnv, num_episodes: int = 10) -> float:
        """Evaluate agent."""
        rewards = []
        
        for _ in range(num_episodes):
            state = env.reset()
            episode_reward = 0
            done = False
            
            while not done:
                action = agent.select_action(state, add_noise=False)
                next_state, reward, done, _ = env.step(action)
                episode_reward += reward
                state = next_state
            
            rewards.append(episode_reward)
        
        return np.mean(rewards) 