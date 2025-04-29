import gym
import numpy as np
import torch
import logging
from datetime import datetime
import os
import matplotlib.pyplot as plt
from tqdm import tqdm
from typing import List, Optional, Dict, Tuple
import json
import pandas as pd
from torch.utils.tensorboard import SummaryWriter

from env.energy_env import EnergyEnv
from agents.ddpg_agent import DDPGAgent
from utils.data_manager import DataManager
from config import Config
from utils.utils import setup_logging, set_seed
from utils.metrics import Metrics
from utils.tensorboard_logger import TensorBoardLogger
from utils.hyperparameter_tuning import HyperparameterTuner
from utils.curriculum_learning import CurriculumLearning
from utils.prioritized_replay_buffer import PrioritizedReplayBuffer

class EarlyStopping:
    """Early stopping to prevent overfitting."""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_reward = -np.inf
        self.early_stop = False
        
    def __call__(self, current_reward: float) -> bool:
        if current_reward > self.best_reward + self.min_delta:
            self.best_reward = current_reward
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop

class ModelCheckpoint:
    """Model checkpointing to save the best model."""
    
    def __init__(self, save_dir: str, monitor: str = 'reward', mode: str = 'max'):
        self.save_dir = save_dir
        self.monitor = monitor
        self.mode = mode
        self.best_value = -np.inf if mode == 'max' else np.inf
        self.best_episode = 0
        
    def __call__(self, agent: DDPGAgent, current_value: float, episode: int) -> None:
        if (self.mode == 'max' and current_value > self.best_value) or \
           (self.mode == 'min' and current_value < self.best_value):
            self.best_value = current_value
            self.best_episode = episode
            model_path = os.path.join(self.save_dir, 'best_model.pt')
            agent.save_models(model_path)
            logging.getLogger(__name__).info(
                f"New best model saved at episode {episode} with {self.monitor}: {current_value:.4f}"
            )

def run_episode(
    env: EnergyEnv,
    agent: DDPGAgent,
    is_training: bool = True
) -> Tuple[float, float, float, float]:
    """
    Run a single episode with improved training process.
    
    Args:
        env: The environment instance
        agent: The DDPG agent instance
        is_training: Whether to train the agent
        
    Returns:
        Tuple of (total_reward, total_cost, total_comfort, total_efficiency)
    """
    state = env.reset()
    done = False
    total_reward = 0
    total_cost = 0
    total_comfort = 0
    total_efficiency = 0
    steps = 0
    episode_history = []
    
    while not done:
        # Select action with exploration
        if is_training and steps < agent.config.WARMUP_STEPS:
            action = env.action_space.sample()  # Random actions during warmup
        else:
            action = agent.select_action(state, add_noise=is_training)
        
        # Take step in environment
        next_state, reward, done, info = env.step(action)
        
        # Store experience in replay buffer if training
        if is_training:
            agent.store_experience(state, action, reward, next_state, done)
            
            # Train only after warmup and at specified frequency
            if steps >= agent.config.WARMUP_STEPS and steps % agent.config.UPDATE_EVERY == 0:
                agent.train()
        
        # Update metrics
        total_reward += reward
        total_cost += info['cost']
        total_comfort += info['comfort']
        total_efficiency += info['efficiency']
        
        # Store episode history
        episode_history.append({
            'state': state,
            'action': action,
            'reward': reward,
            'next_state': next_state,
            'done': done,
            'info': info
        })
        
        # Update state
        state = next_state
        steps += 1
    
    # Calculate averages
    avg_cost = total_cost / steps
    avg_comfort = total_comfort / steps
    avg_efficiency = total_efficiency / steps
    
    # Analyze episode performance
    if is_training:
        analyze_episode_performance(episode_history, agent)
    
    return total_reward, avg_cost, avg_comfort, avg_efficiency

def analyze_episode_performance(episode_history: List[Dict], agent: DDPGAgent) -> None:
    """
    Analyze episode performance and update agent parameters if needed.
    
    Args:
        episode_history: List of episode transitions
        agent: DDPG agent instance
    """
    # Calculate average reward
    avg_reward = np.mean([t['reward'] for t in episode_history])
    
    # Calculate action statistics
    actions = np.array([t['action'] for t in episode_history])
    action_mean = np.mean(actions, axis=0)
    action_std = np.std(actions, axis=0)
    
    # Update noise parameters based on performance
    if avg_reward < 0:
        agent.config.NOISE_STD *= 1.1  # Increase exploration
    else:
        agent.config.NOISE_STD *= 0.99  # Decrease exploration
    
    # Log performance metrics
    logging.getLogger(__name__).info(
        f"Episode analysis - Avg reward: {avg_reward:.2f}, "
        f"Action mean: {action_mean}, Action std: {action_std}"
    )

def train(
    config: Config,
    logger: Optional[logging.Logger] = None
) -> Tuple[List[float], List[float]]:
    """
    Train the DDPG agent with advanced training process.
    
    Args:
        config: Configuration object
        logger: Optional logger instance
        
    Returns:
        Tuple of (training_rewards, validation_rewards)
    """
    logger = logger or logging.getLogger(__name__)
    
    # Initialize metrics and loggers
    training_rewards = []
    validation_rewards = []
    writer = SummaryWriter(config.LOG_DIR)
    
    # Initialize environment and agent
    env = EnergyEnv(config)
    agent = DDPGAgent(
        state_dim=env.observation_space.shape[0],
        action_dim=env.action_space.shape[0],
        hidden_dim=config.HIDDEN_DIM,
        config=config
    )
    
    # Initialize data manager
    data_manager = DataManager(config, logger)
    
    # Training loop
    best_reward = -np.inf
    for episode in tqdm(range(config.MAX_EPISODES), desc="Training"):
        # Run training episode
        reward, cost, comfort, efficiency = run_episode(env, agent, is_training=True)
        training_rewards.append(reward)
        
        # Log metrics
        writer.add_scalar('Training/Reward', reward, episode)
        writer.add_scalar('Training/Cost', cost, episode)
        writer.add_scalar('Training/Comfort', comfort, episode)
        writer.add_scalar('Training/Efficiency', efficiency, episode)
        
        # Save best model
        if reward > best_reward:
            best_reward = reward
            agent.save_models(os.path.join(config.MODEL_DIR, 'best_model.pt'))
            logger.info(f"New best model saved at episode {episode} with reward: {reward:.4f}")
        
        # Run validation episode every N episodes
        if episode % config.VALIDATION_INTERVAL == 0:
            val_reward, val_cost, val_comfort, val_efficiency = run_episode(env, agent, is_training=False)
            validation_rewards.append(val_reward)
            
            # Log validation metrics
            writer.add_scalar('Validation/Reward', val_reward, episode)
            writer.add_scalar('Validation/Cost', val_cost, episode)
            writer.add_scalar('Validation/Comfort', val_comfort, episode)
            writer.add_scalar('Validation/Efficiency', val_efficiency, episode)
            
            logger.info(
                f"Episode {episode} - Training Reward: {reward:.4f}, "
                f"Validation Reward: {val_reward:.4f}"
            )
        
        # Save training data
        data_manager.save_training_data(episode, reward, cost, comfort, efficiency)
    
    # Close writer
    writer.close()
    
    return training_rewards, validation_rewards

def plot_training_results(rewards, costs, comfort_scores, efficiency_scores, log_dir):
    """Plot training metrics."""
    plt.figure(figsize=(15, 10))
    
    # Plot rewards
    plt.subplot(2, 2, 1)
    plt.plot(rewards)
    plt.title('Episode Rewards')
    plt.xlabel('Episode')
    plt.ylabel('Average Reward')
    
    # Plot costs
    plt.subplot(2, 2, 2)
    plt.plot(costs)
    plt.title('Episode Costs')
    plt.xlabel('Episode')
    plt.ylabel('Average Cost')
    
    # Plot comfort scores
    plt.subplot(2, 2, 3)
    plt.plot(comfort_scores)
    plt.title('Episode Comfort Scores')
    plt.xlabel('Episode')
    plt.ylabel('Average Comfort Score')
    
    # Plot efficiency scores
    plt.subplot(2, 2, 4)
    plt.plot(efficiency_scores)
    plt.title('Episode Efficiency Scores')
    plt.xlabel('Episode')
    plt.ylabel('Average Efficiency Score')
    
    # Save plot
    plt.tight_layout()
    plt.savefig(os.path.join(log_dir, 'training_results.png'))
    plt.close()

def evaluate(config: Config, model_path: str, num_episodes: int = 10) -> None:
    """
    Evaluate the trained model.
    
    Args:
        config: Configuration object
        model_path: Path to the trained model
        num_episodes: Number of evaluation episodes
    """
    # Setup logging
    setup_logging(config.LOG_DIR)
    logger = logging.getLogger(__name__)
    
    # Initialize environment and agent
    env = EnergyEnv(config)
    agent = DDPGAgent(
        state_dim=config.OBSERVATION_SPACE_DIM,
        action_dim=config.ACTION_SPACE_DIM,
        hidden_dim=config.HIDDEN_DIM,
        actor_lr=config.ACTOR_LR,
        critic_lr=config.CRITIC_LR,
        gamma=config.GAMMA,
        tau=config.TAU,
        buffer_size=config.BUFFER_SIZE,
        batch_size=config.BATCH_SIZE
    )
    
    # Load trained model
    agent.load_models(model_path)
    
    # Evaluation metrics
    episode_rewards = []
    episode_costs = []
    episode_comfort_scores = []
    episode_efficiency_scores = []
    
    # Evaluation loop
    for episode in tqdm(range(num_episodes)):
        state = env.reset()
        episode_reward = 0
        episode_cost = 0
        episode_comfort = 0
        episode_efficiency = 0
        done = False
        
        while not done:
            # Select action (without exploration noise)
            action = agent.select_action(state, add_noise=False)
            
            # Take step in environment
            next_state, reward, done, info = env.step(action)
            
            # Update metrics
            episode_reward += reward
            episode_cost += info['cost']
            episode_comfort += info['comfort']
            episode_efficiency += info['efficiency']
            
            # Update state
            state = next_state
        
        # Calculate average metrics
        steps = env.current_step
        episode_rewards.append(episode_reward / steps)
        episode_costs.append(episode_cost / steps)
        episode_comfort_scores.append(episode_comfort / steps)
        episode_efficiency_scores.append(episode_efficiency / steps)
        
        # Log results
        logger.info(f"Evaluation Episode {episode + 1}/{num_episodes}")
        logger.info(f"Average Reward: {episode_rewards[-1]:.2f}")
        logger.info(f"Average Cost: {episode_costs[-1]:.2f}")
        logger.info(f"Average Comfort: {episode_comfort_scores[-1]:.2f}")
        logger.info(f"Average Efficiency: {episode_efficiency_scores[-1]:.2f}")
    
    # Plot evaluation results
    plot_evaluation_results(
        episode_rewards,
        episode_costs,
        episode_comfort_scores,
        episode_efficiency_scores,
        config.LOG_DIR
    )

def plot_evaluation_results(rewards, costs, comfort_scores, efficiency_scores, log_dir):
    """Plot evaluation metrics."""
    plt.figure(figsize=(15, 10))
    
    # Plot rewards
    plt.subplot(2, 2, 1)
    plt.bar(range(len(rewards)), rewards)
    plt.title('Evaluation Rewards')
    plt.xlabel('Episode')
    plt.ylabel('Average Reward')
    
    # Plot costs
    plt.subplot(2, 2, 2)
    plt.bar(range(len(costs)), costs)
    plt.title('Evaluation Costs')
    plt.xlabel('Episode')
    plt.ylabel('Average Cost')
    
    # Plot comfort scores
    plt.subplot(2, 2, 3)
    plt.bar(range(len(comfort_scores)), comfort_scores)
    plt.title('Evaluation Comfort Scores')
    plt.xlabel('Episode')
    plt.ylabel('Average Comfort Score')
    
    # Plot efficiency scores
    plt.subplot(2, 2, 4)
    plt.bar(range(len(efficiency_scores)), efficiency_scores)
    plt.title('Evaluation Efficiency Scores')
    plt.xlabel('Episode')
    plt.ylabel('Average Efficiency Score')
    
    # Save plot
    plt.tight_layout()
    plt.savefig(os.path.join(log_dir, 'evaluation_results.png'))
    plt.close()

def main():
    """Main function."""
    # Load configuration
    config = Config()
    
    # Setup logging
    logger = setup_logging(config.LOG_DIR)
    
    # Get user input for mode
    mode = input("Choose mode (train/tune): ").lower()
    
    if mode == 'train':
        logger.info("Starting training...")
        training_rewards, validation_rewards = train(config, logger)
        logger.info("Training completed")
        
    elif mode == 'tune':
        from utils.hyperparameter_tuning import tune_hyperparameters
        logger.info("Starting hyperparameter tuning...")
        best_params = tune_hyperparameters(config, logger)
        logger.info(f"Best parameters found: {best_params}")
        
    else:
        logger.error("Invalid mode selected")

if __name__ == '__main__':
    main() 