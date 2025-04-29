import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import torch

from env.energy_env import EnergyEnv
from agents.ddpg_agent import DDPGAgent
from config import Config
from utils.utils import setup_logging

def analyze_model_performance(config: Config, model_path: str):
    """
    Analyze the trained model's performance in detail.
    
    Args:
        config: Configuration object
        model_path: Path to the trained model
    """
    # Setup logging
    setup_logging(config.LOG_DIR)
    
    # Load training data
    training_data = pd.read_csv('data/training_data.csv')
    
    # Plot training metrics
    plot_training_metrics(training_data, config.LOG_DIR)
    
    # Analyze energy consumption patterns
    analyze_energy_patterns(training_data, config.LOG_DIR)
    
    # Analyze cost efficiency
    analyze_cost_efficiency(training_data, config.LOG_DIR)
    
    # Analyze comfort vs efficiency trade-off
    analyze_comfort_efficiency_tradeoff(training_data, config.LOG_DIR)
    
    # Save analysis results
    save_analysis_results(training_data, config.LOG_DIR)

def plot_training_metrics(data: pd.DataFrame, log_dir: str):
    """Plot training metrics over episodes."""
    plt.figure(figsize=(15, 10))
    
    # Plot reward
    plt.subplot(2, 2, 1)
    plt.plot(data['episode'], data['reward'], label='Training Reward')
    plt.title('Training Reward over Episodes')
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.legend()
    
    # Plot cost
    plt.subplot(2, 2, 2)
    plt.plot(data['episode'], data['cost'], label='Energy Cost')
    plt.title('Energy Cost over Episodes')
    plt.xlabel('Episode')
    plt.ylabel('Cost')
    plt.legend()
    
    # Plot comfort
    plt.subplot(2, 2, 3)
    plt.plot(data['episode'], data['comfort'], label='Comfort Score')
    plt.title('Comfort Score over Episodes')
    plt.xlabel('Episode')
    plt.ylabel('Comfort Score')
    plt.legend()
    
    # Plot efficiency
    plt.subplot(2, 2, 4)
    plt.plot(data['episode'], data['efficiency'], label='Energy Efficiency')
    plt.title('Energy Efficiency over Episodes')
    plt.xlabel('Episode')
    plt.ylabel('Efficiency Score')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(log_dir, 'training_metrics.png'))
    plt.close()

def analyze_energy_patterns(data: pd.DataFrame, log_dir: str):
    """Analyze energy consumption patterns."""
    # Calculate moving averages
    window_size = 50
    data['reward_ma'] = data['reward'].rolling(window=window_size).mean()
    data['cost_ma'] = data['cost'].rolling(window=window_size).mean()
    
    # Plot moving averages
    plt.figure(figsize=(12, 6))
    plt.plot(data['episode'], data['reward_ma'], label='Reward (MA)')
    plt.plot(data['episode'], data['cost_ma'], label='Cost (MA)')
    plt.title('Moving Averages of Reward and Cost')
    plt.xlabel('Episode')
    plt.ylabel('Value')
    plt.legend()
    plt.savefig(os.path.join(log_dir, 'energy_patterns.png'))
    plt.close()

def analyze_cost_efficiency(data: pd.DataFrame, log_dir: str):
    """Analyze cost efficiency of the model."""
    # Calculate efficiency metrics
    cost_efficiency = data['reward'] / data['cost']
    
    # Plot cost efficiency
    plt.figure(figsize=(10, 6))
    plt.plot(data['episode'], cost_efficiency)
    plt.title('Cost Efficiency over Episodes')
    plt.xlabel('Episode')
    plt.ylabel('Reward/Cost Ratio')
    plt.savefig(os.path.join(log_dir, 'cost_efficiency.png'))
    plt.close()

def analyze_comfort_efficiency_tradeoff(data: pd.DataFrame, log_dir: str):
    """Analyze the trade-off between comfort and efficiency."""
    plt.figure(figsize=(10, 6))
    plt.scatter(data['comfort'], data['efficiency'], alpha=0.5)
    plt.title('Comfort vs Efficiency Trade-off')
    plt.xlabel('Comfort Score')
    plt.ylabel('Efficiency Score')
    
    # Add trend line
    z = np.polyfit(data['comfort'], data['efficiency'], 1)
    p = np.poly1d(z)
    plt.plot(data['comfort'], p(data['comfort']), "r--", alpha=0.8)
    
    plt.savefig(os.path.join(log_dir, 'comfort_efficiency_tradeoff.png'))
    plt.close()

def save_analysis_results(data: pd.DataFrame, log_dir: str):
    """Save statistical analysis results."""
    # Calculate summary statistics
    stats = {
        'reward': {
            'mean': data['reward'].mean(),
            'std': data['reward'].std(),
            'min': data['reward'].min(),
            'max': data['reward'].max()
        },
        'cost': {
            'mean': data['cost'].mean(),
            'std': data['cost'].std(),
            'min': data['cost'].min(),
            'max': data['cost'].max()
        },
        'comfort': {
            'mean': data['comfort'].mean(),
            'std': data['comfort'].std(),
            'min': data['comfort'].min(),
            'max': data['comfort'].max()
        },
        'efficiency': {
            'mean': data['efficiency'].mean(),
            'std': data['efficiency'].std(),
            'min': data['efficiency'].min(),
            'max': data['efficiency'].max()
        }
    }
    
    # Save statistics to file
    with open(os.path.join(log_dir, 'analysis_results.txt'), 'w') as f:
        f.write('Model Performance Analysis Results\n')
        f.write('=================================\n\n')
        
        for metric, values in stats.items():
            f.write(f'{metric.capitalize()} Statistics:\n')
            f.write(f'  Mean: {values["mean"]:.4f}\n')
            f.write(f'  Std:  {values["std"]:.4f}\n')
            f.write(f'  Min:  {values["min"]:.4f}\n')
            f.write(f'  Max:  {values["max"]:.4f}\n\n')

if __name__ == "__main__":
    # Load configuration
    config = Config()
    
    # Run analysis
    model_path = os.path.join(config.MODEL_DIR, "best_model.pt")
    analyze_model_performance(config, model_path) 