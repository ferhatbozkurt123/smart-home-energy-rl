import gym
import numpy as np
import torch
import logging
from datetime import datetime, timedelta
import os
import matplotlib.pyplot as plt
from tqdm import tqdm

from env.energy_env import EnergyEnv
from agents.ddpg_agent import DDPGAgent
from data.data_manager import DataManager
from config import Config
from utils.utils import setup_logging, set_seed

def run_simulation(config: Config, model_path: str, num_days: int = 7):
    """
    Run a simulation with the trained model.
    
    Args:
        config: Configuration object
        model_path: Path to the trained model
        num_days: Number of days to simulate
    """
    # Setup logging
    setup_logging(config.LOG_DIR)
    logger = logging.getLogger(__name__)
    
    # Set random seed
    set_seed(42)
    
    # Initialize environment and agent
    env = EnergyEnv()
    agent = DDPGAgent(
        state_dim=config.OBSERVATION_SPACE_DIM,
        action_dim=config.ACTION_SPACE_DIM,
        hidden_dim=config.HIDDEN_DIM,
        num_layers=config.NUM_LAYERS
    )
    
    # Load trained model
    agent.load_model(model_path)
    
    # Initialize data manager
    data_manager = DataManager()
    
    # Simulation metrics
    hourly_consumption = np.zeros(24)
    hourly_costs = np.zeros(24)
    hourly_comfort_scores = np.zeros(24)
    hourly_efficiency_scores = np.zeros(24)
    
    # Run simulation
    total_steps = num_days * 24
    for step in tqdm(range(total_steps)):
        state = env.reset()
        done = False
        
        while not done:
            # Select action (without exploration noise)
            action = agent.select_action(state, add_noise=False)
            
            # Take step in environment
            next_state, reward, done, info = env.step(action)
            
            # Update metrics
            hour = step % 24
            hourly_consumption[hour] += info['total_consumption']
            hourly_costs[hour] += info['cost']
            hourly_comfort_scores[hour] += info['comfort_score']
            hourly_efficiency_scores[hour] += info['efficiency_score']
            
            # Collect data
            data_manager.collect_energy_data(
                datetime.now(),
                info['total_consumption'],
                env.appliance_states
            )
            data_manager.collect_weather_data(
                datetime.now(),
                env.weather_state
            )
            data_manager.collect_user_activity(
                datetime.now(),
                env.user_active
            )
            
            # Update state
            state = next_state
    
    # Calculate averages
    hourly_consumption /= num_days
    hourly_costs /= num_days
    hourly_comfort_scores /= num_days
    hourly_efficiency_scores /= num_days
    
    # Plot results
    plot_simulation_results(
        hourly_consumption,
        hourly_costs,
        hourly_comfort_scores,
        hourly_efficiency_scores,
        config.LOG_DIR
    )
    
    # Save data
    data_manager.save_data(os.path.join(config.DATA_DIR, 'simulation_results.xlsx'))
    
    # Log statistics
    logger.info("Simulation Statistics:")
    logger.info(f"Average Daily Consumption: {np.mean(hourly_consumption):.2f} W")
    logger.info(f"Average Daily Cost: {np.mean(hourly_costs):.2f}")
    logger.info(f"Average Daily Comfort: {np.mean(hourly_comfort_scores):.2f}")
    logger.info(f"Average Daily Efficiency: {np.mean(hourly_efficiency_scores):.2f}")

def plot_simulation_results(consumption, costs, comfort_scores, efficiency_scores, log_dir):
    """Plot simulation results."""
    plt.figure(figsize=(15, 10))
    
    # Plot hourly consumption
    plt.subplot(2, 2, 1)
    plt.bar(range(24), consumption)
    plt.title('Hourly Energy Consumption')
    plt.xlabel('Hour')
    plt.ylabel('Average Consumption (W)')
    
    # Plot hourly costs
    plt.subplot(2, 2, 2)
    plt.bar(range(24), costs)
    plt.title('Hourly Energy Costs')
    plt.xlabel('Hour')
    plt.ylabel('Average Cost')
    
    # Plot hourly comfort scores
    plt.subplot(2, 2, 3)
    plt.bar(range(24), comfort_scores)
    plt.title('Hourly Comfort Scores')
    plt.xlabel('Hour')
    plt.ylabel('Average Comfort Score')
    
    # Plot hourly efficiency scores
    plt.subplot(2, 2, 4)
    plt.bar(range(24), efficiency_scores)
    plt.title('Hourly Efficiency Scores')
    plt.xlabel('Hour')
    plt.ylabel('Average Efficiency Score')
    
    # Save plot
    plt.tight_layout()
    plt.savefig(os.path.join(log_dir, 'simulation_results.png'))
    plt.close()

def test_scenarios(config: Config, model_path: str):
    """
    Test the model under different scenarios.
    
    Args:
        config: Configuration object
        model_path: Path to the trained model
    """
    # Setup logging
    setup_logging(config.LOG_DIR)
    logger = logging.getLogger(__name__)
    
    # Set random seed
    set_seed(42)
    
    # Define scenarios
    scenarios = {
        'normal': {
            'temperature': 22,
            'humidity': 50,
            'solar_radiation': 500,
            'user_activity': 0.5
        },
        'hot_day': {
            'temperature': 32,
            'humidity': 70,
            'solar_radiation': 800,
            'user_activity': 0.7
        },
        'cold_day': {
            'temperature': 12,
            'humidity': 40,
            'solar_radiation': 200,
            'user_activity': 0.6
        },
        'vacation': {
            'temperature': 22,
            'humidity': 50,
            'solar_radiation': 500,
            'user_activity': 0.2
        }
    }
    
    # Test each scenario
    for scenario_name, params in scenarios.items():
        logger.info(f"\nTesting {scenario_name} scenario...")
        
        # Initialize environment with scenario parameters
        env = EnergyEnv()
        env.weather_state = {
            'temperature': params['temperature'],
            'humidity': params['humidity'],
            'solar_radiation': params['solar_radiation']
        }
        env.user_active = params['user_activity']
        
        # Initialize agent
        agent = DDPGAgent(
            state_dim=config.OBSERVATION_SPACE_DIM,
            action_dim=config.ACTION_SPACE_DIM,
            hidden_dim=config.HIDDEN_DIM,
            num_layers=config.NUM_LAYERS
        )
        agent.load_model(model_path)
        
        # Run simulation
        total_consumption = 0
        total_cost = 0
        total_comfort = 0
        total_efficiency = 0
        steps = 0
        
        state = env.reset()
        done = False
        
        while not done:
            action = agent.select_action(state, add_noise=False)
            next_state, reward, done, info = env.step(action)
            
            total_consumption += info['total_consumption']
            total_cost += info['cost']
            total_comfort += info['comfort_score']
            total_efficiency += info['efficiency_score']
            steps += 1
            
            state = next_state
        
        # Log results
        logger.info(f"Total Consumption: {total_consumption:.2f} W")
        logger.info(f"Total Cost: {total_cost:.2f}")
        logger.info(f"Average Comfort: {total_comfort/steps:.2f}")
        logger.info(f"Average Efficiency: {total_efficiency/steps:.2f}")

if __name__ == "__main__":
    # Load configuration
    config = Config()
    
    # Run simulation
    model_path = os.path.join(config.MODEL_DIR, "model_episode_1000.pt")
    run_simulation(config, model_path)
    
    # Test scenarios
    test_scenarios(config, model_path) 