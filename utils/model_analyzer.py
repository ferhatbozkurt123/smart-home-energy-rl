import os
import json
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict
from config import Config
from env.energy_env import EnergyEnv
from agents.ddpg_agent import DDPGAgent

class ModelAnalyzer:
    """Analyze the best model's performance and device schedules."""
    
    def __init__(self, config: Config, model_path: str):
        self.config = config
        self.model_path = model_path
        self.env = EnergyEnv(config)
        self.agent = DDPGAgent(
            state_dim=config.OBSERVATION_SPACE_DIM,
            action_dim=config.ACTION_SPACE_DIM,
            hidden_dim=config.HIDDEN_DIM,
            config=config
        )
        self.agent.load_models(model_path)
        
    def analyze_performance(self, num_episodes: int = 5) -> Dict:
        """
        Analyze model performance over multiple episodes.
        
        Args:
            num_episodes: Number of episodes to analyze
            
        Returns:
            Dict containing analysis results
        """
        results = {
            'episodes': [],
            'device_schedules': {appliance: [] for appliance in self.config.APPLIANCES},
            'environment_states': [],
            'tariff_periods': [],
            'performance_metrics': []
        }
        
        for episode in range(num_episodes):
            state = self.env.reset()
            done = False
            episode_data = {
                'steps': [],
                'rewards': [],
                'costs': [],
                'comfort_scores': [],
                'efficiency_scores': []
            }
            
            while not done:
                # Get action from agent
                action = self.agent.select_action(state, add_noise=False)
                
                # Take step in environment
                next_state, reward, done, info = self.env.step(action)
                
                # Record step data
                step_data = {
                    'hour': self.env.current_step % 24,
                    'device_states': self.env.appliance_states.copy(),
                    'weather': self.env.weather_state.copy(),
                    'user_activity': self.env.user_activity,
                    'tariff_info': self.env._get_current_tariff_info(),
                    'reward': reward,
                    'cost': info['cost'],
                    'comfort': info['comfort'],
                    'efficiency': info['efficiency']
                }
                
                episode_data['steps'].append(step_data)
                episode_data['rewards'].append(reward)
                episode_data['costs'].append(info['cost'])
                episode_data['comfort_scores'].append(info['comfort'])
                episode_data['efficiency_scores'].append(info['efficiency'])
                
                # Update state
                state = next_state
            
            # Process episode data
            self._process_episode_data(episode_data, results)
            results['episodes'].append(episode_data)
        
        return results
    
    def _process_episode_data(self, episode_data: Dict, results: Dict) -> None:
        """Process data from a single episode."""
        # Analyze device schedules
        for appliance in self.config.APPLIANCES:
            usage_hours = []
            for step in episode_data['steps']:
                if step['device_states'][appliance] > 0.5:  # Device is active
                    usage_hours.append(step['hour'])
            results['device_schedules'][appliance].append(usage_hours)
        
        # Analyze environment states
        env_states = []
        for step in episode_data['steps']:
            env_states.append({
                'hour': step['hour'],
                'weather': step['weather'],
                'user_activity': step['user_activity'],
                'tariff': step['tariff_info']['current_tariff']
            })
        results['environment_states'].append(env_states)
        
        # Calculate performance metrics
        avg_reward = np.mean(episode_data['rewards'])
        avg_cost = np.mean(episode_data['costs'])
        avg_comfort = np.mean(episode_data['comfort_scores'])
        avg_efficiency = np.mean(episode_data['efficiency_scores'])
        
        results['performance_metrics'].append({
            'avg_reward': avg_reward,
            'avg_cost': avg_cost,
            'avg_comfort': avg_comfort,
            'avg_efficiency': avg_efficiency
        })
    
    def plot_analysis(self, results: Dict, save_dir: str) -> None:
        """Plot analysis results."""
        # Create plots directory
        os.makedirs(save_dir, exist_ok=True)
        
        # Plot device schedules
        plt.figure(figsize=(15, 10))
        for i, (appliance, schedules) in enumerate(results['device_schedules'].items()):
            plt.subplot(len(results['device_schedules']), 1, i+1)
            for episode_schedule in schedules:
                plt.scatter(episode_schedule, [1]*len(episode_schedule), alpha=0.3)
            plt.title(f'{appliance} Usage Schedule')
            plt.xlabel('Hour of Day')
            plt.ylabel('Active')
            plt.ylim(0, 2)
            plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'device_schedules.png'))
        plt.close()
        
        # Plot environment states
        plt.figure(figsize=(15, 10))
        for i, episode_states in enumerate(results['environment_states']):
            hours = [state['hour'] for state in episode_states]
            temperatures = [state['weather']['temperature'] for state in episode_states]
            activities = [state['user_activity'] for state in episode_states]
            
            plt.subplot(3, 1, 1)
            plt.plot(hours, temperatures, label=f'Episode {i+1}')
            plt.title('Temperature Over Time')
            plt.xlabel('Hour')
            plt.ylabel('Temperature (°C)')
            
            plt.subplot(3, 1, 2)
            plt.plot(hours, activities, label=f'Episode {i+1}')
            plt.title('User Activity Over Time')
            plt.xlabel('Hour')
            plt.ylabel('Activity Level')
            
            plt.subplot(3, 1, 3)
            tariffs = [state['tariff'] for state in episode_states]
            plt.plot(hours, tariffs, label=f'Episode {i+1}')
            plt.title('Tariff Periods')
            plt.xlabel('Hour')
            plt.ylabel('Tariff')
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'environment_states.png'))
        plt.close()
        
        # Plot performance metrics
        metrics = results['performance_metrics']
        plt.figure(figsize=(15, 10))
        
        plt.subplot(2, 2, 1)
        plt.plot([m['avg_reward'] for m in metrics])
        plt.title('Average Reward per Episode')
        plt.xlabel('Episode')
        plt.ylabel('Reward')
        
        plt.subplot(2, 2, 2)
        plt.plot([m['avg_cost'] for m in metrics])
        plt.title('Average Cost per Episode')
        plt.xlabel('Episode')
        plt.ylabel('Cost')
        
        plt.subplot(2, 2, 3)
        plt.plot([m['avg_comfort'] for m in metrics])
        plt.title('Average Comfort per Episode')
        plt.xlabel('Episode')
        plt.ylabel('Comfort Score')
        
        plt.subplot(2, 2, 4)
        plt.plot([m['avg_efficiency'] for m in metrics])
        plt.title('Average Efficiency per Episode')
        plt.xlabel('Episode')
        plt.ylabel('Efficiency Score')
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'performance_metrics.png'))
        plt.close()
    
    def save_analysis(self, results: Dict, save_dir: str) -> None:
        """Save analysis results to files."""
        os.makedirs(save_dir, exist_ok=True)
        
        # Save device schedules
        device_schedules = {}
        for appliance, schedules in results['device_schedules'].items():
            device_schedules[appliance] = schedules
        
        with open(os.path.join(save_dir, 'device_schedules.json'), 'w') as f:
            json.dump(device_schedules, f, indent=4)
        
        # Save environment states
        with open(os.path.join(save_dir, 'environment_states.json'), 'w') as f:
            json.dump(results['environment_states'], f, indent=4)
        
        # Save performance metrics
        with open(os.path.join(save_dir, 'performance_metrics.json'), 'w') as f:
            json.dump(results['performance_metrics'], f, indent=4)
        
        # Save summary
        summary = {
            'num_episodes': len(results['episodes']),
            'avg_reward': np.mean([m['avg_reward'] for m in results['performance_metrics']]),
            'avg_cost': np.mean([m['avg_cost'] for m in results['performance_metrics']]),
            'avg_comfort': np.mean([m['avg_comfort'] for m in results['performance_metrics']]),
            'avg_efficiency': np.mean([m['avg_efficiency'] for m in results['performance_metrics']])
        }
        
        with open(os.path.join(save_dir, 'summary.json'), 'w') as f:
            json.dump(summary, f, indent=4) 