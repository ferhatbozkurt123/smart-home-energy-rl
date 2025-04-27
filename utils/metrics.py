import numpy as np
from typing import Dict, List, Tuple
import logging

class Metrics:
    """Class for tracking and calculating training metrics."""
    
    def __init__(self):
        self.episode_rewards = []
        self.episode_costs = []
        self.episode_comfort = []
        self.episode_efficiency = []
        self.logger = logging.getLogger(__name__)
    
    def update(
        self,
        episode: int,
        reward: float,
        cost: float,
        comfort: float,
        efficiency: float
    ) -> None:
        """Update metrics for an episode."""
        self.episode_rewards.append(reward)
        self.episode_costs.append(cost)
        self.episode_comfort.append(comfort)
        self.episode_efficiency.append(efficiency)
        
        self.logger.info(f"Episode {episode + 1}")
        self.logger.info(f"Reward: {reward:.2f}")
        self.logger.info(f"Cost: {cost:.2f}")
        self.logger.info(f"Comfort: {comfort:.2f}")
        self.logger.info(f"Efficiency: {efficiency:.2f}")
    
    def get_statistics(self) -> Dict[str, float]:
        """Calculate statistics for all metrics."""
        return {
            'mean_reward': np.mean(self.episode_rewards),
            'std_reward': np.std(self.episode_rewards),
            'mean_cost': np.mean(self.episode_costs),
            'std_cost': np.std(self.episode_costs),
            'mean_comfort': np.mean(self.episode_comfort),
            'std_comfort': np.std(self.episode_comfort),
            'mean_efficiency': np.mean(self.episode_efficiency),
            'std_efficiency': np.std(self.episode_efficiency)
        }
    
    def get_best_episode(self) -> Tuple[int, Dict[str, float]]:
        """Get the episode with the highest reward and its metrics."""
        best_idx = np.argmax(self.episode_rewards)
        return best_idx, {
            'reward': self.episode_rewards[best_idx],
            'cost': self.episode_costs[best_idx],
            'comfort': self.episode_comfort[best_idx],
            'efficiency': self.episode_efficiency[best_idx]
        }
    
    def reset(self) -> None:
        """Reset all metrics."""
        self.episode_rewards = []
        self.episode_costs = []
        self.episode_comfort = []
        self.episode_efficiency = []
    
    def calculate_metrics(self, 
                         rewards: List[float],
                         costs: List[float],
                         comfort_scores: List[float],
                         efficiency_scores: List[float]) -> Dict[str, float]:
        """Calculate various metrics from episode results."""
        metrics = {
            'avg_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'max_reward': np.max(rewards),
            'min_reward': np.min(rewards),
            
            'avg_cost': np.mean(costs),
            'std_cost': np.std(costs),
            'max_cost': np.max(costs),
            'min_cost': np.min(costs),
            
            'avg_comfort': np.mean(comfort_scores),
            'std_comfort': np.std(comfort_scores),
            'max_comfort': np.max(comfort_scores),
            'min_comfort': np.min(comfort_scores),
            
            'avg_efficiency': np.mean(efficiency_scores),
            'std_efficiency': np.std(efficiency_scores),
            'max_efficiency': np.max(efficiency_scores),
            'min_efficiency': np.min(efficiency_scores),
            
            'cost_comfort_ratio': np.mean(costs) / np.mean(comfort_scores),
            'reward_efficiency_ratio': np.mean(rewards) / np.mean(efficiency_scores)
        }
        
        return metrics
    
    def log_metrics(self, metrics: Dict[str, float], phase: str = "Training") -> None:
        """Log calculated metrics."""
        self.logger.info(f"\n{phase} Metrics:")
        self.logger.info("=" * 50)
        
        for metric, value in metrics.items():
            self.logger.info(f"{metric}: {value:.4f}")
        
        self.logger.info("=" * 50)
    
    def compare_metrics(self, 
                       train_metrics: Dict[str, float],
                       val_metrics: Dict[str, float]) -> Dict[str, float]:
        """Compare training and validation metrics."""
        comparison = {}
        
        for metric in train_metrics.keys():
            if metric in val_metrics:
                comparison[f"{metric}_diff"] = train_metrics[metric] - val_metrics[metric]
                comparison[f"{metric}_ratio"] = train_metrics[metric] / val_metrics[metric]
        
        return comparison 