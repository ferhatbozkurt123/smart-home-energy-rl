import os
import logging
import pandas as pd
from typing import Optional
from config import Config

class DataManager:
    def __init__(self, config: Config, logger: Optional[logging.Logger] = None):
        """
        Initialize the data manager.
        
        Args:
            config: Configuration object
            logger: Optional logger instance
        """
        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        
        # Initialize data storage
        self.training_data = {
            'episode': [],
            'reward': [],
            'cost': [],
            'comfort': [],
            'efficiency': []
        }
        
        # Create data directory if it doesn't exist
        os.makedirs(config.DATA_DIR, exist_ok=True)
        
    def save_training_data(self, episode: int, reward: float, cost: float, comfort: float, efficiency: float) -> None:
        """
        Save training data for an episode.
        
        Args:
            episode: Episode number
            reward: Total reward
            cost: Energy cost
            comfort: Comfort score
            efficiency: Energy efficiency score
        """
        # Append data
        self.training_data['episode'].append(episode)
        self.training_data['reward'].append(reward)
        self.training_data['cost'].append(cost)
        self.training_data['comfort'].append(comfort)
        self.training_data['efficiency'].append(efficiency)
        
        # Save to file every 10 episodes
        if episode % 10 == 0:
            self._save_to_file()
            
    def _save_to_file(self) -> None:
        """Save training data to file."""
        data_file = os.path.join(self.config.DATA_DIR, 'training_data.csv')
        df = pd.DataFrame(self.training_data)
        df.to_csv(data_file, index=False)
        self.logger.info(f"Training data saved to {data_file}")
        
    def load_training_data(self) -> pd.DataFrame:
        """
        Load training data from file.
        
        Returns:
            DataFrame containing training data
        """
        data_file = os.path.join(self.config.DATA_DIR, 'training_data.csv')
        if os.path.exists(data_file):
            return pd.read_csv(data_file)
        else:
            self.logger.warning(f"No training data file found at {data_file}")
            return pd.DataFrame() 