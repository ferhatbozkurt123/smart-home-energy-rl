import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import logging
from config import Config
import os
import random
from pathlib import Path
from .data_processor import DataProcessor
from .data_visualizer import DataVisualizer

class DataManager:
    """Class for managing energy management data."""
    
    def __init__(self, config: Config, logger: Optional[logging.Logger] = None):
        """
        Initialize the DataManager.
        
        Args:
            config: Configuration object containing data management settings
            logger: Optional logger instance for logging
        """
        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        self.data_dir = Path(config.DATA_DIR)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        self.processor = DataProcessor(config, logger)
        self.visualizer = DataVisualizer(config, logger)
        
        # Data storage
        self.energy_data = []
        self.weather_data = []
        self.user_activity_data = []
        self.training_data = []
        
        # Statistics
        self.consumption_stats = {
            'daily_avg': 0.0,
            'peak_hours': [],
            'appliance_usage': {}
        }
    
    def load_and_process_data(self, file_path: str) -> Tuple[pd.DataFrame, Dict[str, str], Dict[str, str]]:
        """
        Load and process data from a file.
        
        Args:
            file_path: Path to the data file
            
        Returns:
            Tuple of (processed_data, split_file_paths, plot_file_paths)
        """
        try:
            # Load the data
            data = self.processor.load_data(file_path)
            
            # Process the data
            processed_data = self.processor.preprocess_data(data)
            
            # Split and save the data
            split_file_paths = self.processor.split_and_save_data(processed_data)
            
            # Generate plots
            plot_file_paths = self.visualizer.generate_all_plots(processed_data)
            
            self.logger.info("Data loaded, processed, and visualized successfully")
            return processed_data, split_file_paths, plot_file_paths
            
        except Exception as e:
            self.logger.error(f"Error loading and processing data: {str(e)}")
            raise
    
    def get_latest_metrics(self) -> Optional[Dict[str, float]]:
        """
        Get the latest metrics from the training data.
        
        Returns:
            Dictionary of metrics if found, None otherwise
        """
        try:
            # Get the latest training data
            data = self.processor.get_latest_training_data()
            
            if data is None:
                return None
                
            # Calculate metrics
            metrics = {
                'reward': data['reward'].mean(),
                'cost': data['cost'].mean(),
                'comfort': data['comfort'].mean(),
                'efficiency': data['efficiency'].mean()
            }
            
            self.logger.info("Latest metrics calculated successfully")
            return metrics
            
        except Exception as e:
            self.logger.error(f"Error getting latest metrics: {str(e)}")
            return None
    
    def get_training_history(self) -> Optional[Dict[str, List[float]]]:
        """
        Get the training history from the training data.
        
        Returns:
            Dictionary of training history if found, None otherwise
        """
        try:
            # Get the latest training data
            data = self.processor.get_latest_training_data()
            
            if data is None:
                return None
                
            # Extract history
            history = {
                'episodes': data['episode'].tolist(),
                'rewards': data['reward'].tolist(),
                'costs': data['cost'].tolist(),
                'comfort': data['comfort'].tolist(),
                'efficiency': data['efficiency'].tolist()
            }
            
            self.logger.info("Training history extracted successfully")
            return history
            
        except Exception as e:
            self.logger.error(f"Error getting training history: {str(e)}")
            return None
    
    def collect_energy_data(
        self,
        timestamp: datetime,
        consumption: float,
        appliance_states: Dict[str, float]
    ) -> None:
        """Collect energy consumption data."""
        data_point = {
            'timestamp': timestamp,
            'total_consumption': consumption,
            'appliance_states': appliance_states.copy()
        }
        self.energy_data.append(data_point)
        
        # Update statistics
        self._update_consumption_stats(consumption, appliance_states)
    
    def collect_weather_data(
        self,
        timestamp: datetime,
        weather_state: Dict[str, float]
    ) -> None:
        """Collect weather data."""
        data_point = {
            'timestamp': timestamp,
            **weather_state
        }
        self.weather_data.append(data_point)
    
    def collect_user_activity(
        self,
        timestamp: datetime,
        user_active: bool,
        activity_type: str = None
    ) -> None:
        """Collect user activity data."""
        data_point = {
            'timestamp': timestamp,
            'user_active': user_active,
            'activity_type': activity_type
        }
        self.user_activity_data.append(data_point)
    
    def collect_training_data(
        self,
        episode: int,
        reward: float,
        cost: float,
        comfort: float,
        efficiency: float
    ) -> None:
        """Collect training data for an episode."""
        self.training_data.append({
            'episode': episode,
            'reward': reward,
            'cost': cost,
            'comfort': comfort,
            'efficiency': efficiency,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        })
    
    def _update_consumption_stats(
        self,
        consumption: float,
        appliance_states: Dict[str, float]
    ) -> None:
        """Update consumption statistics."""
        # Update daily average consumption
        if len(self.energy_data) > 0:
            self.consumption_stats['daily_avg'] = (
                (self.consumption_stats['daily_avg'] * (len(self.energy_data) - 1) + consumption) 
                / len(self.energy_data)
            )
        
        # Update peak hours
        hour = self.energy_data[-1]['timestamp'].hour
        if consumption > self.consumption_stats['daily_avg'] * 1.2:  # 20% above average
            if hour not in self.consumption_stats['peak_hours']:
                self.consumption_stats['peak_hours'].append(hour)
        
        # Update appliance usage statistics
        for appliance, state in appliance_states.items():
            if appliance not in self.consumption_stats['appliance_usage']:
                self.consumption_stats['appliance_usage'][appliance] = {
                    'total_usage': 0,
                    'active_hours': []
                }
            
            if state > 0:
                self.consumption_stats['appliance_usage'][appliance]['total_usage'] += 1
                if hour not in self.consumption_stats['appliance_usage'][appliance]['active_hours']:
                    self.consumption_stats['appliance_usage'][appliance]['active_hours'].append(hour)
    
    def get_consumption_pattern(self, days: int = 7) -> Dict[str, List[float]]:
        """Get consumption pattern for the last n days."""
        if len(self.energy_data) == 0:
            return {}
        
        pattern = {
            'hours': list(range(24)),
            'consumption': [0.0] * 24,
            'count': [0] * 24
        }
        
        cutoff_date = datetime.now() - timedelta(days=days)
        
        for data_point in self.energy_data:
            if data_point['timestamp'] >= cutoff_date:
                hour = data_point['timestamp'].hour
                pattern['consumption'][hour] += data_point['total_consumption']
                pattern['count'][hour] += 1
        
        # Calculate averages
        for hour in range(24):
            if pattern['count'][hour] > 0:
                pattern['consumption'][hour] /= pattern['count'][hour]
        
        return pattern
    
    def get_weather_impact(self, days: int = 7) -> Dict[str, List[float]]:
        """Analyze weather impact on consumption."""
        if len(self.weather_data) == 0 or len(self.energy_data) == 0:
            return {}
        
        impact = {
            'temperature': [],
            'consumption': []
        }
        
        cutoff_date = datetime.now() - timedelta(days=days)
        
        for weather_point, energy_point in zip(self.weather_data, self.energy_data):
            if weather_point['timestamp'] >= cutoff_date:
                impact['temperature'].append(weather_point['temperature'])
                impact['consumption'].append(energy_point['total_consumption'])
        
        return impact
    
    def get_user_behavior_pattern(self, days: int = 7) -> Dict[str, List[float]]:
        """Analyze user behavior pattern."""
        if len(self.user_activity_data) == 0:
            return {}
        
        pattern = {
            'hours': list(range(24)),
            'active_probability': [0.0] * 24,
            'count': [0] * 24
        }
        
        cutoff_date = datetime.now() - timedelta(days=days)
        
        for data_point in self.user_activity_data:
            if data_point['timestamp'] >= cutoff_date:
                hour = data_point['timestamp'].hour
                pattern['active_probability'][hour] += 1 if data_point['user_active'] else 0
                pattern['count'][hour] += 1
        
        # Calculate probabilities
        for hour in range(24):
            if pattern['count'][hour] > 0:
                pattern['active_probability'][hour] /= pattern['count'][hour]
        
        return pattern
    
    def save_data(self, filepath: str) -> bool:
        """Save collected data to Excel file."""
        try:
            # Convert training data to DataFrame
            df = pd.DataFrame(self.training_data)
            
            # Ensure directory exists
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            
            # Save to Excel
            df.to_excel(filepath, index=False)
            
            self.logger.info(f"Saved {len(df)} rows of training data to {filepath}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error saving data to {filepath}: {str(e)}")
            return False
    
    def get_data_stats(self, data: List[Dict]) -> Dict:
        """Calculate statistics for a dataset."""
        if not data:
            return {}
            
        df = pd.DataFrame(data)
        return {
            'mean_reward': df['reward'].mean(),
            'mean_cost': df['cost'].mean(),
            'mean_comfort': df['comfort'].mean(),
            'mean_efficiency': df['efficiency'].mean(),
            'std_reward': df['reward'].std(),
            'std_cost': df['cost'].std(),
            'std_comfort': df['comfort'].std(),
            'std_efficiency': df['efficiency'].std()
        }
    
    def split_data(
        self,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15
    ) -> Tuple[List[Dict], List[Dict], List[Dict]]:
        """Split data into training, validation and test sets."""
        if not self.training_data:
            return [], [], []
            
        # Shuffle data
        random.shuffle(self.training_data)
        
        # Calculate split indices
        n = len(self.training_data)
        train_idx = int(n * train_ratio)
        val_idx = train_idx + int(n * val_ratio)
        
        # Split data
        train_data = self.training_data[:train_idx]
        val_data = self.training_data[train_idx:val_idx]
        test_data = self.training_data[val_idx:]
        
        self.logger.info(
            f"Data split into: Train ({len(train_data)}), "
            f"Validation ({len(val_data)}), "
            f"Test ({len(test_data)}) samples"
        )
        
        return train_data, val_data, test_data 