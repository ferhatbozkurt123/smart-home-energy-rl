import os
from typing import Dict, List, Tuple
import numpy as np

class Config:
    """Configuration class for the energy management environment."""
    
    def __init__(self):
        # Environment parameters
        self.MAX_STEPS = 24 * 7  # 1 week of hourly steps
        self.PRICE_PER_KWH = 0.12  # $/kWh
        self.PEAK_HOURS = [17, 18, 19, 20]  # 5 PM - 9 PM
        self.PEAK_PRICE_MULTIPLIER = 1.5
        self.OFF_PEAK_PRICE_MULTIPLIER = 0.8
        
        # Weather parameters
        self.MIN_TEMPERATURE = 0  # °C
        self.MAX_TEMPERATURE = 40  # °C
        self.MIN_HUMIDITY = 0  # %
        self.MAX_HUMIDITY = 100  # %
        self.MIN_SOLAR = 0  # W/m²
        self.MAX_SOLAR = 1000  # W/m²
        self.IDEAL_TEMPERATURE = 22  # °C
        
        # User activity probabilities
        self.ACTIVITY_PROBABILITIES = {
            'morning': 0.8,  # 6 AM - 9 AM
            'day': 0.3,  # 9 AM - 5 PM
            'evening': 0.7,  # 5 PM - 10 PM
            'night': 0.1  # 10 PM - 6 AM
        }
        
        # Reward weights
        self.COST_WEIGHT = 0.4
        self.COMFORT_WEIGHT = 0.3
        self.PEAK_WEIGHT = 0.2
        self.TASK_WEIGHT = 0.1
        self.EFFICIENCY_WEIGHT = 0.2
        
        # Appliance configurations
        self.APPLIANCES = {
            'Air Conditioner': {
                'min_power': 0.0,  # kW
                'max_power': 3.5,  # kW
                'weather_dependency': True,
                'control_type': 'mode_control',
                'modes': [0.0, 0.25, 0.5, 0.75, 1.0],
                'ideal_usage_time': 14,  # 2 PM
                'comfort_impact': 0.8
            },
            'Electric Heater': {
                'min_power': 0.0,  # kW
                'max_power': 2.0,  # kW
                'weather_dependency': True,
                'control_type': 'mode_control',
                'modes': [0.0, 0.25, 0.5, 0.75, 1.0],
                'ideal_usage_time': 8,  # 8 AM
                'comfort_impact': 0.8
            },
            'Washing Machine': {
                'min_power': 0.0,  # kW
                'max_power': 2.0,  # kW
                'weather_dependency': False,
                'control_type': 'schedulable',
                'ideal_usage_time': 10,  # 10 AM
                'comfort_impact': 0.4
            },
            'Dishwasher': {
                'min_power': 0.0,  # kW
                'max_power': 1.8,  # kW
                'weather_dependency': False,
                'control_type': 'schedulable',
                'ideal_usage_time': 20,  # 8 PM
                'comfort_impact': 0.4
            },
            'Lights': {
                'min_power': 0.0,  # kW
                'max_power': 0.5,  # kW
                'weather_dependency': False,
                'control_type': 'direct_control',
                'ideal_usage_time': 18,  # 6 PM
                'comfort_impact': 0.6
            }
        }
        
        # Training parameters
        self.MAX_EPISODES = 1000
        self.BATCH_SIZE = 64
        self.BUFFER_SIZE = 1000000
        self.GAMMA = 0.99
        self.TAU = 0.001
        self.ACTOR_LR = 1e-4
        self.CRITIC_LR = 1e-3
        self.EARLY_STOPPING_PATIENCE = 10
        self.SAVE_INTERVAL = 10
        self.TRAIN_SPLIT = 0.7
        self.VAL_SPLIT = 0.15
        
        # Model parameters
        self.HIDDEN_DIM = 256
        
        # Evaluation parameters
        self.EVAL_EPISODES = 10
        
        # Logging parameters
        self.LOG_DIR = 'logs'
        self.MODEL_DIR = 'models'
        self.DATA_DIR = 'data'
        self.PLOT_DIR = 'plots'
        
        # Create directories
        os.makedirs(self.LOG_DIR, exist_ok=True)
        os.makedirs(self.MODEL_DIR, exist_ok=True)
        os.makedirs(self.DATA_DIR, exist_ok=True)
        os.makedirs(self.PLOT_DIR, exist_ok=True)
        
        # Calculate observation and action space dimensions
        self.OBSERVATION_SPACE_DIM = self._calculate_observation_space_dim()
        self.ACTION_SPACE_DIM = self._calculate_action_space_dim()
    
    def _calculate_observation_space_dim(self) -> int:
        """Calculate the dimension of the observation space."""
        # Appliance states
        num_appliances = len(self.APPLIANCES)
        
        # Weather conditions (temperature, humidity, solar radiation)
        num_weather = 3
        
        # Time features (hour, day of week)
        num_time = 2
        
        # User activity
        num_activity = 1
        
        # Total consumption
        num_consumption = 1
        
        return num_appliances + num_weather + num_time + num_activity + num_consumption
    
    def _calculate_action_space_dim(self) -> int:
        """Calculate the dimension of the action space."""
        return len(self.APPLIANCES)
    
    def get_observation_space_dim(self) -> int:
        """Gözlem uzayının boyutunu döndürür."""
        return self.OBSERVATION_SPACE_DIM
    
    def get_action_space_dim(self) -> int:
        """Eylem uzayının boyutunu döndürür."""
        return self.ACTION_SPACE_DIM 