import os
from typing import Dict, List, Tuple
import numpy as np
import torch
from datetime import datetime

class Config:
    """Configuration class for the energy management environment."""
    
    def __init__(self):
        # Device configuration
        self.DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Environment parameters
        self.MAX_STEPS = 24 * 7  # 1 week of hourly steps
        self.PRICE_PER_KWH = 0.12  # $/kWh
        self.PEAK_HOURS = [17, 18, 19, 20]  # 5 PM - 9 PM
        self.PEAK_PRICE_MULTIPLIER = 1.5
        self.OFF_PEAK_PRICE_MULTIPLIER = 0.8
        
        # Price calculation parameters
        self.PRICE_CALCULATION = {
            'base_price': self.PRICE_PER_KWH,
            'price_volatility': 0.2,
            'demand_sensitivity': 0.3,
            'weather_sensitivity': 0.1,
            'time_sensitivity': 0.2
        }
        
        # Tariff periods
        self.TARIFF_PERIODS = {
            'peak': {
                'start': 17,
                'end': 21,
                'price': self.PRICE_PER_KWH * self.PEAK_PRICE_MULTIPLIER
            },
            'shoulder': {
                'start': 7,
                'end': 17,
                'price': self.PRICE_PER_KWH
            },
            'shoulder2': {
                'start': 21,
                'end': 23,
                'price': self.PRICE_PER_KWH
            },
            'off_peak': {
                'start': 23,
                'end': 7,
                'price': self.PRICE_PER_KWH * self.OFF_PEAK_PRICE_MULTIPLIER
            }
        }
        
        self.TARIFF_RATES = {
            'peak': self.PRICE_PER_KWH * self.PEAK_PRICE_MULTIPLIER,
            'shoulder': self.PRICE_PER_KWH,
            'shoulder2': self.PRICE_PER_KWH,
            'off_peak': self.PRICE_PER_KWH * self.OFF_PEAK_PRICE_MULTIPLIER
        }
        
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
        self.PEAK_PENALTY_WEIGHT = 1.0
        self.STABILITY_WEIGHT = 0.8
        self.TASK_COMPLETION_WEIGHT = 1.0
        self.ENERGY_BALANCE_WEIGHT = 0.7
        self.USER_SATISFACTION_WEIGHT = 0.9
        self.TARIFF_OPTIMIZATION_WEIGHT = 0.6
        self.APPLIANCE_USAGE_WEIGHT = 0.8
        self.WEATHER_ADAPTATION_WEIGHT = 0.7
        self.EFFICIENCY_WEIGHT = 0.9
        
        # User preferences
        self.USER_PREFERENCES = {
            'temperature': 22.0,  # Preferred temperature in Celsius
            'humidity': 0.5,  # Preferred humidity level (0-1)
            'light_level': 0.7,  # Preferred light level (0-1)
            'noise_level': 0.3,  # Preferred noise level (0-1)
            'energy_savings': 0.6  # Importance of energy savings (0-1)
        }
        
        # Appliance configurations
        self.APPLIANCES = {
            'hvac': {
                'power_range': (500, 3500),  # Watts
                'comfort_impact': 0.8,
                'priority': 0.9
            },
            'water_heater': {
                'power_range': (1000, 4500),
                'comfort_impact': 0.6,
                'priority': 0.7
            },
            'dishwasher': {
                'power_range': (1200, 2400),
                'comfort_impact': 0.4,
                'priority': 0.5
            },
            'washing_machine': {
                'power_range': (500, 2500),
                'comfort_impact': 0.3,
                'priority': 0.4
            },
            'dryer': {
                'power_range': (2000, 4000),
                'comfort_impact': 0.3,
                'priority': 0.4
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
        self.VALIDATION_INTERVAL = 10
        self.WARMUP_STEPS = 1000  # Number of random actions before training starts
        self.NOISE_STD = 0.2  # Initial exploration noise standard deviation
        self.HISTORY_WINDOW = 24  # Number of past time steps to include in state
        
        # Model parameters
        self.HIDDEN_DIM = 256
        
        # Evaluation parameters
        self.EVAL_EPISODES = 10
        
        # Logging parameters
        self.BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        self.MODEL_DIR = os.path.join(self.BASE_DIR, 'models')
        self.LOG_DIR = os.path.join(self.BASE_DIR, 'logs', datetime.now().strftime('%Y%m%d_%H%M%S'))
        self.DATA_DIR = 'data'
        self.PLOT_DIR = 'plots'
        
        # Create directories
        os.makedirs(self.MODEL_DIR, exist_ok=True)
        os.makedirs(self.LOG_DIR, exist_ok=True)
        os.makedirs(self.DATA_DIR, exist_ok=True)
        os.makedirs(self.PLOT_DIR, exist_ok=True)
        
        # Calculate observation and action space dimensions
        self.OBSERVATION_SPACE_DIM = self._calculate_observation_space_dim()
        self.ACTION_SPACE_DIM = self._calculate_action_space_dim()
    
    def _calculate_observation_space_dim(self) -> int:
        """Calculate the dimension of the observation space."""
        # Time
        num_time = 1
        
        # Weather conditions (temperature, humidity)
        num_weather = 2
        
        # Tariff rate
        num_tariff = 1
        
        # User preferences
        num_preferences = len(self.USER_PREFERENCES)
        
        # Appliance states
        num_appliances = len(self.APPLIANCES)
        
        # Historical consumption
        num_history = self.HISTORY_WINDOW
        
        return num_time + num_weather + num_tariff + num_preferences + num_appliances + num_history
    
    def _calculate_action_space_dim(self) -> int:
        """Calculate the dimension of the action space."""
        return len(self.APPLIANCES)
    
    def get_observation_space_dim(self) -> int:
        """Gözlem uzayının boyutunu döndürür."""
        return self.OBSERVATION_SPACE_DIM
    
    def get_action_space_dim(self) -> int:
        """Eylem uzayının boyutunu döndürür."""
        return self.ACTION_SPACE_DIM 