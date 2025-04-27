import gym
from gym import spaces
import numpy as np
from typing import Dict, Tuple, Any, List
from config import Config
from utils.utils import simulate_temperature, calculate_energy_cost, simulate_weather, calculate_appliance_priority, calculate_comfort_score, calculate_energy_efficiency

class EnergyEnv(gym.Env):
    """Custom Gym environment for energy management in a smart home."""
    
    def __init__(self, config: Config):
        super(EnergyEnv, self).__init__()
        self.config = config
        
        # Define observation and action spaces
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.config.OBSERVATION_SPACE_DIM,),
            dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.config.ACTION_SPACE_DIM,),
            dtype=np.float32
        )
        
        # Initialize environment state
        self.current_step = 0
        self.appliance_states = {appliance: 0.0 for appliance in self.config.APPLIANCES}
        self.random_consumption = {appliance: 0.0 for appliance in self.config.APPLIANCES}
        self.peak_demand_history = []
        self.weather_state = None
        self.user_activity = 0.0
        self.appliance_usage_times = {appliance: [] for appliance in self.config.APPLIANCES}
        
    def reset(self) -> np.ndarray:
        """Reset the environment to initial state."""
        self.current_step = 0
        self.appliance_states = {appliance: 0.0 for appliance in self.config.APPLIANCES}
        self.random_consumption = {appliance: 0.0 for appliance in self.config.APPLIANCES}
        self.peak_demand_history = []
        self.weather_state = None
        self.user_activity = 0.0
        self.appliance_usage_times = {appliance: [] for appliance in self.config.APPLIANCES}
        
        # Initialize weather and user activity
        self._update_weather()
        self._update_user_activity()
        
        return self._get_observation()
    
    def _update_weather(self) -> None:
        """Update weather state based on current time."""
        hour = self.current_step % 24
        day_of_year = (self.current_step // 24) % 365
        self.weather_state = simulate_weather(hour, day_of_year)
    
    def _update_user_activity(self) -> None:
        """Update user activity level based on time of day."""
        hour = self.current_step % 24
        if 6 <= hour < 9:
            self.user_activity = self.config.ACTIVITY_PROBABILITIES['morning']
        elif 9 <= hour < 17:
            self.user_activity = self.config.ACTIVITY_PROBABILITIES['day']
        elif 17 <= hour < 22:
            self.user_activity = self.config.ACTIVITY_PROBABILITIES['evening']
        else:
            self.user_activity = self.config.ACTIVITY_PROBABILITIES['night']
    
    def _update_peak_demand(self) -> None:
        """Update peak demand history."""
        current_demand = self._calculate_total_consumption()
        self.peak_demand_history.append(current_demand)
        if len(self.peak_demand_history) > 24:  # Keep last 24 hours
            self.peak_demand_history.pop(0)
    
    def _calculate_total_consumption(self) -> float:
        """Calculate total energy consumption including weather and user activity effects."""
        total = 0.0
        for appliance, state in self.appliance_states.items():
            config = self.config.APPLIANCES[appliance]
            base_consumption = state * (config['max_power'] - config['min_power']) + config['min_power']
            
            # Apply weather effects
            if config['weather_dependency']:
                if appliance in ['ac', 'heater']:
                    temp_diff = abs(self.weather_state['temperature'] - self.config.IDEAL_TEMPERATURE)
                    weather_factor = 1.0 + (temp_diff / 10.0)  # 10°C difference doubles consumption
                else:
                    weather_factor = 1.0
            else:
                weather_factor = 1.0
            
            # Apply user activity effects
            if appliance in ['lights']:
                activity_factor = 1.0 + self.user_activity
            else:
                activity_factor = 1.0
            
            total += base_consumption * weather_factor * activity_factor
        
        return total
    
    def _get_observation(self) -> np.ndarray:
        """Get current environment state as observation."""
        hour = self.current_step % 24
        day_of_week = (self.current_step // 24) % 7
        
        # Normalize values
        normalized_states = [state for state in self.appliance_states.values()]
        normalized_weather = [
            (self.weather_state['temperature'] - self.config.MIN_TEMPERATURE) / (self.config.MAX_TEMPERATURE - self.config.MIN_TEMPERATURE),
            (self.weather_state['humidity'] - self.config.MIN_HUMIDITY) / (self.config.MAX_HUMIDITY - self.config.MIN_HUMIDITY),
            (self.weather_state['solar_radiation'] - self.config.MIN_SOLAR) / (self.config.MAX_SOLAR - self.config.MIN_SOLAR)
        ]
        
        # Combine all observations
        observation = np.array([
            hour / 24.0,  # Normalized hour
            day_of_week / 7.0,  # Normalized day of week
            self.user_activity,  # User activity level
            *normalized_states,  # Appliance states
            *normalized_weather,  # Weather conditions
            self._calculate_total_consumption() / 10000.0  # Normalized total consumption
        ], dtype=np.float32)
        
        return observation
    
    def _calculate_reward(self) -> float:
        """Calculate reward based on multiple factors."""
        # Cost penalty
        cost_penalty = self._calculate_cost_penalty()
        
        # Comfort penalty
        comfort_penalty = self._calculate_comfort_penalty()
        
        # Peak demand penalty
        peak_penalty = self._calculate_peak_penalty()
        
        # Task completion reward
        task_reward = self._calculate_task_reward()
        
        # Energy efficiency score
        efficiency_score = self._calculate_efficiency_score()
        
        # Combine all components with weights
        reward = (
            -self.config.COST_WEIGHT * cost_penalty +
            -self.config.COMFORT_WEIGHT * comfort_penalty +
            -self.config.PEAK_WEIGHT * peak_penalty +
            self.config.TASK_WEIGHT * task_reward +
            self.config.EFFICIENCY_WEIGHT * efficiency_score
        )
        
        return reward
    
    def _calculate_cost_penalty(self) -> float:
        """Calculate penalty based on energy costs."""
        total_consumption = self._calculate_total_consumption()
        hour = self.current_step % 24
        
        if hour in self.config.PEAK_HOURS:
            price_multiplier = self.config.PEAK_PRICE_MULTIPLIER
        else:
            price_multiplier = self.config.OFF_PEAK_PRICE_MULTIPLIER
        
        cost = calculate_energy_cost(total_consumption, self.config.PRICE_PER_KWH, price_multiplier)
        return cost / 100.0  # Normalize to reasonable range
    
    def _calculate_comfort_penalty(self) -> float:
        """Calculate penalty based on user comfort."""
        comfort_score = calculate_comfort_score(
            self.appliance_states,
            self.weather_state,
            self.user_activity,
            self.config.APPLIANCES
        )
        return 1.0 - comfort_score  # Convert to penalty
    
    def _calculate_peak_penalty(self) -> float:
        """Calculate penalty based on peak demand."""
        current_demand = self._calculate_total_consumption()
        if not self.peak_demand_history:
            return 0.0
        
        avg_demand = sum(self.peak_demand_history) / len(self.peak_demand_history)
        if current_demand > avg_demand:
            return (current_demand - avg_demand) / avg_demand
        return 0.0
    
    def _calculate_task_reward(self) -> float:
        """Calculate reward for completing scheduled tasks."""
        reward = 0.0
        hour = self.current_step % 24
        
        for appliance, config in self.config.APPLIANCES.items():
            if config['control_type'] == 'schedulable':
                ideal_time = config['ideal_usage_time']
                time_diff = abs(hour - ideal_time)
                
                if time_diff <= 2:  # Within 2 hours of ideal time
                    if self.appliance_states[appliance] > 0.5:  # Appliance is being used
                        reward += 1.0 - (time_diff / 2.0)
        
        return reward
    
    def _calculate_efficiency_score(self) -> float:
        """Calculate energy efficiency score."""
        return calculate_energy_efficiency(
            self._calculate_total_consumption(),
            self.peak_demand_history,
            self.weather_state,
            self.user_activity
        )
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        """Take a step in the environment."""
        # Update appliance states based on action
        for i, appliance in enumerate(self.config.APPLIANCES.keys()):
            self.appliance_states[appliance] = float(action[i])
        
        # Update environment state
        self._update_weather()
        self._update_user_activity()
        self.total_consumption = self._calculate_total_consumption()
        
        # Calculate reward components
        reward = self._calculate_reward()
        comfort = self._calculate_comfort_penalty()
        cost = self._calculate_cost_penalty()
        efficiency = calculate_energy_efficiency(
            self.total_consumption,
            self.peak_demand_history,
            self.weather_state,
            self.user_activity
        )
        
        # Update step counter
        self.current_step += 1
        done = self.current_step >= self.config.MAX_STEPS
        
        info = {
            'comfort': comfort,
            'cost': cost,
            'efficiency': efficiency,
            'total_consumption': self.total_consumption
        }
        
        return self._get_observation(), reward, done, info
    
    def render(self, mode: str = 'human') -> None:
        """Render the current state of the environment."""
        if mode == 'human':
            print(f"\nStep: {self.current_step}")
            print(f"Weather: {self.weather_state}")
            print(f"User Activity: {self.user_activity:.2f}")
            print("\nAppliance States:")
            for appliance, state in self.appliance_states.items():
                print(f"{appliance}: {state:.2f}")
            print(f"\nTotal Consumption: {self._calculate_total_consumption():.2f} W")
            print(f"Current Cost: ${self._calculate_cost_penalty() * 100.0:.2f}")
            print(f"Comfort Score: {1.0 - self._calculate_comfort_penalty():.2f}")
            print(f"Efficiency Score: {self._calculate_efficiency_score():.2f}") 