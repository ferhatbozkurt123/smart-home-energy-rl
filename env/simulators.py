import numpy as np
from typing import Tuple, Dict

class WeatherSimulator:
    """Simulates weather conditions."""
    
    def __init__(self):
        self.temperature = 20.0  # Initial temperature in Celsius
        self.humidity = 0.5  # Initial humidity (0-1)
        
    def step(self) -> Tuple[float, float]:
        """
        Update weather conditions for the next time step.
        
        Returns:
            Tuple of (temperature, humidity)
        """
        # Add some random variations
        self.temperature += np.random.normal(0, 2)  # Temperature varies by ±2°C
        self.humidity += np.random.normal(0, 0.1)  # Humidity varies by ±0.1
        
        # Keep values in reasonable ranges
        self.temperature = np.clip(self.temperature, 10, 35)
        self.humidity = np.clip(self.humidity, 0, 1)
        
        return self.temperature, self.humidity
        
    def reset(self) -> None:
        """Reset weather conditions to initial values."""
        self.temperature = 20.0
        self.humidity = 0.5

class TariffManager:
    """Manages electricity tariffs."""
    
    def __init__(self):
        self.current_rate = 0.15  # Initial rate in $/kWh
        self.peak_hours = set(range(17, 21))  # 5 PM to 8 PM
        self.peak_rate_multiplier = 1.5
        
    def get_current_rate(self, hour: int) -> float:
        """
        Get the current electricity rate.
        
        Args:
            hour: Current hour (0-23)
            
        Returns:
            Current electricity rate in $/kWh
        """
        if hour in self.peak_hours:
            return self.current_rate * self.peak_rate_multiplier
        return self.current_rate
        
    def reset(self) -> None:
        """Reset tariff rate to initial value."""
        self.current_rate = 0.15

class UserPreferences:
    """Simulates user preferences and behavior."""
    
    def __init__(self):
        self.temperature_preference = 22.0  # Preferred temperature in Celsius
        self.comfort_range = 2.0  # Acceptable temperature range (±°C)
        self.activity_level = 0.5  # Current activity level (0-1)
        
    def update(self, hour: int) -> None:
        """
        Update user preferences based on time of day.
        
        Args:
            hour: Current hour (0-23)
        """
        # Simulate daily activity pattern
        if 7 <= hour < 9:  # Morning routine
            self.activity_level = 0.8
        elif 9 <= hour < 17:  # Work hours
            self.activity_level = 0.3
        elif 17 <= hour < 23:  # Evening activities
            self.activity_level = 0.7
        else:  # Night time
            self.activity_level = 0.1
            
        # Add some random variations
        self.activity_level += np.random.normal(0, 0.1)
        self.activity_level = np.clip(self.activity_level, 0, 1)
        
    def get_comfort_score(self, temperature: float) -> float:
        """
        Calculate comfort score based on current temperature.
        
        Args:
            temperature: Current temperature in Celsius
            
        Returns:
            Comfort score between 0 and 1
        """
        temp_diff = abs(temperature - self.temperature_preference)
        if temp_diff <= self.comfort_range:
            return 1.0
        else:
            return max(0, 1 - (temp_diff - self.comfort_range) / 5)
            
    def reset(self) -> None:
        """Reset user preferences to initial values."""
        self.temperature_preference = 22.0
        self.comfort_range = 2.0
        self.activity_level = 0.5 