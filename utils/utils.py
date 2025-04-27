import numpy as np
from typing import Tuple, Dict, Any, List
import logging
from datetime import datetime
import os
from config import Config
import math
import torch
import random

def setup_logging(log_dir: str) -> logging.Logger:
    """
    Setup logging configuration.
    
    Args:
        log_dir: Directory to save log files
        
    Returns:
        Logger instance
    """
    os.makedirs(log_dir, exist_ok=True)
    
    log_file = os.path.join(log_dir, f"log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
    
    # Create logger
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    
    # Create handlers
    file_handler = logging.FileHandler(log_file)
    console_handler = logging.StreamHandler()
    
    # Create formatter
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # Add handlers to logger
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger

def simulate_temperature(hour: int, day_of_year: int) -> float:
    """Günün saatine ve yılın gününe göre sıcaklığı simüle eder."""
    # Mevsimsel etki
    seasonal_effect = np.sin(2 * np.pi * (day_of_year - 80) / 365)  # 80. gün bahar başlangıcı
    
    # Günlük etki
    daily_effect = np.sin(2 * np.pi * (hour - 14) / 24)  # 14:00 en sıcak saat
    
    # Temel sıcaklık
    base_temp = 20.0
    
    # Mevsimsel ve günlük değişimleri uygula
    temperature = base_temp + 10 * seasonal_effect + 5 * daily_effect
    
    # Rastgele gürültü ekle
    noise = np.random.normal(0, 1)
    temperature += noise
    
    return temperature

def simulate_weather(hour: int, day_of_year: int) -> Dict[str, float]:
    """
    Simulate weather conditions based on time of day and year.
    
    Args:
        hour: Current hour (0-23)
        day_of_year: Day of the year (0-365)
        
    Returns:
        Dictionary containing weather parameters
    """
    # Base temperature varies with season
    season = (day_of_year % 365) / 365
    base_temp = 15 + 10 * np.sin(2 * np.pi * season - np.pi/2)
    
    # Daily temperature variation
    daily_temp = 5 * np.sin(2 * np.pi * hour / 24 - np.pi/2)
    
    # Add some randomness
    temp_noise = np.random.normal(0, 2)
    
    # Calculate final temperature
    temperature = base_temp + daily_temp + temp_noise
    
    # Humidity varies inversely with temperature
    humidity = 50 + 30 * np.sin(2 * np.pi * hour / 24) + np.random.normal(0, 5)
    humidity = np.clip(humidity, 20, 90)
    
    # Wind speed (m/s)
    wind_speed = 2 + 3 * np.random.random()
    
    # Solar radiation (W/m²)
    solar = 0
    if 6 <= hour <= 18:  # Daytime
        solar = 800 * np.sin(np.pi * (hour - 6) / 12)
        solar += np.random.normal(0, 50)
    solar = np.clip(solar, 0, 1000)
    
    return {
        'temperature': float(temperature),
        'humidity': float(humidity),
        'wind_speed': float(wind_speed),
        'solar_radiation': float(solar)
    }

def calculate_energy_cost(consumption: float, base_price: float, price_multiplier: float) -> float:
    """
    Calculate energy cost based on consumption and time of day.
    
    Args:
        consumption: Energy consumption in watts
        base_price: Base price per kWh
        price_multiplier: Price multiplier for current time period
        
    Returns:
        Energy cost
    """
    # Convert watts to kilowatts
    consumption_kw = consumption / 1000
    
    # Calculate final price
    price = base_price * price_multiplier
    
    return consumption_kw * price

def calculate_appliance_priority(appliance: str, user_active: bool) -> float:
    """
    Calculate priority of an appliance based on type and user activity.
    
    Args:
        appliance: Appliance name
        user_active: Whether user is currently active
        
    Returns:
        Priority score (0-1)
    """
    # Base priorities
    priorities = {
        'air_conditioner': 0.8,
        'heater': 0.8,
        'washing_machine': 0.4,
        'dishwasher': 0.3,
        'lighting': 0.6
    }
    
    # Adjust priority based on user activity
    if user_active:
        if appliance in ['air_conditioner', 'heater', 'lighting']:
            return min(1.0, priorities[appliance] * 1.5)
        else:
            return priorities[appliance] * 0.8
    else:
        if appliance in ['washing_machine', 'dishwasher']:
            return min(1.0, priorities[appliance] * 1.2)
        else:
            return priorities[appliance] * 0.6

def calculate_comfort_score(appliance_states: Dict[str, float], weather_state: Dict[str, float], 
                         user_active: float, appliances: Dict[str, Dict[str, Any]]) -> float:
    """
    Calculate comfort score based on environmental conditions.
    
    Args:
        appliance_states: Current state of each appliance
        weather_state: Current weather conditions
        user_active: User activity level
        appliances: Appliance configurations
        
    Returns:
        Comfort score (0-1)
    """
    # Temperature comfort (ideal range: 20-24°C)
    temp_score = 1.0
    if weather_state['temperature'] < 20:
        temp_score = max(0, 1 - (20 - weather_state['temperature']) / 10)
    elif weather_state['temperature'] > 24:
        temp_score = max(0, 1 - (weather_state['temperature'] - 24) / 10)
    
    # Lighting comfort
    light_score = appliance_states['Lights'] if user_active > 0.5 else 1.0
    
    # HVAC comfort
    hvac_score = 0.0
    if weather_state['temperature'] < 20:  # Heating needed
        hvac_score = appliance_states['Electric Heater']
    elif weather_state['temperature'] > 24:  # Cooling needed
        hvac_score = appliance_states['ac']
    else:
        hvac_score = 1.0
    
    # Appliance usage comfort
    appliance_score = 0.0
    for appliance, state in appliance_states.items():
        if appliance not in ['ac', 'Electric Heater', 'lights']:  # Already counted
            comfort_impact = appliances[appliance]['comfort_impact']
            appliance_score += state * comfort_impact
    appliance_score /= len(appliance_states) - 3  # Normalize
    
    # Combine scores with weights
    comfort_score = (
        0.4 * temp_score +
        0.2 * light_score +
        0.3 * hvac_score +
        0.1 * appliance_score
    )
    
    return float(np.clip(comfort_score, 0, 1))

def calculate_energy_efficiency(total_consumption: float, peak_demand_history: List[float],
                            weather_state: Dict[str, float], user_activity: float) -> float:
    """
    Calculate energy efficiency score.
    
    Args:
        total_consumption: Current total energy consumption
        peak_demand_history: History of peak demand
        weather_state: Current weather conditions
        user_activity: User activity level
        
    Returns:
        Efficiency score (0-1)
    """
    # Base efficiency based on consumption
    base_efficiency = 1.0 - min(1.0, total_consumption / 10000)  # Assume 10kW is max reasonable consumption
    
    # Peak demand efficiency
    peak_efficiency = 1.0
    if peak_demand_history:
        avg_demand = sum(peak_demand_history) / len(peak_demand_history)
        if total_consumption > avg_demand:
            peak_efficiency = max(0, 1 - (total_consumption - avg_demand) / avg_demand)
    
    # Weather-adjusted efficiency
    weather_efficiency = 1.0
    if weather_state['temperature'] < 10 or weather_state['temperature'] > 30:
        # More lenient during extreme weather
        weather_efficiency = 0.8
    
    # Activity-adjusted efficiency
    activity_efficiency = 1.0
    if user_activity > 0.5:
        # More lenient during high activity
        activity_efficiency = 0.9
    
    # Combine scores with weights
    efficiency_score = (
        0.4 * base_efficiency +
        0.3 * peak_efficiency +
        0.2 * weather_efficiency +
        0.1 * activity_efficiency
    )
    
    return float(np.clip(efficiency_score, 0, 1))

def normalize_state(state: np.ndarray, config) -> np.ndarray:
    """
    Durum vektörünü normalize eder.
    
    Args:
        state: Ham durum vektörü
        config: Yapılandırma nesnesi
        
    Returns:
        Normalize edilmiş durum vektörü
    """
    normalized = np.zeros_like(state)
    
    # Saati normalize et (0-23 -> 0-1)
    normalized[0] = state[0] / 24.0
    
    # Sıcaklığı normalize et
    normalized[1] = (state[1] - config.MIN_TEMPERATURE) / (config.MAX_TEMPERATURE - config.MIN_TEMPERATURE)
    
    # Cihaz durumlarını normalize et
    for i, appliance in enumerate(config.APPLIANCES, start=2):
        if appliance.control_type != "fixed":
            normalized[i] = (state[i] - appliance.min_value) / (appliance.max_value - appliance.min_value)
    
    return normalized

def set_seed(seed: int) -> None:
    """
    Set random seed for reproducibility.
    
    Args:
        seed: Random seed value
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False 