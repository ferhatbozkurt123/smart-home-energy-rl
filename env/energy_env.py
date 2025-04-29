import numpy as np
import gym
from gym import spaces
from typing import Dict, List, Tuple, Optional
from .simulators import WeatherSimulator, TariffManager, UserPreferences
from config import Config
from utils.utils import simulate_temperature, calculate_energy_cost, simulate_weather, calculate_appliance_priority, calculate_comfort_score, calculate_energy_efficiency
import torch

class EnergyEnv(gym.Env):
    """Custom Gym environment for energy management in a smart home."""
    
    def __init__(self, config: Config):
        """Initialize the environment."""
        super().__init__()
        self.config = config
        self.difficulty = 0.0  # Default difficulty level
        
        self.current_step = 0
        self.total_consumption = 0
        self.appliance_states = {appliance: 0.0 for appliance in config.APPLIANCES.keys()}
        self.weather = WeatherSimulator()
        self.tariff = TariffManager()
        self.user = UserPreferences()
        
        # Initialize histories
        self.consumption_history = []
        self.cost_history = []
        self.comfort_history = []
        self.efficiency_history = []
        
        # Define action and observation spaces
        self.action_space = spaces.Box(
            low=-1,
            high=1,
            shape=(len(config.APPLIANCES),),
            dtype=np.float32
        )
        
        # Observation space includes:
        # - Current time (hour)
        # - Weather conditions (temperature, humidity)
        # - Current tariff rate
        # - User preferences
        # - Appliance states
        # - Historical consumption
        obs_dim = (
            1 +  # Time
            2 +  # Weather
            1 +  # Tariff
            len(config.USER_PREFERENCES) +  # User preferences
            len(config.APPLIANCES) +  # Appliance states
            self.config.HISTORY_WINDOW  # Historical consumption
        )
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32
        )
        
        # Initialize environment state
        self.current_step = 0
        self.weather_state = {'temperature': 20.0, 'humidity': 0.5}
        self.user_activity = 0.0
        self.appliance_states = {appliance: 0.0 for appliance in self.config.APPLIANCES}
        self.peak_demand = 0.0
        self.last_actions = {appliance: 0.0 for appliance in self.config.APPLIANCES}
        self.completed_tasks = set()
        self.consumption_history = []  # Track energy consumption history
        
        # Set initial random seeds
        self.np_random = np.random.default_rng()
        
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
        
        return self._get_state()
    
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
        """Calculate total energy consumption."""
        total_consumption = 0.0
        for appliance, state in self.appliance_states.items():
            power_range = self.config.APPLIANCES[appliance]['power_range']
            # Convert state from [0, 1] to actual power consumption
            consumption = state * (power_range[1] - power_range[0]) + power_range[0]
            total_consumption += consumption
        return total_consumption
    
    def _get_state(self) -> np.ndarray:
        """Get current state observation."""
        hour = self.current_step % 24
        temperature, humidity = self.weather.step()
        self.user.update(hour)
        
        # Normalize time to [0, 1]
        normalized_time = hour / 24.0
        
        # Normalize temperature to [0, 1]
        normalized_temp = (temperature - 10) / 25.0  # Temperature range: 10-35°C
        
        # Get current electricity rate
        rate = self.tariff.get_current_rate(hour)
        normalized_rate = rate / 0.3  # Assuming maximum rate is $0.3/kWh
        
        # Get user preferences
        user_prefs = list(self.config.USER_PREFERENCES.values())
        
        # Get appliance states
        appliance_states = list(self.appliance_states.values())
        
        # Get consumption history
        if len(self.consumption_history) < self.config.HISTORY_WINDOW:
            history = [0.0] * self.config.HISTORY_WINDOW
            if self.consumption_history:
                history[-len(self.consumption_history):] = [
                    c / 10000.0 for c in self.consumption_history
                ]
        else:
            history = [
                c / 10000.0 for c in self.consumption_history[-self.config.HISTORY_WINDOW:]
            ]
        
        # Combine all components
        state = np.concatenate([
            [normalized_time],
            [normalized_temp, humidity],
            [normalized_rate],
            user_prefs,
            appliance_states,
            history
        ])
        
        return state.astype(np.float32)
    
    def _calculate_reward(self) -> float:
        """
        Calculate the reward for the current state with advanced reward mechanism.
        
        Returns:
            float: Total reward
        """
        # Temel ödül bileşenleri
        cost_penalty = self._calculate_cost_penalty()
        comfort_penalty = self._calculate_comfort_penalty()
        efficiency_score = self._calculate_efficiency_score()
        peak_penalty = self._calculate_peak_penalty()
        
        # Yeni ödül bileşenleri
        stability_bonus = self._calculate_stability_bonus()
        task_completion_bonus = self._calculate_task_completion_bonus()
        energy_balance_bonus = self._calculate_energy_balance_bonus()
        user_satisfaction_bonus = self._calculate_user_satisfaction_bonus()
        tariff_optimization_bonus = self._calculate_tariff_optimization_bonus()
        appliance_usage_bonus = self._calculate_appliance_usage_bonus()
        weather_adaptation_bonus = self._calculate_weather_adaptation_bonus()
        
        # Tarife bazlı ağırlıklar
        tariff_info = self._get_current_tariff_info()
        current_tariff = tariff_info['current_tariff']
        
        # Zorluk seviyesine göre temel ağırlıklar
        base_cost_weight = self.config.COST_WEIGHT * (1.0 + 0.2 * self.difficulty)
        base_comfort_weight = self.config.COMFORT_WEIGHT * (1.0 + 0.1 * self.difficulty)
        base_efficiency_weight = self.config.EFFICIENCY_WEIGHT * (1.0 + 0.15 * self.difficulty)
        
        # Tarife bazlı ağırlık ayarlamaları
        if current_tariff == 'T2':  # Puant tarifesi
            cost_weight = base_cost_weight * 1.5
            comfort_weight = base_comfort_weight * 0.8
            efficiency_weight = base_efficiency_weight * 1.2
        elif current_tariff == 'T3':  # Gece tarifesi
            cost_weight = base_cost_weight * 0.7
            comfort_weight = base_comfort_weight * 1.2
            efficiency_weight = base_efficiency_weight * 0.9
        else:  # Gündüz tarifesi
            cost_weight = base_cost_weight
            comfort_weight = base_comfort_weight
            efficiency_weight = base_efficiency_weight
        
        # Diğer ağırlıklar
        peak_weight = self.config.PEAK_PENALTY_WEIGHT * (1.0 + 0.1 * self.difficulty)
        stability_weight = 0.2 + 0.1 * self.difficulty
        task_weight = 0.3 + 0.2 * self.difficulty
        balance_weight = 0.1 + 0.1 * self.difficulty
        satisfaction_weight = 0.2 + 0.1 * self.difficulty
        tariff_opt_weight = 0.3 + 0.2 * self.difficulty
        appliance_weight = 0.2 + 0.1 * self.difficulty
        weather_weight = 0.15 + 0.1 * self.difficulty
        
        # Toplam ödül hesaplama
        total_reward = (
            -cost_weight * cost_penalty +
            comfort_weight * (1.0 - comfort_penalty) +
            efficiency_weight * efficiency_score +
            -peak_weight * peak_penalty +
            stability_weight * stability_bonus +
            task_weight * task_completion_bonus +
            balance_weight * energy_balance_bonus +
            satisfaction_weight * user_satisfaction_bonus +
            tariff_opt_weight * tariff_optimization_bonus +
            appliance_weight * appliance_usage_bonus +
            weather_weight * weather_adaptation_bonus
        )
        
        # Tarife değişimine yakın bonus
        if tariff_info['minutes_to_next'] < 60:
            next_tariff = tariff_info['next_tariff']
            if next_tariff == 'T2':  # Puant tarifesine geçiş
                total_reward *= 1.2
            elif next_tariff == 'T3':  # Gece tarifesine geçiş
                total_reward *= 1.1
        
        # Uzun vadeli planlama bonusu
        if self._is_long_term_planning_effective():
            total_reward *= 1.1
        
        return total_reward
    
    def _calculate_max_consumption(self) -> float:
        """Calculate maximum possible energy consumption."""
        max_consumption = 0.0
        for appliance in self.config.APPLIANCES:
            power_range = self.config.APPLIANCES[appliance]['power_range']
            max_consumption += power_range[1]
        return max_consumption
    
    def _calculate_cost_penalty(self) -> float:
        """Calculate cost penalty based on current consumption and tariff."""
        hour = self.current_step % 24
        rate = self.tariff.get_current_rate(hour)
        current_consumption = self.consumption_history[-1] if self.consumption_history else 0
        
        # Calculate cost in dollars (consumption in watts, rate in $/kWh)
        cost = (current_consumption / 1000.0) * rate  # Convert W to kW
        
        # Normalize by maximum possible cost
        max_cost = (self._calculate_max_consumption() / 1000.0) * self.tariff.peak_rate_multiplier * self.tariff.current_rate
        
        return cost / max_cost
    
    def _get_current_tariff_info(self) -> Dict:
        """
        Get information about current tariff period.
        
        Returns:
            Dict: Current tariff information
        """
        hour = self.current_step % 24
        current_tariff = None
        next_tariff = None
        minutes_to_next = 0
        
        # Find current tariff
        for tariff, period in self.config.TARIFF_PERIODS.items():
            if period['start'] <= period['end']:
                if period['start'] <= hour < period['end']:
                    current_tariff = tariff
                    minutes_to_next = (period['end'] - hour) * 60
                    break
            else:
                if hour >= period['start'] or hour < period['end']:
                    current_tariff = tariff
                    if hour >= period['start']:
                        minutes_to_next = (24 - hour + period['end']) * 60
                    else:
                        minutes_to_next = (period['end'] - hour) * 60
                    break
        
        # Find next tariff
        tariffs = list(self.config.TARIFF_PERIODS.keys())
        current_index = tariffs.index(current_tariff)
        next_tariff = tariffs[(current_index + 1) % len(tariffs)]
        
        return {
            'current_tariff': current_tariff,
            'next_tariff': next_tariff,
            'minutes_to_next': minutes_to_next,
            'current_price': self.config.TARIFF_PERIODS[current_tariff]['price'],
            'next_price': self.config.TARIFF_PERIODS[next_tariff]['price']
        }
    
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
    
    def _calculate_stability_bonus(self) -> float:
        """
        Calculate bonus for stable energy consumption.
        
        Returns:
            float: Stability bonus
        """
        if len(self.peak_demand_history) < 2:
            return 0.0
        
        # Son 24 saatlik tüketim varyansını hesapla
        recent_consumption = self.peak_demand_history[-24:]
        if len(recent_consumption) < 2:
            return 0.0
        
        variance = np.var(recent_consumption)
        max_variance = 1000.0  # Maksimum kabul edilebilir varyans
        
        # Varyans ne kadar düşükse bonus o kadar yüksek
        stability_bonus = max(0.0, 1.0 - (variance / max_variance))
        return stability_bonus
    
    def _calculate_task_completion_bonus(self) -> float:
        """Calculate bonus for completing scheduled tasks."""
        score = 0.0
        total_priority = 0.0
        
        for appliance, state in self.appliance_states.items():
            priority = self.config.APPLIANCES[appliance]['priority']
            # Higher score for high-priority appliances running at appropriate times
            score += priority * state * self.user.activity_level
            total_priority += priority
        
        return score / total_priority if total_priority > 0 else 0.0
    
    def _calculate_energy_balance_bonus(self) -> float:
        """
        Calculate bonus for maintaining energy balance.
        
        Returns:
            float: Energy balance bonus
        """
        # Üretim ve tüketim dengesini hesapla
        production = self.weather_state['solar_radiation']
        consumption = self._calculate_total_consumption()
        
        # Denge oranı (0-1 arası)
        balance_ratio = min(production / (consumption + 1e-6), 1.0)
        
        # Denge bonusu
        balance_bonus = balance_ratio * 0.5  # Maksimum 0.5 bonus
        
        return balance_bonus
    
    def _calculate_user_satisfaction_bonus(self) -> float:
        """
        Calculate bonus for user satisfaction.
        
        Returns:
            float: User satisfaction bonus
        """
        satisfaction_score = 0.0
        
        # Konfor seviyesi
        comfort_score = 1.0 - self._calculate_comfort_penalty()
        
        # Görev tamamlama oranı
        completed_tasks = sum(1 for a in self.appliance_states.values() 
                             if a > 0.5)
        total_tasks = sum(1 for a in self.appliance_states.values())
        task_completion_ratio = completed_tasks / (total_tasks + 1e-6)
        
        # Maliyet etkinliği
        cost_score = 1.0 - min(self._calculate_cost_penalty(), 1.0)
        
        # Kullanıcı memnuniyet skoru
        satisfaction_score = (
            0.4 * comfort_score +
            0.3 * task_completion_ratio +
            0.3 * cost_score
        )
        
        return satisfaction_score
    
    def _calculate_tariff_optimization_bonus(self) -> float:
        """
        Calculate bonus for optimal tariff usage.
        
        Returns:
            float: Tariff optimization bonus
        """
        tariff_info = self._get_current_tariff_info()
        current_tariff = tariff_info['current_tariff']
        
        # Tüketim oranı
        consumption_ratio = self._calculate_total_consumption() / self._calculate_max_consumption()
        
        # Tarife bazlı optimal tüketim hedefleri
        if current_tariff == 'T2':  # Puant tarifesi
            target_ratio = 0.3  # Düşük tüketim hedefi
        elif current_tariff == 'T3':  # Gece tarifesi
            target_ratio = 0.8  # Yüksek tüketim hedefi
        else:  # Gündüz tarifesi
            target_ratio = 0.5  # Orta tüketim hedefi
        
        # Hedef tüketime yakınlık bonusu
        ratio_diff = abs(consumption_ratio - target_ratio)
        optimization_bonus = max(0.0, 1.0 - ratio_diff)
        
        return optimization_bonus
    
    def _calculate_appliance_usage_bonus(self) -> float:
        """Calculate bonus for efficient appliance usage."""
        score = 0.0
        total_weight = 0.0
        
        for appliance, state in self.appliance_states.items():
            config = self.config.APPLIANCES[appliance]
            weight = config['comfort_impact']
            
            # Calculate usage efficiency
            if state > 0:  # If appliance is being used
                # Higher score for using appliance during appropriate activity levels
                usage_score = 1 - abs(state - self.user.activity_level)
                # Higher score for using appliance within power range
                power_range = config['power_range']
                power = state * (power_range[1] - power_range[0]) + power_range[0]
                power_score = 1 - (power - power_range[0]) / (power_range[1] - power_range[0])
                score += weight * (0.7 * usage_score + 0.3 * power_score)
            else:
                # Small bonus for keeping unused appliances off
                score += weight * 0.1
            
            total_weight += weight
        
        return score / total_weight if total_weight > 0 else 0.0
    
    def _calculate_weather_adaptation_bonus(self) -> float:
        """
        Calculate bonus for weather-adaptive behavior.
        
        Returns:
            float: Weather adaptation bonus
        """
        # Hava durumu bazlı adaptasyon
        temperature = self.weather_state['temperature']
        solar_radiation = self.weather_state['solar_radiation']
        
        # Sıcaklık adaptasyonu
        temp_diff = abs(temperature - self.config.IDEAL_TEMPERATURE)
        temp_adaptation = max(0.0, 1.0 - (temp_diff / 10.0))
        
        # Güneş ışınımı adaptasyonu
        solar_ratio = min(solar_radiation / self.config.MAX_SOLAR, 1.0)
        solar_adaptation = solar_ratio
        
        # Toplam adaptasyon bonusu
        adaptation_bonus = 0.6 * temp_adaptation + 0.4 * solar_adaptation
        
        return adaptation_bonus
    
    def _is_long_term_planning_effective(self) -> bool:
        """
        Check if long-term planning is effective.
        
        Returns:
            bool: True if long-term planning is effective
        """
        # Son 24 saatlik tüketim trendi
        if len(self.consumption_history) < 24:
            return False
        
        recent_consumption = self.consumption_history[-24:]
        consumption_trend = np.polyfit(range(24), recent_consumption, 1)[0]
        
        # Son 24 saatlik maliyet trendi
        recent_costs = [self._calculate_cost_penalty() for _ in range(24)]
        cost_trend = np.polyfit(range(24), recent_costs, 1)[0]
        
        # Trend analizi
        is_consumption_stable = abs(consumption_trend) < 100  # 100W/saat'ten az değişim
        is_cost_decreasing = cost_trend < 0
        
        return is_consumption_stable and is_cost_decreasing
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Take a step in the environment.
        
        Args:
            action: Array of actions for each appliance
            
        Returns:
            next_state: Next state observation
            reward: Reward for the action
            done: Whether the episode is done
            info: Additional information
        """
        # Update time step
        self.current_step += 1
        
        # Convert action to numpy array if it's not already
        if isinstance(action, torch.Tensor):
            action = action.detach().cpu().numpy()
        elif not isinstance(action, np.ndarray):
            action = np.array(action, dtype=np.float32)
        
        # Ensure action is 1D array
        if len(action.shape) > 1:
            action = action.flatten()
        
        # Update appliance states
        for i, appliance in enumerate(self.appliance_states.keys()):
            # Ensure action is within bounds
            action_value = float(np.clip(action[i], -1, 1))
            # Convert from [-1, 1] to [0, 1] range
            normalized_action = (action_value + 1) / 2
            self.appliance_states[appliance] = normalized_action
        
        # Calculate energy consumption and costs
        consumption = self._calculate_total_consumption()
        cost = self._calculate_cost_penalty()
        comfort = self._calculate_comfort_penalty()
        efficiency = self._calculate_efficiency_score()
        
        # Update history
        self.consumption_history.append(consumption)
        self.cost_history.append(cost)
        self.comfort_history.append(comfort)
        self.efficiency_history.append(efficiency)
        
        # Calculate reward components
        peak_penalty = self._calculate_peak_penalty()
        stability = self._calculate_stability_bonus()
        task_completion = self._calculate_task_completion_bonus()
        energy_balance = self._calculate_energy_balance_bonus()
        user_satisfaction = self._calculate_user_satisfaction_bonus()
        tariff_optimization = self._calculate_tariff_optimization_bonus()
        appliance_usage = self._calculate_appliance_usage_bonus()
        weather_adaptation = self._calculate_weather_adaptation_bonus()
        
        # Calculate total reward
        reward = (
            -cost * self.config.COST_WEIGHT +
            comfort * self.config.COMFORT_WEIGHT +
            -peak_penalty * self.config.PEAK_PENALTY_WEIGHT +
            stability * self.config.STABILITY_WEIGHT +
            task_completion * self.config.TASK_COMPLETION_WEIGHT +
            energy_balance * self.config.ENERGY_BALANCE_WEIGHT +
            user_satisfaction * self.config.USER_SATISFACTION_WEIGHT +
            tariff_optimization * self.config.TARIFF_OPTIMIZATION_WEIGHT +
            appliance_usage * self.config.APPLIANCE_USAGE_WEIGHT +
            weather_adaptation * self.config.WEATHER_ADAPTATION_WEIGHT +
            efficiency * self.config.EFFICIENCY_WEIGHT
        )
        
        # Check if episode is done
        done = self.current_step >= self.config.MAX_STEPS
        
        # Get next state
        next_state = self._get_state()
        
        # Additional info
        info = {
            'consumption': consumption,
            'cost': cost,
            'comfort': comfort,
            'efficiency': efficiency,
            'peak_penalty': peak_penalty,
            'stability': stability,
            'task_completion': task_completion,
            'energy_balance': energy_balance,
            'user_satisfaction': user_satisfaction,
            'tariff_optimization': tariff_optimization,
            'appliance_usage': appliance_usage,
            'weather_adaptation': weather_adaptation
        }
        
        return next_state, reward, done, info
    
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
    
    def set_difficulty(self, difficulty: float) -> None:
        """
        Set environment difficulty.
        
        Args:
            difficulty: Difficulty level between 0 and 1
        """
        self.difficulty = difficulty
        
        # Adjust environment parameters based on difficulty
        self.price_volatility = 0.1 + 0.4 * difficulty  # 0.1 to 0.5
        self.weather_volatility = 0.1 + 0.4 * difficulty  # 0.1 to 0.5
        print(f"Efficiency Score: {self._calculate_efficiency_score():.2f}")
    
    def _calculate_efficiency_score(self) -> float:
        """Calculate the efficiency score based on energy usage patterns."""
        # Get current consumption
        current_consumption = self._calculate_total_consumption()
        
        # Get maximum possible consumption
        max_consumption = self._calculate_max_consumption()
        
        # Calculate efficiency as ratio of current to maximum consumption
        efficiency = 1.0 - (current_consumption / max_consumption)
        
        # Ensure efficiency is between 0 and 1
        efficiency = max(0.0, min(1.0, efficiency))
        
        return efficiency 