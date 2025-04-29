from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

@dataclass
class ApplianceConfig:
    name: str
    max_power: float  # Watt
    control_type: str  # 'fixed', 'mode_control', 'schedulable', 'user_controlled', 'optional_control', 'time_based'
    priority: float = 0.0  # 0-1 arası öncelik
    comfort_impact: float = 0.0  # Konfor etkisi
    usage_pattern: List[float] = None  # 24 saatlik kullanım deseni
    standby_power: float = 0.0  # Bekleme modu güç tüketimi
    startup_power: float = 0.0  # Başlangıç anındaki ekstra güç tüketimi
    usage_duration: int = 0  # Kullanım süresi (dakika)

class Config:
    """Yapılandırma parametreleri."""
    
    def __init__(self):
        # Ortam parametreleri
        self.TIME_STEPS_PER_DAY = 24
        self.MAX_EPISODE_STEPS = 24 * 30  # 30 günlük simülasyon
        self.TIME_STEP_MINUTES = 60  # Her adımın dakika cinsinden süresi
        
        # Cihaz parametreleri
        self.APPLIANCES = {
            'hvac': ApplianceConfig(
                name='hvac',
                max_power=2000,
                control_type='mode_control',
                priority=0.8,
                comfort_impact=0.9,
                usage_pattern=[0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7,
                              0.8, 0.9, 1.0, 1.0, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3],
                standby_power=10.0,
                startup_power=1800.0
            ),
            'water_heater': ApplianceConfig(
                name='water_heater',
                max_power=1500,
                control_type='schedulable',
                priority=0.7,
                comfort_impact=0.6,
                usage_pattern=[0.1] * 24,
                standby_power=5.0,
                startup_power=2250.0,
                usage_duration=60
            ),
            'lights': ApplianceConfig(
                name='lights',
                max_power=500,
                control_type='mode_control',
                priority=0.6,
                comfort_impact=0.7,
                usage_pattern=[0.1, 0.1, 0.1, 0.1, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8,
                              0.9, 1.0, 1.0, 1.0, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3],
                standby_power=0.0
            ),
            'refrigerator': ApplianceConfig(
                name='refrigerator',
                max_power=150,
                control_type='fixed',
                priority=0.9,
                comfort_impact=0.4,
                usage_pattern=[1.0] * 24,
                standby_power=5.0
            ),
            'washer': ApplianceConfig(
                name='washer',
                max_power=500,
                control_type='schedulable',
                priority=0.5,
                comfort_impact=0.3,
                usage_pattern=[0.1] * 24,
                standby_power=2.0,
                startup_power=750.0,
                usage_duration=120
            ),
            'dryer': ApplianceConfig(
                name='dryer',
                max_power=1000,
                control_type='schedulable',
                priority=0.4,
                comfort_impact=0.2,
                usage_pattern=[0.1] * 24,
                standby_power=3.0,
                startup_power=1500.0,
                usage_duration=90
            )
        }
        
        # Fiyatlandırma parametreleri
        self.DEFAULT_PRICE_PER_KWH = 0.15  # TL/kWh
        self.PEAK_PRICE_MULTIPLIER = 2.0
        self.PEAK_HOURS = [9, 10, 11, 17, 18, 19, 20]  # Peak saatler
        self.TARIFF_PERIODS = {
            'T1': {'start': 7, 'end': 18, 'price': 3.09},  # Gündüz tarifesi
            'T2': {'start': 18, 'end': 23, 'price': 4.91},  # Puant tarifesi
        
        # Hava durumu parametreleri
        self.MIN_TEMPERATURE = 0  # Celsius
        self.MAX_TEMPERATURE = 40  # Celsius
        self.MIN_HUMIDITY = 20  # %
        self.MAX_HUMIDITY = 80  # %
        self.MIN_SOLAR = 0  # W/m²
        self.MAX_SOLAR = 1000  # W/m²
        self.TEMPERATURE_STD = 5.0  # °C
        self.HUMIDITY_STD = 10.0  # %
        self.SOLAR_STD = 100.0  # W/m²
        
        # Konfor parametreleri
        self.IDEAL_TEMPERATURE = 22  # Celsius
        self.TEMPERATURE_TOLERANCE = 2  # Celsius
        self.IDEAL_HUMIDITY = 50  # %
        self.HUMIDITY_TOLERANCE = 10  # %
        
        # Rastgele tüketim parametreleri
        self.BASE_RANDOM_CONSUMPTION = 100.0  # Watt
        self.RANDOM_CONSUMPTION_STD = 50.0  # Watt
        self.CONSUMPTION_TREND_CHANGE_PROB = 0.1
        self.MAX_TREND_DURATION = 24
        self.TREND_AMPLITUDE = 200.0
        
        # Tepe yük parametreleri
        self.PEAK_DEMAND_WINDOW = 4  # Tepe yük hesaplama penceresi (saat)
        self.PEAK_DEMAND_THRESHOLD = 5000.0  # Tepe yük eşiği (Watt)
        self.PEAK_DEMAND_PENALTY = 0.5  # Tepe yük ceza katsayısı
        
        # Kullanıcı davranış parametreleri
        self.USER_ACTIVITY_PROB = 0.3  # Kullanıcı aktivite olasılığı
        self.USER_ACTIVITY_IMPACT = 0.5  # Kullanıcı aktivitesinin tüketime etkisi
        
        # Eğitim parametreleri
        self.MAX_EPISODES = 1000
        self.EARLY_STOPPING_PATIENCE = 50
        self.EARLY_STOPPING_MIN_DELTA = 0.01
        self.SAVE_INTERVAL = 10
        self.VALIDATION_INTERVAL = 10
        
        # Curriculum learning parametreleri
        self.INITIAL_DIFFICULTY = 0.1
        self.MAX_DIFFICULTY = 1.0
        self.DIFFICULTY_STEP = 0.1
        self.IMPROVEMENT_THRESHOLD = 0.05
        self.MAX_EPISODES_AT_DIFFICULTY = 50
        
        # RL parametreleri
        self.GAMMA = 0.99
        self.TAU = 0.001
        self.BATCH_SIZE = 128
        self.BUFFER_SIZE = 200000
        self.ACTOR_LEARNING_RATE = 1e-4
        self.CRITIC_LEARNING_RATE = 1e-3
        self.NOISE_STD = 0.2
        self.NOISE_DECAY = 0.995
        self.UPDATE_EVERY = 1
        self.WARMUP_STEPS = 1000
        
        # Ödül ağırlıkları
        self.COST_WEIGHT = 1.0
        self.COMFORT_WEIGHT = 0.8
        self.EFFICIENCY_WEIGHT = 0.5
        self.PEAK_PENALTY_WEIGHT = 0.3
        self.TASK_COMPLETION_REWARD = 10.0
        self.STABILITY_BONUS = 0.1
        
        # Yeni ödül parametreleri
        self.STABILITY_WEIGHT = 0.2
        self.TASK_WEIGHT = 0.3
        self.BALANCE_WEIGHT = 0.1
        self.SATISFACTION_WEIGHT = 0.2
        
        # Ödül eşikleri
        self.MIN_STABILITY_VARIANCE = 100.0
        self.MAX_STABILITY_VARIANCE = 1000.0
        self.MIN_BALANCE_RATIO = 0.3
        self.MAX_BALANCE_RATIO = 0.8
        self.MIN_SATISFACTION_SCORE = 0.4
        self.MAX_SATISFACTION_SCORE = 0.9
        
        # Ödül ölçeklendirme
        self.REWARD_SCALING = 1.0
        self.PENALTY_SCALING = 1.0
        self.BONUS_SCALING = 1.0
        
        # Logging ve model kaydetme
        self.LOG_DIR = 'logs'
        self.MODEL_DIR = 'models'
        self.DATA_DIR = 'data'
    
    def get_observation_space_dim(self) -> int:
        """Gözlem uzayının boyutunu döndürür."""
        return (
            len(self.APPLIANCES) +  # Cihaz durumları
            1 +  # Saat
            3 +  # Sıcaklık, nem, güneş ışınımı
            1 +  # Kullanıcı aktivitesi
            1   # Tepe yük geçmişi
        )
    
    def get_action_space_dim(self) -> int:
        """Eylem uzayının boyutunu döndürür."""
        return len([a for a in self.APPLIANCES.values() 
                   if a.control_type in ['mode_control', 'schedulable']])
    
    def get_appliance_bounds(self) -> Tuple[List[float], List[float]]:
        """Cihaz güç sınırlarını döndürür."""
        controllable_appliances = [a for a in self.APPLIANCES.values() 
                                 if a.control_type in ['mode_control', 'schedulable']]
        lower_bounds = [0.0] * len(controllable_appliances)
        upper_bounds = [a.max_power for a in controllable_appliances]
        return lower_bounds, upper_bounds 