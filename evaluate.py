import gym
import numpy as np
import torch
from env.energy_env import EnergyEnv
from agents.ddpg_agent import DDPGAgent
from config.config import Config
from utils.utils import setup_logging, set_seed
import logging
import matplotlib.pyplot as plt
from datetime import datetime
import os

def evaluate_model(model_path: str, num_episodes: int = 10):
    """Eğitilmiş modeli değerlendirir."""
    setup_logging()
    
    # Yapılandırmayı yükle
    config = Config()
    
    # Sabit rastgele sayı üreteci
    set_seed(42)
    
    # Ortamı oluştur
    env = EnergyEnv(config)
    
    # Ajanı oluştur ve modeli yükle
    agent = DDPGAgent(
        state_dim=config.get_observation_space_dim(),
        action_dim=config.get_action_space_dim(),
        config=config
    )
    agent.load(model_path)
    
    # Değerlendirme metrikleri
    total_rewards = []
    daily_costs = []
    appliance_usage = {appliance.name: [] for appliance in config.APPLIANCES}
    
    for episode in range(num_episodes):
        state = env.reset()
        episode_reward = 0
        daily_cost = 0
        
        for step in range(config.MAX_EPISODE_STEPS):
            # Eylem seç (gürültü olmadan)
            action = agent.select_action(state, add_noise=False)
            
            # Ortamda bir adım ilerle
            next_state, reward, done, info = env.step(action)
            
            # Metrikleri güncelle
            episode_reward += reward
            daily_cost += info['total_cost']
            
            # Cihaz kullanımını kaydet
            for appliance in config.APPLIANCES:
                appliance_usage[appliance.name].append(env.appliance_states[appliance.name])
            
            state = next_state
            
            if done:
                break
        
        total_rewards.append(episode_reward)
        daily_costs.append(daily_cost)
        
        logging.info(f"Evaluation Episode {episode + 1}/{num_episodes}")
        logging.info(f"Total Reward: {episode_reward:.2f}")
        logging.info(f"Daily Cost: {daily_cost:.2f} TL")
    
    # Sonuçları görselleştir
    plot_results(total_rewards, daily_costs, appliance_usage)

def plot_results(total_rewards: list, daily_costs: list, appliance_usage: dict):
    """Değerlendirme sonuçlarını görselleştirir."""
    # Grafikler için dizin oluştur
    plots_dir = "plots"
    if not os.path.exists(plots_dir):
        os.makedirs(plots_dir)
    
    # Toplam ödül grafiği
    plt.figure(figsize=(10, 5))
    plt.plot(total_rewards)
    plt.title("Toplam Ödül Değerlendirmesi")
    plt.xlabel("Bölüm")
    plt.ylabel("Toplam Ödül")
    plt.savefig(os.path.join(plots_dir, "total_rewards.png"))
    plt.close()
    
    # Günlük maliyet grafiği
    plt.figure(figsize=(10, 5))
    plt.plot(daily_costs)
    plt.title("Günlük Enerji Maliyeti")
    plt.xlabel("Gün")
    plt.ylabel("Maliyet (TL)")
    plt.savefig(os.path.join(plots_dir, "daily_costs.png"))
    plt.close()
    
    # Cihaz kullanım grafikleri
    for appliance_name, usage in appliance_usage.items():
        plt.figure(figsize=(10, 5))
        plt.plot(usage)
        plt.title(f"{appliance_name} Kullanımı")
        plt.xlabel("Zaman Adımı")
        plt.ylabel("Kullanım Oranı")
        plt.savefig(os.path.join(plots_dir, f"{appliance_name}_usage.png"))
        plt.close()

if __name__ == "__main__":
    # En son kaydedilen modeli değerlendir
    model_dir = "models"
    if os.path.exists(model_dir):
        model_files = [f for f in os.listdir(model_dir) if f.endswith('.pt')]
        if model_files:
            latest_model = max(model_files, key=lambda x: os.path.getctime(os.path.join(model_dir, x)))
            evaluate_model(os.path.join(model_dir, latest_model))
        else:
            logging.error("Model dosyası bulunamadı!")
    else:
        logging.error("Model dizini bulunamadı!") 