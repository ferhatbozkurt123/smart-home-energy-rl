import streamlit as st
import json
import os
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from config import Config

def load_analysis_data(analysis_dir: str) -> dict:
    """Load analysis data from JSON files."""
    data = {}
    files = {
        'device_schedules': 'device_schedules.json',
        'environment_states': 'environment_states.json',
        'performance_metrics': 'performance_metrics.json',
        'summary': 'summary.json'
    }
    
    for key, filename in files.items():
        filepath = os.path.join(analysis_dir, filename)
        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                data[key] = json.load(f)
    
    return data

def plot_device_schedules(data: dict) -> None:
    """Plot device usage schedules."""
    st.subheader("Cihaz Kullanım Zamanlamaları")
    
    for appliance, schedules in data['device_schedules'].items():
        st.write(f"### {appliance}")
        
        # Convert schedules to DataFrame
        df = pd.DataFrame()
        for episode_idx, episode_schedule in enumerate(schedules):
            df_episode = pd.DataFrame({
                'hour': episode_schedule,
                'episode': [episode_idx] * len(episode_schedule),
                'active': [1] * len(episode_schedule)
            })
            df = pd.concat([df, df_episode])
        
        # Create heatmap
        fig = px.density_heatmap(
            df,
            x='hour',
            y='episode',
            z='active',
            title=f'{appliance} Kullanım Yoğunluğu',
            labels={'hour': 'Saat', 'episode': 'Bölüm', 'active': 'Aktiflik'}
        )
        st.plotly_chart(fig)

def plot_environment_states(data: dict) -> None:
    """Plot environment states."""
    st.subheader("Ortam Değişkenleri")
    
    # Convert environment states to DataFrame
    df = pd.DataFrame()
    for episode_idx, episode_states in enumerate(data['environment_states']):
        df_episode = pd.DataFrame(episode_states)
        df_episode['episode'] = episode_idx
        df = pd.concat([df, df_episode])
    
    # Plot temperature
    fig_temp = px.line(
        df,
        x='hour',
        y='weather.temperature',
        color='episode',
        title='Sıcaklık Değişimi',
        labels={'hour': 'Saat', 'weather.temperature': 'Sıcaklık (°C)', 'episode': 'Bölüm'}
    )
    st.plotly_chart(fig_temp)
    
    # Plot user activity
    fig_activity = px.line(
        df,
        x='hour',
        y='user_activity',
        color='episode',
        title='Kullanıcı Aktivitesi',
        labels={'hour': 'Saat', 'user_activity': 'Aktivite Seviyesi', 'episode': 'Bölüm'}
    )
    st.plotly_chart(fig_activity)
    
    # Plot tariff periods
    fig_tariff = px.line(
        df,
        x='hour',
        y='tariff',
        color='episode',
        title='Tarife Dönemleri',
        labels={'hour': 'Saat', 'tariff': 'Tarife', 'episode': 'Bölüm'}
    )
    st.plotly_chart(fig_tariff)

def plot_performance_metrics(data: dict) -> None:
    """Plot performance metrics."""
    st.subheader("Performans Metrikleri")
    
    # Convert metrics to DataFrame
    df = pd.DataFrame(data['performance_metrics'])
    
    # Create metrics dashboard
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Ortalama Ödül", f"{df['avg_reward'].mean():.2f}")
    with col2:
        st.metric("Ortalama Maliyet", f"{df['avg_cost'].mean():.2f}")
    with col3:
        st.metric("Ortalama Konfor", f"{df['avg_comfort'].mean():.2f}")
    with col4:
        st.metric("Ortalama Verimlilik", f"{df['avg_efficiency'].mean():.2f}")
    
    # Plot metrics over episodes
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        y=df['avg_reward'],
        name='Ödül',
        mode='lines+markers'
    ))
    
    fig.add_trace(go.Scatter(
        y=df['avg_cost'],
        name='Maliyet',
        mode='lines+markers'
    ))
    
    fig.add_trace(go.Scatter(
        y=df['avg_comfort'],
        name='Konfor',
        mode='lines+markers'
    ))
    
    fig.add_trace(go.Scatter(
        y=df['avg_efficiency'],
        name='Verimlilik',
        mode='lines+markers'
    ))
    
    fig.update_layout(
        title='Bölümler Arası Performans Metrikleri',
        xaxis_title='Bölüm',
        yaxis_title='Değer'
    )
    
    st.plotly_chart(fig)

def main():
    st.set_page_config(
        page_title="Akıllı Ev Enerji Yönetimi Analizi",
        page_icon="🏠",
        layout="wide"
    )
    
    st.title("🏠 Akıllı Ev Enerji Yönetimi Analizi")
    
    # Load configuration
    config = Config()
    analysis_dir = os.path.join(config.LOG_DIR, 'model_analysis')
    
    if not os.path.exists(analysis_dir):
        st.error("Analiz verileri bulunamadı. Lütfen önce analiz çalıştırın.")
        return
    
    # Load analysis data
    data = load_analysis_data(analysis_dir)
    
    if not data:
        st.error("Analiz verileri yüklenemedi.")
        return
    
    # Create tabs
    tab1, tab2, tab3 = st.tabs(["Cihaz Kullanımı", "Ortam Değişkenleri", "Performans Metrikleri"])
    
    with tab1:
        plot_device_schedules(data)
    
    with tab2:
        plot_environment_states(data)
    
    with tab3:
        plot_performance_metrics(data)

if __name__ == '__main__':
    main() 