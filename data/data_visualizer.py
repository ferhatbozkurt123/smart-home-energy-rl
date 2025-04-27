import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
import logging
import os
from datetime import datetime
from config import Config
from pathlib import Path

class DataVisualizer:
    """A class for visualizing energy management data."""
    
    def __init__(self, config: Config, logger: Optional[logging.Logger] = None):
        """
        Initialize the DataVisualizer.
        
        Args:
            config: Configuration object containing visualization settings
            logger: Optional logger instance for logging
        """
        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        self.plots_dir = Path(config.PLOT_DIR)
        self.plots_dir.mkdir(parents=True, exist_ok=True)
        
    def plot_training_progress(
        self,
        data: pd.DataFrame,
        metrics: List[str] = ['reward', 'cost', 'comfort', 'efficiency'],
        save_path: Optional[str] = None
    ) -> bool:
        """Plot training progress metrics over episodes."""
        try:
            plt.figure(figsize=(12, 8))
            
            for metric in metrics:
                if metric in data.columns:
                    plt.plot(data['episode'], data[metric], label=metric.capitalize())
            
            plt.xlabel('Episode')
            plt.ylabel('Value')
            plt.title('Training Progress')
            plt.legend()
            plt.grid(True)
            
            if save_path:
                plt.savefig(save_path)
                self.logger.info(f"Saved training progress plot to {save_path}")
            else:
                plt.show()
            
            plt.close()
            return True
            
        except Exception as e:
            self.logger.error(f"Error plotting training progress: {str(e)}")
            return False
    
    def plot_episode_metrics(
        self,
        episode_data: Dict,
        save_path: Optional[str] = None
    ) -> bool:
        """Plot metrics for a specific episode."""
        try:
            metrics = ['reward', 'cost', 'comfort', 'efficiency']
            values = [episode_data.get(metric, 0) for metric in metrics]
            
            plt.figure(figsize=(10, 6))
            bars = plt.bar(metrics, values)
            
            # Add value labels on top of bars
            for bar in bars:
                height = bar.get_height()
                plt.text(
                    bar.get_x() + bar.get_width()/2.,
                    height,
                    f'{height:.2f}',
                    ha='center',
                    va='bottom'
                )
            
            plt.xlabel('Metric')
            plt.ylabel('Value')
            plt.title(f'Episode {episode_data.get("episode", "N/A")} Metrics')
            plt.grid(True, axis='y')
            
            if save_path:
                plt.savefig(save_path)
                self.logger.info(f"Saved episode metrics plot to {save_path}")
            else:
                plt.show()
            
            plt.close()
            return True
            
        except Exception as e:
            self.logger.error(f"Error plotting episode metrics: {str(e)}")
            return False
    
    def plot_energy_consumption(self, data: pd.DataFrame, save_path: Optional[str] = None) -> str:
        """
        Plot energy consumption over time.
        
        Args:
            data: DataFrame containing energy consumption data
            save_path: Optional path to save the plot
            
        Returns:
            Path to the saved plot
        """
        try:
            plt.figure(figsize=(12, 6))
            sns.lineplot(data=data, x='timestamp', y='total_consumption')
            plt.title('Energy Consumption Over Time')
            plt.xlabel('Time')
            plt.ylabel('Energy Consumption (kWh)')
            plt.xticks(rotation=45)
            plt.tight_layout()
            
            if save_path is None:
                save_path = self.plots_dir / 'energy_consumption.png'
            else:
                save_path = Path(save_path)
                
            plt.savefig(save_path)
            plt.close()
            
            self.logger.info(f"Energy consumption plot saved to {save_path}")
            return str(save_path)
            
        except Exception as e:
            self.logger.error(f"Error plotting energy consumption: {str(e)}")
            raise
            
    def plot_appliance_usage(self, data: pd.DataFrame, save_path: Optional[str] = None) -> str:
        """
        Plot appliance usage patterns.
        
        Args:
            data: DataFrame containing appliance usage data
            save_path: Optional path to save the plot
            
        Returns:
            Path to the saved plot
        """
        try:
            plt.figure(figsize=(12, 6))
            appliances = [col for col in data.columns if col.endswith('_usage')]
            sns.boxplot(data=data[appliances])
            plt.title('Appliance Usage Distribution')
            plt.xlabel('Appliance')
            plt.ylabel('Usage (kWh)')
            plt.xticks(rotation=45)
            plt.tight_layout()
            
            if save_path is None:
                save_path = self.plots_dir / 'appliance_usage.png'
            else:
                save_path = Path(save_path)
                
            plt.savefig(save_path)
            plt.close()
            
            self.logger.info(f"Appliance usage plot saved to {save_path}")
            return str(save_path)
            
        except Exception as e:
            self.logger.error(f"Error plotting appliance usage: {str(e)}")
            raise
            
    def plot_weather_impact(self, data: pd.DataFrame, save_path: Optional[str] = None) -> str:
        """
        Plot the impact of weather on energy consumption.
        
        Args:
            data: DataFrame containing weather and consumption data
            save_path: Optional path to save the plot
            
        Returns:
            Path to the saved plot
        """
        try:
            plt.figure(figsize=(12, 6))
            sns.scatterplot(data=data, x='temperature', y='total_consumption', hue='weather_state')
            plt.title('Weather Impact on Energy Consumption')
            plt.xlabel('Temperature (°C)')
            plt.ylabel('Energy Consumption (kWh)')
            plt.tight_layout()
            
            if save_path is None:
                save_path = self.plots_dir / 'weather_impact.png'
            else:
                save_path = Path(save_path)
                
            plt.savefig(save_path)
            plt.close()
            
            self.logger.info(f"Weather impact plot saved to {save_path}")
            return str(save_path)
            
        except Exception as e:
            self.logger.error(f"Error plotting weather impact: {str(e)}")
            raise
            
    def plot_user_activity(self, data: pd.DataFrame, save_path: Optional[str] = None) -> str:
        """
        Plot user activity patterns.
        
        Args:
            data: DataFrame containing user activity data
            save_path: Optional path to save the plot
            
        Returns:
            Path to the saved plot
        """
        try:
            plt.figure(figsize=(12, 6))
            sns.histplot(data=data, x='user_activity', bins=20)
            plt.title('User Activity Distribution')
            plt.xlabel('Activity Level')
            plt.ylabel('Frequency')
            plt.tight_layout()
            
            if save_path is None:
                save_path = self.plots_dir / 'user_activity.png'
            else:
                save_path = Path(save_path)
                
            plt.savefig(save_path)
            plt.close()
            
            self.logger.info(f"User activity plot saved to {save_path}")
            return str(save_path)
            
        except Exception as e:
            self.logger.error(f"Error plotting user activity: {str(e)}")
            raise
            
    def plot_correlation_matrix(self, data: pd.DataFrame, save_path: Optional[str] = None) -> str:
        """
        Plot correlation matrix of features.
        
        Args:
            data: DataFrame containing feature data
            save_path: Optional path to save the plot
            
        Returns:
            Path to the saved plot
        """
        try:
            plt.figure(figsize=(12, 10))
            sns.heatmap(data.corr(), annot=True, cmap='coolwarm', center=0)
            plt.title('Feature Correlation Matrix')
            plt.tight_layout()
            
            if save_path is None:
                save_path = self.plots_dir / 'correlation_matrix.png'
            else:
                save_path = Path(save_path)
                
            plt.savefig(save_path)
            plt.close()
            
            self.logger.info(f"Correlation matrix plot saved to {save_path}")
            return str(save_path)
            
        except Exception as e:
            self.logger.error(f"Error plotting correlation matrix: {str(e)}")
            raise
            
    def plot_histograms(
        self,
        data: pd.DataFrame,
        metrics: List[str] = ['reward', 'cost', 'comfort', 'efficiency'],
        save_path: Optional[str] = None
    ) -> bool:
        """Plot histograms of metrics."""
        try:
            n_metrics = len(metrics)
            fig, axes = plt.subplots(n_metrics, 1, figsize=(10, 4*n_metrics))
            
            for i, metric in enumerate(metrics):
                if metric in data.columns:
                    sns.histplot(data[metric], ax=axes[i], kde=True)
                    axes[i].set_title(f'{metric.capitalize()} Distribution')
                    axes[i].set_xlabel('Value')
                    axes[i].set_ylabel('Frequency')
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path)
                self.logger.info(f"Saved histograms plot to {save_path}")
            else:
                plt.show()
            
            plt.close()
            return True
            
        except Exception as e:
            self.logger.error(f"Error plotting histograms: {str(e)}")
            return False
    
    def generate_all_plots(self, data: pd.DataFrame) -> Dict[str, str]:
        """
        Generate all available plots for the data.
        
        Args:
            data: DataFrame containing all necessary data
            
        Returns:
            Dictionary mapping plot names to their file paths
        """
        plots = {}
        
        try:
            plots['energy_consumption'] = self.plot_energy_consumption(data)
            plots['appliance_usage'] = self.plot_appliance_usage(data)
            plots['weather_impact'] = self.plot_weather_impact(data)
            plots['user_activity'] = self.plot_user_activity(data)
            plots['correlation_matrix'] = self.plot_correlation_matrix(data)
            
            self.logger.info("All plots generated successfully")
            return plots
            
        except Exception as e:
            self.logger.error(f"Error generating plots: {str(e)}")
            raise 