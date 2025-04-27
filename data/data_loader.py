import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import logging
import os
from config import Config

class DataLoader:
    """Class for loading and preprocessing energy management data."""
    
    def __init__(self, config: Config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Data storage
        self.raw_data: Optional[pd.DataFrame] = None
        self.processed_data: Optional[pd.DataFrame] = None
        
        # Statistics
        self.data_stats: Dict = {}
    
    def load_data(self, filepath: str) -> bool:
        """Load data from Excel file."""
        try:
            if not os.path.exists(filepath):
                self.logger.error(f"File not found: {filepath}")
                return False
            
            self.raw_data = pd.read_excel(filepath)
            self.logger.info(f"Loaded {len(self.raw_data)} rows from {filepath}")
            
            # Calculate basic statistics
            self._calculate_stats()
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error loading data from {filepath}: {str(e)}")
            return False
    
    def _calculate_stats(self) -> None:
        """Calculate basic statistics for the loaded data."""
        if self.raw_data is None:
            return
            
        self.data_stats = {
            'episodes': len(self.raw_data),
            'mean_reward': self.raw_data['reward'].mean(),
            'mean_cost': self.raw_data['cost'].mean(),
            'mean_comfort': self.raw_data['comfort'].mean(),
            'mean_efficiency': self.raw_data['efficiency'].mean(),
            'std_reward': self.raw_data['reward'].std(),
            'std_cost': self.raw_data['cost'].std(),
            'std_comfort': self.raw_data['comfort'].std(),
            'std_efficiency': self.raw_data['efficiency'].std()
        }
        
        self.logger.info("Calculated data statistics")
    
    def preprocess_data(self) -> bool:
        """Preprocess the loaded data."""
        if self.raw_data is None:
            self.logger.error("No data loaded for preprocessing")
            return False
            
        try:
            # Create a copy of the raw data
            self.processed_data = self.raw_data.copy()
            
            # Convert timestamp to datetime
            self.processed_data['timestamp'] = pd.to_datetime(self.processed_data['timestamp'])
            
            # Add time-based features
            self._add_time_features()
            
            # Normalize numerical columns
            self._normalize_data()
            
            self.logger.info("Data preprocessing completed")
            return True
            
        except Exception as e:
            self.logger.error(f"Error preprocessing data: {str(e)}")
            return False
    
    def _add_time_features(self) -> None:
        """Add time-based features to the data."""
        if self.processed_data is None:
            return
            
        # Extract hour and day of week
        self.processed_data['hour'] = self.processed_data['timestamp'].dt.hour
        self.processed_data['day_of_week'] = self.processed_data['timestamp'].dt.dayofweek
        
        # Add peak hour indicator
        self.processed_data['is_peak_hour'] = self.processed_data['hour'].isin(self.config.PEAK_HOURS)
        
        # Add weekend indicator
        self.processed_data['is_weekend'] = self.processed_data['day_of_week'].isin([5, 6])
    
    def _normalize_data(self) -> None:
        """Normalize numerical columns in the data."""
        if self.processed_data is None:
            return
            
        # Columns to normalize
        columns_to_normalize = ['reward', 'cost', 'comfort', 'efficiency']
        
        for column in columns_to_normalize:
            if column in self.processed_data.columns:
                mean = self.processed_data[column].mean()
                std = self.processed_data[column].std()
                self.processed_data[f'{column}_normalized'] = (
                    (self.processed_data[column] - mean) / std
                )
    
    def get_training_data(
        self,
        features: List[str],
        target: str,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Get training, validation and test data."""
        if self.processed_data is None:
            self.logger.error("No processed data available")
            return np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), np.array([])
            
        try:
            # Ensure all features exist
            missing_features = [f for f in features if f not in self.processed_data.columns]
            if missing_features:
                self.logger.error(f"Missing features: {missing_features}")
                return np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), np.array([])
            
            # Shuffle data
            data = self.processed_data.sample(frac=1, random_state=42)
            
            # Calculate split indices
            n = len(data)
            train_idx = int(n * train_ratio)
            val_idx = train_idx + int(n * val_ratio)
            
            # Split data
            train_data = data.iloc[:train_idx]
            val_data = data.iloc[train_idx:val_idx]
            test_data = data.iloc[val_idx:]
            
            # Extract features and target
            X_train = train_data[features].values
            y_train = train_data[target].values
            X_val = val_data[features].values
            y_val = val_data[target].values
            X_test = test_data[features].values
            y_test = test_data[target].values
            
            self.logger.info(
                f"Data split into: Train ({len(X_train)}), "
                f"Validation ({len(X_val)}), "
                f"Test ({len(X_test)}) samples"
            )
            
            return X_train, y_train, X_val, y_val, X_test, y_test
            
        except Exception as e:
            self.logger.error(f"Error preparing training data: {str(e)}")
            return np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), np.array([])
    
    def get_latest_episode_data(self) -> Optional[Dict]:
        """Get data for the latest episode."""
        if self.processed_data is None:
            return None
            
        try:
            latest_episode = self.processed_data.iloc[-1]
            return latest_episode.to_dict()
            
        except Exception as e:
            self.logger.error(f"Error getting latest episode data: {str(e)}")
            return None
    
    def get_episode_data(self, episode: int) -> Optional[Dict]:
        """Get data for a specific episode."""
        if self.processed_data is None:
            return None
            
        try:
            episode_data = self.processed_data[self.processed_data['episode'] == episode]
            if len(episode_data) == 0:
                self.logger.warning(f"No data found for episode {episode}")
                return None
            return episode_data.iloc[0].to_dict()
            
        except Exception as e:
            self.logger.error(f"Error getting episode {episode} data: {str(e)}")
            return None 