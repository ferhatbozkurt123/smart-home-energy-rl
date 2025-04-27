from torch.utils.tensorboard import SummaryWriter
from typing import Dict, List
import numpy as np
import os
from datetime import datetime

class TensorBoardLogger:
    """Logger for TensorBoard visualization."""
    
    def __init__(self, log_dir: str):
        """Initialize TensorBoard logger."""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.writer = SummaryWriter(os.path.join(log_dir, timestamp))
    
    def log_metrics(self, episode: int, metrics: Dict[str, float]) -> None:
        """Log metrics for an episode."""
        for name, value in metrics.items():
            self.writer.add_scalar(f'Metrics/{name}', value, episode)
    
    def log_histogram(self, name: str, values: List[float], episode: int) -> None:
        """Log histogram of values."""
        self.writer.add_histogram(name, np.array(values), episode)
    
    def log_scalars(self, episode: int, **kwargs) -> None:
        """Log multiple scalar values."""
        for name, value in kwargs.items():
            self.writer.add_scalar(name, value, episode)
    
    def log_hyperparameters(self, 
                          hyperparams: Dict[str, float],
                          metrics: Dict[str, float]) -> None:
        """Log hyperparameters and final metrics."""
        self.writer.add_hparams(hyperparams, metrics)
    
    def log_model_graph(self, model, input_tensor) -> None:
        """Log model architecture."""
        self.writer.add_graph(model, input_tensor)
    
    def log_histogram(self, 
                     tag: str,
                     values: List[float],
                     episode: int) -> None:
        """Log histogram of values."""
        self.writer.add_histogram(tag, np.array(values), episode)
    
    def close(self) -> None:
        """Close TensorBoard writer."""
        self.writer.close() 