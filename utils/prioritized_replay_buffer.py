import numpy as np
import random
from typing import Tuple, List, Optional

class PrioritizedReplayBuffer:
    """Prioritized Experience Replay buffer."""
    
    def __init__(
        self,
        capacity: int,
        alpha: float = 0.6,
        beta: float = 0.4,
        beta_increment: float = 0.001,
        epsilon: float = 1e-6
    ):
        self.capacity = capacity
        self.alpha = alpha  # Prioritization exponent
        self.beta = beta    # Importance sampling exponent
        self.beta_increment = beta_increment
        self.epsilon = epsilon
        
        self.buffer = []
        self.priorities = []
        self.position = 0
        self.max_priority = 1.0
        
    def push(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ) -> None:
        """Push experience to buffer."""
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
            self.priorities.append(None)
        
        max_priority = max(self.priorities) if self.priorities else 1.0
        self.buffer[self.position] = (state, action, reward, next_state, done)
        self.priorities[self.position] = max_priority
        self.position = (self.position + 1) % self.capacity
    
    def sample(
        self,
        batch_size: int
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[float], List[np.ndarray], List[bool], List[float]]:
        """
        Sample a batch of experiences.
        
        Returns:
            Tuple of (states, actions, rewards, next_states, dones, weights)
        """
        if len(self.buffer) < batch_size:
            return None
        
        priorities = np.array(self.priorities)
        probs = priorities ** self.alpha
        probs /= probs.sum()
        
        indices = np.random.choice(len(self.buffer), batch_size, p=probs)
        samples = [self.buffer[idx] for idx in indices]
        
        states, actions, rewards, next_states, dones = zip(*samples)
        weights = (len(self.buffer) * probs[indices]) ** (-self.beta)
        weights /= weights.max()
        
        # Update beta
        self.beta = min(1.0, self.beta + self.beta_increment)
        
        return list(states), list(actions), list(rewards), list(next_states), list(dones), list(weights)
    
    def update_priorities(self, indices: List[int], priorities: List[float]) -> None:
        """Update priorities of sampled experiences."""
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority
        self.max_priority = max(self.max_priority, max(priorities))
    
    def __len__(self) -> int:
        """Return current size of buffer."""
        return len(self.buffer) 