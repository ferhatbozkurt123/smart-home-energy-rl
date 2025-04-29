class CurriculumLearning:
    """Curriculum learning to gradually increase task difficulty."""
    
    def __init__(
        self,
        initial_difficulty: float = 0.1,
        max_difficulty: float = 1.0,
        difficulty_step: float = 0.1,
        improvement_threshold: float = 0.05
    ):
        self.initial_difficulty = initial_difficulty
        self.max_difficulty = max_difficulty
        self.difficulty_step = difficulty_step
        self.improvement_threshold = improvement_threshold
        self.current_difficulty = initial_difficulty
        self.best_reward = float('-inf')
        self.episodes_at_current_difficulty = 0
        self.max_episodes_at_difficulty = 50
        
    def get_difficulty(self) -> float:
        """Get current difficulty level."""
        return self.current_difficulty
    
    def update(self, reward: float) -> None:
        """
        Update curriculum based on performance.
        
        Args:
            reward: Current episode reward
        """
        self.episodes_at_current_difficulty += 1
        
        # Check if performance has improved
        if reward > self.best_reward + self.improvement_threshold:
            self.best_reward = reward
            self.episodes_at_current_difficulty = 0
            
            # Increase difficulty if possible
            if self.current_difficulty < self.max_difficulty:
                self.current_difficulty = min(
                    self.current_difficulty + self.difficulty_step,
                    self.max_difficulty
                )
                logging.getLogger(__name__).info(
                    f"Increased difficulty to {self.current_difficulty:.2f}"
                )
        
        # Decrease difficulty if stuck
        elif self.episodes_at_current_difficulty >= self.max_episodes_at_difficulty:
            self.current_difficulty = max(
                self.current_difficulty - self.difficulty_step,
                self.initial_difficulty
            )
            self.episodes_at_current_difficulty = 0
            logging.getLogger(__name__).info(
                f"Decreased difficulty to {self.current_difficulty:.2f}"
            ) 