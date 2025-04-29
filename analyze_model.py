import os
import logging
from config import Config
from utils.model_analyzer import ModelAnalyzer

def main():
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # Load configuration
    config = Config()
    
    # Get model path
    model_path = os.path.join(config.MODEL_DIR, 'best_model.pt')
    if not os.path.exists(model_path):
        logger.error(f"Model not found at {model_path}")
        return
    
    # Create analyzer
    analyzer = ModelAnalyzer(config, model_path)
    
    # Analyze performance
    logger.info("Analyzing model performance...")
    results = analyzer.analyze_performance(num_episodes=5)
    
    # Save and plot results
    save_dir = os.path.join(config.LOG_DIR, 'model_analysis')
    analyzer.save_analysis(results, save_dir)
    analyzer.plot_analysis(results, save_dir)
    
    logger.info(f"Analysis results saved to {save_dir}")
    logger.info("Analysis completed")

if __name__ == '__main__':
    main() 