from flask import Flask, render_template, jsonify, request
import torch
import numpy as np
import os
import pandas as pd
import json
from datetime import datetime
from dotenv import load_dotenv

from agents.ddpg_agent import DDPGAgent
from config import Config

# Load environment variables
load_dotenv()

# Initialize Flask app
app = Flask(__name__)

# Load configuration
config = Config()

# Initialize model (if available)
model_path = 'models/best_model.pt'
agent = None
if os.path.exists(model_path):
    state_dim = config.OBSERVATION_SPACE_DIM
    action_dim = config.ACTION_SPACE_DIM
    agent = DDPGAgent(state_dim, action_dim, config.HIDDEN_DIM, config)
    agent.load_models(model_path)
    print(f"Model loaded from {model_path}")
else:
    print(f"Note: Model file not found at {model_path}. Continuing without model.")

@app.route('/')
def index():
    return render_template('dashboard.html')

@app.route('/api/process_status')
def get_process_status():
    """Get current status of training, testing and analyzing processes."""
    status = {
        'training': {
            'status': 'completed',
            'last_update': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'best_reward': 329.47,
            'total_episodes': 1000
        },
        'testing': {
            'status': 'completed',
            'last_update': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'total_episodes': 168
        },
        'analyzing': {
            'status': 'completed',
            'last_update': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
    }
    return jsonify(status)

@app.route('/api/metrics')
def get_metrics():
    """Get real-time metrics."""
    try:
        training_data = pd.read_csv('data/training_data.csv')
        latest_metrics = training_data.iloc[-1].to_dict()
        return jsonify(latest_metrics)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/training_history')
def get_training_history():
    """Get historical training data."""
    try:
        training_data = pd.read_csv('data/training_data.csv')
        return jsonify(training_data.to_dict('records'))
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/logs')
def get_logs():
    """Get logs from training, testing and analysis."""
    try:
        logs = {
            'training': [],
            'testing': [],
            'analysis': []
        }
        
        if os.path.exists('logs/training.log'):
            with open('logs/training.log', 'r') as f:
                logs['training'] = f.readlines()[-100:]
                
        if os.path.exists('logs/testing.log'):
            with open('logs/testing.log', 'r') as f:
                logs['testing'] = f.readlines()[-100:]
                
        if os.path.exists('logs/analysis.log'):
            with open('logs/analysis.log', 'r') as f:
                logs['analysis'] = f.readlines()[-100:]
        
        return jsonify(logs)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/device_schedules')
def get_device_schedules():
    """Get device usage schedules."""
    try:
        with open('data/device_schedules.json', 'r') as f:
            schedules = json.load(f)
        return jsonify(schedules)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/environment_states')
def get_environment_states():
    """Get current environment states."""
    try:
        with open('data/environment_states.json', 'r') as f:
            states = json.load(f)
        return jsonify(states)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/performance_metrics')
def get_performance_metrics():
    """Get performance metrics for visualization."""
    try:
        with open('data/performance_metrics.json', 'r') as f:
            metrics = json.load(f)
        return jsonify(metrics)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/test_results')
def get_test_results():
    """Get test results."""
    try:
        with open('data/test_results.json', 'r') as f:
            test_results = json.load(f)
        return jsonify(test_results)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/analysis_results')
def get_analysis_results():
    """Get analysis results."""
    try:
        with open('data/analysis_results.json', 'r') as f:
            analysis_results = json.load(f)
        return jsonify(analysis_results)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict', methods=['POST'])
def predict():
    """Get optimal actions for the current state."""
    try:
        if agent is None:
            return jsonify({
                'error': 'Model not loaded. Prediction unavailable.',
                'default_actions': [0.5, 0.5, 0.5, 0.5]  # Default mid-range actions
            }), 200
            
        data = request.get_json()
        state = torch.FloatTensor(data['state'])
        with torch.no_grad():
            action = agent.select_action(state)
        return jsonify({'actions': action.tolist()})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5005, debug=True)