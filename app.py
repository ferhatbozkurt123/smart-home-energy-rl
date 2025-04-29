from flask import Flask, render_template, jsonify
import json
import os
from datetime import datetime
import pandas as pd
import subprocess
import threading
import queue
from utils.model_analyzer import ModelAnalyzer
from config import Config

app = Flask(__name__)

# Global variables for processes
training_process = None
test_process = None
analyzer_process = None
training_thread = None
test_thread = None
analyzer_thread = None
log_queue = queue.Queue()
metrics_history = {
    'episodes': [],
    'rewards': [],
    'costs': [],
    'comfort': [],
    'efficiency': []
}

def run_training():
    """Run the training process and capture its output"""
    global training_process
    try:
        training_process = subprocess.Popen(
            ['python3', 'train.py'],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True
        )
        
        for line in training_process.stdout:
            log_queue.put(f"[TRAINING] {line}")
            # Parse metrics from the output
            if 'Episode' in line and 'Reward:' in line:
                try:
                    episode = int(line.split('Episode')[1].split(',')[0].strip())
                    reward = float(line.split('Reward:')[1].split(',')[0].strip())
                    cost = float(line.split('Cost:')[1].split(',')[0].strip())
                    comfort = float(line.split('Comfort:')[1].split(',')[0].strip())
                    efficiency = float(line.split('Efficiency:')[1].strip())
                    
                    metrics_history['episodes'].append(episode)
                    metrics_history['rewards'].append(reward)
                    metrics_history['costs'].append(cost)
                    metrics_history['comfort'].append(comfort)
                    metrics_history['efficiency'].append(efficiency)
                except Exception as e:
                    print(f"Error parsing metrics: {e}")
    except Exception as e:
        print(f"Training error: {e}")
    finally:
        training_process = None

def run_test():
    """Run the test process and capture its output"""
    global test_process
    try:
        test_process = subprocess.Popen(
            ['python3', 'train.py', '--mode', 'test'],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True
        )
        
        for line in test_process.stdout:
            log_queue.put(f"[TEST] {line}")
    except Exception as e:
        print(f"Test error: {e}")
    finally:
        test_process = None

def run_analyzer():
    """Run the model analyzer and capture its output"""
    global analyzer_process
    try:
        analyzer_process = subprocess.Popen(
            ['python3', 'train.py', '--mode', 'analyze'],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True
        )
        
        for line in analyzer_process.stdout:
            log_queue.put(f"[ANALYZER] {line}")
    except Exception as e:
        print(f"Analyzer error: {e}")
    finally:
        analyzer_process = None

def load_training_data():
    """Load the latest training data from Excel file"""
    data_dir = 'data'
    if not os.path.exists(data_dir):
        print(f"Data directory {data_dir} does not exist")
        os.makedirs(data_dir)
        return None
    
    latest_file = None
    latest_episode = -1
    
    try:
        files = os.listdir(data_dir)
        print(f"Found {len(files)} files in data directory")
        
        for file in files:
            if file.startswith('training_data_episode_') and file.endswith('.xlsx'):
                try:
                    episode = int(file.split('_')[3].split('.')[0])
                    if episode > latest_episode:
                        latest_episode = episode
                        latest_file = os.path.join(data_dir, file)
                except Exception as e:
                    print(f"Error parsing episode number from {file}: {e}")
                    continue
        
        if latest_file:
            print(f"Loading latest training data from {latest_file}")
            df = pd.read_excel(latest_file)
            print(f"Successfully loaded data with {len(df)} rows")
            return df
        else:
            print("No training data files found")
            return None
            
    except Exception as e:
        print(f"Error loading training data: {e}")
        return None

@app.route('/')
def dashboard():
    """Render the main dashboard"""
    return render_template('dashboard.html')

@app.route('/api/metrics')
def get_metrics():
    """Get the latest metrics"""
    try:
        df = load_training_data()
        if df is not None and not df.empty:
            latest = df.iloc[-1]
            print(f"Latest metrics: {latest.to_dict()}")
            return jsonify({
                'reward': float(latest.get('reward', 0)),
                'cost': float(latest.get('cost', 0)),
                'comfort': float(latest.get('comfort', 0)),
                'efficiency': float(latest.get('efficiency', 0)),
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            })
        print("No metrics data available")
        return jsonify({
            'reward': 0,
            'cost': 0,
            'comfort': 0,
            'efficiency': 0,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        })
    except Exception as e:
        print(f"Error getting metrics: {e}")
        return jsonify({
            'reward': 0,
            'cost': 0,
            'comfort': 0,
            'efficiency': 0,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        })

@app.route('/api/training_history')
def get_training_history():
    """Get the training history data"""
    try:
        df = load_training_data()
        if df is not None and not df.empty:
            print(f"Returning training history with {len(df)} data points")
            return jsonify({
                'episodes': df['episode'].tolist(),
                'rewards': df['reward'].tolist(),
                'costs': df['cost'].tolist(),
                'comfort': df['comfort'].tolist(),
                'efficiency': df['efficiency'].tolist()
            })
        print("No training history data available")
        return jsonify({
            'episodes': [],
            'rewards': [],
            'costs': [],
            'comfort': [],
            'efficiency': []
        })
    except Exception as e:
        print(f"Error getting training history: {e}")
        return jsonify({
            'episodes': [],
            'rewards': [],
            'costs': [],
            'comfort': [],
            'efficiency': []
        })

@app.route('/api/logs')
def get_logs():
    """Get the latest logs"""
    logs = []
    while not log_queue.empty():
        logs.append(log_queue.get())
    return jsonify(logs)

@app.route('/api/start_training')
def start_training():
    """Start the training process"""
    global training_thread
    if training_process is None:
        training_thread = threading.Thread(target=run_training)
        training_thread.start()
        return jsonify({'status': 'started'})
    return jsonify({'status': 'already_running'})

@app.route('/api/stop_training')
def stop_training():
    """Stop the training process"""
    global training_process
    if training_process is not None:
        training_process.terminate()
        training_process = None
        return jsonify({'status': 'stopped'})
    return jsonify({'status': 'not_running'})

@app.route('/api/start_test')
def start_test():
    """Start the test process"""
    global test_thread
    if test_process is None:
        test_thread = threading.Thread(target=run_test)
        test_thread.start()
        return jsonify({'status': 'started'})
    return jsonify({'status': 'already_running'})

@app.route('/api/stop_test')
def stop_test():
    """Stop the test process"""
    global test_process
    if test_process is not None:
        test_process.terminate()
        test_process = None
        return jsonify({'status': 'stopped'})
    return jsonify({'status': 'not_running'})

@app.route('/api/start_analyzer')
def start_analyzer():
    """Start the model analyzer"""
    global analyzer_thread
    if analyzer_process is None:
        analyzer_thread = threading.Thread(target=run_analyzer)
        analyzer_thread.start()
        return jsonify({'status': 'started'})
    return jsonify({'status': 'already_running'})

@app.route('/api/stop_analyzer')
def stop_analyzer():
    """Stop the model analyzer"""
    global analyzer_process
    if analyzer_process is not None:
        analyzer_process.terminate()
        analyzer_process = None
        return jsonify({'status': 'stopped'})
    return jsonify({'status': 'not_running'})

@app.route('/api/process_status')
def get_process_status():
    """Get the status of all processes"""
    return jsonify({
        'training': training_process is not None,
        'test': test_process is not None,
        'analyzer': analyzer_process is not None
    })

@app.route('/api/device_schedules')
def get_device_schedules():
    """Get device usage schedules from the best model"""
    try:
        config = Config()
        analyzer = ModelAnalyzer(config, os.path.join(config.MODEL_DIR, 'best_model.pt'))
        results = analyzer.analyze_performance(num_episodes=1)
        
        # Convert device schedules to heatmap format
        device_schedules = {}
        for appliance, schedules in results['device_schedules'].items():
            # Create a 24-hour schedule array
            schedule_array = [0] * 24
            for hour in schedules[0]:  # Get first episode's schedule
                schedule_array[hour] = 1
            device_schedules[appliance] = schedule_array
        
        return jsonify(device_schedules)
    except Exception as e:
        print(f"Error getting device schedules: {e}")
        return jsonify({})

@app.route('/api/environment_states')
def get_environment_states():
    """Get environment states from the best model"""
    try:
        config = Config()
        analyzer = ModelAnalyzer(config, os.path.join(config.MODEL_DIR, 'best_model.pt'))
        results = analyzer.analyze_performance(num_episodes=1)
        
        # Get first episode's states
        states = results['environment_states'][0]
        
        # Convert to time series format
        time_series = {
            'temperature': [state['weather']['temperature'] for state in states],
            'activity': [state['user_activity'] for state in states],
            'tariff_period': [state['tariff'] for state in states]
        }
        
        return jsonify(time_series)
    except Exception as e:
        print(f"Error getting environment states: {e}")
        return jsonify({})

@app.route('/api/performance_metrics')
def get_performance_metrics():
    """Get performance metrics from the best model"""
    try:
        config = Config()
        analyzer = ModelAnalyzer(config, os.path.join(config.MODEL_DIR, 'best_model.pt'))
        results = analyzer.analyze_performance(num_episodes=1)
        
        # Get first episode's metrics
        metrics = {
            'reward': results['rewards'][0],
            'cost': results['costs'][0],
            'comfort': results['comfort_scores'][0],
            'efficiency': results['efficiency_scores'][0]
        }
        
        return jsonify(metrics)
    except Exception as e:
        print(f"Error getting performance metrics: {e}")
        return jsonify({})

if __name__ == '__main__':
    app.run(debug=True) 