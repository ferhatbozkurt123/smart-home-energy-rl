from flask import Flask, render_template, jsonify
import json
import os
from datetime import datetime
import pandas as pd
import subprocess
import threading
import queue

app = Flask(__name__)

# Global variables for training process
training_process = None
training_thread = None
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
            log_queue.put(line)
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
    """Get the latest training logs"""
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

if __name__ == '__main__':
    app.run(debug=True, port=5000) 