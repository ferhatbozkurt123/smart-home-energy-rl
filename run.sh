#!/bin/bash

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to display status messages
print_status() {
    echo -e "${GREEN}[$(date '+%Y-%m-%d %H:%M:%S')] $1${NC}"
}

# Function to display warning messages
print_warning() {
    echo -e "${YELLOW}[$(date '+%Y-%m-%d %H:%M:%S')] $1${NC}"
}

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    print_warning "Python 3 is not installed. Please install Python 3 and try again."
    exit 1
fi

# Create necessary directories if they don't exist
mkdir -p models/backup
mkdir -p data
mkdir -p logs

# Backup existing model if it exists
if [ -f "models/best_model.pt" ]; then
    timestamp=$(date +"%Y%m%d_%H%M%S")
    cp models/best_model.pt "models/backup/best_model_${timestamp}.pt"
    print_status "Existing model backed up to models/backup/best_model_${timestamp}.pt"
fi

# Start training
print_status "Starting training process..."
python3 train.py

# Check if training was successful
if [ $? -eq 0 ]; then
    print_status "Training completed successfully"
else
    print_warning "Training failed. Please check the logs for more information."
    exit 1
fi

# Start testing
print_status "Starting testing process..."
python3 test.py

# Check if testing was successful
if [ $? -eq 0 ]; then
    print_status "Testing completed successfully"
else
    print_warning "Testing failed. Please check the logs for more information."
    exit 1
fi

# Start model analysis
print_status "Starting model analysis..."
python3 analyze.py

# Check if analysis was successful
if [ $? -eq 0 ]; then
    print_status "Model analysis completed successfully"
else
    print_warning "Model analysis failed. Please check the logs for more information."
    exit 1
fi

# Generate results for the frontend
print_status "Generating results for frontend..."
cd deploy
python3 generate_results.py
cd ..

# Start Flask frontend
print_status "Starting Flask frontend..."
PYTHONPATH=$PYTHONPATH:. python3 deploy/app.py

print_status "All processes completed successfully!" 