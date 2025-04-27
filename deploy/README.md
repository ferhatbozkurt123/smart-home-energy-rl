# Smart Home Energy Management System Deployment

This directory contains the deployment files for the Smart Home Energy Management System using DDPG.

## Requirements

- Docker
- Python 3.9+
- Trained model file (`best_model.pt`)

## Directory Structure

```
deploy/
├── app.py              # FastAPI application
├── requirements.txt    # Python dependencies
├── Dockerfile         # Docker configuration
└── README.md          # This file
```

## Deployment Options

### 1. Local Deployment

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Set environment variables:
```bash
export MODEL_PATH=/path/to/best_model.pt
```

3. Run the application:
```bash
python app.py
```

### 2. Docker Deployment

1. Build the Docker image:
```bash
docker build -t smart-home-energy .
```

2. Run the container:
```bash
docker run -p 8000:8000 -v /path/to/models:/app/models smart-home-energy
```

## API Endpoints

### POST /predict

Predict optimal energy management actions for given state.

Request body:
```json
{
    "energy_consumption": 0.5,
    "weather_temperature": 25.0,
    "weather_humidity": 0.6,
    "user_activity": 0.8,
    "time_of_day": 0.75,
    "day_of_week": 0.5
}
```

Response:
```json
{
    "hvac_control": 0.7,
    "lighting_control": 0.3,
    "appliance_control": 0.5
}
```

### GET /health

Health check endpoint.

Response:
```json
{
    "status": "healthy"
}
```

## Environment Variables

- `MODEL_PATH`: Path to the trained model file (default: `models/best_model.pt`)
- `PORT`: Port number for the API server (default: `8000`)

## Monitoring

The API server logs are available in the container. To view them:

```bash
docker logs <container_id>
```

## Troubleshooting

1. Model not found:
   - Ensure the model file exists at the specified path
   - Check file permissions

2. API errors:
   - Check the input format matches the expected schema
   - Verify all required fields are provided
   - Check the server logs for detailed error messages 