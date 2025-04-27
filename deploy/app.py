from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
import numpy as np
from typing import List, Dict
import os
from dotenv import load_dotenv

from agents.ddpg_agent import DDPGAgent
from config import Config

# Load environment variables
load_dotenv()

# Initialize FastAPI app
app = FastAPI(
    title="Smart Home Energy Management API",
    description="API for smart home energy management using DDPG",
    version="1.0.0"
)

# Load configuration
config = Config()

# Initialize agent
agent = DDPGAgent(config)

# Load trained model
model_path = os.getenv("MODEL_PATH", "models/best_model.pt")
if os.path.exists(model_path):
    agent.load_models(model_path)
else:
    raise FileNotFoundError(f"Model not found at {model_path}")

class State(BaseModel):
    """State representation for the energy environment."""
    energy_consumption: float
    weather_temperature: float
    weather_humidity: float
    user_activity: float
    time_of_day: float
    day_of_week: float

class Action(BaseModel):
    """Action representation for the energy environment."""
    hvac_control: float
    lighting_control: float
    appliance_control: float

@app.post("/predict", response_model=Action)
async def predict(state: State) -> Action:
    """
    Predict optimal energy management actions for given state.
    
    Args:
        state: Current state of the environment
        
    Returns:
        Optimal actions for energy management
    """
    try:
        # Convert state to tensor
        state_tensor = torch.FloatTensor([
            state.energy_consumption,
            state.weather_temperature,
            state.weather_humidity,
            state.user_activity,
            state.time_of_day,
            state.day_of_week
        ]).unsqueeze(0)
        
        # Get action from agent
        with torch.no_grad():
            action = agent.select_action(state_tensor, add_noise=False)
        
        # Convert action to response
        return Action(
            hvac_control=action[0].item(),
            lighting_control=action[1].item(),
            appliance_control=action[2].item()
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check() -> Dict[str, str]:
    """Health check endpoint."""
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000) 