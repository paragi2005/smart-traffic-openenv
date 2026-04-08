"""
FastAPI HTTP Server for Smart Traffic Signal Control OpenEnv.
Exposes /reset, /step, /state endpoints for the automated evaluator.
"""
import os
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from environment import SmartTrafficEnv
from models import TrafficObservation, TrafficState

app = FastAPI(
    title="Smart Traffic Signal Control — OpenEnv",
    description="A 4-way intersection traffic optimization environment",
    version="1.0.0",
)

# Global environment instance
env: Optional[SmartTrafficEnv] = None


# ---- Pydantic request/response schemas ----

class ResetRequest(BaseModel):
    difficulty: str = "medium"

class ResetResponse(BaseModel):
    observation: List[int]
    info: dict

class StepRequest(BaseModel):
    action: int

class StepResponse(BaseModel):
    observation: List[int]
    reward: float
    done: bool
    info: dict

class StateResponse(BaseModel):
    lanes: List[int]
    current_green: int
    difficulty: str
    total_steps: int
    max_steps: int


# ---- Endpoints ----

@app.get("/")
def root():
    return {
        "env": "SmartTrafficControl-v1",
        "status": "running",
        "tasks": SmartTrafficEnv.TASKS,
    }


@app.post("/reset", response_model=ResetResponse)
def reset(req: ResetRequest = ResetRequest()):
    global env
    try:
        env = SmartTrafficEnv(difficulty=req.difficulty)
        obs = env.reset()
        return ResetResponse(
            observation=obs,
            info={"difficulty": req.difficulty, "max_steps": env.max_steps},
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/step", response_model=StepResponse)
def step(req: StepRequest):
    global env
    if env is None:
        raise HTTPException(status_code=400, detail="Environment not initialized. Call /reset first.")
    try:
        obs, reward, done, info = env.step(req.action)
        return StepResponse(
            observation=obs,
            reward=reward,
            done=done,
            info=info,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/state", response_model=StateResponse)
def state():
    global env
    if env is None:
        raise HTTPException(status_code=400, detail="Environment not initialized. Call /reset first.")
    st = TrafficState.from_env(env)
    return StateResponse(**st.to_dict())


@app.get("/tasks")
def tasks():
    """List available tasks (difficulty levels) for evaluation."""
    return {"tasks": SmartTrafficEnv.TASKS}


@app.post("/grade")
def grade(rewards: List[float]):
    """Grade an episode given a list of rewards. Returns score 0.0–1.0."""
    score = SmartTrafficEnv.grade(rewards)
    return {"score": score}


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False)
