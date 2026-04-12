"""
Inference script for the traffic signal controller.
Connects with the local server and uses an LLM to decide on signal changes.
"""
import os
import sys
import requests
from typing import List, Optional
from openai import OpenAI

# Config from env variables
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
HF_TOKEN = os.getenv("HF_TOKEN") or os.getenv("API_KEY")
ENV_SERVER_URL = os.getenv("ENV_SERVER_URL", "http://localhost:7860")

TASK_NAME = os.getenv("TRAFFIC_TASK", "easy")
BENCHMARK = "SmartTrafficControl-v1"

# Logging helpers for the evaluation service
def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)

def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    print(f"[STEP] step={step} action={action} reward={reward:.2f} done={done_val} error={error_val}", flush=True)

def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)

def call_llm(client: OpenAI, observation: list) -> Optional[int]:
    """Ask the model to pick a lane index based on car counts."""
    if not HF_TOKEN:
        return None

    prompt = (
        "You're controlling a 4-way traffic intersection.\n"
        f"Vehicle counts: North={observation[0]}, South={observation[1]}, "
        f"East={observation[2]}, West={observation[3]}.\n"
        f"Green lane index: {observation[4]}.\n"
        "Switching costs 1 step (yellow phase).\n"
        "Which lane (0-3) should be green? respond with just the number."
    )

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "Traffic controller. Return only 0-3."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=5,
            temperature=0.0,
        )
        answer = response.choices[0].message.content.strip()
        return int(answer)
    except Exception as e:
        print(f"LLM error: {e}", file=sys.stderr, flush=True)

    return None

def greedy_action(observation: list) -> int:
    """Fallback if LLM fails: pick the longest queue."""
    lanes = observation[:4]
    return lanes.index(max(lanes))

def main():
    client = None
    if HF_TOKEN:
        try:
            client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)
        except Exception as e:
            print(f"Warning: Could not initialize OpenAI client: {e}", file=sys.stderr)
    else:
        print("Warning: HF_TOKEN not set. Running in greedy fallback mode.", file=sys.stderr)
    difficulty = TASK_NAME
    
    try:
        # Reset the env
        reset_resp = requests.post(f"{ENV_SERVER_URL}/reset", json={"difficulty": difficulty})
        reset_resp.raise_for_status()
        obs = reset_resp.json()["observation"]

        log_start(task=difficulty, env=BENCHMARK, model=MODEL_NAME)

        rewards_list = []
        step_num = 0
        done = False

        while not done:
            step_num += 1

            # Get action (LLM or heuristic)
            action = call_llm(client, obs)
            if action is None:
                action = greedy_action(obs)

            # Execution
            resp = requests.post(f"{ENV_SERVER_URL}/step", json={"action": action})
            resp.raise_for_status()
            data = resp.json()

            obs = data["observation"]
            reward = data["reward"]
            done = data["done"]
            
            rewards_list.append(reward)
            log_step(step=step_num, action=str(action), reward=reward, done=done, error=None)

        score = sum(rewards_list) / len(rewards_list) if rewards_list else 0.0
        log_end(success=(score >= 0.5), steps=step_num, score=score, rewards=rewards_list)

    except Exception as e:
        print(f"Error during run: {e}", file=sys.stderr, flush=True)
        log_end(success=False, steps=step_num if 'step_num' in locals() else 0, score=0.0, rewards=rewards_list if 'rewards_list' in locals() else [])

if __name__ == "__main__":
    main()

