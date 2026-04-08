"""
Official OpenEnv Inference Script for Meta PyTorch Hackathon.
Uses the OpenAI client to call an LLM that decides traffic signal actions.
Falls back to a greedy heuristic if LLM is unavailable.

Required environment variables:
  API_BASE_URL  — The API endpoint for the LLM
  MODEL_NAME    — The model identifier
  HF_TOKEN      — Hugging Face / API key
"""
import os
import sys
import json
import requests

# ---------- Configuration ----------
API_BASE_URL = os.environ.get("API_BASE_URL", "")
MODEL_NAME = os.environ.get("MODEL_NAME", "")
HF_TOKEN = os.environ.get("HF_TOKEN", "")
ENV_SERVER_URL = os.environ.get("ENV_SERVER_URL", "http://localhost:7860")

# ---------- LLM helper ----------
def call_llm(observation: list, history: list) -> int:
    """
    Ask the LLM to pick the best lane (0-3) given the current observation.
    Returns an integer action.
    """
    if not API_BASE_URL or not MODEL_NAME:
        return None  # LLM not configured — will use fallback

    prompt = (
        "You are controlling a 4-way traffic intersection.\n"
        f"Current vehicle counts: North={observation[0]}, South={observation[1]}, "
        f"East={observation[2]}, West={observation[3]}.\n"
        f"Currently green lane index: {observation[4]}.\n"
        "Switching lanes costs 1 step (yellow phase, no cars cleared).\n"
        "Pick the lane (0=North, 1=South, 2=East, 3=West) to give the green signal.\n"
        "Respond with ONLY a single integer: 0, 1, 2, or 3."
    )

    try:
        from openai import OpenAI
        client = OpenAI(
            base_url=API_BASE_URL,
            api_key=HF_TOKEN,
        )
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "You are a traffic signal controller. Respond with only a single integer 0-3."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=5,
            temperature=0.0,
        )
        answer = response.choices[0].message.content.strip()
        action = int(answer)
        if 0 <= action <= 3:
            return action
    except Exception as e:
        print(f"[LLM ERROR] {e}", file=sys.stderr)

    return None


def greedy_action(observation: list) -> int:
    """Fallback: pick the lane with the most cars."""
    lanes = observation[:4]
    return lanes.index(max(lanes))


# ---------- Main runner ----------
def run_inference():
    difficulties = ["easy", "medium", "hard"]

    for difficulty in difficulties:
        # Reset environment via HTTP
        reset_resp = requests.post(
            f"{ENV_SERVER_URL}/reset",
            json={"difficulty": difficulty},
        )
        reset_resp.raise_for_status()
        reset_data = reset_resp.json()
        observation = reset_data["observation"]

        # [START]
        start_payload = {
            "env": "SmartTrafficControl-v1",
            "task": difficulty,
            "difficulty": difficulty,
        }
        print(f"[START] {json.dumps(start_payload)}")
        sys.stdout.flush()

        total_reward = 0.0
        step_num = 0
        done = False
        history = []

        while not done:
            step_num += 1

            # Try LLM first, fallback to greedy
            action = call_llm(observation, history)
            if action is None:
                action = greedy_action(observation)

            # Step environment via HTTP
            step_resp = requests.post(
                f"{ENV_SERVER_URL}/step",
                json={"action": action},
            )
            step_resp.raise_for_status()
            step_data = step_resp.json()

            observation = step_data["observation"]
            reward = step_data["reward"]
            done = step_data["done"]
            total_reward += reward

            # [STEP]
            step_payload = {
                "step": step_num,
                "action": action,
                "observation": observation,
                "reward": reward,
                "done": done,
            }
            print(f"[STEP] {json.dumps(step_payload)}")
            sys.stdout.flush()
            history.append(step_payload)

        # [END]
        score = round(total_reward / step_num, 4) if step_num > 0 else 0.0
        end_payload = {
            "task": difficulty,
            "total_steps": step_num,
            "total_reward": round(total_reward, 4),
            "score": score,
        }
        print(f"[END] {json.dumps(end_payload)}")
        sys.stdout.flush()


if __name__ == "__main__":
    run_inference()
