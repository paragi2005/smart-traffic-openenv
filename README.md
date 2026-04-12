---
title: Smart Traffic Signal Control
emoji: 🚦
sdk: docker
app_port: 7860
---

# Smart Traffic Signal Control

A simulation of a 4-way traffic intersection for training and evaluating AI agents. This project follows the OpenEnv specification to provide a standardized interface for RL and LLM agents.

## Core Features
*   **Intersection Logic**: 4-way intersection with vehicle arrival probabilities.
*   **Yellow Phase**: Logic that penalizes rapid signal switching.
*   **OpenEnv Protocol**: HTTP API with `/reset`, `/step`, and `/state` endpoints.
*   **Multi-Task**: Includes `easy`, `medium`, and `hard` traffic scenarios.
*   **Monitoring**: Built-in dashboard for local debugging.

## Local Setup
1.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
2.  Start the environment server:
    ```bash
    python server.py
    ```
3.  Run the inference agent (separate terminal):
    ```bash
    python inference.py
    ```

## Environment Specs

### Observations
A vector of 5 values: `[North_Count, South_Count, East_Count, West_Count, Current_Green_Index]`.

### Actions
Discrete(4): The index of the lane to give the green light (0-3).

### Rewards
Reward is calculated as: `1.0 - (total_cars / 80)`.
*   A perfectly clear intersection gives a reward of 1.0.
*   Total congestion (80+ cars) results in 0.0 reward.

### Tasks
| Task | Arrival Rate | Description |
| :--- | :--- | :--- |
| easy | 0.1 | Low traffic density |
| medium | 0.3 | Normal urban traffic |
| hard | 0.6 | Peak hour congestion |

## Submission Details (Hackathon)
1.  Deploy to Hugging Face Spaces (Docker SDK).
2.  Configure environment variables in the Space settings:
    *   `API_BASE_URL`: LLM endpoint.
    *   `MODEL_NAME`: Target model.
    *   `HF_TOKEN`: API key.

## Project Files
*   `environment.py`: Main intersection simulation logic.
*   `models.py`: Data models for API communication.
*   `server.py`: FastAPI server implementation.
*   `inference.py`: Baseline agent script.
*   `openenv.yaml`: Environment metadata.

---

## 🚦 Features

- **OpenEnv HTTP Server**: FastAPI-based server exposing `/reset`, `/step`, `/state` endpoints.
- **3 Difficulty Tasks**: `easy`, `medium`, `hard` with normalized rewards (0.0–1.0).
- **Yellow Phase Penalty**: Switching lanes incurs a 1-step penalty (no cars cleared).
- **LLM Integration**: `inference.py` uses the OpenAI client with `API_BASE_URL`, `MODEL_NAME`, `HF_TOKEN`.
- **Typed Models**: Dataclass-based Action, Observation, and State models.
- **Premium Dashboard**: Interactive 2D Streamlit visualization with AI Auto-Pilot (local only).

---

## 🛠️ Setup

### Local (Python 3.10+)

```bash
pip install -r requirements.txt

# Start the OpenEnv HTTP server (port 7860)
python server.py

# In a separate terminal — run inference
python inference.py

# Optional — launch the Streamlit dashboard (local only)
streamlit run app.py
```

### Docker

```bash
docker build -t traffic-env .
docker run -p 7860:7860 traffic-env
```

---

## ⚙️ Environment Specification

### Observation Space
`Box(5,)`: `[North, South, East, West, Current_Green_Lane]`

### Action Space
`Discrete(4)`: Lane index to give green signal (0–3).

### Reward
Normalized **0.0–1.0**: `reward = 1.0 - (total_cars / 80)`
- `1.0` = all lanes empty (perfect)
- `0.0` = all lanes at max capacity

### Tasks (3 difficulty levels)
| Task | Arrival Prob | Description |
|------|-------------|-------------|
| easy | 0.1 | Low traffic |
| medium | 0.3 | Moderate traffic |
| hard | 0.6 | Heavy traffic |

### Grader
Each task uses `average_reward` grading — the mean reward across all steps in an episode. Score range: 0.0–1.0.

---

## 📡 HTTP API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Health check |
| `/reset` | POST | Reset env with `{"difficulty": "medium"}` |
| `/step` | POST | Take action with `{"action": 0}` |
| `/state` | GET | Get full environment state |
| `/tasks` | GET | List available tasks |
| `/grade` | POST | Score an episode given rewards list |

---

## 🚀 Hackathon Submission

1. Deploy to [Hugging Face Spaces](https://huggingface.co/new-space) (Docker SDK).
2. Upload all files.
3. Paste the Space URL into the [Scaler Dashboard](https://www.scaler.com/school-of-technology/meta-pytorch-hackathon/dashboard).

### Required Environment Variables (set in HF Space settings)
- `API_BASE_URL` — LLM API endpoint
- `MODEL_NAME` — Model identifier
- `HF_TOKEN` — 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

---

## 📂 Project Structure
- `environment.py` — Core environment with Yellow Phase + normalized rewards
- `models.py` — Typed dataclass models (Action, Observation, State)
- `server.py` — FastAPI HTTP server for OpenEnv spec
- `inference.py` — Official runner with LLM + greedy fallback
- `app.py` — Premium Streamlit dashboard (local only)
- `openenv.yaml` — OpenEnv manifest
- `Dockerfile` — Production deployment (HF Spaces compatible)
