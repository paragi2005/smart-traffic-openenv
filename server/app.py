"""
FastAPI server for the traffic intersection environment.
Exposes endpoints for reset, step, and state.
"""
import os
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import List, Optional
from .environment import SmartTrafficEnv
from .models import TrafficObservation, TrafficState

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

@app.get("/", response_class=HTMLResponse)
def root():
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Smart Traffic Signal Control — OpenEnv</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:'Inter',sans-serif;background:#0a0a0f;color:#e0e0e0;min-height:100vh;overflow-x:hidden}
.bg-glow{position:fixed;top:-50%;left:-50%;width:200%;height:200%;background:radial-gradient(circle at 30% 40%,rgba(0,200,100,0.06) 0%,transparent 50%),radial-gradient(circle at 70% 60%,rgba(0,100,255,0.05) 0%,transparent 50%);animation:drift 20s ease-in-out infinite;z-index:0}
@keyframes drift{0%,100%{transform:translate(0,0)}50%{transform:translate(-2%,2%)}}
.wrap{position:relative;z-index:1;max-width:1200px;margin:0 auto;padding:30px 24px}
.hdr{text-align:center;margin-bottom:30px}
.hdr-emoji{font-size:48px;display:block;animation:pulse 2s ease-in-out infinite}
@keyframes pulse{0%,100%{transform:scale(1)}50%{transform:scale(1.1)}}
h1{font-size:1.8rem;font-weight:700;background:linear-gradient(135deg,#00e676,#00b0ff);-webkit-background-clip:text;-webkit-text-fill-color:transparent;margin:8px 0 4px}
.sub{color:#888;font-size:0.85rem;font-weight:300}
.badge{display:inline-flex;align-items:center;gap:8px;background:rgba(0,230,118,0.1);border:1px solid rgba(0,230,118,0.3);padding:6px 16px;border-radius:50px;font-size:0.78rem;font-weight:500;color:#00e676;margin-top:12px}
.dot{width:7px;height:7px;border-radius:50%;background:#00e676;animation:blink 1.5s infinite}
@keyframes blink{0%,100%{opacity:1}50%{opacity:0.3}}
.main-grid{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-bottom:24px}
@media(max-width:800px){.main-grid{grid-template-columns:1fr}}
.panel{background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.08);border-radius:16px;padding:20px;backdrop-filter:blur(10px)}
.panel-title{font-size:0.75rem;text-transform:uppercase;letter-spacing:1.5px;color:#666;margin-bottom:14px;font-weight:600}
canvas{display:block;margin:0 auto;border-radius:12px;background:#0e1117}
.ctrl-row{display:flex;gap:8px;margin-bottom:10px;flex-wrap:wrap}
.btn{padding:10px 18px;border:1px solid rgba(255,255,255,0.12);border-radius:10px;background:rgba(255,255,255,0.04);color:#ddd;font-family:'Inter',sans-serif;font-size:0.82rem;font-weight:500;cursor:pointer;transition:all 0.2s ease;flex:1;text-align:center}
.btn:hover{border-color:#00e676;background:rgba(0,230,118,0.08);color:#fff;box-shadow:0 0 12px rgba(0,230,118,0.15)}
.btn:active{transform:scale(0.97)}
.btn.active{border-color:#00e676;background:rgba(0,230,118,0.15);color:#00e676}
.btn-north{border-color:rgba(52,152,219,0.4);color:#3498db}.btn-north:hover{border-color:#3498db;background:rgba(52,152,219,0.12)}
.btn-south{border-color:rgba(231,76,60,0.4);color:#e74c3c}.btn-south:hover{border-color:#e74c3c;background:rgba(231,76,60,0.12)}
.btn-east{border-color:rgba(46,204,113,0.4);color:#2ecc71}.btn-east:hover{border-color:#2ecc71;background:rgba(46,204,113,0.12)}
.btn-west{border-color:rgba(241,196,15,0.4);color:#f1c40f}.btn-west:hover{border-color:#f1c40f;background:rgba(241,196,15,0.12)}
select{padding:8px 12px;border:1px solid rgba(255,255,255,0.12);border-radius:8px;background:#141420;color:#ddd;font-family:'Inter',sans-serif;font-size:0.82rem;outline:none;cursor:pointer}
select:focus{border-color:#00e676}
.toggle-wrap{display:flex;align-items:center;gap:10px;cursor:pointer;user-select:none}
.toggle-track{width:44px;height:24px;border-radius:12px;background:#333;position:relative;transition:background 0.3s}
.toggle-track.on{background:#00e676}
.toggle-knob{width:18px;height:18px;border-radius:50%;background:#fff;position:absolute;top:3px;left:3px;transition:left 0.3s}
.toggle-track.on .toggle-knob{left:23px}
.metrics-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:14px}
.metric{background:rgba(255,255,255,0.02);border:1px solid rgba(255,255,255,0.06);border-radius:10px;padding:12px;text-align:center}
.metric .lbl{font-size:0.65rem;text-transform:uppercase;letter-spacing:1px;color:#666;margin-bottom:4px}
.metric .val{font-size:1.3rem;font-weight:600;color:#fff}
.metric .delta{font-size:0.7rem;margin-top:2px}
.delta.good{color:#00e676}.delta.bad{color:#ff3d00}.delta.neutral{color:#ffb700}
.progress-bar{width:100%;height:6px;background:#1a1a2e;border-radius:3px;overflow:hidden;margin-top:6px}
.progress-fill{height:100%;border-radius:3px;transition:width 0.4s ease,background 0.4s ease}
.log-box{font-family:'SF Mono','Courier New',monospace;font-size:0.75rem;background:#0e1117;color:#888;padding:10px;border-radius:8px;height:180px;overflow-y:auto;border:1px solid rgba(255,255,255,0.06)}
.log-box div{padding:2px 0;border-bottom:1px solid rgba(255,255,255,0.03)}
.log-box .green{color:#00e676}.log-box .yellow{color:#ffb700}.log-box .white{color:#ddd}
.reward-canvas{width:100%;height:80px;border-radius:8px;background:#0e1117;margin-top:10px}
.footer{text-align:center;margin-top:30px;color:#444;font-size:0.75rem}
.lane-labels{display:grid;grid-template-columns:1fr 1fr 1fr 1fr;gap:6px;margin-top:10px}
.lane-lbl{text-align:center;font-size:0.7rem;padding:6px;border-radius:6px;background:rgba(255,255,255,0.02);border:1px solid rgba(255,255,255,0.06)}
.lane-lbl .name{color:#888;font-size:0.6rem;text-transform:uppercase;letter-spacing:0.5px}
.lane-lbl .cnt{font-size:1rem;font-weight:600;margin-top:2px}
</style>
</head>
<body>
<div class="bg-glow"></div>
<div class="wrap">
<div class="hdr">
<span class="hdr-emoji">&#128678;</span>
<h1>Smart Traffic Signal Control</h1>
<p class="sub">AI-Powered Traffic Optimization &mdash; OpenEnv Environment</p>
<div class="badge"><span class="dot"></span> Environment Running</div>
</div>

<div class="main-grid">
<!-- LEFT: Intersection Canvas -->
<div class="panel">
<div class="panel-title">Live Intersection</div>
<canvas id="intersection" width="420" height="420"></canvas>
<div class="lane-labels">
<div class="lane-lbl"><div class="name">North</div><div class="cnt" id="ln0" style="color:#3498db">0</div></div>
<div class="lane-lbl"><div class="name">South</div><div class="cnt" id="ln1" style="color:#e74c3c">0</div></div>
<div class="lane-lbl"><div class="name">East</div><div class="cnt" id="ln2" style="color:#2ecc71">0</div></div>
<div class="lane-lbl"><div class="name">West</div><div class="cnt" id="ln3" style="color:#f1c40f">0</div></div>
</div>
</div>

<!-- RIGHT: Controls + Metrics -->
<div class="panel">
<div class="panel-title">Control Hub</div>

<div class="ctrl-row" style="margin-bottom:14px">
<select id="diffSel"><option value="easy">Easy</option><option value="medium" selected>Medium</option><option value="hard">Hard</option></select>
<div class="btn" onclick="resetEnv()" style="flex:0 0 auto;padding:8px 16px">&#x21bb; Reset</div>
<div class="toggle-wrap" onclick="toggleAuto()">
<div class="toggle-track" id="autoTrack"><div class="toggle-knob"></div></div>
<span style="font-size:0.82rem;color:#aaa" id="autoLbl">Auto-Pilot OFF</span>
</div>
</div>

<div style="font-size:0.72rem;color:#666;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px">Manual Signal Control</div>
<div class="ctrl-row">
<div class="btn btn-north" onclick="doStep(0)">&#9650; North</div>
<div class="btn btn-south" onclick="doStep(1)">&#9660; South</div>
<div class="btn btn-east" onclick="doStep(2)">&#9654; East</div>
<div class="btn btn-west" onclick="doStep(3)">&#9664; West</div>
</div>

<div class="metrics-grid">
<div class="metric"><div class="lbl">Efficiency</div><div class="val" id="mEff">—</div><div class="delta neutral" id="mEffD">&nbsp;</div><div class="progress-bar"><div class="progress-fill" id="effBar" style="width:0%;background:#00e676"></div></div></div>
<div class="metric"><div class="lbl">Step</div><div class="val" id="mStep">0 / 100</div><div class="delta neutral" id="mPhase">&nbsp;</div></div>
<div class="metric"><div class="lbl">Last Reward</div><div class="val" id="mRew">—</div><div class="delta neutral" id="mRewD">&nbsp;</div></div>
<div class="metric"><div class="lbl">Total Cars</div><div class="val" id="mCars">0</div><div class="delta neutral" id="mCarsD">&nbsp;</div></div>
</div>

<div style="font-size:0.72rem;color:#666;text-transform:uppercase;letter-spacing:1px;margin-bottom:6px">Reward History</div>
<canvas class="reward-canvas" id="rewardChart" height="80"></canvas>

<div style="font-size:0.72rem;color:#666;text-transform:uppercase;letter-spacing:1px;margin:12px 0 6px">Activity Log</div>
<div class="log-box" id="logBox"></div>
</div>
</div>

<div class="footer">Traffic Control OpenEnv &middot; Powered by FastAPI &middot; <a href="/docs" style="color:#00b0ff;text-decoration:none">API Docs</a></div>
</div>

<script>
const API = window.location.origin;
let state = [0,0,0,0,-1];
let autoPilot = false;
let autoTimer = null;
let rewards = [];
let stepNum = 0;
let lastReward = 0;
const LANE_COLORS = ['#3498db','#e74c3c','#2ecc71','#f1c40f'];
const LANE_NAMES = ['North','South','East','West'];

async function resetEnv() {
    const diff = document.getElementById('diffSel').value;
    try {
        const r = await fetch(API + '/reset', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({difficulty:diff})});
        const d = await r.json();
        state = d.observation;
        rewards = [];
        stepNum = 0;
        lastReward = 0;
        addLog('-- Reset (' + diff + ') --', 'white');
        updateUI();
        drawIntersection();
        drawRewardChart();
    } catch(e) { addLog('Error: ' + e.message, 'yellow'); }
}

async function doStep(action) {
    try {
        const r = await fetch(API + '/step', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({action:action})});
        const d = await r.json();
        state = d.observation;
        lastReward = d.reward;
        rewards.push(d.reward);
        stepNum = d.info.total_steps || rewards.length;
        const phase = d.info.is_yellow_phase ? 'YELLOW' : 'GREEN';
        const phaseClr = d.info.is_yellow_phase ? 'yellow' : 'green';
        addLog('Step ' + String(stepNum).padStart(3,'0') + ' | ' + LANE_NAMES[action] + ' ' + phase + ' | R:' + d.reward.toFixed(3) + ' | Cars:' + d.info.total_cars, phaseClr);
        updateUI();
        drawIntersection();
        drawRewardChart();
        if (d.done) {
            const avg = rewards.reduce((a,b)=>a+b,0)/rewards.length;
            addLog('=== Episode Done! Score: ' + avg.toFixed(4) + ' ===', 'white');
            if (autoPilot) setTimeout(()=>resetEnv(), 500);
        }
    } catch(e) { addLog('Error: ' + e.message, 'yellow'); }
}

function toggleAuto() {
    autoPilot = !autoPilot;
    const track = document.getElementById('autoTrack');
    const lbl = document.getElementById('autoLbl');
    if (autoPilot) { track.classList.add('on'); lbl.textContent = 'Auto-Pilot ON'; runAuto(); }
    else { track.classList.remove('on'); lbl.textContent = 'Auto-Pilot OFF'; clearTimeout(autoTimer); }
}

function runAuto() {
    if (!autoPilot) return;
    const lanes = state.slice(0,4);
    let best = 0;
    for (let i=1;i<4;i++) if(lanes[i]>lanes[best]) best=i;
    doStep(best).then(()=>{ autoTimer = setTimeout(runAuto, 350); });
}

function updateUI() {
    for(let i=0;i<4;i++) document.getElementById('ln'+i).textContent = state[i];
    const total = state[0]+state[1]+state[2]+state[3];
    const eff = Math.max(0, 100 - (total/80*100));
    document.getElementById('mEff').textContent = eff.toFixed(1)+'%';
    const effD = document.getElementById('mEffD');
    effD.textContent = (eff>=50?'+':'') + (eff-50).toFixed(1)+'%';
    effD.className = 'delta ' + (eff>=60?'good':eff>=40?'neutral':'bad');
    const bar = document.getElementById('effBar');
    bar.style.width = eff+'%';
    bar.style.background = eff>=60?'#00e676':eff>=40?'#ffb700':'#ff3d00';
    document.getElementById('mStep').textContent = stepNum + ' / 100';
    const mp = document.getElementById('mPhase');
    if(state[4]>=0) { mp.textContent = LANE_NAMES[state[4]]+' green'; mp.className='delta good'; }
    document.getElementById('mRew').textContent = lastReward.toFixed(3);
    const rd = document.getElementById('mRewD');
    rd.textContent = lastReward>=0.8?'Excellent':lastReward>=0.6?'Good':lastReward>=0.4?'Fair':'Low';
    rd.className = 'delta '+(lastReward>=0.6?'good':lastReward>=0.4?'neutral':'bad');
    document.getElementById('mCars').textContent = total;
    const cd = document.getElementById('mCarsD');
    cd.textContent = total<=20?'Light':total<=40?'Moderate':'Heavy';
    cd.className = 'delta '+(total<=20?'good':total<=40?'neutral':'bad');
}

function addLog(msg, cls) {
    const box = document.getElementById('logBox');
    const d = document.createElement('div');
    d.className = cls||'';
    d.textContent = msg;
    box.prepend(d);
    if(box.children.length>50) box.removeChild(box.lastChild);
}

function drawIntersection() {
    const c = document.getElementById('intersection');
    const ctx = c.getContext('2d');
    const W = c.width, H = c.height;
    ctx.clearRect(0,0,W,H);
    // Background
    ctx.fillStyle='#0e1117'; ctx.fillRect(0,0,W,H);
    // Roads
    ctx.fillStyle='#1c2833';
    ctx.fillRect(W*0.38,0,W*0.24,H); // N-S
    ctx.fillRect(0,H*0.38,W,H*0.24); // E-W
    // Center intersection
    ctx.fillStyle='#212f3d';
    ctx.fillRect(W*0.38,H*0.38,W*0.24,H*0.24);
    // Road lines
    ctx.strokeStyle='rgba(255,255,255,0.15)'; ctx.lineWidth=1; ctx.setLineDash([8,8]);
    ctx.beginPath(); ctx.moveTo(W*0.5,0); ctx.lineTo(W*0.5,H*0.38); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(W*0.5,H*0.62); ctx.lineTo(W*0.5,H); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0,H*0.5); ctx.lineTo(W*0.38,H*0.5); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(W*0.62,H*0.5); ctx.lineTo(W,H*0.5); ctx.stroke();
    ctx.setLineDash([]);
    // Lane configs: position, direction for car stacking
    const lanes = [
        {x:W*0.44, y:H*0.34, dx:0, dy:-14, col:LANE_COLORS[0]}, // North
        {x:W*0.56, y:H*0.66, dx:0, dy:14, col:LANE_COLORS[1]},  // South
        {x:W*0.66, y:H*0.44, dx:14, dy:0, col:LANE_COLORS[2]},  // East
        {x:W*0.34, y:H*0.56, dx:-14, dy:0, col:LANE_COLORS[3]}  // West
    ];
    // Draw cars
    for(let i=0;i<4;i++){
        const count = Math.min(state[i],15);
        for(let c=0;c<count;c++){
            const cx = lanes[i].x + lanes[i].dx*c;
            const cy = lanes[i].y + lanes[i].dy*c;
            ctx.beginPath(); ctx.arc(cx,cy,5,0,Math.PI*2);
            ctx.fillStyle=lanes[i].col; ctx.globalAlpha=0.85; ctx.fill(); ctx.globalAlpha=1;
        }
    }
    // Traffic signals
    const sigPos = [{x:W*0.5,y:H*0.34},{x:W*0.5,y:H*0.66},{x:W*0.66,y:H*0.5},{x:W*0.34,y:H*0.5}];
    for(let i=0;i<4;i++){
        const isGreen = (state[4]===i);
        ctx.beginPath(); ctx.arc(sigPos[i].x, sigPos[i].y, 10, 0, Math.PI*2);
        ctx.fillStyle = isGreen ? '#00e676' : '#c0392b';
        ctx.fill();
        ctx.strokeStyle='rgba(255,255,255,0.5)'; ctx.lineWidth=1.5; ctx.stroke();
        ctx.fillStyle='#fff'; ctx.font='bold 9px Inter'; ctx.textAlign='center'; ctx.textBaseline='middle';
        ctx.fillText(LANE_NAMES[i][0], sigPos[i].x, sigPos[i].y);
    }
    // Lane direction arrows
    ctx.fillStyle='rgba(255,255,255,0.12)'; ctx.font='16px Inter'; ctx.textAlign='center';
    ctx.fillText('\\u25BC',W*0.44,H*0.18); ctx.fillText('\\u25B2',W*0.56,H*0.82);
    ctx.fillText('\\u25C0',W*0.82,H*0.44); ctx.fillText('\\u25B6',W*0.18,H*0.56);
}

function drawRewardChart() {
    const c = document.getElementById('rewardChart');
    const ctx = c.getContext('2d');
    const W = c.width, H = c.height;
    ctx.clearRect(0,0,W,H);
    if(rewards.length<2) return;
    const maxPts = Math.min(rewards.length, 100);
    const pts = rewards.slice(-maxPts);
    const step = W/(maxPts-1);
    // Gradient fill
    const grad = ctx.createLinearGradient(0,0,0,H);
    grad.addColorStop(0,'rgba(0,230,118,0.2)'); grad.addColorStop(1,'rgba(0,230,118,0)');
    ctx.beginPath(); ctx.moveTo(0,H);
    for(let i=0;i<pts.length;i++) ctx.lineTo(i*step, H - pts[i]*H*0.9);
    ctx.lineTo((pts.length-1)*step,H); ctx.closePath(); ctx.fillStyle=grad; ctx.fill();
    // Line
    ctx.beginPath();
    for(let i=0;i<pts.length;i++){
        const x=i*step, y=H-pts[i]*H*0.9;
        i===0?ctx.moveTo(x,y):ctx.lineTo(x,y);
    }
    ctx.strokeStyle='#00e676'; ctx.lineWidth=1.5; ctx.stroke();
}

// Init
resetEnv();
</script>
</body>
</html>"""


@app.get("/health")
def health():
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


def main():
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run("server.app:app", host="0.0.0.0", port=port, reload=False)

if __name__ == "__main__":
    main()
