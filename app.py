import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import time
from environment import SmartTrafficEnv

# Set Page Config
st.set_page_config(page_title="Smart Traffic AI Controller", page_icon="🚦", layout="wide")

# Custom CSS for Premium Look
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        height: 3em;
        background-color: #262730;
        color: white;
        border: 1px solid #4a4a4a;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        border-color: #00ff00;
        background-color: #1a1b21;
        box-shadow: 0 0 10px rgba(0,255,0,0.2);
    }
    .status-card {
        background: rgba(255, 255, 255, 0.05);
        padding: 20px;
        border-radius: 15px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
    }
    .log-container {
        font-family: 'Courier New', Courier, monospace;
        font-size: 0.85em;
        background: #1a1b21;
        color: white;
        padding: 10px;
        border-radius: 8px;
        height: 300px;
        overflow-y: auto;
    }
    </style>
    """, unsafe_allow_html=True)

# Initialize Session State
if 'env' not in st.session_state:
    st.session_state.env = SmartTrafficEnv(difficulty='medium')
if 'current_state' not in st.session_state:
    st.session_state.current_state = st.session_state.env.reset()
if 'history' not in st.session_state:
    st.session_state.history = []
if 'last_info' not in st.session_state:
    st.session_state.last_info = {}
if 'auto_pilot' not in st.session_state:
    st.session_state.auto_pilot = False

def draw_intersection(state_vec):
    """Draws a 2D top-down view of the intersection."""
    lanes = state_vec[:4]
    current_green = state_vec[4]
    
    fig, ax = plt.subplots(figsize=(8, 8), facecolor='#0e1117')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    
    # Draw Roads
    ax.add_patch(patches.Rectangle((0.4, 0), 0.2, 1, color='#2c3e50')) # N-S Road
    ax.add_patch(patches.Rectangle((0, 0.4), 1, 0.2, color='#2c3e50')) # E-W Road
    
    # Draw Road Lines
    ax.plot([0.5, 0.5], [0, 0.4], color='white', linestyle='--', alpha=0.5)
    ax.plot([0.5, 0.5], [0.6, 1], color='white', linestyle='--', alpha=0.5)
    ax.plot([0, 0.4], [0.5, 0.5], color='white', linestyle='--', alpha=0.5)
    ax.plot([0.6, 1], [0.5, 0.5], color='white', linestyle='--', alpha=0.5)
    
    # Lane Centers & Directions: 0:North, 1:South, 2:East, 3:West
    lane_cfg = [
        {'pos': (0.45, 0.75), 'dir': (0, 0.05), 'color': '#3498db', 'name': 'North'},
        {'pos': (0.55, 0.25), 'dir': (0, -0.05), 'color': '#e74c3c', 'name': 'South'},
        {'pos': (0.75, 0.55), 'dir': (0.05, 0), 'color': '#2ecc71', 'name': 'East'},
        {'pos': (0.25, 0.45), 'dir': (-0.05, 0), 'color': '#f1c40f', 'name': 'West'}
    ]
    
    for i, cfg in enumerate(lane_cfg):
        count = int(lanes[i])
        # Draw "Cars"
        for c in range(count):
            offset = c * 0.04
            cx = cfg['pos'][0] + (cfg['dir'][0] * -c)
            cy = cfg['pos'][1] + (cfg['dir'][1] * -c)
            ax.add_patch(patches.Circle((cx, cy), 0.015, color=cfg['color'], alpha=0.8))
        
        # Draw Signal Light
        light_color = 'green' if i == current_green else ('yellow' if st.session_state.last_info.get('is_yellow_phase', False) and i == st.session_state.env.last_action else 'red')
        
        # Position signals at the edge of the intersection
        sig_pos = [
            (0.5, 0.65), (0.5, 0.35), (0.65, 0.5), (0.35, 0.5)
        ]
        ax.add_patch(patches.Circle(sig_pos[i], 0.03, color=light_color, ec='white', lw=1))
        ax.text(sig_pos[i][0], sig_pos[i][1], cfg['name'][0], color='white', ha='center', va='center', fontsize=8, fontweight='bold')

    plt.tight_layout()
    return fig

def update_step(action_idx):
    """Processes environment step."""
    next_state, reward, done, info = st.session_state.env.step(action_idx)
    st.session_state.current_state = next_state
    st.session_state.last_info = info
    
    phase_text = "YELLOW" if info['is_yellow_phase'] else "GREEN"
    log_entry = f"Step {info['total_steps']:03d} | Lane {action_idx} {phase_text} | Reward: {reward:.3f} | Cars: {info.get('total_cars', sum(next_state[:4]))}"
    st.session_state.history.insert(0, log_entry)
    
    if done:
        st.warning("Episode Complete!")
        time.sleep(1)
        st.session_state.current_state = st.session_state.env.reset()
        st.session_state.history = ["-- Simulation Reset --"]

# Main Layout
st.title("🚦 Smart Traffic Signal Control")
st.markdown("Optimization of traffic flow using **Reinforcement Learning** patterns.")

col_map, col_ctrl = st.columns([2, 1])

with col_map:
    st.markdown('<div class="status-card">', unsafe_allow_html=True)
    st.subheader("Live Intersection Visualization")
    fig = draw_intersection(st.session_state.current_state)
    st.pyplot(fig)
    st.markdown('</div>', unsafe_allow_html=True)

with col_ctrl:
    st.markdown('<div class="status-card">', unsafe_allow_html=True)
    st.subheader("Control Hub")
    
    with st.expander("Settings", expanded=True):
        diff = st.selectbox("Traffic Density", ["Easy", "Medium", "Hard"], index=1)
        if st.button("Apply & Reset"):
            st.session_state.env = SmartTrafficEnv(difficulty=diff.lower())
            st.session_state.current_state = st.session_state.env.reset()
            st.session_state.history = ["Settings updated. Resetting..."]
            st.rerun()

    st.divider()
    
    auto_pilot = st.toggle("🚀 Auto-Pilot (Greedy AI)", value=st.session_state.auto_pilot)
    st.session_state.auto_pilot = auto_pilot

    if auto_pilot:
        # Greedy logic: Pick lane with most cars
        state = st.session_state.current_state
        action = np.argmax(state[:4])
        update_step(action)
        time.sleep(0.3)
        st.rerun()
    else:
        st.write("Manual Control:")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("North"): update_step(0); st.rerun()
            if st.button("East"): update_step(2); st.rerun()
        with c2:
            if st.button("South"): update_step(1); st.rerun()
            if st.button("West"): update_step(3); st.rerun()

    st.divider()
    st.subheader("Activity Log")
    log_content = "\n".join(st.session_state.history[:15])
    st.markdown(f'<div class="log-container"><pre>{log_content}</pre></div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

st.sidebar.title("📊 Efficiency Metrics")
total_cars = sum(st.session_state.current_state[:4])
max_total = 80 # 4 lanes * 20 max
efficiency = max(0, 100 - (total_cars / max_total * 100))

st.sidebar.metric("Traffic Efficiency", f"{efficiency:.1f}%", delta=f"{efficiency-50:.1f}%")
st.sidebar.progress(efficiency/100)

st.sidebar.write(f"**Total Steps:** `{st.session_state.last_info.get('total_steps', 0)} / 100`")
st.sidebar.info("💡 **AI Goal:** Keep the Efficiency as high as possible by minimizing queue lengths.")
