import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


# ======================================================
# 1. Distance-free logic (does not require true distance)
# ======================================================

def calculate_auditory_looming(decibel_list, dt):
    """
    Compute looming (d/dt ln(I)) from decibel history.
    Uses central differences on the last 3 samples.
    Returns np.nan if not enough samples are provided.
    """
    if len(decibel_list) < 3:
        return np.nan
    triplet = np.array(decibel_list[-3:])
    change_in_db = (triplet[2] - triplet[0]) / (2*dt)
    looming_value = 0.2303 * change_in_db
    return looming_value

def calculate_auditory_ttc(looming_value, eps=1e-6):
    lv = looming_value
    if np.abs(lv) < eps or np.isnan(lv):
        return np.inf
    return 2.0 / lv

def calculate_frequency_change(frequency_list, dt):
    """
    Compute normalized frequency slope: (df/dt)/f
    Uses central differences on the last 3 samples.
    Returns 0.0 if not enough samples are provided.
    """
    if len(frequency_list) < 3:
        return 0.0
    triplet = np.array(frequency_list[-3:])
    df = (triplet[2] - triplet[0]) / (2*dt)
    return df / (triplet[-1] + 1e-6)

def classify_acceleration(Lf, strong=0.075, weak=0.025):
    if Lf <= -strong: return -2
    elif Lf <= -weak: return -1
    elif Lf <  weak:  return 0
    elif Lf <  strong:return 1
    else:             return 2

def base_ttc_threat(ttc):
    if ttc is None or np.isnan(ttc) or np.isinf(ttc) or ttc <= 0: return 0
    elif ttc <= 1: return 5
    elif ttc <= 2: return 4
    elif ttc <= 3: return 3
    elif ttc <= 5: return 2
    elif ttc <= 8: return 1
    else:          return 0

def adjust_threat(base, acc_signal):
    level = float(base)
    if   acc_signal == -2: level -= 1
    elif acc_signal == -1: level -= 0.25
    elif acc_signal ==  1: level += 0.5
    elif acc_signal ==  2: level += 1
    return max(0, min(5, level))


def categorize_threat(score):
    if score >= 3.5: return "HIGH"
    elif score >= 2: return "MEDIUM"
    elif score > 0:  return "LOW"
    else:            return "NONE"


# ======================================================
# 2. Ground-truth dependent logic (requires true distance)
# ======================================================

def ground_truth_looming(r, dt):  # r is the distance/range list
    r_dot = np.gradient(r, dt)    # r dot is the rate of change of distance/range
    ground_looming_value = -2*r_dot / (r+1e-6)  # Adding a small value to avoid division by zero
    return ground_looming_value


# (Optional) Validation / error metrics
'''
ground_looming_value = ground_truth_looming(distance_list, dt)
ground_ttc = calculate_auditory_ttc(ground_looming_value)
print("Ground Truth Looming Value:", ground_looming_value)
print("Ground Truth TTC:", ground_ttc)

# Looming with known distance and reference volume to compare to ground truth
L_ref = 90 # Reference volume in decibels (90 dB at 1 meter)
db = L_ref - np.log10(distance_list)*20 # convert distance to decibels
looming_value_with_ref = calculate_auditory_looming(db, dt)
auditory_ttc_with_ref = calculate_auditory_ttc(looming_value_with_ref)
print("Looming Value with Reference Volume:", looming_value_with_ref)
print("Auditory TTC with Reference Volume:", auditory_ttc_with_ref)

rmse = np.sqrt(np.mean((ground_looming_value - looming_value_with_ref)**2))
print("RMSE between Ground Truth Looming and Looming with Reference Volume:", rmse)
pearson_correlation = np.corrcoef(ground_looming_value, looming_value_with_ref)[0, 1]
print("Pearson Correlation between Ground Truth Looming and Looming with Reference Volume:", pearson_correlation)
'''


# ======================================================
# 3. Full train simulation (state + signals + visualization)
# ======================================================

def simulate_train_state(
    t,                      # current sim time (s)
    r=1000.0,               # start distance (m)
    v0=40.0,                # initial closing speed toward sensor (m/s)
    accel_start_r=700.0,    # begin accelerating when r <= this (m)
    decel_start_r=300.0,    # begin decelerating when r <= this (m)
    dec=-15,                # deceleration (negative m/s^2); set 0.0 to disable decel
    acc=15,                 # acceleration (positive m/s^2); set 0.0 to disable accel
    dt_step=0.01            # internal integrator step (s), keep small (e.g., your frame DT)
):
    """
    Rules (evaluated every tiny step):
      - If decel enabled and r <= decel_start_r: use dec (negative).
      - Else if accel enabled and r <= accel_start_r: use acc (positive).
      - Else: a_cur = 0 (coast).
    Returns (r_t, v_t) at time t. r is clamped >= 1.0 for stability.
    """
    # Normalize flags based on signs:
    use_accel = acc > 0.0
    use_decel = dec < 0.0

    # Ensure sensible ordering if both are used:
    if use_accel and use_decel and accel_start_r < decel_start_r:
        accel_start_r, decel_start_r = decel_start_r, accel_start_r  # far (accel) ≥ near (decel)

    # State we integrate:
    r_cur = float(r)
    v_cur = float(max(0.0, v0))
    t_rem = float(max(0.0, t))

    # Integrate in tiny steps (last partial step included)
    while t_rem > 0.0 and r_cur > 0.0:
        dt = dt_step if t_rem > dt_step else t_rem

        # Choose current acceleration based on current distance:
        if use_decel and r_cur <= decel_start_r:
            a_cur = dec                        # braking wins when we're inside decel zone
        elif use_accel and r_cur <= accel_start_r:
            a_cur = acc                        # accelerate in accel zone (outside decel zone)
        else:
            a_cur = 0.0                        # otherwise coast

        # Kinematic update over dt (closing motion toward sensor at x=0):
        s = v_cur*dt + 0.5*a_cur*dt*dt
        if s < 0.0:  # numerical guard (e.g., tiny negative from rounding)
            s = 0.0

        # Update distance and speed, with basic clamping:
        r_cur = max(0.0, r_cur - s)
        v_cur = max(0.0, v_cur + a_cur*dt)

        # If we hit the sensor or fully stopped, we can break early
        if r_cur <= 0.0 or v_cur <= 0.0 and a_cur <= 0.0:
            # If we fully stopped while still away from sensor, we remain there.
            break

        t_rem -= dt

    # Keep r >= 1.0 m to avoid log/div-by-zero in your signal generation
    return max(1.0, r_cur), v_cur

def world_to_signals(r, v, c=343.0, I0=1.0, f0=300.0):
    """Generate intensity I ~ 1/r^2 and Doppler frequency from radial speed."""
    I = I0 / (r**2)
    # Doppler for approach: observed f = f0 * c / (c - v) with v > 0 toward sensor
    f = f0 * c / (c - v + 1e-9)
    # Convert intensity to decibels relative scale (arbitrary reference)
    db = 10.0 * np.log10(I + 1e-12) + 90.0
    return db, f


# ------------------------
# Real-time simulation and plotting
# ------------------------
DT = 0.05              # simulation step (s) ~20 Hz
SIM_TIME = 40.0        # seconds
N = int(SIM_TIME / DT)

# Buffers for rolling plots
t_hist = []
ttc_hist = []
score_hist = []

# For derivatives, keep last values
db_history = []
f_history  = []

# Matplotlib layout
plt.figure(figsize=(10,6))
gs = plt.GridSpec(2,2, height_ratios=[1,1], width_ratios=[2,1], hspace=0.35, wspace=0.35)

# Left top: track view
ax_track = plt.subplot(gs[0,0])
ax_track.set_title("Train approach (1D)")
ax_track.set_xlim(-20, 1020)   # sensor at 0, train starts near 800
ax_track.set_ylim(-2, 2)
ax_track.set_yticks([])
ax_track.axvline(0, linestyle="--")  # sensor line
train_dot, = ax_track.plot([], [], marker="s", markersize=12)
sensor_marker, = ax_track.plot([0],[0], marker="o", markersize=10)
track_line, = ax_track.plot([0,1000],[0,0], linewidth=1)

# Right top: big threat badge
ax_badge = plt.subplot(gs[0,1])
ax_badge.axis("off")
badge_text = ax_badge.text(0.5, 0.6, "NONE", ha="center", va="center", fontsize=28, fontweight="bold")
sub_text   = ax_badge.text(0.5, 0.35, "TTC: ∞ s\nLf: 0.000", ha="center", va="center", fontsize=12)

# Bottom left: TTC over time
ax_ttc = plt.subplot(gs[1,0])
ax_ttc.set_title("TTC (s)")
ax_ttc.set_xlim(0, SIM_TIME)
ax_ttc.set_ylim(0, 12)
ttc_line, = ax_ttc.plot([], [])

# Bottom right: threat score over time
ax_score = plt.subplot(gs[1,1])
ax_score.set_title("Threat Score (0–5)")
ax_score.set_xlim(0, SIM_TIME)
ax_score.set_ylim(0, 5.2)
score_line, = ax_score.plot([], [])

def update(frame):
    t = frame * DT

    # --- world step ---
    r, v = simulate_train_state(t)
    db, f = world_to_signals(r, v)

    # Accumulate for derivatives (small buffer)
    db_history.append(db)
    f_history.append(f)

    # Use distance-free functions
    looming = calculate_auditory_looming(db_history, DT)
    ttc = calculate_auditory_ttc(looming)
    Lf = calculate_frequency_change(f_history, DT)

    # Threat scoring
    base = base_ttc_threat(ttc)
    acc_bin = classify_acceleration(Lf)
    score = adjust_threat(base, acc_bin)

    # --- update plots ---
    # Track view: sensor at x=0, train at x=r (positive side)
    train_dot.set_data([r],[0])

    # Badge text and color
    cat = categorize_threat(score)
    badge_text.set_text(cat)
    sub_text.set_text(f"TTC: {'∞' if np.isinf(ttc) else f'{ttc:0.1f}'} s\nLf: {Lf: .4f}")
    color = {"NONE":"#000000ff", "LOW":"#8bc34a", "MEDIUM":"#ffc107", "HIGH":"#f44336"}[cat]
    badge_text.set_color(color)

    # Rolling history for plots
    t_hist.append(t)
    ttc_hist.append(np.nan if np.isinf(ttc) else min(12.0, max(0.0, ttc)))
    score_hist.append(score)
    ttc_line.set_data(t_hist, ttc_hist)
    score_line.set_data(t_hist, score_hist)

    # Scroll x-lims nicely
    if t > 10:
        ax_ttc.set_xlim(t-10, t)
        ax_score.set_xlim(t-10, t)

    return (train_dot, badge_text, sub_text, ttc_line, score_line)

ani = FuncAnimation(plt.gcf(), update, frames=N, interval=int(DT*1000), blit=False, repeat=False)
plt.show()