import streamlit as st
import numpy as np
from scipy.integrate import solve_ivp, RK45
from scipy.interpolate import interp1d, RegularGridInterpolator
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

# --- GENBRUG AF DIN FYSIK-MOTOR (Classes) ---
# (Jeg har inkluderet dine klasser herunder så appen er komplet)

class AdaptiveRK45(RK45):
    def __init__(self, fun, t0, y0, t_bound, adaptive_max_step_fun=None, **kwargs):
        self._adaptive_max_step_fun = adaptive_max_step_fun
        super().__init__(fun, t0, y0, t_bound, **kwargs)

    def _step_impl(self):
        if self._adaptive_max_step_fun is not None:
            ms = float(self._adaptive_max_step_fun(self.t, self.y))
            if not np.isfinite(ms) or ms <= 0:
                ms = np.inf
            self.max_step = ms
        return super()._step_impl()

class Putt():
    BALL_RADIUS = 0.02135 
    BALL_MASS = 0.04593 
    HOLE_RADIUS = 0.054 
    MAX_CUP_CAPTURE_SPEED = 1.31 
    EFFECTIVE_RADIUS = HOLE_RADIUS - BALL_RADIUS
    g = 9.81

    def __init__(self, D, yslope, xslope_samples, stimp_distance=8): 
        self.D = D 
        self.rho_g = self.compute_rho_g(stimp_distance)
        self.yangle, self.xangles_interp = self.compute_angles(yslope, xslope_samples)
        self.heightmap = self.compute_heightmap()

    def compute_rho_g(self, stimp_distance):
        stimp_velocity = 1.83 
        stimp_distance_m = stimp_distance * 0.3048 
        return 7*stimp_velocity**2/(10 * self.g * stimp_distance_m)
    
    def compute_angles(self, yslope, xslope_samples):
        yangle = np.arctan( yslope / 100 ) 
        xangles = np.arctan( xslope_samples[:, 1] / 100 )
        xangles_interp = interp1d( xslope_samples[:,0], xangles, bounds_error=False, fill_value=(xangles[0], xangles[-1]) )
        return yangle, xangles_interp

    def compute_heightmap(self, xlim=None, ylim=None, N=100):
        D = self.D
        if xlim is None or ylim is None:
            margin = D / 5
            xs = np.linspace(-(margin + D/2), margin + D/2, N)
            ys = np.linspace(-margin, D + margin, N)
        else: 
            xs = np.linspace(*xlim, N)
            ys = np.linspace(*ylim, N)
        X, Y = np.meshgrid(xs, ys)
        Z = X * np.tan( self.xangles_interp(Y) ) + Y * np.tan( self.yangle )
        return X, Y, Z
        
    def simulate(self, theta0, v0, return_sol=False, T=10):
        def stop_event(t, s):
            _, _, vx, vy = s 
            return vx**2 + vy**2 - 1e-6
        stop_event.terminal = True
        stop_event.direction = -1

        def cup_event(t, s):
            x, y, vx, vy = s
            dist_sq = x**2 + (y - self.D)**2
            speed_sq = vx**2 + vy**2 
            return max( dist_sq - (self.HOLE_RADIUS - self.BALL_RADIUS)**2, speed_sq - self.MAX_CUP_CAPTURE_SPEED**2 )
        cup_event.terminal = True
        cup_event.direction = -1

        def ode_rhs(t, s): 
            x, y, vx, vy = s
            rg, g = self.rho_g, self.g
            I_b = 2/5
            theta, varphi = self.xangles_interp(y), self.yangle
            beta = np.arctan2(vx, vy)
            phi = np.arctan2( (rg*np.cos(theta)*np.cos(varphi)*np.sin(beta) - I_b*np.sin(theta)), \
                              (rg*np.cos(theta)*np.cos(varphi)*np.cos(beta) - I_b*np.cos(theta)*np.sin(varphi)) )
            f = g*( (rg*np.cos(theta)*np.cos(varphi)*np.cos(beta) - I_b*np.cos(theta)*np.sin(varphi)) / ( (1 + I_b)*np.cos(phi) ) ) 
            ax = -g*np.sin(theta) - f * np.sin(phi)
            ay = -g*np.cos(theta)*np.sin(varphi) - f * np.cos(phi)
            return [vx, vy, ax, ay]
        
        s0 = np.array([0, 0, v0 * np.sin(theta0), v0 * np.cos(theta0)]) 
        def adaptive_max_step_fun(t, s):
            x, y, vx, vy = s
            speed, dist = np.sqrt(vx**2 + vy**2), np.sqrt(x**2 + (y - self.D)**2)
            return 0.5 * max( self.EFFECTIVE_RADIUS / self.MAX_CUP_CAPTURE_SPEED , dist / speed )
        
        sol = solve_ivp(ode_rhs, [0, T], y0=s0, events=(stop_event, cup_event), 
                        method=AdaptiveRK45, adaptive_max_step_fun=adaptive_max_step_fun, dense_output=True)

        is_captured = sol.t_events[1].size > 0
        final_dist = 0 if is_captured else np.sqrt(sol.y[0][-1]**2 + (sol.y[1][-1] - self.D)**2)
        return (final_dist, sol) if return_sol else final_dist

class PuttVisualiser:
    def __init__(self, putt, theta_deg_bounds=(-15, 15), v0_bounds=(1.0, 4.0), N=40):
        self.putt, self.theta_deg_bounds, self.v0_bounds, self.N = putt, theta_deg_bounds, v0_bounds, N
        self._sweep_distances = None

    def grid(self):
        return np.linspace(*self.theta_deg_bounds, self.N), np.linspace(*self.v0_bounds, self.N)

    def _sweep_final_distance(self):
        if self._sweep_distances is not None: return self._sweep_distances
        thetas_deg, v0s = self.grid()
        dist = np.empty((len(thetas_deg), len(v0s)))
        for i, t_deg in enumerate(thetas_deg):
            t_rad = np.deg2rad(t_deg)
            for j, v in enumerate(v0s):
                dist[i, j] = self.putt.simulate(t_rad, v)
        self._sweep_distances = (thetas_deg, v0s, dist)
        return self._sweep_distances

    def best_putt(self, aggressiveness=0.5, sigma_v=0.07):
        thetas_deg, v0s, dist = self._sweep_final_distance()
        interp = RegularGridInterpolator((thetas_deg, v0s), dist, method="nearest", bounds_error=False, fill_value=np.nan)
        
        # Simpel søgning efter mindste distance (for hastighed i appen)
        idx = np.unravel_index(np.argmin(dist), dist.shape)
        best_theta_deg = thetas_deg[idx[0]]
        best_v0 = v0s[idx[1]]
        
        aim_cups = np.tan(np.deg2rad(best_theta_deg)) * self.putt.D / self.putt.HOLE_RADIUS
        return best_theta_deg, best_v0, aim_cups

# --- STREAMLIT FRONTEND ---
st.set_page_config(page_title="ProPutt Optimizer", layout="centered")

st.title("⛳ ProPutt Optimizer")
st.write("Beregn det perfekte sigtepunkt baseret på fysik.")

# 1. Sidebar til generelle indstillinger
with st.sidebar:
    st.header("Green Indstillinger")
    dist_to_hole = st.slider("Afstand til hul (m)", 1.0, 15.0, 5.0)
    stimp = st.slider("Green hastighed (Stimp)", 7.0, 13.0, 9.0)
    y_slope_pct = st.slider("Hældning mod hul (%)", -5.0, 5.0, 1.0, help="Negativ = Nedbakke, Positiv = Opbakke")

# 2. Input til Slope-profil (XSlope)
st.subheader("Hældningsprofil (Side-slope)")
st.info("Indtast hældning ved forskellige afstande. (Positiv = Hældning mod højre)")

# Dynamisk input tabel-agtig løsning
col1, col2 = st.columns(2)
slope_0m = col1.number_input("Ved 0m (%)", value=2.0)
slope_midm = col2.number_input(f"Ved {dist_to_hole/2:.1f}m (%)", value=0.0)
slope_holm = col1.number_input("Ved hullet (%)", value=-2.0)

# Konstruer xslope_samples
xslope_samples = np.array([[0, slope_0m], [dist_to_hole/2, slope_midm], [dist_to_hole, slope_holm]])

# 3. Beregning
if st.button("BEREGN SIGTEPUNKT", type="primary"):
    with st.spinner('Simulerer 1600 putts...'):
        # Initialiser fysikken
        my_putt = Putt(D=dist_to_hole, yslope=y_slope_pct, xslope_samples=xslope_samples, stimp_distance=stimp)
        vis = PuttVisualiser(my_putt, N=40)
        
        best_theta, best_v0, cups = vis.best_putt()

        # Vis resultat
        st.divider()
        side = "HØJRE" if cups < 0 else "VENSTRE"
        st.metric("Sigt efter", f"{abs(cups):.1f} kopper til {side}")
        st.caption(f"Startfart: {best_v0:.2f} m/s | Startvinkel: {best_theta:.1f}°")

        # Visualisering (Trajektorie)
        fig, ax = plt.subplots()
        _, sol = my_putt.simulate(np.deg2rad(best_theta), best_v0, return_sol=True)
        ax.plot(sol.y[0], sol.y[1], color="green", linewidth=2)
        ax.plot([0], [dist_to_hole], 'ro', label="Hul")
        ax.set_title("Optimal boldbane")
        ax.set_aspect('equal')
        st.pyplot(fig)