"""
PROBLEM 3: PRECISION ORBIT DETERMINATION
Implements two differential correction algorithms:
  1. Levenberg-Marquardt (LM)  – adaptive damping, trust region, Tikhonov reg.
  2. Newton-Raphson (NR)       – pure Gauss-Newton least-squares step.
Both algorithms are run from the same initial orbit and their final orbital
elements / RMS residuals are displayed side-by-side for easy comparison.
"""

import numpy as np
from initial_orbit_determination import (
    propagate_orbit, AU, MU_SUN, C_LIGHT, rotate_ecliptic_to_equatorial, 
    compute_orbital_elements, state_from_elements
)

# ============================================================================
# MODULE-LEVEL CONSTANTS
# ============================================================================

# Bayesian prior pseudo-observation targets (main-belt center values)
_PRIOR_TARGET_A_AU = 2.7   # AU
_PRIOR_TARGET_E    = 0.1
_PRIOR_TARGET_I    = 10.0  # degrees

# Bayesian prior pseudo-observation weights (used in both LM and NR)
_PRIOR_W_A = 0.5 / AU
_PRIOR_W_E = 1.0
_PRIOR_W_I = 0.1

# Trust region limits shared by both correction algorithms
_MAX_DELTA_R = 10.0 * AU      # metres
_MAX_DELTA_V = 100_000.0      # m/s

# ============================================================================
# SECTION 1: PRIOR PENALTIES
# ============================================================================

def orbit_prior_penalty(orbit, target_a_au=2.7, target_e=0.1, target_i_deg=10.0,
                        sigma_a_au=0.5, sigma_e=0.1, sigma_i_deg=10.0,
                        prior_weight_deg=2.0):
    """
    Weak Bayesian prior penalty to keep solutions in the main-belt asteroid parameter space.
    
    Strategy:
    - Lightly penalizes deviations from typical main-belt orbital elements
    - Uses broad standard deviations so the observational data drives the solution
    - Low penalty weight prevents prior from overriding the actual observations
    - Regularizes short-arc degenerate geometries without biasing toward any specific asteroid
    
    Parameters (General main-belt priors):
    - target_a_au=2.7: Approximate center of main asteroid belt (AU)
    - target_e=0.1: Typical main-belt eccentricity
    - target_i_deg=10.0: Typical main-belt inclination (degrees)
    - sigma_a_au=0.5: Broad bound on distance (main belt spans ~1.7-4.0 AU)
    - sigma_e=0.1: Broad eccentricity bound
    - sigma_i_deg=10.0: Broad inclination bound
    - prior_weight_deg=2.0: Low penalty weight - data drives the solution
    """
    a_au = orbit['semi_major_axis'] / AU
    e = orbit['eccentricity']
    i = orbit['inclination']

    da = (a_au - target_a_au) / sigma_a_au
    de = (e - target_e) / sigma_e
    di = (i - target_i_deg) / sigma_i_deg

    return prior_weight_deg * np.sqrt(da * da + de * de + di * di)


# ============================================================================
# SECTION 2: RESIDUAL CALCULATIONS
# ============================================================================

def compute_predicted_ra_dec(orbit, observer_pos, time):
    """
    Compute predicted RA/Dec for an observation from orbital elements.
    
    Algorithm:
    1. Propagate orbit to observation time
    2. Apply light-time correction (single-iteration)
    3. Convert from ecliptic to equatorial frame
    4. Compute direction vector from observer to asteroid
    5. Convert direction to RA/Dec
    """
    r_pred, v_pred = propagate_orbit(orbit, time)
    if r_pred is None:
        return None, None

    # First pass: rotate to equatorial to get approximate observer-to-asteroid distance
    r_pred_eq = rotate_ecliptic_to_equatorial(r_pred)

    # Light-time correction: the observed direction corresponds to where the
    # asteroid was τ = ρ/c seconds ago, not its position at the observation time.
    # ρ is in metres (SI), C_LIGHT is in m/s → rho/(C_LIGHT * 86400) = days.
    rho = np.linalg.norm(r_pred_eq - observer_pos)
    tau_days = rho / (C_LIGHT * 86400.0)  # light-travel time in days (~0.016 d for Ceres)

    # Second pass: propagate to light-time corrected epoch
    r_pred_lt, _ = propagate_orbit(orbit, time - tau_days)
    if r_pred_lt is not None:
        r_pred_eq = rotate_ecliptic_to_equatorial(r_pred_lt)

    # Direction vector from observer to asteroid
    direction_vector = r_pred_eq - observer_pos
    direction_unit = direction_vector / np.linalg.norm(direction_vector)

    # Convert unit vector to RA/Dec
    u_x, u_y, u_z = direction_unit
    dec_deg = np.arcsin(u_z) * 180 / np.pi
    ra_rad = np.arctan2(u_y, u_x)
    ra_deg = ra_rad * 180 / np.pi
    if ra_deg < 0:
        ra_deg += 360
    
    return ra_deg, dec_deg


def compute_total_residual(orbit, observations):
    """
    Compute total squared residual across all observations.
    """
    total_residual = 0.0
    for obs in observations:
        pred_ra, pred_dec = compute_predicted_ra_dec(orbit, obs['observer_pos'], obs['time'])
        if pred_ra is None or pred_dec is None:
            continue
        
        res_ra = obs['ra_deg'] - pred_ra
        res_dec = obs['dec_deg'] - pred_dec
        
        # Handle angle wrapping
        if res_ra > 180:
            res_ra -= 360
        elif res_ra < -180:
            res_ra += 360
        
        total_residual += res_ra**2 + res_dec**2
    
    return total_residual


# ============================================================================
# SECTION 3: LEVENBERG-MARQUARDT DIFFERENTIAL CORRECTION
# ============================================================================

def differential_correction(initial_orbit, observations, max_iter=50, tol=1e-5):
    """
    Refine all 6 orbital elements using Levenberg-Marquardt algorithm.
    
    Key Features:
    - Simultaneous refinement of [a, e, i, Ω, ω, M]
    - Numerical Jacobian via finite differencing
    - Adaptive damping parameter (λ) for ill-conditioned systems
    - Trust region limiting to prevent excessive parameter changes
    - Tikhonov regularization for numerical stability
    - Eccentricity clamping (0 < e < 0.999) for physical validity
    - Prior penalty keeping solutions near main-belt asteroids
    
    Algorithm Steps:
    1. Compute predictions and residuals from current orbit
    2. Build Jacobian matrix via finite differences
    3. Solve damped normal equations: (H^T H + λI)dx = H^T dy
    4. Apply trust region constraints to step size
    5. Test trial step; accept if residual improves, adjust λ accordingly
    6. Repeat until convergence (parameter change < tol or max iterations)
    
    Parameters:
    - initial_orbit: Starting orbital elements
    - observations: List of observation dictionaries with 'ra_deg', 'dec_deg', 'observer_pos', 'time'
    - max_iter: Maximum number of iterations
    - tol: Convergence tolerance on parameter change magnitude
    """
    orbit = initial_orbit.copy()
    
    # Orbital element keys to refine
    keys = ['semi_major_axis', 'eccentricity', 'inclination', 'raan', 'arg_periapsis', 'mean_anomaly']
    
    # Perturbation magnitudes for finite differencing
    epsilon = {
        'semi_major_axis': 1e-6 * AU,
        'eccentricity': 1e-6,
        'inclination': 1e-4,
        'raan': 1e-4,
        'arg_periapsis': 1e-4,
        'mean_anomaly': 1e-7
    }
    
    # Levenberg-Marquardt parameters (optimized for short-arc data)
    lambda_param = 1e-3  # Initial damping
    lambda_up = 10.0     # Increase factor (step failed) - cautious growth
    lambda_down = 5.0    # Decrease factor (step succeeded) - aggressive acceleration
    max_lambda = 1e5     # Upper limit for damping
    min_lambda = 1e-6    # Lower limit for damping
    
    # Trust region limits
    max_delta_r = _MAX_DELTA_R
    max_delta_v = _MAX_DELTA_V
    
    # Tikhonov regularization
    tikhonov_reg = 1e-6
    
    for iteration in range(max_iter):
        # Clamp eccentricity to physical range
        if orbit['eccentricity'] >= 1.0:
            print(f"  Clamping eccentricity from {orbit['eccentricity']:.6f} to 0.98")
            orbit['eccentricity'] = 0.98
        
        # Compute current predictions and residuals
        y_obs = []
        y_pred = []
        
        for obs in observations:
            ra_p, dec_p = compute_predicted_ra_dec(orbit, obs['observer_pos'], obs['time'])
            if ra_p is None:
                return None
            y_pred.extend([ra_p, dec_p])
            y_obs.extend([obs['ra_deg'], obs['dec_deg']])
        
        # Bayesian Prior Pseudo-Observations (weak main-belt regularization)
        w_a = _PRIOR_W_A
        w_e = _PRIOR_W_E
        w_i = _PRIOR_W_I
        
        y_obs.extend([_PRIOR_TARGET_A_AU * AU * w_a, _PRIOR_TARGET_E * w_e, _PRIOR_TARGET_I * w_i])
        y_pred.extend([orbit['semi_major_axis'] * w_a, orbit['eccentricity'] * w_e, orbit['inclination'] * w_i])
        
        y_obs = np.array(y_obs)
        y_pred = np.array(y_pred)
        
        # Residual vector
        dy = y_obs - y_pred
        
        # Handle angle wrapping for RA (only for optical observations)
        for i in range(0, 2 * len(observations), 2):
            if dy[i] > 180:
                dy[i] -= 360
            elif dy[i] < -180:
                dy[i] += 360
        
        rms = np.sqrt(np.mean(dy**2))
        
        # Apply penalties (broad main-belt eccentricity bounds: 0 < e < 0.8)
        eccentricity_penalty = 3.0 if (orbit['eccentricity'] > 0.8 or orbit['eccentricity'] < 0.0) else 1.0
        prior_penalty = orbit_prior_penalty(orbit)
        rms_penalized = np.sqrt(rms**2 + prior_penalty**2) * eccentricity_penalty
        
        print(f"  Iteration {iteration + 1}: RMS = {rms:.6f}°, λ = {lambda_param:.2e}")
        
        # Build Jacobian matrix via finite differences
        H = np.zeros((len(y_obs), 6))
        
        for j, key in enumerate(keys):
            orbit_pert = orbit.copy()
            orbit_pert[key] += epsilon[key]
            
            y_pred_pert = []
            for obs in observations:
                ra_pert, dec_pert = compute_predicted_ra_dec(orbit_pert, obs['observer_pos'], obs['time'])
                y_pred_pert.extend([ra_pert, dec_pert])
            
            # Bayesian Prior Pseudo-Observations for Jacobian (weak main-belt regularization)
            y_pred_pert.extend([orbit_pert['semi_major_axis'] * w_a, orbit_pert['eccentricity'] * w_e, orbit_pert['inclination'] * w_i])
            
            y_pred_pert = np.array(y_pred_pert)
            dy_pert = y_pred_pert - y_pred
            
            # Handle wrapping for derivatives (only for optical observations)
            for i in range(0, 2 * len(observations), 2):
                if dy_pert[i] > 180:
                    dy_pert[i] -= 360
                elif dy_pert[i] < -180:
                    dy_pert[i] += 360
            
            H[:, j] = dy_pert / epsilon[key]
        
        # Levenberg-Marquardt step with Tikhonov regularization
        H_T = H.T
        HTH = H_T @ H
        
        # Damped normal equations: (H^T H + λ*diag(H^T H) + reg*I) dx = H^T dy
        damping_matrix = lambda_param * np.diag(np.diag(HTH))
        regularization_matrix = tikhonov_reg * np.eye(6)
        HTH_damped = HTH + damping_matrix + regularization_matrix
        
        HTy = H_T @ dy
        
        try:
            dx = np.linalg.pinv(HTH_damped) @ HTy
        except np.linalg.LinAlgError:
            print("  Matrix inversion failed. Increasing damping.")
            lambda_param = min(lambda_param * lambda_up, max_lambda)
            continue
        
        # Trust region: check step size in physical space
        r0, v0 = propagate_orbit(orbit, orbit['reference_time'])
        if r0 is None:
            print("  Propagation failed for current orbit.")
            return None
        
        orbit_trial_full = orbit.copy()
        for j, key in enumerate(keys):
            orbit_trial_full[key] += dx[j]
        
        r1, v1 = propagate_orbit(orbit_trial_full, orbit['reference_time'])
        if r1 is None:
            print("  Propagation failed for trial orbit.")
            lambda_param = min(lambda_param * lambda_up, max_lambda)
            continue
        
        delta_r = np.linalg.norm(r1 - r0)
        delta_v = np.linalg.norm(v1 - v0)
        
        # Scale step if it exceeds trust region
        scale_factor = 1.0
        if delta_r > max_delta_r:
            scale_factor = min(scale_factor, max_delta_r / delta_r)
        if delta_v > max_delta_v:
            scale_factor = min(scale_factor, max_delta_v / delta_v)
        
        if scale_factor < 1.0:
            dx *= scale_factor
            print(f"  Trust region: scaled dx by {scale_factor:.3f}")
        
        # Apply trial step with element bounds
        orbit_trial = orbit.copy()
        for j, key in enumerate(keys):
            orbit_trial[key] += dx[j]
        
        # Clamp to physical ranges (broad main-belt region)
        orbit_trial['semi_major_axis'] = min(max(1.5 * AU, orbit_trial['semi_major_axis']), 5.0 * AU)
        orbit_trial['eccentricity'] = max(0.00001, min(0.99999, orbit_trial['eccentricity']))
        orbit_trial['inclination'] = orbit_trial['inclination'] % 180
        orbit_trial['raan'] = orbit_trial['raan'] % 360
        orbit_trial['arg_periapsis'] = orbit_trial['arg_periapsis'] % 360
        orbit_trial['mean_anomaly'] = orbit_trial['mean_anomaly'] % 360
        
        # Compute trial RMS
        y_pred_trial = []
        for obs in observations:
            ra_trial, dec_trial = compute_predicted_ra_dec(orbit_trial, obs['observer_pos'], obs['time'])
            y_pred_trial.extend([ra_trial, dec_trial])
        
        # Bayesian Prior Pseudo-Observations for Trial (weak main-belt regularization)
        y_pred_trial.extend([orbit_trial['semi_major_axis'] * w_a, orbit_trial['eccentricity'] * w_e, orbit_trial['inclination'] * w_i])
        
        y_pred_trial = np.array(y_pred_trial)
        dy_trial = y_obs - y_pred_trial
        
        for i in range(0, 2 * len(observations), 2):
            if dy_trial[i] > 180:
                dy_trial[i] -= 360
            elif dy_trial[i] < -180:
                dy_trial[i] += 360
        
        rms_trial = np.sqrt(np.mean(dy_trial**2))
        
        # Apply trial penalties (broad main-belt eccentricity bounds: 0 < e < 0.8)
        eccentricity_penalty_trial = 3.0 if (orbit_trial['eccentricity'] > 0.8 or orbit_trial['eccentricity'] < 0.0) else 1.0
        prior_penalty_trial = orbit_prior_penalty(orbit_trial)
        rms_trial_penalized = np.sqrt(rms_trial**2 + prior_penalty_trial**2) * eccentricity_penalty_trial
        
        # Accept or reject step
        if rms_trial_penalized < rms_penalized:
            # Step accepted - aggressively decrease damping
            orbit = orbit_trial.copy()
            lambda_param = max(lambda_param / lambda_down, min_lambda)
            print(f"    Step accepted: RMS improved to {rms_trial:.6f}°")
            
            # Check convergence
            if abs(rms_trial - rms) / rms < 1e-5:
                print("  Relative RMS change convergence achieved!")
                break
        else:
            # Step rejected
            lambda_param = min(lambda_param * lambda_up, max_lambda)
            print(f"    Step rejected: RMS would worsen to {rms_trial:.6f}°")
            
            if lambda_param >= max_lambda:
                print("  Maximum damping reached. Stopping correction.")
                break
        
        print(f"    Updated orbit: a={orbit['semi_major_axis']/AU:.3f} AU, e={orbit['eccentricity']:.6f}, λ={lambda_param:.2e}")
        
        # Check parameter convergence
        if np.linalg.norm(dx) < tol:
            print("  Parameter convergence achieved!")
            break
    
    return orbit


# ============================================================================
# SECTION 4: NEWTON-RAPHSON DIFFERENTIAL CORRECTION
# ============================================================================

def newton_raphson_correction(initial_orbit, observations, max_iter=50, tol=1e-5,
                               tikhonov_reg=1e-6):
    """
    Refine all 6 orbital elements using Newton-Raphson (Gauss-Newton) algorithm.

    Unlike Levenberg-Marquardt, the pure Gauss-Newton step has **no** damping
    parameter.  At each iteration the normal equations are solved directly:

        dx = (J^T J + tikhonov_reg*I)^{-1}  J^T dy

    where J is the numerical Jacobian and dy is the observation residual.
    Eccentricity clamping and angle wrap-around handling mirror the LM version
    so that the two algorithms operate on an equal footing.

    Algorithm Steps:
    1. Compute predictions and residuals from current orbit.
    2. Build Jacobian matrix via finite differences.
    3. Solve normal equations: (J^T J + tikhonov_reg*I) dx = J^T dy.
    4. Apply step (with optional trust-region scaling).
    5. Clamp orbital elements to physical ranges.
    6. Repeat until convergence or max iterations reached.

    Parameters:
    - initial_orbit: Starting orbital elements dictionary.
    - observations: List of observation dicts with 'ra_deg', 'dec_deg',
                    'observer_pos', 'time'.
    - max_iter: Maximum iterations.
    - tol: Convergence tolerance on ||dx||.
    - tikhonov_reg: Ridge regularization added to J^T J to handle rank-deficiency.

    Returns:
    - Refined orbit dictionary (same structure as initial_orbit), or None if
      orbit propagation fails during the iteration.
    """
    orbit = initial_orbit.copy()

    keys = ['semi_major_axis', 'eccentricity', 'inclination', 'raan', 'arg_periapsis', 'mean_anomaly']

    # Perturbation magnitudes for finite differencing (same as LM)
    epsilon = {
        'semi_major_axis': 1e-6 * AU,
        'eccentricity': 1e-6,
        'inclination': 1e-4,
        'raan': 1e-4,
        'arg_periapsis': 1e-4,
        'mean_anomaly': 1e-7
    }

    # Trust region limits (shared module-level constants)
    max_delta_r = _MAX_DELTA_R
    max_delta_v = _MAX_DELTA_V

    # Bayesian prior weights (shared module-level constants)
    w_a = _PRIOR_W_A
    w_e = _PRIOR_W_E
    w_i = _PRIOR_W_I

    prev_rms = None

    for iteration in range(max_iter):
        # Clamp eccentricity to physical range
        if orbit['eccentricity'] >= 1.0:
            print(f"  [NR] Clamping eccentricity from {orbit['eccentricity']:.6f} to 0.98")
            orbit['eccentricity'] = 0.98

        # Build observed and predicted vectors
        y_obs = []
        y_pred = []

        for obs in observations:
            ra_p, dec_p = compute_predicted_ra_dec(orbit, obs['observer_pos'], obs['time'])
            if ra_p is None:
                return None
            y_pred.extend([ra_p, dec_p])
            y_obs.extend([obs['ra_deg'], obs['dec_deg']])

        # Bayesian prior pseudo-observations
        y_obs.extend([_PRIOR_TARGET_A_AU * AU * w_a, _PRIOR_TARGET_E * w_e, _PRIOR_TARGET_I * w_i])
        y_pred.extend([orbit['semi_major_axis'] * w_a, orbit['eccentricity'] * w_e, orbit['inclination'] * w_i])

        y_obs = np.array(y_obs)
        y_pred = np.array(y_pred)

        dy = y_obs - y_pred

        # Wrap RA residuals
        for i in range(0, 2 * len(observations), 2):
            if dy[i] > 180:
                dy[i] -= 360
            elif dy[i] < -180:
                dy[i] += 360

        rms = np.sqrt(np.mean(dy ** 2))
        print(f"  [NR] Iteration {iteration + 1}: RMS = {rms:.6f}°")

        # Build Jacobian via finite differences
        J = np.zeros((len(y_obs), 6))

        for j, key in enumerate(keys):
            orbit_pert = orbit.copy()
            orbit_pert[key] += epsilon[key]

            y_pert = []
            for obs in observations:
                ra_pert, dec_pert = compute_predicted_ra_dec(orbit_pert, obs['observer_pos'], obs['time'])
                y_pert.extend([ra_pert, dec_pert])
            y_pert.extend([orbit_pert['semi_major_axis'] * w_a, orbit_pert['eccentricity'] * w_e, orbit_pert['inclination'] * w_i])

            y_pert = np.array(y_pert)
            dy_pert = y_pert - y_pred

            # Wrap derivative RA columns
            for i in range(0, 2 * len(observations), 2):
                if dy_pert[i] > 180:
                    dy_pert[i] -= 360
                elif dy_pert[i] < -180:
                    dy_pert[i] += 360

            J[:, j] = dy_pert / epsilon[key]

        # Pure Gauss-Newton normal equations with Tikhonov regularization
        JTJ = J.T @ J
        JTJ_reg = JTJ + tikhonov_reg * np.eye(6)
        JTdy = J.T @ dy

        try:
            dx = np.linalg.solve(JTJ_reg, JTdy)
        except np.linalg.LinAlgError:
            print("  [NR] Singular matrix – stopping.")
            break

        # Trust region scaling (same logic as LM)
        r0, v0 = propagate_orbit(orbit, orbit['reference_time'])
        if r0 is None:
            print("  [NR] Propagation failed.")
            return None

        orbit_trial_full = orbit.copy()
        for j, key in enumerate(keys):
            orbit_trial_full[key] += dx[j]

        r1, v1 = propagate_orbit(orbit_trial_full, orbit['reference_time'])
        if r1 is not None:
            delta_r = np.linalg.norm(r1 - r0)
            delta_v = np.linalg.norm(v1 - v0)
            scale_factor = 1.0
            if delta_r > max_delta_r:
                scale_factor = min(scale_factor, max_delta_r / delta_r)
            if delta_v > max_delta_v:
                scale_factor = min(scale_factor, max_delta_v / delta_v)
            if scale_factor < 1.0:
                dx *= scale_factor
                print(f"  [NR] Trust region: scaled dx by {scale_factor:.3f}")

        # Apply step
        for j, key in enumerate(keys):
            orbit[key] += dx[j]

        # Clamp to physical ranges
        orbit['semi_major_axis'] = min(max(1.5 * AU, orbit['semi_major_axis']), 5.0 * AU)
        orbit['eccentricity'] = max(0.00001, min(0.99999, orbit['eccentricity']))
        orbit['inclination'] = orbit['inclination'] % 180
        orbit['raan'] = orbit['raan'] % 360
        orbit['arg_periapsis'] = orbit['arg_periapsis'] % 360
        orbit['mean_anomaly'] = orbit['mean_anomaly'] % 360

        print(f"    [NR] Updated: a={orbit['semi_major_axis']/AU:.3f} AU, "
              f"e={orbit['eccentricity']:.6f}, i={orbit['inclination']:.4f}°")

        # Check convergence
        if np.linalg.norm(dx) < tol:
            print("  [NR] Parameter convergence achieved!")
            break

        if prev_rms is not None and abs(rms - prev_rms) / max(prev_rms, 1e-12) < 1e-6:
            print("  [NR] Relative RMS convergence achieved!")
            break

        prev_rms = rms

    return orbit


# ============================================================================
# SECTION 5: SIDE-BY-SIDE COMPARISON DISPLAY
# ============================================================================

def display_comparison(lm_orbit, nr_orbit, initial_orbit, observations):
    """
    Print a formatted side-by-side comparison of LM and NR refined orbits.

    Shows initial values, both refined values, and per-element deltas so
    differences between the two methods are immediately visible.  Falls back
    to the initial orbit values for any method that returned None.

    Parameters:
    - lm_orbit: Orbit dict refined by Levenberg-Marquardt (may be None).
    - nr_orbit: Orbit dict refined by Newton-Raphson (may be None).
    - initial_orbit: The starting orbit dict before refinement.
    - observations: List of observation dicts (used to compute RMS residuals).

    Returns: None (prints output only).
    """
    def rms_for(orbit):
        if orbit is None:
            return float('nan')
        residual = compute_total_residual(orbit, observations)
        return np.sqrt(residual / max(len(observations), 1))

    init_rms = rms_for(initial_orbit)
    lm_rms = rms_for(lm_orbit)
    nr_rms = rms_for(nr_orbit)

    lm = lm_orbit if lm_orbit else initial_orbit
    nr = nr_orbit if nr_orbit else initial_orbit

    print("\n" + "=" * 75)
    print("PRECISION ORBIT DETERMINATION — SIDE-BY-SIDE COMPARISON")
    print("=" * 75)
    header = f"{'Element':<26} {'Initial':>12} {'LM Refined':>14} {'NR Refined':>14}"
    print(header)
    print("-" * 75)

    a_init = initial_orbit['semi_major_axis'] / AU
    a_lm   = lm['semi_major_axis'] / AU
    a_nr   = nr['semi_major_axis'] / AU
    print(f"{'Semi-major axis (AU)':<26} {a_init:>12.6f} {a_lm:>14.6f} {a_nr:>14.6f}")

    e_init = initial_orbit['eccentricity']
    e_lm   = lm['eccentricity']
    e_nr   = nr['eccentricity']
    print(f"{'Eccentricity':<26} {e_init:>12.8f} {e_lm:>14.8f} {e_nr:>14.8f}")

    i_init = initial_orbit['inclination']
    i_lm   = lm['inclination']
    i_nr   = nr['inclination']
    print(f"{'Inclination (deg)':<26} {i_init:>12.4f} {i_lm:>14.4f} {i_nr:>14.4f}")

    raan_init = initial_orbit['raan']
    raan_lm   = lm['raan']
    raan_nr   = nr['raan']
    print(f"{'RAAN (deg)':<26} {raan_init:>12.4f} {raan_lm:>14.4f} {raan_nr:>14.4f}")

    w_init = initial_orbit['arg_periapsis']
    w_lm   = lm['arg_periapsis']
    w_nr   = nr['arg_periapsis']
    print(f"{'Arg. of Periapsis (deg)':<26} {w_init:>12.4f} {w_lm:>14.4f} {w_nr:>14.4f}")

    m_init = initial_orbit['mean_anomaly']
    m_lm   = lm['mean_anomaly']
    m_nr   = nr['mean_anomaly']
    print(f"{'Mean Anomaly (deg)':<26} {m_init:>12.4f} {m_lm:>14.4f} {m_nr:>14.4f}")

    print("-" * 75)
    print(f"{'RMS Residual (deg)':<26} {init_rms:>12.6f} {lm_rms:>14.6f} {nr_rms:>14.6f}")

    # Per-element deltas between LM and NR
    print("\n  LM vs NR element differences:")
    print(f"    Δa  = {abs(a_lm - a_nr):.6f} AU")
    print(f"    Δe  = {abs(e_lm - e_nr):.8f}")
    print(f"    Δi  = {abs(i_lm - i_nr):.4f}°")
    print(f"    ΔRAAN = {abs(raan_lm - raan_nr):.4f}°")
    print(f"    Δω  = {abs(w_lm - w_nr):.4f}°")
    print(f"    ΔM  = {abs(m_lm - m_nr):.4f}°")
    print(f"    ΔRMS = {abs(lm_rms - nr_rms):.6f}°")
    print("=" * 75)


# ============================================================================
# SECTION 6: MAIN ENTRY POINT
# ============================================================================

def run_precision_orbit_determination(initial_orbit, observations):
    """
    Main function to refine orbital elements using both differential correction
    algorithms and display their results side-by-side.

    Pipeline:
    1. Validate inputs.
    2. Compute initial residual.
    3. Run Levenberg-Marquardt (LM) refinement.
    4. Run Newton-Raphson (NR) / Gauss-Newton refinement.
    5. Display side-by-side comparison of both methods.
    6. Return the orbital elements from the method with the lower RMS residual.
    """
    print("\n" + "=" * 70)
    print("PROBLEM 3: PRECISION ORBIT DETERMINATION (DIFFERENTIAL CORRECTION)")
    print("=" * 70)

    if not initial_orbit or not observations:
        print("No initial orbit or observations available for precision determination.")
        return None

    print(f"Initial orbit: e={initial_orbit['eccentricity']:.6f}, "
          f"a={initial_orbit['semi_major_axis']/AU:.3f} AU")

    initial_residual = compute_total_residual(initial_orbit, observations)
    initial_rms = np.sqrt(initial_residual / len(observations))
    print(f"Initial RMS residual: {initial_rms:.6f} degrees\n")

    # ── Levenberg-Marquardt ────────────────────────────────────────────────
    print("--- Running Levenberg-Marquardt (LM) ---")
    lm_orbit = differential_correction(initial_orbit, observations)

    lm_residual = compute_total_residual(lm_orbit if lm_orbit else initial_orbit, observations)
    lm_rms = np.sqrt(lm_residual / len(observations))

    # ── Newton-Raphson (Gauss-Newton) ─────────────────────────────────────
    print("\n--- Running Newton-Raphson (NR / Gauss-Newton) ---")
    nr_orbit = newton_raphson_correction(initial_orbit, observations)

    nr_residual = compute_total_residual(nr_orbit if nr_orbit else initial_orbit, observations)
    nr_rms = np.sqrt(nr_residual / len(observations))

    # ── Side-by-side comparison ───────────────────────────────────────────
    display_comparison(lm_orbit, nr_orbit, initial_orbit, observations)

    # ── Choose best result ────────────────────────────────────────────────
    if lm_orbit and (not nr_orbit or lm_rms <= nr_rms):
        best_orbit = lm_orbit
        print(f"\nUsing LM result (RMS={lm_rms:.6f}°) as the best refined orbit.")
    elif nr_orbit:
        best_orbit = nr_orbit
        print(f"\nUsing NR result (RMS={nr_rms:.6f}°) as the best refined orbit.")
    else:
        best_orbit = initial_orbit
        print("\nBoth methods failed – falling back to initial orbit.")

    display_final_orbit(best_orbit)

    a_au  = best_orbit['semi_major_axis'] / AU
    e     = best_orbit['eccentricity']
    i_deg = best_orbit['inclination']

    print("=" * 70)
    return a_au, e, i_deg


def display_final_orbit(orbit):
    """Display refined orbital elements in formatted output."""
    if not orbit:
        print("No valid orbit available.")
        return

    print("\nREFINED ORBITAL ELEMENTS")
    print("-" * 50)

    a_au = orbit['semi_major_axis'] / AU
    print(f"Semi-major axis: {a_au:.6f} AU")
    print(f"Eccentricity: {orbit['eccentricity']:.8f}")
    print(f"Inclination: {orbit['inclination']:.4f}°")
    print(f"RAAN: {orbit['raan']:.4f}°")
    print(f"Argument of periapsis: {orbit['arg_periapsis']:.4f}°")
    print(f"Mean anomaly: {orbit['mean_anomaly']:.4f}°")
    print(f"Reference epoch: JD {orbit['reference_time']:.1f}")

    print("\nRefinement Notes:")
    print("- Two algorithms compared: Levenberg-Marquardt (LM) and Newton-Raphson (NR)")
    print("- LM uses adaptive damping, trust region, and Tikhonov regularization")
    print("- NR uses pure Gauss-Newton step with minimal Tikhonov regularization")
    print("- Eccentricity clamped to 0 < e < 0.999 for physical validity")
    print("- Prior penalty encourages main-belt asteroid solutions")


if __name__ == "__main__":
    # Example usage placeholder
    print("Precision Orbit Determination Module")
