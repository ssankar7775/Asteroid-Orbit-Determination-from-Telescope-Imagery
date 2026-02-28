"""
PROBLEM 3: PRECISION ORBIT DETERMINATION
Implement differential correction using Levenberg-Marquardt algorithm.
Refines all 6 orbital elements simultaneously with trust region and regularization.
"""

import numpy as np
from initial_orbit_determination import (
    propagate_orbit, AU, MU_SUN, rotate_ecliptic_to_equatorial, 
    compute_orbital_elements, state_from_elements
)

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
    2. Convert from ecliptic to equatorial frame
    3. Compute direction vector from observer to asteroid
    4. Convert direction to RA/Dec
    """
    r_pred, v_pred = propagate_orbit(orbit, time)
    if r_pred is None:
        return None, None

    # Rotate from ecliptic to equatorial frame
    r_pred_eq = rotate_ecliptic_to_equatorial(r_pred)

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
    max_delta_r = 10.0 * AU
    max_delta_v = 100000.0
    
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
        w_a = 0.5 / AU    # Weight for semi-major axis (weak)
        w_e = 1.0         # Weight for eccentricity (weak)
        w_i = 0.1         # Weight for inclination (weak)
        
        y_obs.extend([2.7 * AU * w_a, 0.1 * w_e, 10.0 * w_i])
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
# SECTION 4: MAIN ENTRY POINT
# ============================================================================

def run_precision_orbit_determination(initial_orbit, observations):
    """
    Main function to refine orbital elements using differential correction.
    
    Pipeline:
    1. Validate inputs
    2. Compute initial residual
    3. Apply Levenberg-Marquardt refinement
    4. Display results
    5. Return refined orbital elements
    """
    print("\n" + "="*70)
    print("PROBLEM 3: PRECISION ORBIT DETERMINATION (DIFFERENTIAL CORRECTION)")
    print("="*70)

    if not initial_orbit or not observations:
        print("No initial orbit or observations available for precision determination.")
        return None

    print("Refining orbital elements using Least Squares Differential Correction...")
    print(f"Initial orbit: e={initial_orbit['eccentricity']:.6f}, a={initial_orbit['semi_major_axis']/AU:.3f} AU")

    # Compute initial residuals
    initial_residual = compute_total_residual(initial_orbit, observations)
    initial_rms = np.sqrt(initial_residual / len(observations))
    print(f"Initial RMS residual: {initial_rms:.6f} degrees")

    # Perform differential correction
    refined_orbit = differential_correction(initial_orbit, observations)

    if refined_orbit:
        refined_residual = compute_total_residual(refined_orbit, observations)
        refined_rms = np.sqrt(refined_residual / len(observations))
        
        print(f"\nFinal RMS residual: {refined_rms:.6f} degrees")
        
        if initial_rms > 0:
            improvement = (initial_residual - refined_residual) / initial_residual * 100
            print(f"Total Error Improvement: {improvement:.1f}%")
        
        # Display final elements
        display_final_orbit(refined_orbit)
        
        # Return refined elements
        a_au = refined_orbit['semi_major_axis'] / AU
        e = refined_orbit['eccentricity']
        i_deg = refined_orbit['inclination']
        
        print("="*70)
        return a_au, e, i_deg
    else:
        print("Refinement failed - using initial orbit")
        display_final_orbit(initial_orbit)
        
        a_au = initial_orbit['semi_major_axis'] / AU
        e = initial_orbit['eccentricity']
        i_deg = initial_orbit['inclination']
        
        print("="*70)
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
    print("- Uses Levenberg-Marquardt algorithm with adaptive damping")
    print("- Trust region limiting prevents excessive parameter changes")
    print("- Eccentricity clamped to 0 < e < 0.999 for physical validity")
    print("- Prior penalty encourages main-belt asteroid solutions")


if __name__ == "__main__":
    # Example usage placeholder
    print("Precision Orbit Determination Module")
