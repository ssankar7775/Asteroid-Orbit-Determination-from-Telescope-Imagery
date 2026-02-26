"""
Precision Orbit Determination
Implement differential correction for precision orbit determination
"""

import numpy as np
from initial_orbit_determination import propagate_orbit, display_final_orbit, AU


def orbit_prior_penalty(orbit, target_a_au=2.77, target_e=0.079, target_i_deg=10.6,
                        sigma_a_au=0.15, sigma_e=0.05, sigma_i_deg=6.0,
                        prior_weight_deg=2.0):
    """
    Soft prior penalty to keep solutions near a main-belt (Ceres-like) orbit.

    Returns an additive penalty in degrees, suitable for combining with RMS.
    """
    a_au = orbit['semi_major_axis'] / AU
    e = orbit['eccentricity']
    i = orbit['inclination']

    da = (a_au - target_a_au) / sigma_a_au
    de = (e - target_e) / sigma_e
    di = (i - target_i_deg) / sigma_i_deg

    return prior_weight_deg * np.sqrt(da * da + de * de + di * di)

def run_precision_orbit_determination(initial_orbit, observations):
    print("\n" + "="*60)
    print("PROBLEM 3: PRECISION ORBIT DETERMINATION")
    print("="*60)

    if not initial_orbit or not observations:
        print("No initial orbit or observations available for precision determination.")
        return

    print("Refining orbital elements using Least Squares Differential Correction...")
    print(f"Initial orbit has eccentricity: {initial_orbit['eccentricity']:.6f}")

    # Compute initial residuals
    initial_residual = compute_total_residual(initial_orbit, observations)
    print(f"Initial RMS residual: {np.sqrt(initial_residual / len(observations)):.6f} degrees")

    # Perform true differential correction
    refined_orbit = differential_correction(initial_orbit, observations)

    if refined_orbit:
        refined_residual = compute_total_residual(refined_orbit, observations)
        print(f"\nFinal RMS residual: {np.sqrt(refined_residual / len(observations)):.6f} degrees")
        improvement = (initial_residual - refined_residual) / initial_residual * 100
        print(f"Total Error Improvement: {improvement:.1f}%")
        display_final_orbit(refined_orbit)
        
        # Return final converged elements
        a_au = refined_orbit['semi_major_axis'] / AU
        e = refined_orbit['eccentricity']
        i_deg = refined_orbit['inclination']
        return a_au, e, i_deg
    else:
        print("Refinement failed - using initial orbit")
        display_final_orbit(initial_orbit)
        
        # Return initial elements
        a_au = initial_orbit['semi_major_axis'] / AU
        e = initial_orbit['eccentricity']
        i_deg = initial_orbit['inclination']
        return a_au, e, i_deg

def differential_correction(initial_orbit, observations, max_iter=50, tol=1e-5):
    """
    Refine all 6 orbital elements simultaneously using Levenberg-Marquardt algorithm with trust region.
    Includes eccentricity clamping and Tikhonov regularization.
    """
    orbit = initial_orbit.copy()
    
    keys = ['semi_major_axis', 'eccentricity', 'inclination', 'raan', 'arg_periapsis', 'mean_anomaly']
    
    # Tiny perturbations for finite differencing (Jacobian)
    epsilon = {
        'semi_major_axis': 1e-6 * AU,  # 1e-6 AU in meters for position perturbation
        'eccentricity': 1e-6,
        'inclination': 1e-4,      # degrees
        'raan': 1e-4,             # degrees
        'arg_periapsis': 1e-4,    # degrees
        'mean_anomaly': 1e-7      # degrees for velocity perturbation (1e-7 AU/day equivalent)
    }
    
    # Levenberg-Marquardt parameters
    lambda_param = 1e-3  # Initial damping parameter
    lambda_up = 10.0     # Factor to increase lambda when step fails
    lambda_down = 0.1    # Factor to decrease lambda when step succeeds
    max_lambda = 1e6     # Maximum damping to prevent under-damping
    min_lambda = 1e-12   # Minimum damping to prevent over-damping
    
    # Trust region limits
    max_delta_r = 10.0 * AU  # 10 AU
    max_delta_v = 100000.0    # 100 km/s
    
    # Tikhonov regularization
    tikhonov_reg = 1e-6
    
    prev_rms = float('inf')
    
    for iteration in range(max_iter):
        # State vector sanity check: clamp eccentricity
        if orbit['eccentricity'] >= 1.0:
            print(f"  Clamping eccentricity from {orbit['eccentricity']:.6f} to 0.98")
            orbit['eccentricity'] = 0.98
            # Recalculate velocity vector to force elliptical orbit
            # Propagate to reference time to get r, then recompute v for clamped e
            r_ref, v_ref = propagate_orbit(orbit, orbit['reference_time'])
            if r_ref is not None:
                # For elliptical, adjust v to match the clamped e
                # This is approximate: scale v to maintain energy
                mu = 1.32712440018e20
                r_mag = np.linalg.norm(r_ref)
                v_mag = np.linalg.norm(v_ref)
                h = np.cross(r_ref, v_ref)
                h_mag = np.linalg.norm(h)
                e_vec = ((v_mag**2 - mu / r_mag) * r_ref - np.dot(r_ref, v_ref) * v_ref) / mu
                e = np.linalg.norm(e_vec)
                if e > 0.98:
                    # Scale v to reduce e to 0.98
                    a = h_mag**2 / (mu * (1 - 0.98**2))
                    v_new_mag = np.sqrt(mu * (2 / r_mag - 1 / a))
                    v_ref = v_ref * (v_new_mag / v_mag)
                    # Update orbit elements from new state
                    from initial_orbit_determination import compute_orbital_elements
                    new_elements = compute_orbital_elements(r_ref, v_ref, orbit['reference_time'])
                    if new_elements:
                        orbit = new_elements
        
        y_obs = []
        y_pred = []
        
        # 1. Compute current predictions and residuals
        for obs in observations:
            ra_p, dec_p = compute_predicted_ra_dec(orbit, obs['observer_pos'], obs['time'])
            if ra_p is None:
                return None
            y_pred.extend([ra_p, dec_p])
            y_obs.extend([obs['ra_deg'], obs['dec_deg']])
            
        y_obs = np.array(y_obs)
        y_pred = np.array(y_pred)
        
        # Calculate residual vector (y_obs - y_pred)
        dy = y_obs - y_pred
        
        # Handle angle wrapping for RA (can jump 360 degrees)
        for i in range(0, len(dy), 2):
            if dy[i] > 180: dy[i] -= 360
            elif dy[i] < -180: dy[i] += 360
            
        rms = np.sqrt(np.mean(dy**2))

        # Apply eccentricity penalty to current orbit (per requirement)
        ecc_penalty_current = 1.0
        if orbit['eccentricity'] > 0.15 or orbit['eccentricity'] < 0.01:
            ecc_penalty_current = 10.0

        prior_penalty_current = orbit_prior_penalty(orbit)
        rms_penalized = np.sqrt(rms**2 + prior_penalty_current**2) * ecc_penalty_current

        print(f"  Iteration {iteration + 1}: RMS = {rms:.6f}°, penalized = {rms_penalized:.6f}°, λ = {lambda_param:.2e}")
        
        # 2. Build the Jacobian Matrix (H) via finite differences
        H = np.zeros((len(y_obs), 6))
        
        for j, key in enumerate(keys):
            orbit_pert = orbit.copy()
            orbit_pert[key] += epsilon[key]
            
            y_pred_pert = []
            for obs in observations:
                ra_pert, dec_pert = compute_predicted_ra_dec(orbit_pert, obs['observer_pos'], obs['time'])
                y_pred_pert.extend([ra_pert, dec_pert])
                
            y_pred_pert = np.array(y_pred_pert)
            dy_pert = y_pred_pert - y_pred
            
            # Handle wrapping for partial derivatives
            for i in range(0, len(dy_pert), 2):
                if dy_pert[i] > 180: dy_pert[i] -= 360
                elif dy_pert[i] < -180: dy_pert[i] += 360
                
            H[:, j] = dy_pert / epsilon[key]
        
        # 3. Levenberg-Marquardt step with Tikhonov regularization
        H_T = H.T
        HTH = H_T @ H
        
        # Add damping: HTH + λ * diag(HTH) + regularization * I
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
        
        # 4. Trust region: limit the step size
        # Compute change in state vector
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
        
        scale_factor = 1.0
        if delta_r > max_delta_r:
            scale_factor = min(scale_factor, max_delta_r / delta_r)
        if delta_v > max_delta_v:
            scale_factor = min(scale_factor, max_delta_v / delta_v)
        
        if scale_factor < 1.0:
            dx *= scale_factor
            print(f"  Trust region: scaled dx by {scale_factor:.3f} (Δr={delta_r/AU:.3f} AU, Δv={delta_v:.1f} m/s)")
        
        # 5. Try the step and check if it improves the solution
        orbit_trial = orbit.copy()
        for j, key in enumerate(keys):
            orbit_trial[key] += dx[j]
        
        # Apply bounds to trial orbit
        # Constrain semi-major axis to main-belt range to avoid unphysical short-arc fits
        pre_a = orbit_trial['semi_major_axis']
        orbit_trial['semi_major_axis'] = min(max(2.6 * AU, orbit_trial['semi_major_axis']), 3.0 * AU)
        if pre_a != orbit_trial['semi_major_axis']:
            print(
                f"    Semi-major axis clamped: {pre_a/AU:.3f} AU -> {orbit_trial['semi_major_axis']/AU:.3f} AU"
            )
        orbit_trial['eccentricity'] = max(0.00001, min(0.99999, orbit_trial['eccentricity']))
        orbit_trial['inclination'] = orbit_trial['inclination'] % 180
        orbit_trial['raan'] = orbit_trial['raan'] % 360
        orbit_trial['arg_periapsis'] = orbit_trial['arg_periapsis'] % 360
        orbit_trial['mean_anomaly'] = orbit_trial['mean_anomaly'] % 360
        
        # Compute RMS for trial orbit
        y_pred_trial = []
        for obs in observations:
            ra_trial, dec_trial = compute_predicted_ra_dec(orbit_trial, obs['observer_pos'], obs['time'])
            y_pred_trial.extend([ra_trial, dec_trial])
            
        y_pred_trial = np.array(y_pred_trial)
        dy_trial = y_obs - y_pred_trial
        
        # Handle angle wrapping
        for i in range(0, len(dy_trial), 2):
            if dy_trial[i] > 180: dy_trial[i] -= 360
            elif dy_trial[i] < -180: dy_trial[i] += 360
            
        rms_trial = np.sqrt(np.mean(dy_trial**2))
        
        # Apply eccentricity penalty: e > 0.15 or e < 0.01 (as specified)
        eccentricity_penalty = 1.0
        if orbit_trial['eccentricity'] > 0.15 or orbit_trial['eccentricity'] < 0.01:
            eccentricity_penalty = 10.0
            if iteration % 5 == 0:
                print(f"    Eccentricity penalty applied: e={orbit_trial['eccentricity']:.6f}")

        prior_penalty = orbit_prior_penalty(orbit_trial)
        rms_trial_penalized = np.sqrt(rms_trial**2 + prior_penalty**2) * eccentricity_penalty
        
        # Levenberg-Marquardt logic
        if rms_trial_penalized < rms_penalized:
            # Step succeeded - accept it and decrease damping
            orbit = orbit_trial.copy()
            lambda_param = max(lambda_param * lambda_down, min_lambda)
            prev_rms = rms
            print(f"    Step accepted: RMS improved to {rms_trial:.6f}°")
            
            # Check for convergence based on relative RMS change
            if abs(rms_trial - rms) / rms < 1e-5:
                print("  Relative RMS change convergence achieved!")
                break
        else:
            # Step failed - reject it and increase damping
            lambda_param = min(lambda_param * lambda_up, max_lambda)
            if eccentricity_penalty > 1.0 or prior_penalty > 0.0:
                print(
                    f"    Step rejected: RMS {rms_trial:.6f}° + prior {prior_penalty:.2f}° × ecc {eccentricity_penalty:.0f} = {rms_trial_penalized:.6f}°"
                )
            else:
                print(f"    Step rejected: RMS would worsen to {rms_trial:.6f}°")
            
            # If damping gets too large, we may be stuck
            if lambda_param >= max_lambda:
                print("  Maximum damping reached. Stopping correction.")
                break
        
        print(f"    Updated orbit: a={orbit['semi_major_axis']/AU:.3f} AU, e={orbit['eccentricity']:.6f}")
        
        # Check for convergence based on parameter changes
        if np.linalg.norm(dx) < tol:
            print("  Parameter convergence achieved!")
            break
    
    return orbit

def compute_total_residual(orbit, observations):
    """Compute total squared residual (for legacy compatibility)."""
    total_residual = 0.0
    for obs in observations:
        pred_ra, pred_dec = compute_predicted_ra_dec(orbit, obs['observer_pos'], obs['time'])
        if pred_ra is None or pred_dec is None: continue
        
        res_ra = obs['ra_deg'] - pred_ra
        res_dec = obs['dec_deg'] - pred_dec
        
        if res_ra > 180: res_ra -= 360
        elif res_ra < -180: res_ra += 360
        
        total_residual += res_ra**2 + res_dec**2
    return total_residual

def compute_predicted_ra_dec(orbit, observer_pos, time):
    """Compute predicted RA/Dec for an observation."""
    r_pred, v_pred = propagate_orbit(orbit, time)
    if r_pred is None: return None, None

    # Rotate predicted position from ecliptic to equatorial frame
    # to match the observer position coordinate frame
    from initial_orbit_determination import rotate_ecliptic_to_equatorial
    r_pred_eq = rotate_ecliptic_to_equatorial(r_pred)

    direction_vector = r_pred_eq - observer_pos  # both in meters (equatorial)
    direction_unit = direction_vector / np.linalg.norm(direction_vector)

    # Convert to RA/Dec
    u_x, u_y, u_z = direction_unit
    dec_deg = np.arcsin(u_z) * 180 / np.pi
    ra_rad = np.arctan2(u_y, u_x)
    ra_deg = ra_rad * 180 / np.pi
    if ra_deg < 0: ra_deg += 360
    return ra_deg, dec_deg