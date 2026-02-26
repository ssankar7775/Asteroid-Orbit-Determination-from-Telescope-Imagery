"""
Precision Orbit Determination
Implement differential correction for precision orbit determination
"""

import numpy as np
from initial_orbit_determination import propagate_orbit, display_final_orbit, AU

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

def differential_correction(initial_orbit, observations, max_iter=15, tol=1e-5):
    """
    Refine all 6 orbital elements simultaneously using Iterative Least Squares.
    """
    orbit = initial_orbit.copy()
    keys = ['semi_major_axis', 'eccentricity', 'inclination', 'raan', 'arg_periapsis', 'mean_anomaly']
    
    # Tiny perturbations for finite differencing (Jacobian)
    # a is in meters (1e-4 AU), e is unitless, angles are in degrees
    # Tiny perturbations for finite differencing (Jacobian)
    # semi_major_axis is in AU, angles are in degrees, eccentricity is unitless
    epsilon = {
        'semi_major_axis': 1e-4,  # Removed the * AU!
        'eccentricity': 1e-6,
        'inclination': 1e-4,
        'raan': 1e-4,
        'arg_periapsis': 1e-4,
        'mean_anomaly': 1e-4
    }

    for iteration in range(max_iter):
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
        print(f"  Iteration {iteration + 1}: RMS = {rms:.6f}°")
        
        print(f"    DEBUG: Residual vector dy (first 10): {dy[:10]}")
        print(f"    DEBUG: Max residual: {np.max(np.abs(dy)):.6f}°")
        
        if rms < tol:
            print("  Convergence achieved!")
            break
            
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
            
        # 3. Solve using Levenberg-Marquardt formulation
        # This prevents ill-conditioned matrices from blowing up the eccentricity
        H_T = H.T
        HTH = H_T @ H
        HTy = H_T @ dy
        
        # Levenberg-Marquardt damping factor (starts strong to control the wild guess)
        lam = 5.0 
        
        # Scale the damping relative to each parameter's sensitivity
        diagonal = np.diag(HTH).copy()
        diagonal[diagonal == 0] = 1e-5 # Prevent division by zero issues
        
        HTH_damped = HTH + lam * np.diag(diagonal)
        
        try:
            # np.linalg.solve is much safer for well-conditioned square matrices
            dx = np.linalg.solve(HTH_damped, HTy)
        except np.linalg.LinAlgError:
            print("  Matrix inversion failed. Stopping correction.")
            break
            
        print(f"    DEBUG: Correction vector dx: {dx}")
        print(f"    DEBUG: Jacobian condition number: {np.linalg.cond(H):.2e}")
        
        # 4. Apply corrections to the state vector (no manual damping needed, LM handles it)
        for j, key in enumerate(keys):
            orbit[key] += dx[j]
            
        # Prevent the semi-major axis from completely collapsing or going negative
        orbit['semi_major_axis'] = max(0.5, orbit['semi_major_axis'])
            
        # 5. Enforce physical and mathematical bounds
        orbit['eccentricity'] = max(0.00001, min(0.99999, orbit['eccentricity']))
        orbit['inclination'] = orbit['inclination'] % 180
        orbit['raan'] = orbit['raan'] % 360
        orbit['arg_periapsis'] = orbit['arg_periapsis'] % 360
        orbit['mean_anomaly'] = orbit['mean_anomaly'] % 360
        
        print(f"    DEBUG: Updated orbit: a={orbit['semi_major_axis']/AU:.3f} AU, e={orbit['eccentricity']:.6f}, i={orbit['inclination']:.3f}°, Ω={orbit['raan']:.3f}°, ω={orbit['arg_periapsis']:.3f}°, M={orbit['mean_anomaly']:.3f}°")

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

    direction_vector = r_pred - observer_pos * AU 
    direction_unit = direction_vector / np.linalg.norm(direction_vector)
    
    u_x, u_y, u_z = direction_unit
    dec_deg = np.arcsin(u_z) * 180 / np.pi
    ra_deg = np.arctan2(u_y, u_x) * 180 / np.pi
    
    if ra_deg < 0: ra_deg += 360
    return ra_deg, dec_deg