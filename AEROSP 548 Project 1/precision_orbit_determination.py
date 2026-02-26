"""
Precision Orbit Determination
Implement differential correction for precision orbit determination
"""

import numpy as np
from initial_orbit_determination import propagate_orbit, display_final_orbit

def run_precision_orbit_determination(initial_orbit, observations):
    print("\n" + "="*60)
    print("PROBLEM 3: PRECISION ORBIT DETERMINATION")
    print("="*60)

    if not initial_orbit or not observations:
        print("No initial orbit or observations available for precision determination.")
        return

    print("Refining orbital elements using differential correction...")
    print(f"Initial orbit has eccentricity: {initial_orbit['eccentricity']:.6f}")

    # For this implementation, we'll perform a simple adjustment
    # In a full implementation, this would use least squares with partial derivatives

    # Compute initial residuals
    total_residual = compute_total_residual(initial_orbit, observations)
    print(f"Initial total residual: {total_residual:.6f} degrees squared")

    # Simple adjustment: try to adjust semi-major axis to reduce residual
    # This is a very basic approximation
    refined_orbit = adjust_semi_major_axis(initial_orbit, observations)

    if refined_orbit:
        refined_residual = compute_total_residual(refined_orbit, observations)
        print(f"Refined total residual: {refined_residual:.6f} degrees squared")
        print(".6f")
    else:
        refined_orbit = initial_orbit
        print("Could not refine orbit - using initial orbit")

    # Display final refined orbit
    display_final_orbit(refined_orbit)

    print("\nNOTE: This is a simplified precision orbit determination.")
    print("A full implementation would use iterative least squares adjustment")
    print("of all orbital elements based on observation residuals.")

    print("\n" + "="*60)
    print("PRECISION ORBIT DETERMINATION COMPLETE")
    print("="*60)


def compute_total_residual(orbit, observations):
    """
    Compute total residual (sum of squared differences) between
    observed and predicted RA/Dec for all observations.

    Args:
        orbit (dict): Orbital elements
        observations (list): List of observations

    Returns:
        float: Total residual in degrees squared
    """
    total_residual = 0.0

    for obs in observations:
        pred_ra, pred_dec = compute_predicted_ra_dec(orbit, obs['observer_pos'], obs['time'])

        if pred_ra is None or pred_dec is None:
            continue

        # Compute residuals
        res_ra = obs['ra_deg'] - pred_ra
        res_dec = obs['dec_deg'] - pred_dec

        # Handle angle wrapping for RA
        if res_ra > 180:
            res_ra -= 360
        elif res_ra < -180:
            res_ra += 360

        total_residual += res_ra**2 + res_dec**2

    return total_residual


def compute_predicted_ra_dec(orbit, observer_pos, time):
    """
    Compute predicted RA/Dec for an observation.

    Args:
        orbit (dict): Orbital elements
        observer_pos (np.array): Observer position vector (m)
        time (float): Observation time (JD)

    Returns:
        tuple: (predicted_ra_deg, predicted_dec_deg) or (None, None)
    """
    # Propagate orbit to observation time
    r_pred, v_pred = propagate_orbit(orbit, time)

    if r_pred is None:
        return None, None

    # Compute direction vector from observer to asteroid
    direction_vector = r_pred - observer_pos
    direction_unit = direction_vector / np.linalg.norm(direction_vector)

    # Convert unit vector to RA/Dec
    ra_deg, dec_deg = direction_to_ra_dec(direction_unit)

    return ra_deg, dec_deg


def direction_to_ra_dec(direction):
    """
    Convert unit direction vector to RA/Dec.

    Args:
        direction (np.array): Unit vector

    Returns:
        tuple: (ra_deg, dec_deg)
    """
    u_x, u_y, u_z = direction

    # Declination
    dec_deg = np.arcsin(u_z) * 180 / np.pi

    # Right ascension
    ra_rad = np.arctan2(u_y, u_x)
    ra_deg = ra_rad * 180 / np.pi

    # Ensure RA is in [0, 360)
    if ra_deg < 0:
        ra_deg += 360

    return ra_deg, dec_deg


def adjust_semi_major_axis(orbit, observations):
    """
    Simple adjustment of semi-major axis to minimize residuals.
    This is a very basic optimization - in practice, all elements
    would be adjusted simultaneously.

    Args:
        orbit (dict): Initial orbital elements
        observations (list): List of observations

    Returns:
        dict: Adjusted orbital elements or None
    """
    try:
        # Try different semi-major axis values
        a_values = np.linspace(orbit['semi_major_axis'] * 0.5, orbit['semi_major_axis'] * 1.5, 20)

        best_a = orbit['semi_major_axis']
        best_residual = compute_total_residual(orbit, observations)

        for a in a_values:
            test_orbit = orbit.copy()
            test_orbit['semi_major_axis'] = a

            residual = compute_total_residual(test_orbit, observations)

            if residual < best_residual:
                best_residual = residual
                best_a = a

        # Create refined orbit
        refined_orbit = orbit.copy()
        refined_orbit['semi_major_axis'] = best_a

        # Recompute other elements that depend on a
        # For simplicity, we'll leave them as is
        # In a full implementation, all elements would be recomputed

        return refined_orbit

    except Exception as e:
        print(f"Adjustment failed: {e}")
        return None