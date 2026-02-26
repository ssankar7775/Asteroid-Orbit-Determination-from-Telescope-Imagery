# Initial Orbit Determination
# Implement Gauss's method for initial orbit determination

import numpy as np
import math
from itertools import combinations
import astrocalcs

# Debug flag for detailed output
DEBUG = True

# Astronomical constants
MU_EARTH = 3.986004418e14  # Earth's gravitational parameter (m^3/s^2)
MU_SUN = 1.32712440018e20  # Sun's gravitational parameter (m^3/s^2)
AU = 1.495978707e11  # Astronomical unit in meters
C_LIGHT = 299792458  # Speed of light (m/s)

def run_initial_orbit_determination(asteroid_positions=None):
    """
    Perform initial orbit determination using Gauss's method.

    Args:
        asteroid_positions (dict): Asteroid positions from identify_asteroid.py

    Returns:
        tuple: (final_orbit, inertial_positions) or (None, None)
    """
    print("\n" + "="*60)
    print("PROBLEM 2: INITIAL ORBIT DETERMINATION")
    print("="*60)

    if asteroid_positions is None or len(asteroid_positions) < 3:
        print("Insufficient asteroid position data for orbit determination.")
        print("Need at least 3 position measurements.")
        return

    print(f"Processing {len(asteroid_positions)} asteroid position measurements...")

    # Convert RA/Dec to inertial position vectors
    inertial_positions = compute_inertial_positions(asteroid_positions)

    if len(inertial_positions) < 3:
        print("Failed to compute sufficient inertial positions.")
        return

    # Process all possible triples
    results = process_all_triples(inertial_positions)

    if not results:
        print("No valid orbit solutions found.")
        return None, inertial_positions

    # Analyze results and select final orbit
    final_orbit = analyze_results_and_select_final(results)

    # Display final results
    display_final_orbit(final_orbit)

    return final_orbit, inertial_positions


def compute_inertial_positions(asteroid_positions):
    """
    Convert RA/Dec measurements to inertial position vectors.

    Args:
        asteroid_positions (dict): RA/Dec positions with times

    Returns:
        list: List of position dictionaries
    """
    print("\nConverting RA/Dec to inertial coordinates...")

    inertial_positions = []

    for date, data in asteroid_positions.items():
        try:
            # Get Earth's position at observation time
            earth_pos = get_earth_position(data['jd'])

            # Convert topocentric RA/Dec to inertial position vector
            direction, observer_pos = ra_dec_to_inertial_position(
                data['ra_deg'], data['dec_deg'],
                earth_pos, data['jd']
            )

            inertial_positions.append({
                'date': date,
                'direction': direction,
                'observer_pos': observer_pos,
                'time': data['jd'],
                'ra_deg': data['ra_deg'],
                'dec_deg': data['dec_deg']
            })

            print(f"  {date}: Direction vector computed")

        except Exception as e:
            print(f"  {date}: Failed to compute position - {e}")
            continue

    print(f"Successfully computed {len(inertial_positions)} inertial directions")
    return inertial_positions

def get_earth_position(jd):
    """
    Compute Earth's heliocentric position vector using improved approximation.
    
    Args:
        jd (float): Julian date
        
    Returns:
        np.array: Heliocentric position vector in AU (position of Sun from Earth)
    """
    T = (jd - 2451545.0) / 36525.0
    
    # Mean longitude of the Sun (degrees)
    L = (280.46646 + 36000.76983 * T + 0.0003032 * T**2) % 360
    
    # Mean anomaly of the Sun (degrees)
    g = (357.52911 + 35999.05029 * T - 0.0001537 * T**2) % 360
    
    # Earth's radius vector (AU)
    R = 1.000001018 * (1 - 0.01671123 * np.cos(np.radians(g)) 
                       - 0.000014384 * np.cos(np.radians(2*g)) 
                       - 0.000000000726 * np.cos(np.radians(3*g)))
    
    # True longitude of the Sun (degrees)
    lambda_sun = L + 1.914602 * np.sin(np.radians(g)) - 0.004817 * np.sin(np.radians(2*g)) - 0.000014 * np.sin(np.radians(3*g))
    
    # Ecliptic coordinates of the Sun from Earth
    x_ecl = R * np.cos(np.radians(lambda_sun))
    y_ecl = R * np.sin(np.radians(lambda_sun))
    z_ecl = 0.0
    
    # Obliquity of the ecliptic (degrees)
    epsilon = 23.439281 - 0.0000004 * T
    
    # Equatorial coordinates of the Sun from Earth
    cos_eps = np.cos(np.radians(epsilon))
    sin_eps = np.sin(np.radians(epsilon))
    
    x = x_ecl
    y = y_ecl * cos_eps - z_ecl * sin_eps
    z = y_ecl * sin_eps + z_ecl * cos_eps
    
    # Position of Earth from Sun
    return -np.array([x, y, z])


def rotate_equatorial_to_ecliptic(vec, jd):
    """
    Rotate a vector from equatorial to ecliptic coordinates.
    
    Args:
        vec (np.array): Vector in equatorial coordinates
        jd (float): Julian date
        
    Returns:
        np.array: Vector in ecliptic coordinates
    """
    T = (jd - 2451545.0) / 36525.0
    epsilon = 23.439281 - 0.0000004 * T
    cos_eps = np.cos(np.radians(epsilon))
    sin_eps = np.sin(np.radians(epsilon))
    
    x_eq, y_eq, z_eq = vec
    x_ecl = x_eq
    y_ecl = y_eq * cos_eps + z_eq * sin_eps
    z_ecl = -y_eq * sin_eps + z_eq * cos_eps
    return np.array([x_ecl, y_ecl, z_ecl])

def ra_dec_to_inertial_position(ra_deg, dec_deg, earth_pos, jd):
    """
    Convert topocentric RA/Dec to unit direction vector and observer position.

    Args:
        ra_deg (float): Right ascension in degrees
        dec_deg (float): Declination in degrees
        earth_pos (np.array): Earth position vector (m)
        jd (float): Julian date

    Returns:
        tuple: (unit direction vector in equatorial coordinates, observer position vector)
    """
    # Convert RA/Dec to unit vector in topocentric equatorial frame
    ra_rad = np.radians(ra_deg)
    dec_rad = np.radians(dec_deg)

    # Unit vector from observer to asteroid (equatorial coordinates)
    u_x_eq = np.cos(dec_rad) * np.cos(ra_rad)
    u_y_eq = np.cos(dec_rad) * np.sin(ra_rad)
    u_z_eq = np.sin(dec_rad)

    unit_vector = np.array([u_x_eq, u_y_eq, u_z_eq])

    return unit_vector, earth_pos


def process_all_triples(positions):
    """
    Process all possible combinations of 3 positions using Gauss method.

    Args:
        positions (list): List of position dictionaries

    Returns:
        list: List of orbit solutions
    """
    print(f"\nProcessing all possible triples from {len(positions)} positions...")
    print(f"Number of triples: {len(list(combinations(range(len(positions)), 3)))}")

    results = []

    # Generate all combinations of 3 positions
    for i, j, k in combinations(range(len(positions)), 3):
        pos1, pos2, pos3 = positions[i], positions[j], positions[k]

        try:
            # Use Gauss method
            orbit_elements = gauss_method(
                pos1['direction'], pos2['direction'], pos3['direction'],
                pos1['observer_pos'], pos2['observer_pos'], pos3['observer_pos'],
                pos1['time'], pos2['time'], pos3['time'],
                positions  # pass all positions for residual calculation
            )

            if orbit_elements:
                result = {
                    'triple': (i, j, k),
                    'dates': (pos1['date'], pos2['date'], pos3['date']),
                    'elements': orbit_elements,
                    'positions': (pos1, pos2, pos3),
                    'method': "Gauss"
                }
                results.append(result)
                print(f"  Triple {i},{j},{k}: Solution found using Gauss")

        except Exception as e:
            print(f"  Triple {i},{j},{k}: Failed with exception: {e}")
            continue

    print(f"Successfully solved {len(results)} triples")
    return results


def gauss_method(u1, u2, u3, R1, R2, R3, t1, t2, t3, all_positions):
    print(f"    Processing triple with times: {t1:.1f}, {t2:.1f}, {t3:.1f}")
    # Convert to canonical units: AU and days
    # R1, R2, R3 are already in AU from get_earth_position

    # Gaussian constant
    k = 0.01720209895  # AU^{1/2}/day
    
    tau1 = k * (t1 - t2)  # scaled time
    tau3 = k * (t3 - t2)  # scaled time
    tau = tau3 - tau1

    mu = 1.0  # in scaled units

    # Explicit cross products of the line-of-sight vectors
    p1 = np.cross(u2, u3)
    p2 = np.cross(u3, u1)
    p3 = np.cross(u1, u2)

    D0 = np.dot(u1, p1)
    if abs(D0) < 1e-12:
        print(f"    Triple rejected: D0 too small ({D0})")
        return None

    # D_ij = R_i dotted with p_j
    D11 = np.dot(R1, p1); D12 = np.dot(R1, p2); D13 = np.dot(R1, p3)
    D21 = np.dot(R2, p1); D22 = np.dot(R2, p2); D23 = np.dot(R2, p3)
    D31 = np.dot(R3, p1); D32 = np.dot(R3, p2); D33 = np.dot(R3, p3)

    # A and B coefficients for the 8th order polynomial
    A = (1.0 / D0) * (-D12 * (tau3 / tau) + D22 + D32 * (tau1 / tau))
    B = (1.0 / (6.0 * D0)) * (D12 * (tau**2 - tau3**2) * (tau3 / tau) - D32 * (tau**2 - tau1**2) * (tau1 / tau))

    # Iterative refinement with light-time correction
    c_au_per_day = 299792458 / 149597870.7  # Speed of light in AU/day ≈ 173.144
    
    # Initial times
    t1_current = t1
    t2_current = t2
    t3_current = t3
    
    max_iterations = 20
    convergence_tol = 1e-5  # AU
    
    for iteration in range(max_iterations):
        print(f"    Iteration {iteration + 1}:")
        
        # Recompute observer positions with current times (light-time correction)
        R1 = get_earth_position(t1_current)
        R3 = get_earth_position(t3_current)
        R2 = get_earth_position(t2)  # R2 stays fixed
        
        # Recompute D matrix with updated positions
        p1 = np.cross(u2, u3)
        p2 = np.cross(u3, u1)
        p3 = np.cross(u1, u2)
        
        D0 = np.dot(u1, p1)
        if abs(D0) < 1e-12:
            print(f"    Triple rejected: D0 too small ({D0})")
            return None
        
        D11 = np.dot(R1, p1); D12 = np.dot(R1, p2); D13 = np.dot(R1, p3)
        D21 = np.dot(R2, p1); D22 = np.dot(R2, p2); D23 = np.dot(R2, p3)
        D31 = np.dot(R3, p1); D32 = np.dot(R3, p2); D33 = np.dot(R3, p3)
        
        # Compute scaled times
        tau1 = k * (t1_current - t2_current)
        tau3 = k * (t3_current - t2_current)
        tau = tau3 - tau1
        
        # A and B coefficients
        A = (1.0 / D0) * (-D12 * (tau3 / tau) + D22 + D32 * (tau1 / tau))
        B = (1.0 / (6.0 * D0)) * (D12 * (tau**2 - tau3**2) * (tau3 / tau) - D32 * (tau**2 - tau1**2) * (tau1 / tau))
        
        # Standardized polynomial coefficients
        E = 2.0 * np.dot(R2, u2)  # E = 2(R2 · L2)
        R2mag_sq = np.dot(R2, R2)
        a = -(A**2 + E*A + R2mag_sq)  # a = -(A^2 + E A + |R2|^2)
        b = -mu * B * (2.0*A + E)
        c_poly = -(mu**2) * (B**2)
        
        # Solve polynomial
        coeffs = [1, 0, a, 0, 0, b, 0, 0, c_poly]
        roots = np.roots(coeffs)
        
        # Get all real roots
        real_roots = [r.real for r in roots if np.isreal(r)]
        real_roots.sort()
        
        if DEBUG:
            print(f"      All real roots: {real_roots}")
        
        # Evaluate each real root with refined selection criteria
        all_candidates = []
        
        for idx, r2_candidate in enumerate(real_roots):
            if DEBUG:
                print(f"      Evaluating root {idx}: r2={r2_candidate:.3f} AU")
            
            # Higher-order f and g series with 1/r^6 terms
            f1 = 1.0 - tau1**2 / (2.0 * r2_candidate**3) + tau1**4 / (24.0 * r2_candidate**6)
            f3 = 1.0 - tau3**2 / (2.0 * r2_candidate**3) + tau3**4 / (24.0 * r2_candidate**6)
            g1 = tau1 - tau1**3 / (6.0 * r2_candidate**3) + tau1**5 / (120.0 * r2_candidate**6)
            g3 = tau3 - tau3**3 / (6.0 * r2_candidate**3) + tau3**5 / (120.0 * r2_candidate**6)
            
            # Compute c1 and c3
            c1 = (tau3 / tau) * (1.0 - (mu / (6.0 * r2_candidate**3)) * (tau**2 - tau3**2))
            c3 = (-tau1 / tau) * (1.0 - (mu / (6.0 * r2_candidate**3)) * (tau**2 - tau1**2))
            
            # Compute rho
            rho1 = - (1.0 / D0) * (D11 - D21 / c1 + D31 * c3 / c1)
            rho2 = (A - mu * B / r2_candidate**3)
            rho3 = - (1.0 / D0) * (D13 * c1 / c3 - D23 / c3 + D33)
            
            if DEBUG:
                print(f"        rho1={rho1:.6f}, rho2={rho2:.6f}, rho3={rho3:.6f}")
            
            # Compute preliminary position and velocity for eccentricity estimate
            r1_prelim = R1 + rho1 * u1
            r2vec_prelim = R2 + rho2 * u2
            r3_prelim = R3 + rho3 * u3
            
            # Use simplified velocity (Herrick-Gibbs approximation)
            dt_days = (t3 - t1)
            tau_prelim = k * dt_days
            r2_norm = np.linalg.norm(r2vec_prelim)
            v2_prelim = (r3_prelim - r1_prelim) / tau_prelim - (tau_prelim / (2.0 * r2_norm**3)) * (r1_prelim + r3_prelim - 2.0 * r2vec_prelim)
            
            # Convert to SI
            TU_seconds = 86400 / k
            r2_si = r2vec_prelim * AU
            v2_si = v2_prelim * (AU / TU_seconds)
            
            # Compute preliminary orbital elements
            elements_prelim = compute_orbital_elements(r2_si, v2_si, t2)
            e_prelim = elements_prelim['eccentricity'] if elements_prelim and elements_prelim['eccentricity'] < 1 else 1.0
            
            rho_sum = abs(rho1) + abs(rho2) + abs(rho3)
            all_candidates.append({
                'r2': r2_candidate,
                'rho1': rho1,
                'rho2': rho2,
                'rho3': rho3,
                'rho_sum': rho_sum,
                'e': e_prelim,
                'c1': c1,
                'c3': c3,
                'f1': f1,
                'f3': f3,
                'g1': g1,
                'g3': g3,
                'idx': idx
            })
        
        if all_candidates:
            # Select the candidate with r2 closest to Main Belt distance (~2.77 AU)
            positive_candidates = [c for c in all_candidates if c['r2'] > 0]
            if positive_candidates:
                best_candidate = min(positive_candidates, key=lambda x: abs(x['r2'] - 2.77))
                print(f"      Selected root {best_candidate['idx']}: r2={best_candidate['r2']:.3f} AU")
            else:
                print(f"      No positive r2 candidates in iteration {iteration + 1}")
                if iteration == max_iterations - 1:
                    return None
                continue
        
        # Check convergence
        rho1_new = best_candidate['rho1']
        rho3_new = best_candidate['rho3']
        
        # Update times with light-time correction
        t1_new = t1 - rho1_new / c_au_per_day
        t3_new = t3 - rho3_new / c_au_per_day
        t2_new = t2  # t2 unchanged
        
        # Check convergence
        delta_t1 = abs(t1_new - t1_current)
        delta_t3 = abs(t3_new - t3_current)
        
        print(f"      Light-time correction: dt1={delta_t1:.6f} days, dt3={delta_t3:.6f} days")
        
        if delta_t1 < convergence_tol / c_au_per_day and delta_t3 < convergence_tol / c_au_per_day:
            print(f"      Converged after {iteration + 1} iterations")
            break
        
        t1_current = t1_new
        t3_current = t3_new
        
        if iteration == max_iterations - 1:
            print(f"      Did not converge after {max_iterations} iterations")
            return None
    
    # After convergence, use the converged times to compute final position and velocity
    print(f"    Converged with dt1={delta_t1*c_au_per_day:.6f} AU, dt3={delta_t3*c_au_per_day:.6f} AU")
    
    # Recompute observer positions and taus with converged times
    R1_conv = get_earth_position(t1_current)
    R3_conv = get_earth_position(t3_current)
    R2_conv = R2  # R2 unchanged
    
    # Recompute taus with converged times (scaled)
    tau1_conv = k * (t1_current - t2)
    tau3_conv = k * (t3_current - t2)
    tau_conv = tau3_conv - tau1_conv
    
    # Recompute A, B with converged D matrix and scaled taus
    D0_conv = np.dot(u1, np.cross(u2, u3))
    if abs(D0_conv) < 1e-12:
        print(f"    D0 too small with converged positions")
        return None
    
    D11_conv = np.dot(R1_conv, np.cross(u2, u3))
    D12_conv = np.dot(R1_conv, np.cross(u1, u3))
    D13_conv = np.dot(R1_conv, np.cross(u1, u2))
    D21_conv = np.dot(R2_conv, np.cross(u2, u3))
    D22_conv = np.dot(R2_conv, np.cross(u1, u3))
    D23_conv = np.dot(R2_conv, np.cross(u1, u2))
    D31_conv = np.dot(R3_conv, np.cross(u2, u3))
    D32_conv = np.dot(R3_conv, np.cross(u1, u3))
    D33_conv = np.dot(R3_conv, np.cross(u1, u2))
    
    A_conv = (1.0 / D0_conv) * (-D12_conv * (tau3_conv / tau_conv) + D22_conv + D32_conv * (tau1_conv / tau_conv))
    B_conv = (1.0 / (6.0 * D0_conv)) * (D12_conv * (tau_conv**2 - tau3_conv**2) * (tau3_conv / tau_conv) - D32_conv * (tau_conv**2 - tau1_conv**2) * (tau1_conv / tau_conv))
    
    # Recompute polynomial coefficients with converged values (standardized)
    E_conv = 2.0 * np.dot(R2_conv, u2)  # E = 2(R2 · L2)
    R2mag_sq_conv = np.dot(R2_conv, R2_conv)
    a_conv = -(A_conv**2 + A_conv * E_conv + R2mag_sq_conv)  # a = -(A^2 + E A + |R2|^2)
    b_conv = -mu * B_conv * (2.0*A_conv + E_conv)
    c_poly_conv = -(mu**2) * (B_conv**2)
    
    # Solve polynomial with converged values
    coeffs_conv = [1, 0, a_conv, 0, 0, b_conv, 0, 0, c_poly_conv]
    roots_conv = np.roots(coeffs_conv)
    
    # Find the root closest to our best candidate
    real_roots_conv = [r.real for r in roots_conv if np.isreal(r)]
    if not real_roots_conv:
        print(f"    No real roots with converged times")
        return None
    
    # Select the root closest to our best candidate
    r2_conv = min(real_roots_conv, key=lambda x: abs(x - best_candidate['r2']))
    
    print(f"    Converged root: r2={r2_conv:.3f} AU")
    
    # Compute final c1, c3 with converged values
    c1_conv = (tau3_conv / tau_conv) * (1.0 - (mu / (6.0 * r2_conv**3)) * (tau_conv**2 - tau3_conv**2))
    c3_conv = (-tau1_conv / tau_conv) * (1.0 - (mu / (6.0 * r2_conv**3)) * (tau_conv**2 - tau1_conv**2))
    
    # Compute final rho with converged values
    rho1_conv = - (1.0 / D0_conv) * (D11_conv - D21_conv / c1_conv + D31_conv * c3_conv / c1_conv)
    rho2_conv = (A_conv - mu * B_conv / r2_conv**3)
    rho3_conv = - (1.0 / D0_conv) * (D13_conv * c1_conv / c3_conv - D23_conv / c3_conv + D33_conv)
    
    print(f"    Final rho: rho1={rho1_conv:.6f}, rho2={rho2_conv:.6f}, rho3={rho3_conv:.6f} AU")
    
    # Compute final position and velocity vectors
    r1_conv = R1_conv + rho1_conv * u1
    r2vec_conv = R2_conv + rho2_conv * u2
    r3_conv = R3_conv + rho3_conv * u3
    
    # Use Gibbs method for velocity determination from three position vectors
    try:
        r1_norm_sq = np.dot(r1_conv, r1_conv)
        r2_norm_sq = np.dot(r2vec_conv, r2vec_conv)
        r3_norm_sq = np.dot(r3_conv, r3_conv)
        
        N = np.cross(r1_conv, r3_conv)
        D = np.cross(r2vec_conv, r3_conv)
        S = r1_conv * (r3_norm_sq - r2_norm_sq) + r2vec_conv * (r1_norm_sq - r3_norm_sq) + r3_conv * (r2_norm_sq - r1_norm_sq)
        
        B = np.cross(D, r2vec_conv) + S
        
        N_dot_r2 = np.dot(N, r2vec_conv)
        if N_dot_r2 <= 0:
            raise ValueError("Gibbs method geometry invalid")
        
        L_g = np.sqrt(mu / (N_dot_r2 * r2_norm_sq))
        
        v2_conv = (L_g / r2_norm_sq) * B
        
        # Check for valid velocity
        if not np.isfinite(v2_conv).all():
            raise ValueError("Gibbs method produced invalid velocity")
            
    except (ValueError, RuntimeWarning):
        print("    Gibbs method failed, falling back to Herrick-Gibbs")
        # Fallback to Herrick-Gibbs method with proper scaling
        real_tau_days = (t3_current - t1_current)  # Time difference in days
        r2_norm = np.linalg.norm(r2vec_conv)
        tau = k * real_tau_days
        v2_conv = (r3_conv - r1_conv) / tau - (tau / (2.0 * r2_norm**3)) * (r1_conv + r3_conv - 2.0 * r2vec_conv)
        # v2_conv is in AU / (k * day), convert to AU/day
        v2_conv = v2_conv * k
    
    # Convert to SI units (v2_conv is in AU/TU)
    TU_seconds = 86400 / k  # Time unit in seconds
    r2vec_si = r2vec_conv * AU
    v2_si = v2_conv * (AU / TU_seconds)
    
    # Compute orbital elements
    elements = compute_orbital_elements(r2vec_si, v2_si, t2)
    if elements is None:
        print(f"    Failed to compute orbital elements")
        return None
    
    print(f"    Final orbit: a={elements['semi_major_axis']/AU:.3f} AU, e={elements['eccentricity']:.3f}")
    
    return elements


def compute_orbital_elements(r, v, t):
    """
    Compute orbital elements from heliocentric position and velocity vectors.

    Args:
        r: Heliocentric position vector (m)
        v: Heliocentric velocity vector (m/s)
        t: Time (JD)

    Returns:
        dict: Orbital elements
    """
    # Use Sun's gravitational parameter for heliocentric orbits
    mu = MU_SUN  # m^3/s^2

    r_mag = np.linalg.norm(r)
    v_mag = np.linalg.norm(v)

    # Specific angular momentum
    h = np.cross(r, v)
    h_mag = np.linalg.norm(h)

    # Inclination
    i = np.arccos(h[2] / h_mag) * 180 / np.pi

    # Node line vector
    n = np.cross([0, 0, 1], h)
    n_mag = np.linalg.norm(n)

    # Right ascension of ascending node
    if n_mag > 1e-10:
        raan = np.arctan2(n[1], -n[0]) * 180 / np.pi
        raan = raan % 360
    else:
        raan = 0

    # Semi-major axis using vis-viva equation
    # a = 1 / (2/|r| - |v|^2/mu)
    a = 1 / (2 / r_mag - v_mag**2 / mu)

    # Eccentricity vector
    e_vec = ((v_mag**2 - mu / r_mag) * r - np.dot(r, v) * v) / mu
    e = np.linalg.norm(e_vec)

    # Argument of periapsis
    if e > 1e-10 and n_mag > 1e-10:
        arg_peri = np.arctan2(np.dot(e_vec, n) / n_mag, np.dot(e_vec, np.cross(h, e_vec)) / (h_mag * e * r_mag))
        arg_peri = arg_peri * 180 / np.pi
        arg_peri = arg_peri % 360
    else:
        arg_peri = 0

    # True anomaly
    if e > 1e-10:
        true_anom = np.arctan2(np.dot(r, e_vec) / (e * r_mag), np.dot(r, np.cross(h, e_vec)) / (h_mag * e * r_mag))
        true_anom = true_anom * 180 / np.pi
        true_anom = true_anom % 360
    else:
        true_anom = 0

    # Mean anomaly (for elliptical orbits)
    if e < 1 and e > 1e-10:
        # Compute eccentric anomaly from true anomaly
        E = 2 * np.arctan(np.sqrt((1 - e) / (1 + e)) * np.tan(np.radians(true_anom) / 2))
        # Mean anomaly from eccentric anomaly
        mean_anom = (E - e * np.sin(E)) * 180 / np.pi
        mean_anom = mean_anom % 360
    else:
        # For circular or parabolic/hyperbolic, approximate with true anomaly
        mean_anom = true_anom

    return {
        'semi_major_axis': a,  # meters
        'eccentricity': e,
        'inclination': i,
        'raan': raan,
        'arg_periapsis': arg_peri,
        'mean_anomaly': mean_anom,
        'reference_time': t
    }


def propagate_orbit(elements, t_target):
    """
    Propagate orbital elements to a new time.

    Args:
        elements (dict): Orbital elements
        t_target (float): Target time (JD)

    Returns:
        tuple: (position vector, velocity vector) in meters and m/s, or (None, None) if invalid
    """
    a = elements['semi_major_axis']
    e = elements['eccentricity']
    i_rad = np.radians(elements['inclination'])
    raan_rad = np.radians(elements['raan'])
    arg_p_rad = np.radians(elements['arg_periapsis'])
    M0_rad = np.radians(elements['mean_anomaly'])
    t0 = elements['reference_time']
    mu = MU_SUN

    if e < 0 or (a > 0 and e >= 1) or (a < 0 and e <= 1):
        return None, None

    dt = (t_target - t0) * 86400  # seconds

    if a > 0:  # Elliptical
        n = np.sqrt(mu / a**3)  # rad/s
        M = M0_rad + n * dt
        M = M % (2 * np.pi)

        # Solve Kepler equation
        E = M
        for _ in range(10):
            E = M + e * np.sin(E)

        # True anomaly
        sin_nu = np.sqrt(1 - e**2) * np.sin(E) / (1 - e * np.cos(E))
        cos_nu = (np.cos(E) - e) / (1 - e * np.cos(E))
        nu = np.arctan2(sin_nu, cos_nu)

        # Distance
        r = a * (1 - e * np.cos(E))

        # Velocity in perifocal frame
        v_x_p = -np.sqrt(mu / (a * (1 - e**2))) * np.sin(E)
        v_y_p = np.sqrt(mu / (a * (1 - e**2))) * (np.cos(E) - e)

    else:  # Hyperbolic
        a_abs = abs(a)
        n = np.sqrt(mu / a_abs**3)  # rad/s
        M = M0_rad + n * dt

        # Solve hyperbolic Kepler equation: e sinh F - F = M
        F = np.arcsinh(M / e)  # Better initial guess
        for _ in range(10):
            sinh_F = np.sinh(F)
            if not np.isfinite(sinh_F):
                return None, None  # Overflow
            F_new = M + e * sinh_F
            if not np.isfinite(F_new):
                return None, None
            F = F_new

        # True anomaly
        tanh_F_half = np.tanh(F / 2)
        if not np.isfinite(tanh_F_half):
            return None, None
        nu = 2 * np.arctan(np.sqrt((e + 1) / (e - 1)) * tanh_F_half)

        # Distance
        cosh_F = np.cosh(F)
        if not np.isfinite(cosh_F):
            return None, None
        r = a_abs * (e * cosh_F - 1)

        # Velocity in perifocal frame
        denom = a_abs * (e**2 - 1)
        if denom <= 0:
            return None, None
        v_x_p = -np.sqrt(mu / denom) * sinh_F
        v_y_p = np.sqrt(mu / denom) * (e * cosh_F - 1)

    # Position in perifocal frame
    x_p = r * np.cos(nu)
    y_p = r * np.sin(nu)
    z_p = 0

    v_z_p = 0

    # Rotation to inertial
    # Rotate by arg_p around z
    x1 = x_p * np.cos(arg_p_rad) - y_p * np.sin(arg_p_rad)
    y1 = x_p * np.sin(arg_p_rad) + y_p * np.cos(arg_p_rad)
    z1 = z_p
    v_x1 = v_x_p * np.cos(arg_p_rad) - v_y_p * np.sin(arg_p_rad)
    v_y1 = v_x_p * np.sin(arg_p_rad) + v_y_p * np.cos(arg_p_rad)
    v_z1 = v_z_p

    # Rotate by i around x
    x2 = x1
    y2 = y1 * np.cos(i_rad) - z1 * np.sin(i_rad)
    z2 = y1 * np.sin(i_rad) + z1 * np.cos(i_rad)
    v_x2 = v_x1
    v_y2 = v_y1 * np.cos(i_rad) - v_z1 * np.sin(i_rad)
    v_z2 = v_y1 * np.sin(i_rad) + v_z1 * np.cos(i_rad)

    # Rotate by raan around z
    x = x2 * np.cos(raan_rad) - y2 * np.sin(raan_rad)
    y = x2 * np.sin(raan_rad) + y2 * np.cos(raan_rad)
    z = z2
    v_x = v_x2 * np.cos(raan_rad) - v_y2 * np.sin(raan_rad)
    v_y = v_x2 * np.sin(raan_rad) + v_y2 * np.cos(raan_rad)
    v_z = v_z2

    r_vec = np.array([x, y, z])
    v_vec = np.array([v_x, v_y, v_z])

    return r_vec, v_vec


def analyze_results_and_select_final(results):
    """
    Analyze orbit solutions and select the best one.

    Args:
        results (list): List of orbit solutions

    Returns:
        dict: Selected final orbit
    """
    if not results:
        return None

    print(f"\nAnalyzing {len(results)} orbit solutions...")

    # Extract orbital elements for statistical analysis
    elements_data = {
        'semi_major_axis': [],
        'eccentricity': [],
        'inclination': [],
        'raan': [],
        'arg_periapsis': [],
        'mean_anomaly': []
    }

    for result in results:
        elements = result['elements']
        if elements is None:
            continue
        # Check for nan values
        if any(np.isnan(v) for v in elements.values() if isinstance(v, (int, float))):
            continue
        for key in elements_data:
            if key in elements:
                elements_data[key].append(elements[key])

    # Compute statistics
    print("\nORBITAL ELEMENT STATISTICS")
    print("-" * 50)
    print(f"{'Element':<25} {'Mean':<10} {'Std':<10} {'Min':<10} {'Max':<10}")
    print("-" * 50)

    for element, values in elements_data.items():
        if values:
            mean_val = np.mean(values)
            std_val = np.std(values)
            min_val = np.min(values)
            max_val = np.max(values)

            if element == 'semi_major_axis':
                # Convert to AU for display
                mean_val /= AU
                std_val /= AU
                min_val /= AU
                max_val /= AU
                unit = 'AU'
            else:
                unit = '°'

            print(f"{element.capitalize():<25} {mean_val:<10.3f} {std_val:<10.3f} {min_val:<10.3f} {max_val:<10.3f} {unit}")

    # Analyze triple performance
    print("\nTRIPLE PERFORMANCE ANALYSIS")
    print("-" * 40)

    # Simple selection criteria: lowest eccentricity variation (more circular = more stable)
    best_result = None
    best_score = float('inf')

    for result in results:
        elements = result['elements']
        if elements is None:
            continue
        # Check for nan values
        if any(np.isnan(v) for v in elements.values() if isinstance(v, (int, float))):
            continue
        # Score based on eccentricity (prefer moderate eccentricity)
        score = abs(elements['eccentricity'] - 0.1)  # Prefer moderate eccentricity

        # Also consider inclination (prefer moderate inclinations)
        score += abs(elements['inclination'] - 10) / 10

        if score < best_score:
            best_score = score
            best_result = result

    print(f"Selected best triple: {best_result['triple']} with dates {best_result['dates']}")
    print(f"Score: {best_score:.3f}")

    return best_result['elements']


def display_final_orbit(orbit):
    """
    Display the final selected orbit elements.

    Args:
        orbit (dict): Orbital elements
    """
    if not orbit:
        print("No valid orbit solution available.")
        print("\nNOTE: Orbit determination from angles-only observations requires")
        print("solving for both orbital elements and ranges simultaneously.")
        print("The current implementation uses approximate distances and may")
        print("not produce accurate orbital elements.")
        return

    print("\nFINAL ORBIT ELEMENTS")
    print("-" * 40)

    # Convert semi-major axis to AU for display
    a_au = orbit['semi_major_axis'] / AU
    if orbit['semi_major_axis'] < 0:
        print(f"Semi-major axis: {abs(a_au):.3f} AU (hyperbolic)")
    else:
        print(f"Semi-major axis: {a_au:.3f} AU")

    print(f"Eccentricity: {orbit['eccentricity']:.6f}")
    print(f"Inclination: {orbit['inclination']:.3f}°")
    print(f"RAAN: {orbit['raan']:.3f}°")
    print(f"Argument of periapsis: {orbit['arg_periapsis']:.3f}°")
    print(f"Mean anomaly: {orbit['mean_anomaly']:.3f}°")
    print(f"Reference epoch: JD {orbit['reference_time']:.1f}")

    print("\nNOTE: These orbital elements are computed using approximate distances")
    print("from Earth. For accurate orbit determination, additional observations")
    print("or range measurements would be required. The current implementation")
    print("demonstrates the mathematical framework for heliocentric orbit determination.")

    print("\n" + "="*60)
    print("INITIAL ORBIT DETERMINATION COMPLETE")
    print("="*60)


def compute_predicted_ra_dec(orbit, observer_pos, time):
    """
    Compute predicted RA/Dec for an observation.

    Args:
        orbit (dict): Orbital elements
        observer_pos (np.array): Observer position vector (AU)
        time (float): Observation time (JD)

    Returns:
        tuple: (predicted_ra_deg, predicted_dec_deg) or (None, None)
    """
    # Propagate orbit to observation time
    r_pred, v_pred = propagate_orbit(orbit, time)

    if r_pred is None:
        return None, None

    # Compute direction vector from observer to asteroid
    direction_vector = r_pred - observer_pos * AU  # observer_pos in AU, AU in m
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