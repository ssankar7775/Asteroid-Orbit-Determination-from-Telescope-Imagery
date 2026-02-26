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

    # Use the first (and only) result
    final_orbit = results[0]['elements']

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
    
    # Position of Earth from Sun in equatorial coordinates (m)
    return -np.array([x, y, z]) * AU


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

    unit_vector_eq = np.array([u_x_eq, u_y_eq, u_z_eq])

    return unit_vector_eq, earth_pos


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
                pos1['time'], pos2['time'], pos3['time']
            )

            if orbit_elements:
                # Check for physically reasonable eccentricity
                eccentricity = orbit_elements.get('eccentricity', 1.0)
                if eccentricity >= 0.99 or np.isnan(eccentricity):
                    print(f"  Triple {i},{j},{k}: Rejected orbit with e={eccentricity:.3f} (hyperbolic or invalid)")
                    continue
                
                result = {
                    'triple': (i, j, k),
                    'dates': (pos1['date'], pos2['date'], pos3['date']),
                    'elements': orbit_elements,
                    'positions': (pos1, pos2, pos3),
                    'method': "Gauss"
                }
                print(f"  Triple {i},{j},{k}: Solution found using Gauss - r2 = {orbit_elements['semi_major_axis']/AU:.3f} AU, e={eccentricity:.3f}")
                return [result]  # Return immediately on first valid success

        except Exception as e:
            print(f"  Triple {i},{j},{k}: Failed with exception: {e}")
            continue

    print(f"No valid orbit solutions found after checking {len(list(combinations(range(len(positions)), 3)))} triples")
    return []


def gauss_method(u1, u2, u3, R1, R2, R3, t1, t2, t3):
    """
    Classical Gauss method for initial orbit determination from 3 observations.
    
    Based on Fundamentals of Astrodynamics, Chapter 5.6:
    - 8th order polynomial (Lagrange's polynomial)
    - Solves for slant ranges (rho values) that satisfy geometric constraints
    - Uses f and g Tailor series for position/velocity relationship
    
    Args:
        u1, u2, u3: Unit direction vectors to asteroid (equatorial)
        R1, R2, R3: Observer position vectors (meters)
        t1, t2, t3: Julian dates of observations
    
    Returns:
        dict: Orbital elements if successful, None otherwise
    """
    
    # Work in AU and days for numerical stability (standard in astrodynamics)
    R1_au = R1 / AU
    R2_au = R2 / AU
    R3_au = R3 / AU
    
    # Gaussian constant k = sqrt(mu_sun) with AU, day units
    # k = sqrt(1.32712440018e20) / (AU^1.5) / sqrt(86400^2) ≈ 0.01720209895
    k = 0.01720209895  # AU^{1/2}/day (Gaussian constant)
    
    # Time intervals
    tau1 = k * (t1 - t2)  # Scaled time from obs 2 to obs 1
    tau3 = k * (t3 - t2)  # Scaled time from obs 2 to obs 3
    tau = tau3 - tau1    # tau from obs 1 to obs 3
    
    # Form the cross products for geometric coefficients (classical Gauss)
    p1 = np.cross(u2, u3)  # u2 × u3
    p2 = np.cross(u3, u1)  # u3 × u1
    p3 = np.cross(u1, u2)  # u1 × u2
    
    # D0 = u1 · (u2 × u3) - triple scalar product
    D0 = np.dot(u1, p1)
    
    if abs(D0) < 1e-7:
        print(f"    Skipping triple due to near-coplanarity: D0={D0:.2e}")
        return None
    
    # D_ij coefficients for Lagrange interpolation
    D11 = np.dot(R1_au, p1)
    D12 = np.dot(R1_au, p2)
    D13 = np.dot(R1_au, p3)
    D21 = np.dot(R2_au, p1)
    D22 = np.dot(R2_au, p2)
    D23 = np.dot(R2_au, p3)
    D31 = np.dot(R3_au, p1)
    D32 = np.dot(R3_au, p2)
    D33 = np.dot(R3_au, p3)
    
    # Classical polynomial coefficients (Fundamentals of Astrodynamics 5.6)
    # Form: a*rho2^8 + b*rho2^6 + c*rho2^3 + d = 0
    # This is derived from Lagrange interpolation with f & g series
    
    A = (1.0 / D0) * (-D12 * (tau3 / tau) + D22 + D32 * (tau1 / tau))
    B = (1.0 / (6.0 * D0)) * (D12 * (tau3 / tau) * (tau**2 - tau3**2) - 
                                 D32 * (tau1 / tau) * (tau**2 - tau1**2))
    E = (2.0 / D0) * np.dot(R2_au, u2)  # E = 2*(R2 · u2)
    R2_sq = np.dot(R2_au, R2_au)
    
    # Coefficients for standardized form of polynomial
    mu = 1.0  # G*M_sun in AU^3/day^2 units
    
    # 8th order polynomial: a*x^8 + 0*x^7 + ... where x = rho2
    # Derived from imposing orbital mechanics constraint at middle observation
    a_coef = -(A**2 + A*E + R2_sq)
    b_coef = -mu * B * (2.0*A + E)
    c_coef = -mu**2 * B**2
    
    print(f"    Gauss polynomial: A={A:.6f}, B={B:.6f}, E={E:.6f}")
    print(f"    Polynomial terms: a={a_coef:.6f}, b={b_coef:.6f}, c={c_coef:.6f}")
    
    # Form and solve the 8th-order polynomial (Lagrange polynomial)
    # rho2^8 + 0*rho2^7 + a*rho2^6 + 0*rho2^5 + 0*rho2^4 + b*rho2^3 + 0*rho2^2 + 0*rho2 + c = 0
    poly_coeffs = np.array([1.0, 0.0, a_coef, 0.0, 0.0, b_coef, 0.0, 0.0, c_coef])
    roots = np.roots(poly_coeffs)
    
    # Filter for physically meaningful roots (positive, real, in main belt region)
    real_roots = []
    for root in roots:
        if abs(root.imag) < 1e-5:  # Nearly real
            r_val = root.real
            if r_val > 0.1:  # Must be positive and reasonable (>0.1 AU)
                real_roots.append(r_val)
    
    real_roots = sorted(set(np.round(real_roots, 8)))  # Deduplicate near-identical roots
    
    print(f"    Roots found: {len(real_roots)} real roots from {len(roots)} total")
    
    if not real_roots:
        print(f"    No valid real roots in solution space")
        return None
    
    # Evaluate each root candidate
    valid_solutions = []
    
    for r2_candidate in real_roots:
        # Compute f, g series coefficients (Chapter 5.5) using unscaled time (days)
        # Use a preliminary v2 estimate to compute f/g consistently
        dt1_days = (t1 - t2)
        dt3_days = (t3 - t2)
        
        # Lagrange coefficients (still in scaled time)
        c1 = (tau3/tau) * (1.0 - (1.0/(6.0*r2_candidate**3))*(tau**2 - tau3**2))
        c3 = -(tau1/tau) * (1.0 - (1.0/(6.0*r2_candidate**3))*(tau**2 - tau1**2))
        
        # Compute slant ranges (rho values)
        denom_c1 = np.dot(u2, p1) * c1 + np.dot(u3, p1) * c3
        rho2_calc = (A + B / r2_candidate**3) / (np.dot(u2, p1) + (B / r2_candidate**3) * np.dot(u2, p1))
        
        # Use matrix form for improved numerical stability (Classical Gauss)
        # [D11  D12  D13] [c1*rho1]   [-D11 + D21 + D31]
        # [D21  D22  D23] [  rho2 ] = [                ]
        # [D31  D32  D33] [c3*rho3]   [-D31 + D32 + D33]
        
        # Simpler calculation: Direct Gaussian elimination using D matrix
        rho1 = (D21 + A*D22 + c3*D23) / (D11 + A*D12 + c3*D13)
        rho2 = A + B / r2_candidate**3
        rho3 = (D21 + A*D22 + c1*D23) / (D31 + A*D32 + c1*D33)
        
        # Check for physical validity
        if rho1 <= 0 or rho2 <= 0 or rho3 <= 0:
            if DEBUG:
                print(f"      r2={r2_candidate:.4f} AU: rejected (negative rho: {rho1:.3f}, {rho2:.3f}, {rho3:.3f})")
            continue
        
        # Compute position vectors
        r1_vec = R1_au + rho1 * u1
        r2_vec = R2_au + rho2 * u2
        r3_vec = R3_au + rho3 * u3

        # Preliminary velocity at middle observation using Herrick-Gibbs
        dt_days_total = (t3 - t1)
        r2_norm = np.linalg.norm(r2_vec)
        if abs(dt_days_total) < 1e-8 or r2_norm < 1e-8:
            if DEBUG:
                print(f"      r2={r2_candidate:.4f}: invalid geometry for velocity estimate")
            continue
        v2_prelim = (r3_vec - r1_vec) / dt_days_total - (dt_days_total / (2.0 * r2_norm**3)) * (r1_vec + r3_vec - 2.0 * r2_vec)

        # Use f/g series (Chapter 5.5) to compute a refined v2
        v2_mag = np.linalg.norm(v2_prelim)
        f1, g1, _, _ = compute_fg_series(r2_norm, v2_mag, dt1_days, mu)
        f3, g3, _, _ = compute_fg_series(r2_norm, v2_mag, dt3_days, mu)

        denom_fg = f1 * g3 - f3 * g1
        if abs(denom_fg) < 1e-10:
            if DEBUG:
                print(f"      r2={r2_candidate:.4f}: f/g denom too small, using Herrick-Gibbs")
            v2_vec = v2_prelim
        else:
            v2_vec = (-f3 * r1_vec + f1 * r3_vec) / denom_fg
        
        # Convert from AU and AU/day to SI units
        r2_si = r2_vec * AU
        v2_si = v2_vec * (AU / 86400.0)  # AU/day to m/s
        
        # Compute orbital elements
        elements = compute_orbital_elements(r2_si, v2_si, t2)
        
        if not elements or elements['eccentricity'] >= 1.0:
            if DEBUG:
                e_val = elements['eccentricity'] if elements else float('nan')
                print(f"      r2={r2_candidate:.4f}: e={e_val:.3f} (invalid)")
            continue
        
        # Check magnitude consistency
        r2_magnitude = np.linalg.norm(r2_vec)
        r2_magnitude_check = np.linalg.norm(R2_au + rho2*u2)
        
        if abs(r2_magnitude - r2_candidate) / r2_candidate > 0.01:
            if DEBUG:
                print(f"      r2={r2_candidate:.4f}: magnitude check failed ({r2_magnitude:.4f})")
            continue
        
        valid_solutions.append({
            'r2': r2_candidate,
            'rho1': rho1,
            'rho2': rho2,
            'rho3': rho3,
            'elements': elements,
            'residual': 0.0
        })
        
        if DEBUG:
            print(f"      r2={r2_candidate:.4f} AU: VALID - e={elements['eccentricity']:.4f}, a={elements['semi_major_axis']/AU:.4f} AU")
    
    if not valid_solutions:
        print(f"    No valid solutions from any root")
        return None
    
    # Return best solution (lowest eccentricity preferred for asteroid)
    best = min(valid_solutions, key=lambda x: x['elements']['eccentricity'])
    print(f"    Solution selected: r2={best['r2']:.4f} AU, e={best['elements']['eccentricity']:.6f}")
    
    return best['elements']


def rotate_equatorial_to_ecliptic(r, v):
    """
    Rotate position and velocity vectors from Heliocentric Equatorial to Ecliptic frame.

    Args:
        r (np.array): Position vector in equatorial frame (m)
        v (np.array): Velocity vector in equatorial frame (m/s)

    Returns:
        tuple: (r_ecl, v_ecl) in ecliptic frame
    """
    epsilon = np.radians(23.439281)  # Obliquity of the ecliptic (degrees)
    R_eq_to_ecl = np.array([[1, 0, 0],
                            [0, np.cos(epsilon), np.sin(epsilon)],
                            [0, -np.sin(epsilon), np.cos(epsilon)]])
    
    r_ecl = R_eq_to_ecl @ r
    v_ecl = R_eq_to_ecl @ v
    
    return r_ecl, v_ecl


def rotate_ecliptic_to_equatorial(vec):
    """
    Rotate a vector from Ecliptic to Equatorial frame.

    Args:
        vec (np.array): Vector in ecliptic frame

    Returns:
        np.array: Vector in equatorial frame
    """
    epsilon = np.radians(23.439281)  # Obliquity of the ecliptic (degrees)
    R_ecl_to_eq = np.array([[1, 0, 0],
                            [0, np.cos(epsilon), np.sin(epsilon)],
                            [0, -np.sin(epsilon), np.cos(epsilon)]])
    
    return R_ecl_to_eq @ vec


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
    # Rotate from equatorial to ecliptic frame
    r, v = rotate_equatorial_to_ecliptic(r, v)
    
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


def state_from_elements(elements):
    """
    Compute position and velocity vectors from orbital elements at the reference time.

    Uses Chapter 5.5 Kepler equation for elliptical orbits.

    Args:
        elements (dict): Orbital elements

    Returns:
        tuple: (r_vec, v_vec) in meters and m/s, or (None, None) if invalid
    """
    a = elements['semi_major_axis']
    e = elements['eccentricity']
    i_rad = np.radians(elements['inclination'])
    raan_rad = np.radians(elements['raan'])
    arg_p_rad = np.radians(elements['arg_periapsis'])
    M0_rad = np.radians(elements['mean_anomaly'])
    mu = MU_SUN

    if e < 0 or (a > 0 and e >= 1) or (a < 0 and e <= 1):
        return None, None

    if a > 0:  # Elliptical
        # Solve Kepler equation
        E = solve_kepler_equation(M0_rad, e)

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
        M = M0_rad

        # Solve hyperbolic Kepler equation: e sinh F - F = M
        F = np.arcsinh(M / e) if e != 0 else 0.0
        for _ in range(10):
            sinh_F = np.sinh(F)
            if not np.isfinite(sinh_F):
                return None, None
            F_new = (M + F) / (e * np.cosh(F) - 1) if (e * np.cosh(F) - 1) != 0 else F
            if not np.isfinite(F_new):
                return None, None
            if abs(F_new - F) < 1e-12:
                break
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
        v_x_p = -np.sqrt(mu / denom) * np.sinh(F)
        v_y_p = np.sqrt(mu / denom) * (e * cosh_F - 1)

    # Position in perifocal frame
    r_x_p = r * np.cos(nu)
    r_y_p = r * np.sin(nu)
    r_z_p = 0.0

    # Rotate by argument of periapsis around z
    x1 = r_x_p * np.cos(arg_p_rad) - r_y_p * np.sin(arg_p_rad)
    y1 = r_x_p * np.sin(arg_p_rad) + r_y_p * np.cos(arg_p_rad)
    z1 = r_z_p
    v_x1 = v_x_p * np.cos(arg_p_rad) - v_y_p * np.sin(arg_p_rad)
    v_y1 = v_x_p * np.sin(arg_p_rad) + v_y_p * np.cos(arg_p_rad)
    v_z1 = 0.0

    # Rotate by inclination around x
    x2 = x1
    y2 = y1 * np.cos(i_rad) - z1 * np.sin(i_rad)
    z2 = y1 * np.sin(i_rad) + z1 * np.cos(i_rad)
    v_x2 = v_x1
    v_y2 = v_y1 * np.cos(i_rad) - v_z1 * np.sin(i_rad)
    v_z2 = v_y1 * np.sin(i_rad) + v_z1 * np.cos(i_rad)

    # Rotate by RAAN around z
    x = x2 * np.cos(raan_rad) - y2 * np.sin(raan_rad)
    y = x2 * np.sin(raan_rad) + y2 * np.cos(raan_rad)
    z = z2
    v_x = v_x2 * np.cos(raan_rad) - v_y2 * np.sin(raan_rad)
    v_y = v_x2 * np.sin(raan_rad) + v_y2 * np.cos(raan_rad)
    v_z = v_z2

    r_vec = np.array([x, y, z])
    v_vec = np.array([v_x, v_y, v_z])

    return r_vec, v_vec


def propagate_orbit(elements, t_target, use_fg=True, fg_dt_threshold_days=5.0):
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

    # Optional short-arc propagation using f/g series (Chapter 5.5)
    if use_fg and a > 0 and e < 1.0 and abs(dt) <= fg_dt_threshold_days * 86400:
        r0_vec, v0_vec = state_from_elements(elements)
        if r0_vec is not None and v0_vec is not None:
            r0_mag = np.linalg.norm(r0_vec)
            v0_mag = np.linalg.norm(v0_vec)
            f, g, f_dot, g_dot = compute_fg_series(r0_mag, v0_mag, dt, mu)
            if f is not None and g is not None and f_dot is not None and g_dot is not None:
                r_vec = f * r0_vec + g * v0_vec
                v_vec = f_dot * r0_vec + g_dot * v0_vec
                return r_vec, v_vec

    if a > 0:  # Elliptical
        n = np.sqrt(mu / a**3)  # rad/s
        M = M0_rad + n * dt
        M = M % (2 * np.pi)

        # Solve Kepler equation (Chapter 5.5) using Newton-Raphson
        E = solve_kepler_equation(M, e)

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

    # Analyze triple performance with rigorous selection criteria
    print("\nTRIPLE PERFORMANCE ANALYSIS")
    print("-" * 40)

    # Rigorous selection: choose orbit with best RMS residual across all observations
    best_result = None
    best_rms = float('inf')

    # Get all positions from the first result (they should be the same for all)
    all_positions = results[0]['positions'] if results else []

    for result in results:
        elements = result['elements']
        if elements is None:
            continue
        # Check for nan values
        if any(np.isnan(v) for v in elements.values() if isinstance(v, (int, float))):
            continue
            
        # Compute RMS residual across all observations for this orbit
        total_residual = 0.0
        valid_obs = 0
        
        for obs in all_positions:
            pred_ra, pred_dec = compute_predicted_ra_dec(elements, obs['observer_pos'], obs['time'])
            if pred_ra is None or pred_dec is None:
                continue
                
            res_ra = obs['ra_deg'] - pred_ra
            res_dec = obs['dec_deg'] - pred_dec
            
            if res_ra > 180: res_ra -= 360
            elif res_ra < -180: res_ra += 360
            
            total_residual += res_ra**2 + res_dec**2
            valid_obs += 1
            
        if valid_obs > 0:
            rms = np.sqrt(total_residual / valid_obs)
            if rms < best_rms:
                best_rms = rms
                best_result = result
                print(f"  Triple {result['triple']}: RMS = {rms:.3f}°")

    if best_result:
        print(f"Selected best triple: {best_result['triple']} with RMS {best_rms:.3f}°")
    else:
        # Fallback to previous method if RMS calculation fails
        best_result = results[0] if results else None
        print("RMS calculation failed, using first available result")

    return best_result['elements']


def solve_kepler_equation(M, e, tol=1e-12):
    """
    Solve Kepler's equation: M = E - e*sin(E)

    Based on Fundamentals of Astrodynamics, Chapter 5.5:
    Uses Newton-Raphson iteration for robust convergence.

    Args:
        M (float): Mean anomaly (radians), 0 <= M < 2*pi
        e (float): Eccentricity, 0 <= e < 1
        tol (float): Convergence tolerance

    Returns:
        float: Eccentric anomaly E (radians)
    """
    if e < 1e-8:  # Nearly circular
        return M

    # Initial guess using Ramanujan's approximation
    M_norm = M % (2 * np.pi)
    if M_norm > np.pi:
        M_norm = 2 * np.pi - M_norm
        sign = -1
    else:
        sign = 1

    E = np.pi / 2 if M_norm > np.pi / 2 else M_norm
    if M_norm > np.pi / 2:
        E = np.pi - M_norm if e > 0.8 else np.pi / 2

    # Newton-Raphson iteration
    for iteration in range(100):
        f = E - e * np.sin(E) - M_norm
        f_prime = 1.0 - e * np.cos(E)

        if abs(f_prime) < 1e-14:
            break

        E_new = E - f / f_prime

        if abs(E_new - E) < tol:
            return sign * E_new if M > np.pi else E_new

        E = E_new

    return sign * E if M > np.pi else E


def compute_fg_series(r_mag, v_mag, dt, mu):
    """
    Compute f and g series coefficients (5th order Taylor expansion).

    Based on Fundamentals of Astrodynamics, Chapter 5.5:
    f, g, f_dot, g_dot describe linear relationship between positions and velocities
    at different times for Keplerian orbits.

    Args:
        r_mag (float): Position magnitude at initial time
        v_mag (float): Velocity magnitude at initial time
        dt (float): Time interval
        mu (float): Gravitational parameter (1.0 for scaled units)

    Returns:
        tuple: (f, g, f_dot, g_dot) coefficients
    """
    # Compute orbital energy and angular momentum
    alpha = 2.0 / r_mag - v_mag**2 / mu  # 1/a (or 2/r for circular approximation)

    if abs(alpha) < 1e-14:  # Parabolic case
        p = v_mag**2 * r_mag / mu  # Semi-latus rectum
        D = 3.0 * np.sqrt(mu / (2.0 * p**3)) * dt
        f = 1.0 - 0.5 * (mu / p) * D**2
        g = (2.0 / 3.0) * np.sqrt(2.0 * p / mu) * D
        return f, g, None, None

    # Elliptical/hyperbolic case
    n = np.sqrt(mu / abs(alpha)**3) if alpha > 0 else np.sqrt(-mu / alpha**3)
    E_delta = n * dt  # Change in eccentric anomaly (approximate)

    # f and g series to 5th order
    f = 1.0 - 0.5 * mu * dt**2 / r_mag**3 + (mu**2 * dt**4) / (24.0 * r_mag**6)
    g = dt - (dt**3 * mu) / (6.0 * r_mag**3) + (dt**5 * mu**2) / (120.0 * r_mag**6)
    f_dot = -(mu * dt) / r_mag**3 + (mu**2 * dt**3) / (6.0 * r_mag**6)
    g_dot = 1.0 - 0.5 * (mu * dt**2) / r_mag**3 + (mu**2 * dt**4) / (24.0 * r_mag**6)

    return f, g, f_dot, g_dot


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

    # Rotate observer position from equatorial to ecliptic
    observer_pos_ecl = rotate_equatorial_to_ecliptic(observer_pos, np.zeros(3))[0]

    # Compute direction vector from observer to asteroid
    direction_vector = r_pred - observer_pos_ecl  # both in meters
    direction_unit = direction_vector / np.linalg.norm(direction_vector)

    # Rotate direction unit vector from ecliptic to equatorial for RA/Dec
    direction_unit_eq = rotate_ecliptic_to_equatorial(direction_unit)

    # Convert unit vector to RA/Dec
    ra_deg, dec_deg = direction_to_ra_dec(direction_unit_eq)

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