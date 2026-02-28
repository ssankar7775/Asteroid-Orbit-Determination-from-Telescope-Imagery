"""
PROBLEM 2: INITIAL ORBIT DETERMINATION
Implement Gauss's method for initial orbit determination from three observations.
Uses classical astrodynamic principles to solve for heliocentric orbital elements.
"""

import numpy as np
import math

# ============================================================================
# SECTION 1: CONSTANTS
# ============================================================================

# Astronomical constants
MU_EARTH = 3.986004418e14    # Earth's gravitational parameter (m^3/s^2)
MU_SUN = 1.32712440018e20   # Sun's gravitational parameter (m^3/s^2)
AU = 1.495978707e11         # Astronomical unit in meters
C_LIGHT = 299792458         # Speed of light (m/s)

DEBUG = True  # Enable detailed output


# ============================================================================
# SECTION 2: EARTH POSITION CALCULATION
# ============================================================================

def get_earth_position(jd):
    """
    Compute Earth's heliocentric position vector using VSOP87 approximation.
    
    Algorithm:
    1. Calculate time in Julian centuries from J2000
    2. Compute Sun's mean longitude and anomaly
    3. Calculate Earth's orbital radius and true longitude
    4. Account for ecliptic obliquity
    5. Return position vector from Sun (in meters)
    """
    T = (jd - 2451545.0) / 36525.0
    
    # Mean longitude of the Sun
    L = (280.46646 + 36000.76983 * T + 0.0003032 * T**2) % 360
    
    # Mean anomaly of the Sun
    g = (357.52911 + 35999.05029 * T - 0.0001537 * T**2) % 360
    
    # Earth's orbital radius (AU)
    R = 1.000001018 * (1 - 0.01671123 * np.cos(np.radians(g)) 
                       - 0.000014384 * np.cos(np.radians(2*g)) 
                       - 0.000000000726 * np.cos(np.radians(3*g)))
    
    # True longitude of the Sun
    lambda_sun = L + 1.914602 * np.sin(np.radians(g)) - 0.004817 * np.sin(np.radians(2*g)) - 0.000014 * np.sin(np.radians(3*g))
    
    # Ecliptic coordinates
    x_ecl = R * np.cos(np.radians(lambda_sun))
    y_ecl = R * np.sin(np.radians(lambda_sun))
    z_ecl = 0.0
    
    # Obliquity of the ecliptic
    epsilon = 23.439281 - 0.0000004 * T
    cos_eps = np.cos(np.radians(epsilon))
    sin_eps = np.sin(np.radians(epsilon))
    
    # Rotate to equatorial coordinates
    x = x_ecl
    y = y_ecl * cos_eps - z_ecl * sin_eps
    z = y_ecl * sin_eps + z_ecl * cos_eps
    
    # Position of Earth from Sun in meters
    return -np.array([x, y, z]) * AU


# ============================================================================
# SECTION 3: COORDINATE TRANSFORMATIONS
# ============================================================================

def ra_dec_to_inertial_position(ra_deg, dec_deg, earth_pos, jd):
    """
    Convert topocentric RA/Dec to unit direction vector.
    
    Algorithm:
    1. Convert RA/Dec angles to radians
    2. Construct unit direction vector in equatorial frame
    3. Return direction and observer position
    """
    ra_rad = np.radians(ra_deg)
    dec_rad = np.radians(dec_deg)

    # Unit vector from observer to asteroid
    u_x_eq = np.cos(dec_rad) * np.cos(ra_rad)
    u_y_eq = np.cos(dec_rad) * np.sin(ra_rad)
    u_z_eq = np.sin(dec_rad)

    unit_vector_eq = np.array([u_x_eq, u_y_eq, u_z_eq])

    return unit_vector_eq, earth_pos


def rotate_equatorial_to_ecliptic(r, v):
    """Convert position/velocity from equatorial to ecliptic frame."""
    epsilon = np.radians(23.439281)
    R_eq_to_ecl = np.array([[1, 0, 0],
                            [0, np.cos(epsilon), np.sin(epsilon)],
                            [0, -np.sin(epsilon), np.cos(epsilon)]])
    
    r_ecl = R_eq_to_ecl @ r
    v_ecl = R_eq_to_ecl @ v
    return r_ecl, v_ecl


def rotate_ecliptic_to_equatorial(vec):
    """Convert vector from ecliptic to equatorial frame."""
    epsilon = np.radians(23.439281)
    R_ecl_to_eq = np.array([[1, 0, 0],
                            [0, np.cos(epsilon), np.sin(epsilon)],
                            [0, -np.sin(epsilon), np.cos(epsilon)]])
    
    return R_ecl_to_eq @ vec


def direction_to_ra_dec(direction):
    """Convert unit direction vector to RA/Dec."""
    u_x, u_y, u_z = direction

    # Declination from z component
    dec_deg = np.arcsin(u_z) * 180 / np.pi

    # Right ascension from x,y components
    ra_rad = np.arctan2(u_y, u_x)
    ra_deg = ra_rad * 180 / np.pi

    if ra_deg < 0:
        ra_deg += 360

    return ra_deg, dec_deg


# ============================================================================
# SECTION 4: INERTIAL POSITION CONVERSION
# ============================================================================

def compute_inertial_positions(asteroid_positions):
    """
    Convert RA/Dec measurements to inertial position vectors.
    
    Pipeline:
    1. For each observation, get Earth's position at that time
    2. Convert topocentric RA/Dec to direction vector
    3. Store direction, observer position, and timing info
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


# ============================================================================
# SECTION 5: GAUSS METHOD - CORE ALGORITHM
# ============================================================================

def gauss_method(u1, u2, u3, R1, R2, R3, t1, t2, t3):
    """
    Classical Gauss method for initial orbit determination from 3 observations.
    
    Mathematical Foundation (Fundamentals of Astrodynamics, Chapter 5.6):
    - Solves 8th order polynomial for middle observation slant range (rho2)
    - Uses Lagrange interpolation with f/g series coefficients
    - Geometric constraint: three unit vectors must correspond to single orbit
    
    Algorithm Steps:
    1. Compute time intervals and scaled parameters
    2. Calculate geometric cross products and coefficients
    3. Form and solve 8th-order polynomial for rho2
    4. For each root, compute positions and check physical validity
    5. Return best solution (lowest eccentricity)
    """
    
    # Work in AU and days for numerical stability
    R1_au = R1 / AU
    R2_au = R2 / AU
    R3_au = R3 / AU
    
    # Gaussian constant: k = sqrt(GM_sun) in AU^{1/2}/day
    k = 0.01720209895
    
    # Scaled time intervals
    tau1 = k * (t1 - t2)
    tau3 = k * (t3 - t2)
    tau = tau3 - tau1
    
    # Geometric coefficients via cross products
    p1 = np.cross(u2, u3)  # u2 × u3
    p2 = np.cross(u3, u1)  # u3 × u1
    p3 = np.cross(u1, u2)  # u1 × u2
    
    # Triple scalar product (check coplanarity)
    D0 = np.dot(u1, p1)
    
    if abs(D0) < 1e-7:
        if DEBUG:
            print(f"    Gauss method failed: near-coplanarity detected with D0={D0:.2e}")
            print(f"    (D0 threshold = 1e-7) - triggering grid search fallback...")
        return None
    
    # D matrix coefficients for Lagrange interpolation
    D11 = np.dot(R1_au, p1)
    D12 = np.dot(R1_au, p2)
    D13 = np.dot(R1_au, p3)
    D21 = np.dot(R2_au, p1)
    D22 = np.dot(R2_au, p2)
    D23 = np.dot(R2_au, p3)
    D31 = np.dot(R3_au, p1)
    D32 = np.dot(R3_au, p2)
    D33 = np.dot(R3_au, p3)
    
    # Polynomial coefficients from Gauss theory
    A = (1.0 / D0) * (-D12 * (tau3 / tau) + D22 + D32 * (tau1 / tau))
    B = (1.0 / (6.0 * D0)) * (D12 * (tau3 / tau) * (tau**2 - tau3**2) - 
                                 D32 * (tau1 / tau) * (tau**2 - tau1**2))
    E = (2.0 / D0) * np.dot(R2_au, u2)
    R2_sq = np.dot(R2_au, R2_au)
    
    # 8th-order polynomial: coefficients for rho2
    mu = 1.0  # GM_sun in AU^3/day^2
    a_coef = -(A**2 + A*E + R2_sq)
    b_coef = -mu * B * (2.0*A + E)
    c_coef = -mu**2 * B**2
    
    if DEBUG:
        print(f"    Gauss polynomial: A={A:.6f}, B={B:.6f}, E={E:.6f}")
    
    # Form and solve polynomial
    poly_coeffs = np.array([1.0, 0.0, a_coef, 0.0, 0.0, b_coef, 0.0, 0.0, c_coef])
    roots = np.roots(poly_coeffs)
    
    # Filter for real, positive roots in main belt region
    real_roots = []
    for root in roots:
        if abs(root.imag) < 1e-5:
            r_val = root.real
            if r_val > 0.1:
                real_roots.append(r_val)
    
    real_roots = sorted(set(np.round(real_roots, 8)))
    
    if not real_roots:
        print(f"    No valid real roots in solution space")
        return None
    
    # Evaluate each root candidate
    valid_solutions = []
    
    for r2_candidate in real_roots:
        # Compute slant ranges using Gaussian elimination
        rho1 = (D21 + A*D22) / (D11 + A*D12)
        rho2 = A + B / r2_candidate**3
        rho3 = (D21 + A*D22) / (D31 + A*D32)
        
        # Check physical validity
        if rho1 <= 0 or rho2 <= 0 or rho3 <= 0:
            continue
        
        # Compute position vectors
        r1_vec = R1_au + rho1 * u1
        r2_vec = R2_au + rho2 * u2
        r3_vec = R3_au + rho3 * u3

        # Velocity at middle observation (Herrick-Gibbs formula)
        dt_days_total = (t3 - t1)
        r2_norm = np.linalg.norm(r2_vec)
        if abs(dt_days_total) < 1e-8 or r2_norm < 1e-8:
            continue
        v2_vec = (r3_vec - r1_vec) / dt_days_total

        # Convert to SI units
        r2_si = r2_vec * AU
        v2_si = v2_vec * (AU / 86400.0)
        
        # Compute orbital elements
        elements = compute_orbital_elements(r2_si, v2_si, t2)
        
        if not elements or elements['eccentricity'] >= 1.0:
            continue
        
        valid_solutions.append({
            'r2': r2_candidate,
            'elements': elements
        })
        
        if DEBUG:
            print(f"      r2={r2_candidate:.4f} AU: VALID - e={elements['eccentricity']:.4f}")
    
    if not valid_solutions:
        print(f"    No valid solutions from any root")
        return None
    
    # Return best solution (lowest eccentricity)
    best = min(valid_solutions, key=lambda x: x['elements']['eccentricity'])
    print(f"    Solution selected: r2={best['r2']:.4f} AU, e={best['elements']['eccentricity']:.6f}")
    
    return best['elements']


# ============================================================================
# SECTION 6: ORBITAL ELEMENTS COMPUTATION
# ============================================================================

def compute_orbital_elements(r, v, t):
    """
    Compute orbital elements from heliocentric position and velocity.
    
    Algorithm:
    1. Rotate to ecliptic frame (standard for orbital elements)
    2. Compute angular momentum vector and inclination
    3. Calculate RAAN, eccentricity, semi-major axis
    4. Find argument of periapsis and anomalies
    """
    # Rotate from equatorial to ecliptic frame
    r, v = rotate_equatorial_to_ecliptic(r, v)
    
    mu = MU_SUN

    r_mag = np.linalg.norm(r)
    v_mag = np.linalg.norm(v)

    # Specific angular momentum
    h = np.cross(r, v)
    h_mag = np.linalg.norm(h)

    # Inclination
    i = np.arccos(h[2] / h_mag) * 180 / np.pi

    # Node line vector (intersection of orbital and reference planes)
    n = np.cross([0, 0, 1], h)
    n_mag = np.linalg.norm(n)

    # Right ascension of ascending node
    if n_mag > 1e-10:
        raan = np.arctan2(n[1], -n[0]) * 180 / np.pi
        raan = raan % 360
    else:
        raan = 0

    # Semi-major axis (vis-viva equation)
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

    # Mean anomaly
    if e < 1 and e > 1e-10:
        E = 2 * np.arctan(np.sqrt((1 - e) / (1 + e)) * np.tan(np.radians(true_anom) / 2))
        mean_anom = (E - e * np.sin(E)) * 180 / np.pi
        mean_anom = mean_anom % 360
    else:
        mean_anom = true_anom

    return {
        'semi_major_axis': a,
        'eccentricity': e,
        'inclination': i,
        'raan': raan,
        'arg_periapsis': arg_peri,
        'mean_anomaly': mean_anom,
        'reference_time': t
    }


# ============================================================================
# SECTION 7: KEPLER EQUATION SOLVER
# ============================================================================

def solve_kepler_equation(M, e, tol=1e-12):
    """
    Solve Kepler's equation: M = E - e*sin(E) using Newton-Raphson.
    
    Algorithm:
    1. Start with initial guess using Ramanujan approximation
    2. Iteratively refine using Newton-Raphson
    3. Stop when convergence tolerance achieved
    """
    if e < 1e-8:
        return M

    M_norm = M % (2 * np.pi)
    sign = 1 if M_norm <= np.pi else -1
    if M_norm > np.pi:
        M_norm = 2 * np.pi - M_norm

    E = np.pi / 2 if M_norm > np.pi / 2 else M_norm

    # Newton-Raphson iteration
    for _ in range(100):
        f = E - e * np.sin(E) - M_norm
        f_prime = 1.0 - e * np.cos(E)

        if abs(f_prime) < 1e-14:
            break

        E_new = E - f / f_prime

        if abs(E_new - E) < tol:
            return sign * E_new if M > np.pi else E_new

        E = E_new

    return sign * E if M > np.pi else E


# ============================================================================
# SECTION 8: ORBIT PROPAGATION
# ============================================================================

def state_from_elements(elements):
    """
    Compute position and velocity vectors from orbital elements.
    
    Algorithm:
    1. Solve Kepler equation for eccentric anomaly
    2. Compute position in perifocal frame
    3. Apply three rotations to convert to inertial frame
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
        E = solve_kepler_equation(M0_rad, e)

        sin_nu = np.sqrt(1 - e**2) * np.sin(E) / (1 - e * np.cos(E))
        cos_nu = (np.cos(E) - e) / (1 - e * np.cos(E))
        nu = np.arctan2(sin_nu, cos_nu)

        r = a * (1 - e * np.cos(E))
        v_x_p = -np.sqrt(mu / (a * (1 - e**2))) * np.sin(E)
        v_y_p = np.sqrt(mu / (a * (1 - e**2))) * (np.cos(E) - e)
    else:  # Hyperbolic
        a_abs = abs(a)
        M = M0_rad
        F = np.arcsinh(M / e) if e != 0 else 0.0
        tanh_F_half = np.tanh(F / 2)
        nu = 2 * np.arctan(np.sqrt((e + 1) / (e - 1)) * tanh_F_half) if np.isfinite(tanh_F_half) else 0

        cosh_F = np.cosh(F)
        if not np.isfinite(cosh_F):
            return None, None
        r = a_abs * (e * cosh_F - 1)

        denom = a_abs * (e**2 - 1)
        if denom <= 0:
            return None, None
        v_x_p = -np.sqrt(mu / denom) * np.sinh(F)
        v_y_p = np.sqrt(mu / denom) * (e * cosh_F - 1)

    # Position in perifocal frame
    r_x_p = r * np.cos(nu)
    r_y_p = r * np.sin(nu)
    r_z_p = 0.0

    # Apply three rotations to get inertial frame
    x1 = r_x_p * np.cos(arg_p_rad) - r_y_p * np.sin(arg_p_rad)
    y1 = r_x_p * np.sin(arg_p_rad) + r_y_p * np.cos(arg_p_rad)
    z1 = r_z_p
    v_x1 = v_x_p * np.cos(arg_p_rad) - v_y_p * np.sin(arg_p_rad)
    v_y1 = v_x_p * np.sin(arg_p_rad) + v_y_p * np.cos(arg_p_rad)
    v_z1 = 0.0

    x2 = x1
    y2 = y1 * np.cos(i_rad) - z1 * np.sin(i_rad)
    z2 = y1 * np.sin(i_rad) + z1 * np.cos(i_rad)
    v_x2 = v_x1
    v_y2 = v_y1 * np.cos(i_rad) - v_z1 * np.sin(i_rad)
    v_z2 = v_y1 * np.sin(i_rad) + v_z1 * np.cos(i_rad)

    x = x2 * np.cos(raan_rad) - y2 * np.sin(raan_rad)
    y = x2 * np.sin(raan_rad) + y2 * np.cos(raan_rad)
    z = z2
    v_x = v_x2 * np.cos(raan_rad) - v_y2 * np.sin(raan_rad)
    v_y = v_x2 * np.sin(raan_rad) + v_y2 * np.cos(raan_rad)
    v_z = v_z2

    r_vec = np.array([x, y, z])
    v_vec = np.array([v_x, v_y, v_z])

    return r_vec, v_vec


def propagate_orbit(elements, t_target):
    """
    Propagate orbital elements to a new time using mean motion.
    
    Algorithm:
    1. Calculate mean motion from semi-major axis
    2. Update mean anomaly based on time difference
    3. Compute position/velocity at new time
    """
    a = elements['semi_major_axis']
    e = elements['eccentricity']
    M0_rad = np.radians(elements['mean_anomaly'])
    t0 = elements['reference_time']
    mu = MU_SUN

    if e < 0 or (a > 0 and e >= 1) or (a < 0 and e <= 1):
        return None, None

    dt = (t_target - t0) * 86400

    if a > 0:
        n = np.sqrt(mu / a**3)
        M = M0_rad + n * dt
        M = M % (2 * np.pi)
        
        elements_updated = elements.copy()
        elements_updated['mean_anomaly'] = M * 180 / np.pi
        
        r_vec, v_vec = state_from_elements(elements_updated)
        return r_vec, v_vec
    else:
        return None, None


# ============================================================================
# SECTION 8B: LAMBERT SOLVER (UNIVERSAL VARIABLES METHOD)
# ============================================================================

def lambert_solver(r1_vec, r2_vec, dt, mu=MU_SUN, prograde=True, max_iter=200, tol=1e-8):
    """
    Solve Lambert's problem using Universal Variables method (Bate, Mueller, White).
    
    Given two position vectors and time of flight, compute the initial velocity.
    
    Algorithm:
    1. Compute geometric parameters (r1, r2, chord, transfer angle)
    2. Initialize universal variable χ (chi)
    3. Iterate using Newton-Raphson to solve time equation
    4. Compute Lagrange coefficients f and g
    5. Calculate initial velocity vector
    
    Args:
        r1_vec: Initial position vector (m)
        r2_vec: Final position vector (m)
        dt: Time of flight (seconds)
        mu: Gravitational parameter (m^3/s^2)
        prograde: True for prograde orbit, False for retrograde
        max_iter: Maximum iterations
        tol: Convergence tolerance
        
    Returns:
        v1_vec: Initial velocity vector (m/s), or None if failed
    """
    if dt <= 0:
        return None
        
    r1 = np.linalg.norm(r1_vec)
    r2 = np.linalg.norm(r2_vec)
    
    if r1 < 1e3 or r2 < 1e3:  # Less than 1 km is unphysical
        return None
    
    # Compute cross product to determine transfer angle
    cross = np.cross(r1_vec, r2_vec)
    cos_dnu = np.dot(r1_vec, r2_vec) / (r1 * r2)
    cos_dnu = np.clip(cos_dnu, -1.0, 1.0)
    
    # Transfer angle
    if prograde:
        # Prograde: 0 < dnu < 180 if cross[2] > 0
        if cross[2] >= 0:
            dnu = np.arccos(cos_dnu)
        else:
            dnu = 2 * np.pi - np.arccos(cos_dnu)
    else:
        # Retrograde
        if cross[2] < 0:
            dnu = np.arccos(cos_dnu)
        else:
            dnu = 2 * np.pi - np.arccos(cos_dnu)
    
    # Compute A parameter (semi-latus rectum parameter)
    A = np.sin(dnu) * np.sqrt(r1 * r2 / (1 - cos_dnu + 1e-12))
    
    if abs(A) < 1e-10:
        return None  # Degenerate case
    
    # Initial guess for chi - use parabolic orbit approximation
    # For parabolic: chi ~ sqrt(2*mu) * dt / A
    chi = 0.0
    
    # Newton-Raphson iteration on universal variable
    for iteration in range(max_iter):
        chi2 = chi * chi
        chi3 = chi2 * chi
        
        # Compute psi = chi^2 / a
        # For initial iteration, estimate using psi ~ 0
        psi = chi2 / (r1 + r2 + A + 1e-12)
        
        # Stumpff functions C(psi) and S(psi)
        if abs(psi) > 1e-6:
            sqrt_psi = np.sqrt(abs(psi))
            if psi > 0:  # Elliptical
                c2 = (1 - np.cos(sqrt_psi)) / psi
                c3 = (sqrt_psi - np.sin(sqrt_psi)) / (psi * sqrt_psi)
            else:  # Hyperbolic
                c2 = (1 - np.cosh(sqrt_psi)) / psi
                c3 = (np.sinh(sqrt_psi) - sqrt_psi) / ((-psi) * sqrt_psi)
        else:  # Near-parabolic
            c2 = 0.5 - psi/24.0 + psi*psi/720.0
            c3 = 1.0/6.0 - psi/120.0 + psi*psi/5040.0
        
        # Compute y from universal variables formulation
        y = r1 + r2 + A * (psi * c3 - 1) / np.sqrt(c2 + 1e-12)
        
        if y < 0:
            # Adjust chi to make y positive - reduce magnitude
            chi = chi * 0.5
            continue
            
        sqrt_y = np.sqrt(y)
        
        # Compute time from chi
        t_chi = (chi3 * c3 + A * sqrt_y) / np.sqrt(mu)
        
        # Check convergence
        dt_error = t_chi - dt
        
        if abs(dt_error) < tol * dt:
            # Converged - compute velocity using Lagrange coefficients
            f = 1 - y / r1
            g_dot = 1 - y / r2
            g = A * sqrt_y / np.sqrt(mu)
            
            if abs(g) < 1e-12:
                return None  # Singular
            
            v1_vec = (r2_vec - f * r1_vec) / g
            
            # Sanity check on velocity magnitude
            v1_mag = np.linalg.norm(v1_vec)
            v_circ_1 = np.sqrt(mu / r1)
            v_esc_1 = np.sqrt(2 * mu / r1)
            
            # Allow wider range for long time-of-flight transfers
            if v1_mag < 0.05 * v_circ_1 or v1_mag > 5 * v_esc_1:
                return None  # Unphysical velocity
                
            return v1_vec
        
        # Newton-Raphson update: dchi = -f/f'
        # Derivative of time with respect to chi
        if y > 1e-12:
            sqrt_mu = np.sqrt(mu)
            dt_dchi = (chi2 * c2 + A / sqrt_y * (1 - psi * c3) + A / sqrt_y) / sqrt_mu
        else:
            dt_dchi = chi2 * c2 / np.sqrt(mu)
            
        if abs(dt_dchi) < 1e-20:
            # Derivative too small - try perturbation
            if iteration < max_iter / 2:
                chi = chi + np.sign(dt_error) * 0.5
            else:
                return None  # Cannot converge
        else:
            # Standard Newton-Raphson step
            dchi = -dt_error / dt_dchi
            
            # Limit step size for stability
            max_step = max(abs(chi) * 0.5, 10.0)
            dchi = np.clip(dchi, -max_step, max_step)
            
            chi = chi + dchi
    
    # Failed to converge
    return None


# ============================================================================
# SECTION 8C: GRID SEARCH FALLBACK FOR SHORT ARC
# ============================================================================

def grid_search_fallback(u1, u2, u3, u4, R1, R2, R3, R4, t1, t2, t3, t4):
    """Grid search when Gauss fails: find optimal slant range using 4th observation residual."""
    print(f"\n    Triggering Grid Search Fallback (1D residual minimization)...")
    if DEBUG:
        print(f"      t1={t1:.1f}, t2={t2:.1f}, t3={t3:.1f}, t4={t4:.1f} (JD)")
        print(f"      dt_total={t3-t1:.2f} days, dt_24={t4-t2:.2f} days")
    
    rho_min = 2.0  # AU
    rho_max = 3.5  # AU  
    rho_step = 0.05
    
    dt_total = t3 - t1  # days
    dt_24 = t4 - t2  # days
    
    best_residual = float('inf')
    best_elements = None
    attempts = 0
    successes = 0
    
    for rho_guess_au in np.arange(rho_min, rho_max + rho_step/2, rho_step):
        rho_guess = rho_guess_au * AU  # Convert to meters
        attempts += 1
        
        try:
            # Heliocentric positions (meters)
            r1 = R1 + rho_guess * u1
            r2 = R2 + rho_guess * u2
            r3 = R3 + rho_guess * u3
            
            # Velocity (m/s) - Herrick-Gibbs formula
            v2 = (r3 - r1) / (dt_total * 86400)
            
            # Sanity check on velocity
            v_mag = np.linalg.norm(v2)
            r2_mag = np.linalg.norm(r2)
            
            if v_mag < 1 or v_mag > 100000:  # < 1 m/s or > 100 km/s is unphysical
                if DEBUG and rho_guess_au < 2.2:
                    print(f"      rho={rho_guess_au:.2f} AU: v_mag={v_mag:.1f} m/s (unphysical)")
                continue
            
            # Orbital elements
            elements = compute_orbital_elements(r2, v2, t2)
            if not elements:
                if DEBUG and rho_guess_au < 2.2:
                    print(f"      rho={rho_guess_au:.2f} AU: elements=None")
                continue
                
            if elements['eccentricity'] >= 1.0:
                if DEBUG and rho_guess_au < 2.2:
                    a_au = elements['semi_major_axis'] / AU
                    print(f"      rho={rho_guess_au:.2f} AU: v={v_mag/1000:.2f} km/s, r={r2_mag/AU:.2f} AU, e={elements['eccentricity']:.3f}, a={a_au:.2f} AU")
                continue
            
            successes += 1
            
            # Propagate and compare 4th obs
            r4_pred = r2 + v2 * (dt_24 * 86400)
            los = r4_pred - R4
            los_norm = np.linalg.norm(los)
            if los_norm < 1e9:
                if DEBUG and rho_guess_au < 2.2:
                    print(f"      rho={rho_guess_au:.2f} AU: los_norm={los_norm:.2e} too small")
                continue
            
            dir_pred = los / los_norm
            cos_ang = np.clip(np.dot(dir_pred, u4), -1, 1)
            residual = np.arccos(cos_ang)
            
            if DEBUG and successes <= 3:
                print(f"      rho={rho_guess_au:.2f} AU: residual={np.degrees(residual):.2f}°, a={elements['semi_major_axis']/AU:.3f} AU")
            
            if residual < best_residual:
                best_residual = residual
                best_elements = elements
                if DEBUG:
                    print(f"        -> NEW BEST at rho={rho_guess_au:.2f} AU")
        
        except Exception as e:
            if DEBUG and rho_guess_au < 2.2:
                print(f"      rho={rho_guess_au:.2f} AU: Exception: {type(e).__name__}: {str(e)[:50]}")
            continue
    
    if best_elements:
        print(f"    Grid search CONVERGED: {successes}/{attempts} candidates valid, angular residual = {np.degrees(best_residual):.4f}°")
        return best_elements
    
    if DEBUG:
        print(f"    Grid search failed: only {successes}/{attempts} candidates produced valid elements")
    return None


# ============================================================================
# SECTION 9: TRIPLE PROCESSING
# ============================================================================

def process_all_triples(positions):
    """
    Process optimal triple selection using first, middle, and last observations.
    
    Optimization Strategy:
    1. Sort observations by time (already sorted in input)
    2. If 4+ observations: select first 3 in time order to allow validation with remaining observations
    3. If <4 observations: select first, middle, last to maximize baseline
    4. Apply Gauss method to this single optimal triple
    5. If Gauss fails AND 4+ observations available: trigger grid search fallback
    6. Grid search uses unused observation(s) to optimize slant range
    7. Check physical validity (eccentricity < 1)
    """
    print(f"\nOptimal triple selection from {len(positions)} positions...")
    
    # Select optimal triple
    if len(positions) >= 4:
        # Use first three for better backward compatibility with grid search
        i = 0
        j = 1
        k = 2
        print(f"Selected triple indices: {i}, {j}, {k} (first three observations, leaving later ones for validation)")
    else:
        # Use first, middle, last for short arcs
        i = 0
        j = len(positions) // 2
        k = len(positions) - 1
        print(f"Selected triple indices: {i}, {j}, {k} (first, middle, last)")
    
    print(f"Maximizing time baseline to reduce near-coplanarity")

    results = []
    pos1, pos2, pos3 = positions[i], positions[j], positions[k]

    # Try standard Gauss method first
    try:
        orbit_elements = gauss_method(
            pos1['direction'], pos2['direction'], pos3['direction'],
            pos1['observer_pos'], pos2['observer_pos'], pos3['observer_pos'],
            pos1['time'], pos2['time'], pos3['time']
        )

        if orbit_elements:
            eccentricity = orbit_elements.get('eccentricity', 1.0)
            if eccentricity >= 0.99 or np.isnan(eccentricity):
                print(f"  Triple {i},{j},{k}: Rejected orbit with e={eccentricity:.3f}")
            else:
                result = {
                    'triple': (i, j, k),
                    'dates': (pos1['date'], pos2['date'], pos3['date']),
                    'elements': orbit_elements,
                    'positions': (pos1, pos2, pos3)
                }
                print(f"  Triple {i},{j},{k}: Solution found - a = {orbit_elements['semi_major_axis']/AU:.3f} AU, e={eccentricity:.3f}")
                return [result]
        else:
            print(f"  Gauss method returned None for triple {i},{j},{k}")

    except Exception as e:
        print(f"  Triple {i},{j},{k}: Gauss failed with exception: {e}")

    # If Gauss failed, try grid search if 4+ observations available
    if len(positions) >= 4:
        print(f"\n  Attempting Grid Search Fallback with {len(positions)} observations...")
        
        # Select 4th observation (not in triple) - find any observation after position 3
        used_indices = {i, j, k}
        unused_indices = sorted([idx for idx in range(len(positions)) if idx not in used_indices])
        
        # Prefer observations after t3 for forward propagation
        forward_unused = [idx for idx in unused_indices if positions[idx]['time'] > pos3['time']]
        
        if forward_unused:
            obs4_idx = forward_unused[0]
            pos4 = positions[obs4_idx]
        elif unused_indices:
            # Fallback: use any unused (even if backward)
            obs4_idx = max(unused_indices)
            pos4 = positions[obs4_idx]
        else:
            print(f"  No unused observations available")
            print(f"No valid orbit solutions found (Gauss and Grid Search both failed).")
            return []
        
        print(f"  Using observation {obs4_idx} (time={pos4['time']:.1f}) for residual minimization...")
        
        try:
            orbit_elements = grid_search_fallback(
                pos1['direction'], pos2['direction'], pos3['direction'], pos4['direction'],
                pos1['observer_pos'], pos2['observer_pos'], pos3['observer_pos'], pos4['observer_pos'],
                pos1['time'], pos2['time'], pos3['time'], pos4['time']
            )
            
            if orbit_elements:
                eccentricity = orbit_elements.get('eccentricity', 1.0)
                if eccentricity >= 0.99 or np.isnan(eccentricity):
                    print(f"  Grid search rejected orbit with e={eccentricity:.3f}")
                else:
                    result = {
                        'triple': (i, j, k, obs4_idx),
                        'dates': (pos1['date'], pos2['date'], pos3['date'], pos4['date']),
                        'elements': orbit_elements,
                        'positions': (pos1, pos2, pos3, pos4),
                        'method': 'grid_search'
                    }
                    print(f"  Grid search succeeded: a = {orbit_elements['semi_major_axis']/AU:.3f} AU, e={eccentricity:.3f}")
                    return [result]
            else:
                print(f"  Grid search returned None")
        
        except Exception as e:
            print(f"  Grid search failed with exception: {e}")

    print(f"No valid orbit solutions found (Gauss and Grid Search both failed).")
    return []


# ============================================================================
# SECTION 10: MAIN ENTRY POINT
# ============================================================================

def run_initial_orbit_determination(asteroid_positions=None):
    """
    Main function to perform initial orbit determination using Gauss's method.
    
    Pipeline:
    1. Validate input data (need at least 3 observations)
    2. Convert RA/Dec to inertial position vectors
    3. Process all possible observation triples
    4. Display and return final orbital elements
    """
    print("\n" + "="*70)
    print("PROBLEM 2: INITIAL ORBIT DETERMINATION (GAUSS METHOD)")
    print("="*70)

    if asteroid_positions is None or len(asteroid_positions) < 3:
        print("Insufficient asteroid position data for orbit determination.")
        print("Need at least 3 position measurements.")
        return None, None

    print(f"Processing {len(asteroid_positions)} asteroid position measurements...")

    # Convert RA/Dec to inertial coordinates
    inertial_positions = compute_inertial_positions(asteroid_positions)

    if len(inertial_positions) < 3:
        print("Failed to compute sufficient inertial positions.")
        return None, None

    # Process all triples using Gauss method
    results = process_all_triples(inertial_positions)

    if not results:
        print("No valid orbit solutions found.")
        return None, inertial_positions

    # Use first valid result
    final_orbit = results[0]['elements']

    # Display results
    display_final_orbit(final_orbit)

    print("="*70)
    return final_orbit, inertial_positions


def display_final_orbit(orbit):
    """Display orbital elements in formatted output."""
    if not orbit:
        print("No valid orbit solution available.")
        return

    print("\nFINAL ORBITAL ELEMENTS")
    print("-" * 50)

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

    print("\nNOTE: These elements are from angles-only observations.")
    print("Accuracy limited without range measurements.")
    print("="*70)


if __name__ == "__main__":
    asteroid_positions = {
        'obs1': {'ra_deg': 12.5, 'dec_deg': 45.2, 'jd': 2451545.0},
        'obs2': {'ra_deg': 12.6, 'dec_deg': 45.1, 'jd': 2451550.0},
        'obs3': {'ra_deg': 12.7, 'dec_deg': 45.0, 'jd': 2451555.0}
    }
    orbit, positions = run_initial_orbit_determination(asteroid_positions)
