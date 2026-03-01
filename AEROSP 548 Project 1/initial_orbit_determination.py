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
    """Convert vector from ecliptic to equatorial frame (inverse of equatorial->ecliptic)."""
    epsilon = np.radians(23.439281)
    # Transpose of the equatorial-to-ecliptic matrix (rotation by -epsilon about x-axis)
    R_ecl_to_eq = np.array([[1, 0, 0],
                            [0, np.cos(epsilon), -np.sin(epsilon)],
                            [0, np.sin(epsilon), np.cos(epsilon)]])
    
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
    
    # Lagrange coefficient ratios (zeroth order)
    c1 = tau3 / tau   # positive
    c3 = -tau1 / tau  # positive (tau1 < 0)

    # Polynomial coefficients from Gauss theory
    A = (1.0 / D0) * (c1 * D12 + c3 * D32 - D22)
    B = (1.0 / (6.0 * D0)) * (c1 * D12 * (tau**2 - tau3**2) +
                                c3 * D32 * (tau**2 - tau1**2))
    # E must NOT include the 1/D0 factor; it is simply 2*(R2 . u2)
    E = 2.0 * np.dot(R2_au, u2)
    R2_sq = np.dot(R2_au, R2_au)
    
    # 8th-order polynomial: coefficients for rho2
    # mu = k^2 in Gaussian units (AU^3/day^2)
    mu = 0.01720209895 ** 2
    a_coef = -(A**2 + A*E + R2_sq)
    b_coef = -mu * B * (2.0*A + E)
    c_coef = -mu**2 * B**2
    
    if DEBUG:
        print(f"    Gauss polynomial: A={A:.6f}, B={B:.6f}, E={E:.6f}")
    
    # Form and solve polynomial
    poly_coeffs = np.array([1.0, 0.0, a_coef, 0.0, 0.0, b_coef, 0.0, 0.0, c_coef])
    roots = np.roots(poly_coeffs)
    
    # Filter for real, positive roots within the Main Belt heliocentric range.
    # The problem specification calls for 2.0–3.5 AU; this rejects spurious roots
    # at small distances (inner planets) and very large distances (outer solar system).
    real_roots = []
    for root in roots:
        if abs(root.imag) < 1e-5:
            r_val = root.real
            if 2.0 < r_val < 3.5:   # Main Belt bounds (2.0–3.5 AU)
                real_roots.append(r_val)
    
    real_roots = sorted(set(np.round(real_roots, 8)))
    
    if not real_roots:
        print(f"    No valid real roots in solution space")
        return None
    
    # Evaluate each root candidate
    valid_solutions = []
    
    for r2_candidate in real_roots:
        # Compute slant ranges from the corrected D-matrix formulas
        rho1 = (D21 - c1 * D11 - c3 * D31) / (c1 * D0)
        rho2 = A + mu * B / r2_candidate**3
        rho3 = (D23 - c1 * D13 - c3 * D33) / (c3 * D0)
        
        # Check physical validity
        if rho1 <= 0 or rho2 <= 0 or rho3 <= 0:
            continue
        
        # Compute position vectors
        r1_vec = R1_au + rho1 * u1
        r2_vec = R2_au + rho2 * u2
        r3_vec = R3_au + rho3 * u3

        # Velocity at middle observation via Herrick-Gibbs method.
        # This finite-difference formula includes curvature corrections and is
        # vastly superior to the simple (r3-r1)/dt for closely-spaced observations.
        # Reference: Bate, Mueller, White, "Fundamentals of Astrodynamics" §5.8
        r1_norm = np.linalg.norm(r1_vec)
        r2_norm = np.linalg.norm(r2_vec)
        r3_norm = np.linalg.norm(r3_vec)
        if r1_norm < 1e-8 or r2_norm < 1e-8 or r3_norm < 1e-8:
            continue

        dt12 = t2 - t1  # days
        dt23 = t3 - t2  # days
        dt13 = t3 - t1  # days
        if abs(dt12) < 1e-8 or abs(dt23) < 1e-8 or abs(dt13) < 1e-8:
            continue

        # mu in AU^3/day^2 (Gaussian units)
        mu_hg = k * k
        v2_vec = ((-dt23 * (1.0/(dt12*dt13) + mu_hg/(12.0*r1_norm**3))) * r1_vec
                + ((dt23 - dt12) * (1.0/(dt12*dt23) + mu_hg/(12.0*r2_norm**3))) * r2_vec
                + (dt12 * (1.0/(dt23*dt13) + mu_hg/(12.0*r3_norm**3))) * r3_vec)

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
        raan = np.arctan2(n[1], n[0]) * 180 / np.pi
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
        arg_peri = np.arctan2(np.dot(e_vec, np.cross(h, n)) / (h_mag * n_mag), np.dot(n, e_vec) / n_mag)
        arg_peri = arg_peri * 180 / np.pi
        arg_peri = arg_peri % 360
    else:
        arg_peri = 0

    # True anomaly
    if e > 1e-10:
        true_anom = np.arctan2(np.dot(r, np.cross(h, e_vec)) / (h_mag * e * r_mag), np.dot(r, e_vec) / (e * r_mag))
        true_anom = true_anom * 180 / np.pi
        true_anom = true_anom % 360
    else:
        # For nearly-circular orbits the eccentricity vector (and therefore periapsis)
        # is undefined.  Use the argument of latitude (ω+ν measured from ascending node)
        # so that state_from_elements reproduces the correct initial position.
        if n_mag > 1e-10:
            n_hat = n / n_mag
            hn = np.cross(h, n_hat)
            hn_mag = np.linalg.norm(hn)
            if hn_mag > 1e-10:
                hn_hat = hn / hn_mag
                r_n  = np.dot(r, n_hat)   # projection along ascending node
                r_hn = np.dot(r, hn_hat)  # in-plane perpendicular to node
                true_anom = np.arctan2(r_hn, r_n) * 180 / np.pi
                true_anom = true_anom % 360
            else:
                true_anom = 0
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

    # Allow both elliptical and hyperbolic
    if e < 0:
        return None, None

    if a > 0:  # Elliptical
        E = solve_kepler_equation(M0_rad, e)

        sin_nu = np.sqrt(1 - e**2) * np.sin(E) / (1 - e * np.cos(E))
        cos_nu = (np.cos(E) - e) / (1 - e * np.cos(E))
        nu = np.arctan2(sin_nu, cos_nu)

        r = a * (1 - e * np.cos(E))
        denom_E = 1 - e * np.cos(E)
        v_x_p = -np.sqrt(mu / a) * np.sin(E) / denom_E
        v_y_p = np.sqrt(mu / a) * np.sqrt(1 - e**2) * np.cos(E) / denom_E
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
    Supports both elliptical (e < 1) and hyperbolic (e > 1) orbits.
    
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

    # Allow hyperbolic orbits (a < 0, e > 1) for residual validation
    if e < 0:
        return None, None

    dt = (t_target - t0) * 86400

    if a > 0:
        # Elliptical orbit
        n = np.sqrt(mu / a**3)
        M = M0_rad + n * dt
        M = M % (2 * np.pi)
        
        elements_updated = elements.copy()
        elements_updated['mean_anomaly'] = M * 180 / np.pi
        
        r_vec, v_vec = state_from_elements(elements_updated)
        return r_vec, v_vec
    elif a < 0 and e > 1:
        # Hyperbolic orbit - use hyperbolic mean motion
        n = np.sqrt(-mu / a**3)
        # For hyperbolic orbits, use hyperbolic anomaly
        D = M0_rad + n * dt
        
        elements_updated = elements.copy()
        elements_updated['mean_anomaly'] = D * 180 / np.pi
        
        # Try to compute state - may fail for hyperbolic
        try:
            r_vec, v_vec = state_from_elements(elements_updated)
            return r_vec, v_vec
        except:
            return None, None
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
    
    # Initial guess for chi using circular-orbit eccentric anomaly estimate.
    # For a transfer arc where r1 ≈ r2 ≈ r_mean, the eccentric anomaly change
    # ΔE ≈ n_mean * dt and chi = sqrt(a) * ΔE  →  chi_init = sqrt(r_mean) * n_mean * dt.
    # This gives chi ~ 3e4 m^{1/2} for main-belt asteroids, avoiding the y<0 trap
    # that occurs when starting from chi=0 for short-arc (small dnu) problems.
    r_mean = (r1 + r2) / 2.0
    n_est = np.sqrt(mu / r_mean**3)       # estimated mean motion
    chi = np.sqrt(r_mean) * n_est * dt    # chi_init = sqrt(a_est) * ΔE_est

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
        # Derivative of time with respect to chi (correct dimensionally-consistent formula):
        # t = (chi³·c3 + A·√y) / √μ
        # dt/dchi = [3·chi²·c3 + A·(dy/dchi)/(2·√y)] / √μ
        # dy/dchi = A · (2chi/(r1+r2+A)) · c3/√c2   (for the dominant near-parabolic term)
        if y > 1e-12:
            sqrt_mu = np.sqrt(mu)
            dpsi_dchi = 2.0 * chi / (r1 + r2 + A + 1e-12)
            dy_dchi = A * dpsi_dchi * c3 / np.sqrt(c2 + 1e-12)
            dt_dchi = (3.0 * chi2 * c3 + A * dy_dchi / (2.0 * sqrt_y)) / sqrt_mu
        else:
            dt_dchi = 3.0 * chi2 * c3 / np.sqrt(mu)
            
        if abs(dt_dchi) < 1e-20:
            # Derivative too small - try perturbation scaled to current chi
            if iteration < max_iter / 2:
                step = max(abs(chi) * 0.1, 1.0)
                chi = chi - np.sign(dt_error) * step
            else:
                return None  # Cannot converge
        else:
            # Standard Newton-Raphson step
            dchi = -dt_error / dt_dchi
            
            # Limit step size for stability
            max_step = max(abs(chi) * 0.3, 10.0)
            dchi = np.clip(dchi, -max_step, max_step)
            
            chi = chi + dchi
    
    # Failed to converge
    return None


# ============================================================================
# SECTION 8C: GAUSS F-G SERIES METHOD (5TH ORDER)
# ============================================================================

def gauss_fg_series_iod(positions):
    """
    Full Gauss Angles-Only Iteration using 5th order f and g series.
    
    Solves for all three slant ranges (ρ₁, ρ₂, ρ₃) simultaneously using:
    - The Lagrange scalar equation: c₁r₁ - r₂ + c₃r₃ = 0
    - Canonical time units: τ = √μ(t - t₂)
    - 5th order Taylor expansion of f and g series
    
    Algorithm:
    1. Convert time intervals to canonical units: τ = √μ(t - t₂) with μ in AU³/day²
    2. Grid search: for each ρ₂ ∈ [2.4, 3.2] AU
    3. For each ρ₂, iterate (up to 10 times):
       a) Compute r₂ = R₂ + ρ₂u₂
       b) Calculate u = μ/r₂³, z = (r₂·v₂)/r₂², q = v₂²/r₂² - u
       c) Compute f and g series (5th order) for τ₁ and τ₃
       d) Solve Lagrange equation: ρ₁L₁ - ρ₂L₂ + ρ₃L₃ = Earth offset
          via linear system to find ρ₁, ρ₃
       e) Compute r₁ = R₁ + ρ₁u₁, r₃ = R₃ + ρ₃u₃
       f) Update velocity: v₂ = (r₃ - f₃r₂) / g₃
       g) Check convergence
    4. Validate: reject if e > 1 (hyperbolic)
    5. Compute residual against all 4 observations
    6. Select best ρ₂ with minimum residual
    
    Reference: Fundamentals of Astrodynamics (Bate, Mueller, White)
    """
    if len(positions) < 3:
        print("  Gauss angles-only iteration requires 3+ observations")
        return None
    
    print(f"\n  === FULL GAUSS ANGLES-ONLY ITERATION (5TH ORDER) ===")
    print(f"  Solving for all three slant ranges (ρ₁, ρ₂, ρ₃) simultaneously")
    print(f"  Using Lagrange scalar equation and f,g series")
    
    # Use observations 0 (early), 1 (middle), 2 (late)
    obs1 = positions[0]  # Early
    obs2 = positions[1]  # Middle (reference)
    obs3 = positions[2]  # Late
    
    R1 = obs1['observer_pos']
    R2 = obs2['observer_pos']
    R3 = obs3['observer_pos']
    
    u1 = obs1['direction']
    u2 = obs2['direction']
    u3 = obs3['direction']
    
    t1 = obs1['time']  # Julian Date (days)
    t2 = obs2['time']  # Julian Date (days) - REFERENCE
    t3 = obs3['time']  # Julian Date (days)
    
    # Time intervals in SECONDS (consistent with SI units used for r and v)
    tau1_si = (t1 - t2) * 86400.0  # Seconds (negative - backward in time)
    tau3_si = (t3 - t2) * 86400.0  # Seconds (positive - forward in time)
    
    print(f"  Observations: 3 positions from {len(positions)} total")
    print(f"  Time intervals: τ₁={tau1_si/86400:.3f} days, τ₃={tau3_si/86400:.3f} days")
    print(f"  Grid: ρ_2 ∈ [1.5, 4.0] AU, step=0.025 AU")
    
    # Grid parameters covering the full main asteroid belt
    rho2_min = 1.5
    rho2_max = 4.0
    rho2_step = 0.025
    
    best_orbit = None
    best_residual = float('inf')
    total_attempts = 0
    hyperbolic_rejected = 0
    convergence_failures = 0
    
    rho2_range = np.arange(rho2_min, rho2_max + rho2_step/2, rho2_step)
    total_combinations = len(rho2_range)
    
    print(f"  Testing {total_combinations} candidates with 10-iteration refinement...")
    
    sample_count = 0
    
    for rho2_au in rho2_range:
        rho2 = rho2_au * AU  # Convert to meters
        total_attempts += 1
        
        # Debug output for first few candidates
        if total_attempts <= 3:
            print(f"    Candidate {total_attempts}: ρ_2 = {rho2_au:.3f} AU", end="")
        
        # STEP 1: Initialize position r_2
        r2_vec = R2 + rho2 * u2
        r2_mag = np.linalg.norm(r2_vec)

        # STEP 2: Initialize velocity for circular prograde orbit in the ECLIPTIC plane.
        # Rotating to ecliptic gives a better initial inclination for low-i asteroids
        # (equatorial cross-product would give i≈23.4° in ecliptic instead of ≈0°).
        v2_mag = np.sqrt(MU_SUN / r2_mag)
        r2_ecl, _ = rotate_equatorial_to_ecliptic(r2_vec, np.zeros(3))
        ecl_z = np.array([0.0, 0.0, 1.0])
        v2_ecl_dir = np.cross(ecl_z, r2_ecl)
        v2_ecl_dir_mag = np.linalg.norm(v2_ecl_dir)
        if v2_ecl_dir_mag > 1e-10:
            v2_ecl_dir = v2_ecl_dir / v2_ecl_dir_mag
        else:
            v2_ecl_dir = np.array([0.0, 1.0, 0.0])
        v2_vec = rotate_ecliptic_to_equatorial(v2_mag * v2_ecl_dir)

        # Escape velocity at r2 – used to reject unphysical velocity updates
        v2_escape = np.sqrt(2.0 * MU_SUN / r2_mag)

        # STEP 3: For each rho2, solve for rho1 and rho3 using the Lagrange equation
        # We use the constraints from the f,g series relationships
        for iteration in range(10):
            # Position at middle observation
            r2_vec = R2 + rho2 * u2
            r2_mag = np.linalg.norm(r2_vec)
            
            # Calculate f,g series coefficients (all in SI: r in m, v in m/s, t in s)
            u = MU_SUN / (r2_mag ** 3)  # 1/s²
            z = np.dot(r2_vec, v2_vec) / (r2_mag ** 2)  # 1/s
            q = np.dot(v2_vec, v2_vec) / (r2_mag ** 2) - u  # 1/s²
            
            tau1_2 = tau1_si * tau1_si
            tau1_3 = tau1_2 * tau1_si
            tau1_4 = tau1_3 * tau1_si
            tau1_5 = tau1_4 * tau1_si
            
            f1 = 1.0 - 0.5*u*tau1_2 + 0.5*u*z*tau1_3 + \
                 (1.0/24.0)*u*(u - 15.0*z*z + 3.0*q)*tau1_4
            
            g1 = tau1_si - (1.0/6.0)*u*tau1_3 + 0.25*u*z*tau1_4 + \
                 (1.0/120.0)*u*(u - 45.0*z*z + 9.0*q)*tau1_5
            
            tau3_2 = tau3_si * tau3_si
            tau3_3 = tau3_2 * tau3_si
            tau3_4 = tau3_3 * tau3_si
            tau3_5 = tau3_4 * tau3_si
            
            f3 = 1.0 - 0.5*u*tau3_2 + 0.5*u*z*tau3_3 + \
                 (1.0/24.0)*u*(u - 15.0*z*z + 3.0*q)*tau3_4
            
            g3 = tau3_si - (1.0/6.0)*u*tau3_3 + 0.25*u*z*tau3_4 + \
                 (1.0/120.0)*u*(u - 45.0*z*z + 9.0*q)*tau3_5
            
            # Lagrange coefficients
            denom = f1*g3 - f3*g1
            if abs(denom) < 1e-12:
                break
            
            c1 = g3 / denom
            c3 = -g1 / denom
            
            # Solve linear system for ρ₁ and ρ₃
            # From: r₂ = c₁r₁ + c₃r₃
            # Substituting: R₂ + ρ₂u₂ = c₁(R₁ + ρ₁u₁) + c₃(R₃ + ρ₃u₃)
            # Rearranging: c₁ρ₁u₁ - ρ₂u₂ + c₃ρ₃u₃ = R₂ - c₁R₁ - c₃R₃
            
            RHS = R2 + rho2*u2 - c1*R1 - c3*R3
            A = np.column_stack([c1*u1, c3*u3])
            
            try:
                rho_1_3, residuals = np.linalg.lstsq(A, RHS, rcond=None)[:2]
                rho1 = rho_1_3[0]
                rho3 = rho_1_3[1]
            except:
                break
            
            # Ensure positive and physically plausible slant ranges.
            # Near-coplanar observations make the lstsq ill-conditioned; a rho
            # outside [0, 10 AU] signals divergence – stop iterating.
            if rho1 < 0 or rho3 < 0 or rho1 > 10*AU or rho3 > 10*AU:
                if total_attempts <= 2 and iteration == 0:
                    print(f"\n      Iteration {iteration}: ρ₁={rho1/AU:.3f} AU, ρ₃={rho3/AU:.3f} AU (out of range - breaking)")
                break
            
            # Compute updated positions
            r1_vec = R1 + rho1 * u1
            r3_vec = R3 + rho3 * u3
            
            # Update velocity using two-point formula
            if abs(g3) > 1e-12:
                v2_vec_new = (r3_vec - f3 * r2_vec) / g3
            else:
                break

            # Only accept the updated velocity if it is sub-escape (physically bound).
            # When observations are nearly coplanar the lstsq can give very large
            # rho values that push the velocity well above escape speed.
            if np.linalg.norm(v2_vec_new) < v2_escape:
                dv = np.linalg.norm(v2_vec_new - v2_vec)
                v2_vec = v2_vec_new
                if dv < 1e-3 or iteration == 9:
                    break
            else:
                break  # Don't update – keep current (physical) velocity
        
        # STEP 4: Compute orbital elements
        elements = compute_orbital_elements(r2_vec, v2_vec, t2)
        
        if not elements:
            convergence_failures += 1
            if total_attempts <= 3:
                print(f" → element computation failed")
            continue
        
        a_au = elements['semi_major_axis'] / AU
        e = elements['eccentricity']
        i_deg = elements['inclination']
        
        # Debug: Show eccentricity for first few
        if total_attempts <= 3:
            print(f" → e={e:.4f}, a={a_au:.3f} AU", end="")
        
        # VALIDATION: Reject hyperbolic orbits immediately
        if e > 1.0:
            hyperbolic_rejected += 1
            if total_attempts <= 3:
                print(f" (hyperbolic - rejected)")
            continue
        
        if total_attempts <= 3:
            print(f" ✓ VALID ELLIPSE")
        
        # Show sample candidates
        if sample_count < 5:
            print(f"    Sample: ρ_2={rho2_au:.3f} AU → e={e:.4f}, a={a_au:.3f} AU, i={i_deg:.1f}°")
            sample_count += 1
        
        # STEP 5: Compute residuals
        total_residual = 0.0
        valid = True
        
        obs4 = positions[3] if len(positions) >= 4 else None
        t4 = obs4['time'] if obs4 is not None else None
        
        validation_list = [(obs1, t1), (obs2, t2), (obs3, t3)]
        if obs4 is not None:
            validation_list.append((obs4, t4))
        
        for obs, t_obs in validation_list:
            r_pred, v_pred = propagate_orbit(elements, t_obs)
            
            if r_pred is None:
                valid = False
                break
            
            r_pred_eq = rotate_ecliptic_to_equatorial(r_pred)
            dir_pred = r_pred_eq - obs['observer_pos']
            dir_pred = dir_pred / np.linalg.norm(dir_pred)
            
            cos_ang = np.clip(np.dot(dir_pred, obs['direction']), -1, 1)
            residual_rad = np.arccos(cos_ang)
            total_residual += residual_rad
        
        if not valid:
            convergence_failures += 1
            continue
        
        # STEP 6: Select best solution
        if total_residual < best_residual:
            best_residual = total_residual
            best_orbit = elements
            
            print(f"    ✓ NEW BEST: ρ_2={rho2_au:.3f} AU: "
                  f"a={a_au:.3f} AU, e={e:.4f}, i={i_deg:.1f}°, "
                  f"residual={np.degrees(total_residual):.4f}°")
    
    # Report results
    print(f"\n  Full Gauss angles-only iteration complete:")
    print(f"    Total attempts: {total_attempts}")
    print(f"    Hyperbolic orbits rejected: {hyperbolic_rejected}")
    print(f"    Convergence failures: {convergence_failures}")
    
    if best_orbit:
        print(f"    ✓ BEST ORBIT: residual={np.degrees(best_residual):.4f}°")
        print(f"      a={best_orbit['semi_major_axis']/AU:.4f} AU")
        print(f"      e={best_orbit['eccentricity']:.6f}")
        print(f"      i={best_orbit['inclination']:.2f}°")
        return best_orbit
    else:
        print(f"    ✗ No valid elliptical orbits found")
        return None


def grid_search_fallback(u1, u2, u3, u4, R1, R2, R3, R4, t1, t2, t3, t4):
    """Legacy wrapper - redirects to new Gauss f-g series method."""
    # Reconstruct positions list for new function
    positions = [
        {'observer_pos': R1, 'direction': u1, 'time': t1},
        {'observer_pos': R2, 'direction': u2, 'time': t2},
        {'observer_pos': R3, 'direction': u3, 'time': t3},
        {'observer_pos': R4, 'direction': u4, 'time': t4}
    ]
    return gauss_fg_series_iod(positions)


# ============================================================================
# SECTION 9: TRIPLE PROCESSING
# ============================================================================
# ============================================================================

def score_orbit_plausibility(elements):
    """
    Score how plausible an orbit is for a main-belt asteroid (0=bad, 100=excellent).
    Main belt typical ranges: a=2.0-3.5 AU, e=0.0-0.3, i=0-30°
    """
    a_au = elements['semi_major_axis'] / AU
    e = elements['eccentricity']
    i_deg = elements['inclination']
    
    score = 100.0
    
    # Semi-major axis penalty (main belt spans 2.0-3.5 AU, center ~2.7 AU)
    if 2.0 <= a_au <= 3.5:
        score -= abs(a_au - 2.7) * 5  # Mild preference for main belt center
    else:
        score -= 100  # Out of main belt
    
    # Eccentricity penalty (prefer circular to moderate, but tolerate short-arc errors)
    if e < 0.15:
        score -= e * 30  # Slight preference for circular
    elif e < 0.3:
        score -= (e - 0.15) * 100  # Moderate penalty for typical main belt
    elif e < 0.5:
        score -= (e - 0.3) * 300  # Heavy penalty for high eccentricity (short-arc artifact)
    else:
        score -= 100  # Highly eccentric very unlikely
    
    # Inclination penalty (prefer low inclination)
    if i_deg < 30:
        score -= i_deg * 0.5  # Mild penalty
    else:
        score -= (i_deg - 30) * 3  # Heavy penalty for high i
    
    return max(0, score)


def process_all_triples(positions):
    """
    Try multiple observation triples and select the most physically plausible orbit.
    
    Strategy:
    1. Try ALL reasonable triples (with sufficient time baseline)
    2. For each, try Gauss method first, then grid search if available
    3. Score each valid solution by main-belt plausibility
    4. Return the best-scoring solution
    """
    print(f"\nTrying multiple observation triples from {len(positions)} positions...")
    
    all_candidates = []
    
    # Generate candidate triples - PRIORITIZE MAXIMUM SPACING to reduce coplanarity
    n = len(positions)
    candidate_triples = []
    
    if n >= 5:
        # PRIORITY 0 (highest): 1st, 3rd, 5th observations maximise the temporal
        # baseline and minimise the near-coplanarity that plagues short arcs.
        candidate_triples.extend([
            (0, 2, 4),   # 1st, 3rd, 5th – maximum baseline for 5+ observations
            (0, 1, 4),
            (1, 2, 4),
        ])
    if n >= 4:
        # PRIORITY 1: Maximum-spaced triples (best for Gauss - reduces coplanarity)
        candidate_triples.extend([
            (0, 2, 3),       # Skip one observation for wider baseline
            (0, 1, 3),       # Skip middle observation
        ])
        # PRIORITY 2: Closer triples as fallback
        candidate_triples.extend([
            (0, 1, 2),       # First three (most coplanar for short arc)
            (1, 2, 3),       # Later observations
        ])
        if n >= 6:
            candidate_triples.append((0, 2, 5))  # Full span
    else:
        # Only one choice for 3 observations
        candidate_triples = [(0, 1, 2)] if n == 3 else [(0, n//2, n-1)]
    
    # Remove duplicates
    candidate_triples = list(set(candidate_triples))
    
    print(f"Testing {len(candidate_triples)} triple combinations...")

    for i, j, k in candidate_triples:
        if i >= n or j >= n or k >= n:
            continue
            
        pos1, pos2, pos3 = positions[i], positions[j], positions[k]
        
        # Check time baseline - need sufficient separation
        dt_total = pos3['time'] - pos1['time']
        if dt_total < 0.5:  # Less than 0.5 days
            if DEBUG:
                print(f"  Triple ({i},{j},{k}): Skipped - baseline too short ({dt_total:.2f} days)")
            continue

        # Try standard Gauss method first
        Gauss_elements = None
        try:
            Gauss_elements = gauss_method(
                pos1['direction'], pos2['direction'], pos3['direction'],
                pos1['observer_pos'], pos2['observer_pos'], pos3['observer_pos'],
                pos1['time'], pos2['time'], pos3['time']
            )

            if Gauss_elements:
                score = score_orbit_plausibility(Gauss_elements)
                all_candidates.append({
                    'triple': (i, j, k),
                    'elements': Gauss_elements,
                    'method': 'gauss',
                    'score': score
                })
                if DEBUG:
                    print(f"  Triple ({i},{j},{k}): Gauss successful, score={score:.1f}")

        except Exception as e:
            if DEBUG:
                print(f"  Triple ({i},{j},{k}): Gauss failed - {type(e).__name__}")

        # PRIMARY FALLBACK: Try Gauss f-g series if Gauss method failed or gave an
        # implausible result (score < 10, e.g. orbit outside the main asteroid belt)
        if (Gauss_elements is None or score < 10) and n >= 3:
            print(f"  Triple ({i},{j},{k}): Attempting Gauss f-g series method...")
            try:
                FG_elements = gauss_fg_series_iod(positions)
                if FG_elements:
                    score = score_orbit_plausibility(FG_elements)
                    all_candidates.append({
                        'triple': (i, j, k, 'all_obs'),
                        'elements': FG_elements,
                        'method': 'gauss_fg_series',
                        'score': score
                    })
                    # Only try f-g series once, then break to avoid redundancy
                    break
            except Exception as e:
                print(f"    Gauss f-g series failed: {type(e).__name__}: {str(e)[:100]}")
    
    # Select best candidate based on plausibility score
    if not all_candidates:
        print(f"\nNo valid orbit solutions found from any triple.")
        return []
    
    all_candidates.sort(key=lambda x: x['score'], reverse=True)
    best = all_candidates[0]
    
    print(f"\n✓ BEST SOLUTION: Triple {best['triple']} via {best['method']}")
    print(f"  Score: {best['score']:.1f}/100")
    print(f"  a = {best['elements']['semi_major_axis']/AU:.3f} AU")
    print(f"  e = {best['elements']['eccentricity']:.4f}")
    print(f"  i = {best['elements']['inclination']:.2f}°")
    
    # Show top alternatives if available
    if len(all_candidates) > 1:
        print(f"\n  Alternative solutions found:")
        for alt in all_candidates[1:min(4, len(all_candidates))]:
            a_au = alt['elements']['semi_major_axis'] / AU
            e = alt['elements']['eccentricity']
            i = alt['elements']['inclination']
            print(f"    Triple {alt['triple']}: a={a_au:.3f} AU, e={e:.4f}, i={i:.2f}°, score={alt['score']:.1f}")
    
    # Return in original format
    result = {
        'triple': best['triple'],
        'elements': best['elements'],
        'method': best['method']
    }
    
    return [result]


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
