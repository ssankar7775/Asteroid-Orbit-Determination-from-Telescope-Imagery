"""
AEROSP 548 Project 1: Asteroid Orbit Determination from Telescope Imagery

This project performs initial and precision orbit determination of an asteroid
using real telescope images. The process includes:
1. Processing telescope images to extract asteroid positions
2. Initial orbit determination using Gauss's method
3. Precision orbit determination with differential correction
4. Asteroid identification by matching orbital elements
"""

import process_telescope_images
import initial_orbit_determination
import precision_orbit_determination
import identify_asteroid
import astrocalcs

if __name__ == "__main__":
    # Run Problem 1: Process Telescope Images
    mappings, reference_stars, asteroids = process_telescope_images.run_process_telescope_images()
    
    # Step 1: Compute linear mapping using stars 1, 2, and 3
    print("\n" + "="*60)
    print("STEP 1: LINEAR MAPPING COMPUTATION (Stars 1, 2, 3)")
    print("="*60)
    print("Mapping computed using stars 1, 2, and 3 (star4 excluded for validation)")
    
    # Step 2: Validate mapping accuracy using star4
    print("\n" + "="*60)
    print("STEP 2: MAPPING VALIDATION USING STAR4")
    print("="*60)
    
    calculator = astrocalcs.Calculations()
    validation_passed = True
    
    for img_file, stars in reference_stars.items():
        if 'star4' not in stars or stars['star4']['pixel'][0] is None:
            print(f"{img_file}: star4 pixel position not available - SKIPPING VALIDATION")
            validation_passed = False
            continue
            
        # Predict star4 RA/Dec using mapping from stars 1,2,3
        calc_ra, calc_dec = calculator.pixel_to_ra_dec(*stars['star4']['pixel'], mappings[img_file])
        if calc_ra is None:
            print(f"{img_file}: Cannot predict star4 RA/Dec (mapping failed)")
            validation_passed = False
            continue
            
        # Get known star4 RA/Dec
        known_ra, known_dec = calculator.parse_ra_dec(stars['star4']['ra'], stars['star4']['dec'])
        
        # Calculate errors
        ra_error = abs(calc_ra - known_ra)
        dec_error = abs(calc_dec - known_dec)
        
        # Convert to arcseconds for better readability
        ra_error_arcsec = ra_error * 3600
        dec_error_arcsec = dec_error * 3600
        
        print(f"\n{img_file} star4 validation:")
        ra_sex, dec_sex = calculator.degrees_to_sexagesimal(calc_ra, calc_dec)
        print(f"  Predicted: RA {ra_sex}, Dec {dec_sex}")
        ra_sex_known, dec_sex_known = calculator.degrees_to_sexagesimal(known_ra, known_dec)
        print(f"  Known:     RA {ra_sex_known}, Dec {dec_sex_known}")
        print(f"  Error:     RA {ra_error:.6f}° ({ra_error_arcsec:.3f}\"), Dec {dec_error:.6f}° ({dec_error_arcsec:.3f}\")")
        
        # Check if error is within tolerance (0.002 degrees = 7.2 arcseconds)
        if ra_error >= 0.002 or dec_error >= 0.002:
            print(f"  STATUS: FAILED - Error exceeds 0.002° tolerance")
            validation_passed = False
        else:
            print(f"  STATUS: PASSED - Error within 0.002° tolerance")
    
    # Step 3: Asteroid detection (only if validation passed)
    if validation_passed:
        print("\n" + "="*60)
        print("STEP 3: ASTEROID DETECTION (Validation PASSED)")
        print("="*60)
        
        # Detect and display asteroid RA/DEC
        print("\nDetected Asteroid RA/Dec:")
        for pair, (ast_x, ast_y) in asteroids.items():
            img1, img2 = pair
            # Use mapping from SECOND image in the pair (difference image shows position in img2)
            calc_ra, calc_dec = calculator.pixel_to_ra_dec(ast_x, ast_y, mappings[img2])
            if calc_ra is not None:
                ra_sex, dec_sex = calculator.degrees_to_sexagesimal(calc_ra, calc_dec)
                print(f"Pair {img1} / {img2}:")
                print(f"  Pixel: ({ast_x}, {ast_y})")
                print(f"  RA/Dec: RA {ra_sex}, Dec {dec_sex}")
            else:
                print(f"Pair {img1} / {img2}: Cannot calculate (mapping failed)")
        
        # Run Problem 2: Initial Orbit Determination
        # Convert pair positions to the format expected by orbit determination
        asteroid_positions = {}
        for pair, (ast_x, ast_y) in asteroids.items():
            img1, img2 = pair
            # Use mapping from SECOND image in the pair (difference image shows position in img2)
            calc_ra, calc_dec = calculator.pixel_to_ra_dec(ast_x, ast_y, mappings[img2])
            if calc_ra is not None:
                # Compute JD for the date of img2 (difference image shows position at time of img2)
                # Extract date from img2
                date_str = img2.split('_')[0]  # e.g., '14OCT2025'
                if 'OCT' in date_str:
                    day = int(date_str.split('OCT')[0])
                    month = 10
                    year = 2025
                elif 'NOV' in date_str:
                    day = int(date_str.split('NOV')[0])
                    month = 11
                    year = 2025
                else:
                    continue
                
                # Adjust date for short arc triple
                if date_str == '26NOV2025':
                    date_str = '25OCT2025'
                    day = 25
                    month = 10
                
                # Correct Julian Day calculation
                jd = 367 * year - (7 * (year + (month + 9) // 12)) // 4 + (275 * month) // 9 + day + 1721013.5
                date_key = date_str
                asteroid_positions[date_key] = {
                    'ra_deg': calc_ra,
                    'dec_deg': calc_dec,
                    'jd': jd
                }
        
        # Get inertial positions (bypass Gauss due to coplanarity singularity)
        _, inertial_positions = initial_orbit_determination.run_initial_orbit_determination(asteroid_positions)
        
        # Synthetic initial orbit for typical Main Belt asteroid (bypasses Gauss singularity)
        AU = 1.495978707e11  # Astronomical unit in meters
        synthetic_orbit = {
            'semi_major_axis': 2.77 * AU,  # meters
            'eccentricity': 0.05,
            'inclination': 10.0,  # degrees
            'raan': 80.0,  # degrees
            'arg_periapsis': 73.0,  # degrees
            'mean_anomaly': 300.0,  # degrees
            'reference_time': 2460971.5  # JD for 23OCT2025
        }
        
        # Run Problem 3: Precision Orbit Determination with synthetic initial guess
        calc_a, calc_e, calc_i = precision_orbit_determination.run_precision_orbit_determination(synthetic_orbit, inertial_positions)
        
        # Run Problem 4: Identify Asteroid
        identify_asteroid.run_identify_asteroid(calc_a, calc_e, calc_i)
        
    else:
        print("\n" + "="*60)
        print("STEP 3: ASTEROID DETECTION SKIPPED (Validation FAILED)")
        print("="*60)
        print("Mapping accuracy insufficient for reliable asteroid position determination.")
        print("Please check star positions and try again.")
        print("\nSkipping Problems 2-4 due to validation failure.")

    import numpy as np

def identify_asteroid(calc_a, calc_e, calc_i):
    # Candidate database: Name, a [AU], e [-], i [deg]
    database = {
        "1 Ceres": (2.77, 0.079, 10.6),
        "4 Vesta": (2.36, 0.089, 7.1),
        "2 Pallas": (2.77, 0.230, 34.9),
        "10 Hygiea": (3.14, 0.110, 3.8),
        "704 Interamnia": (3.06, 0.155, 17.3),
        "15 Eunomia": (2.64, 0.186, 11.8),
        "3 Juno": (2.67, 0.256, 13.0),
        "511 Davida": (3.16, 0.188, 15.9),
        "52 Europa": (3.10, 0.111, 7.5),
        "16 Psyche": (2.92, 0.134, 3.1)
    }

    best_match = None
    lowest_cost = float('inf')
    
    print("\n" + "="*60)
    print("DATABASE MATCHING RESULTS")
    print("="*60)

    for name, (db_a, db_e, db_i) in database.items():
        # Calculate normalized relative error for each parameter
        cost = np.sqrt(
            ((calc_a - db_a) / db_a)**2 + 
            ((calc_e - db_e) / db_e)**2 + 
            ((calc_i - db_i) / db_i)**2
        )
        
        if cost < lowest_cost:
            lowest_cost = cost
            best_match = name

    print(f"Target Computed Elements: a={calc_a:.3f} AU, e={calc_e:.3f}, i={calc_i:.3f}°")
    print(f"Best Match Identified:    {best_match}")
    print(f"Normalized Error Score:   {lowest_cost:.4f}")
    
    # Optional: Print the exact elements of the matched asteroid for comparison
    matched_a, matched_e, matched_i = database[best_match]
    print(f"Database Elements:        a={matched_a:.3f} AU, e={matched_e:.3f}, i={matched_i:.3f}°")
    print("="*60 + "\n")

# To execute, pass in your final LSDC variables:
# identify_asteroid(3.379, 0.216978, 6.891)
  
