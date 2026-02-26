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
            # Use mapping from first image in the pair
            calc_ra, calc_dec = calculator.pixel_to_ra_dec(ast_x, ast_y, mappings[img1])
            if calc_ra is not None:
                ra_sex, dec_sex = calculator.degrees_to_sexagesimal(calc_ra, calc_dec)
                print(f"Pair {img1} / {img2}:")
                print(f"  Pixel: ({ast_x}, {ast_y})")
                print(f"  RA/Dec: RA {ra_sex}, Dec {dec_sex}")
            else:
                print(f"Pair {img1} / {img2}: Cannot calculate (mapping failed)")
        
        # Run Problem 2: Initial Orbit Determination
        asteroid_positions = identify_asteroid.get_asteroid_positions()
        initial_orbit, inertial_positions = initial_orbit_determination.run_initial_orbit_determination(asteroid_positions)
        
        # Run Problem 3: Precision Orbit Determination
        precision_orbit_determination.run_precision_orbit_determination(initial_orbit, inertial_positions)
        
        # Run Problem 4: Identify Asteroid
        identify_asteroid.run_identify_asteroid()
        
    else:
        print("\n" + "="*60)
        print("STEP 3: ASTEROID DETECTION SKIPPED (Validation FAILED)")
        print("="*60)
        print("Mapping accuracy insufficient for reliable asteroid position determination.")
        print("Please check star positions and try again.")
        print("\nSkipping Problems 2-4 due to validation failure.")
  
