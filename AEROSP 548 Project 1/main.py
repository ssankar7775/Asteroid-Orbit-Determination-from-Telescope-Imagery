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
    mappings, reference_stars = process_telescope_images.run_process_telescope_images()
    
    # Compute and display RA/Dec validation for star4
    calculator = astrocalcs.Calculations()
    print("\n" + "="*50)
    print("RA/DEC VALIDATION FOR STAR4")
    print("="*50)
    print("\nKnown RA/Dec for star4:")
    for img_file, stars in reference_stars.items():
        star = 'star4'
        if star in stars:
            ra, dec = calculator.parse_ra_dec(stars[star]['ra'], stars[star]['dec'])
            ra_sex, dec_sex = calculator.degrees_to_sexagesimal(ra, dec)
            print(f"{img_file} {star}: RA {ra_sex}, Dec {dec_sex}")

    print("\nCalculated RA/Dec for star4:")
    for img_file, stars in reference_stars.items():
        star = 'star4'
        if star in stars and stars[star]['pixel'][0] is not None:
            calc_ra, calc_dec = calculator.pixel_to_ra_dec(*stars[star]['pixel'], mappings[img_file])
            if calc_ra is not None:
                ra_sex, dec_sex = calculator.degrees_to_sexagesimal(calc_ra, calc_dec)
                print(f"{img_file} {star}: RA {ra_sex}, Dec {dec_sex}")
                # Calculate error
                known_ra, known_dec = calculator.parse_ra_dec(stars[star]['ra'], stars[star]['dec'])
                diff_ra = abs(calc_ra - known_ra)
                diff_dec = abs(calc_dec - known_dec)
                print(f"  Error: RA {diff_ra:.6f}°, Dec {diff_dec:.6f}°")
            else:
                print(f"{img_file} {star}: Cannot calculate (mapping failed)")
        else:
            print(f"{img_file} {star}: Pixel not set")
    
    # Run Problem 2: Initial Orbit Determination
    initial_orbit_determination.run_initial_orbit_determination()
    
    # Run Problem 3: Precision Orbit Determination
    precision_orbit_determination.run_precision_orbit_determination()
    
    # Run Problem 4: Identify Asteroid
    identify_asteroid.run_identify_asteroid()
    # Run Problem 1: Process Telescope Images
    mappings, reference_stars = process_telescope_images.run_process_telescope_images()
    
    # Compute and display RA/Dec validation for star4
    calculator = astrocalcs.Calculations()
    print("\n" + "="*50)
    print("RA/DEC VALIDATION FOR STAR4")
    print("="*50)
    print("\nKnown RA/Dec for star4:")
    for img_file, stars in reference_stars.items():
        star = 'star4'
        if star in stars:
            ra, dec = calculator.parse_ra_dec(stars[star]['ra'], stars[star]['dec'])
            ra_sex, dec_sex = calculator.degrees_to_sexagesimal(ra, dec)
            print(f"{img_file} {star}: RA {ra_sex}, Dec {dec_sex}")

    print("\nCalculated RA/Dec for star4:")
    for img_file, stars in reference_stars.items():
        star = 'star4'
        if star in stars and stars[star]['pixel'][0] is not None:
            calc_ra, calc_dec = calculator.pixel_to_ra_dec(*stars[star]['pixel'], mappings[img_file])
            if calc_ra is not None:
                ra_sex, dec_sex = calculator.degrees_to_sexagesimal(calc_ra, calc_dec)
                print(f"{img_file} {star}: RA {ra_sex}, Dec {dec_sex}")
                # Calculate error
                known_ra, known_dec = calculator.parse_ra_dec(stars[star]['ra'], stars[star]['dec'])
                diff_ra = abs(calc_ra - known_ra)
                diff_dec = abs(calc_dec - known_dec)
                print(f"  Error: RA {diff_ra:.6f}°, Dec {diff_dec:.6f}°")
            else:
                print(f"{img_file} {star}: Cannot calculate (mapping failed)")
        else:
            print(f"{img_file} {star}: Pixel not set")
    
    # Run Problem 2: Initial Orbit Determination
    initial_orbit_determination.run_initial_orbit_determination()
    
    # Run Problem 3: Precision Orbit Determination
    precision_orbit_determination.run_precision_orbit_determination()
    
    # Run Problem 4: Identify Asteroid
    identify_asteroid.run_identify_asteroid()
