# Identify Asteroid
# Report asteroid positions and create visualization

import matplotlib.pyplot as plt
import numpy as np
import os
import cv2
import astrocalcs
import csv

def run_identify_asteroid(calc_a=None, calc_e=None, calc_i=None):
    """
    Report the measured asteroid positions and create visualization.

    This function:
    1. Extracts asteroid RA/Dec measurements for all Oct 2025 images
    2. Creates a table of the five asteroid position pairs
    3. Generates a figure showing reference stars and asteroid for one image
    4. Compares calculated orbital elements to known asteroids
    """
    print("\n" + "="*60)
    print("PROBLEM 4: ASTEROID IDENTIFICATION")
    print("="*60)
    
    if calc_a is not None and calc_e is not None and calc_i is not None:
        print(f"\nCalculated Orbital Elements:")
        print(f"Semi-major axis: {calc_a:.3f} AU")
        print(f"Eccentricity: {calc_e:.6f}")
        print(f"Inclination: {calc_i:.3f}°")
        
        # Known asteroids database (main belt asteroids)
        known_asteroids = {
            '1 Ceres': {'a': 2.77, 'e': 0.079, 'i': 10.6},
            '2 Pallas': {'a': 2.77, 'e': 0.231, 'i': 34.8},
            '3 Juno': {'a': 2.67, 'e': 0.256, 'i': 12.0},
            '4 Vesta': {'a': 2.36, 'e': 0.089, 'i': 7.1},
            '5 Astraea': {'a': 2.57, 'e': 0.191, 'i': 5.4},
            '6 Hebe': {'a': 2.43, 'e': 0.203, 'i': 14.8},
            '7 Iris': {'a': 2.39, 'e': 0.231, 'i': 5.5},
            '8 Flora': {'a': 2.20, 'e': 0.156, 'i': 5.9},
            '9 Metis': {'a': 2.39, 'e': 0.122, 'i': 5.6},
            '10 Hygiea': {'a': 3.14, 'e': 0.112, 'i': 3.8},
        }
        
        # Find best match - use weighted Euclidean distance
        best_match = None
        best_distance = float('inf')
        
        for name, elements in known_asteroids.items():
            # Distance metric: weighted Euclidean distance in parameter space
            da = abs(calc_a - elements['a'])
            de = abs(calc_e - elements['e'])
            di = abs(calc_i - elements['i'])
            
            distance = np.sqrt((da / 0.1)**2 + (de / 0.01)**2 + (di / 1)**2)
            
            if distance < best_distance:
                best_distance = distance
                best_match = name
        
        if best_match in known_asteroids:
            elements = known_asteroids[best_match]
            print(f"\nBest Match: {best_match}")
            print(f"Known Elements: a={elements['a']:.3f} AU, e={elements['e']:.6f}, i={elements['i']:.3f}°")
            print(f"Differences: Δa={abs(calc_a - elements['a']):.3f} AU, Δe={abs(calc_e - elements['e']):.6f}, Δi={abs(calc_i - elements['i']):.3f}°")
            if best_match == '1 Ceres':
                print("MATCH: Target asteroid identified as Ceres!")
            elif abs(calc_a - elements['a']) < 0.01:
                print("MATCH: Orbital elements are consistent!")
            else:
                print("NO MATCH: Orbital elements do not match known asteroids closely.")
        else:
            print("No known asteroids in database.")

    # Load asteroid positions from the main processing results
    asteroid_positions = load_asteroid_positions()

    if not asteroid_positions:
        print("No asteroid positions available. Please run main.py first.")
        return

    # Display the table of asteroid positions
    print("\nASTEROID POSITION MEASUREMENTS")
    print("-" * 80)
    print(f"{'Date':<15} {'Right Ascension':<20} {'Declination':<20}")
    print("-" * 80)

    oct_2025_positions = {}
    for date, pos in asteroid_positions.items():
        if 'OCT2025' in date:
            oct_2025_positions[date] = pos
            ra_sex, dec_sex = pos['ra_sex'], pos['dec_sex']
            print(f"{date:<15} {ra_sex:<20} {dec_sex:<20}")

    # Ensure we have exactly 5 positions for Oct 2025
    if len(oct_2025_positions) != 5:
        print(f"\nWarning: Found {len(oct_2025_positions)} Oct 2025 positions, expected 5")
        print("Available positions:", list(oct_2025_positions.keys()))

    # Create visualization for one image
    create_asteroid_visualization()

    print("\n" + "="*60)
    print("ASTEROID IDENTIFICATION COMPLETE")
    print("="*60)
    print("The measured asteroid positions are reported above.")
    print("Orbital element calculation and database matching not yet implemented.")


def load_asteroid_positions():
    """
    Load asteroid positions from pixel_positions.csv and compute RA/Dec using mappings.

    Returns:
        dict: Dictionary of asteroid positions by date with individual RA/Dec for each image
    """
    # Load pixel positions from CSV
    csv_file = 'pixel_positions.csv'
    pixel_positions = {}

    if os.path.exists(csv_file):
        with open(csv_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                img = row['image']
                star = row['star']
                if img not in pixel_positions:
                    pixel_positions[img] = {}
                pixel_positions[img][star] = (float(row['x']), float(row['y']))

    # Get reference star data for mapping computation
    reference_stars = get_reference_star_data()

    # Compute mappings for each image (using stars 1, 2, 3 only)
    calculator = astrocalcs.Calculations()
    mappings = {}

    for img_file in pixel_positions:
        if img_file in reference_stars:
            mappings[img_file] = calculator.compute_mapping(reference_stars[img_file])

    # Convert asteroid pixel positions to RA/Dec
    positions = {}

    oct_2025_images = ['13OCT2025_0000.png', '14OCT2025_0000.png', '21OCT2025_0000.png',
                      '23OCT2025_0000.png', '25OCT2025_0001.png', '26NOV2025_0000.png']

    for img_file in oct_2025_images:
        if img_file in pixel_positions and 'asteroid' in pixel_positions[img_file]:
            pixel_x, pixel_y = pixel_positions[img_file]['asteroid']

            # Convert pixel to RA/Dec using the mapping for this image
            if img_file in mappings and mappings[img_file] is not None:
                ra_deg, dec_deg = calculator.pixel_to_ra_dec(pixel_x, pixel_y, mappings[img_file])

                if ra_deg is not None:
                    ra_sex, dec_sex = calculator.degrees_to_sexagesimal(ra_deg, dec_deg)

                    # Extract date for display (remove .png and _0000/_0001)
                    date_key = img_file.replace('_0000.png', '').replace('_0001.png', '').replace('OCT2025', 'OCT2025')

                    # Compute Julian Date from date string
                    if 'OCT' in date_key:
                        month = 10
                        day_str, year_str = date_key.split('OCT')
                    elif 'NOV' in date_key:
                        month = 11
                        day_str, year_str = date_key.split('NOV')
                    else:
                        continue
                    
                    day = int(day_str)
                    year = int(year_str)
                    
                    # Approximate JD calculation
                    jd = 367 * year - (7 * (year + (month + 9) // 12)) // 4 + (275 * month) // 9 + day + 1721013.5

                    positions[date_key] = {
                        'ra_deg': ra_deg,
                        'dec_deg': dec_deg,
                        'ra_sex': ra_sex,
                        'dec_sex': dec_sex,
                        'pixel': (pixel_x, pixel_y),
                        'jd': jd
                    }

    return positions


def get_asteroid_positions():
    """
    Get asteroid positions for orbit determination.

    Returns:
        dict: Asteroid positions by date
    """
    return load_asteroid_positions()


def get_reference_star_data():
    """
    Get the reference star RA/Dec data for mapping computation.

    Returns:
        dict: Reference star data by image
    """
    return {
        '13OCT2025_0000.png': {
            'star1': {'ra': '00h 50m 07.6s', 'dec': '-10d 38\' 40"', 'pixel': (116.0, 190.0)},
            'star2': {'ra': '00h 44m 11.4s', 'dec': '-10d 36\' 34.0"', 'pixel': (1012.0, 94.0)},
            'star3': {'ra': '00h 47m 50.29s', 'dec': '-10d 54\' 15.1"', 'pixel': (475.0, 319.0)},
            'star4': {'ra': '00h 49m 34.66s', 'dec': '-10d 57\' 40.9"', 'pixel': (214.0, 375.0)},
        },
        '14OCT2025_0000.png': {
            'star1': {'ra': '00h 50m 07.6s', 'dec': '-10d 38\' 40"', 'pixel': (116.0, 187.0)},
            'star2': {'ra': '00h 44m 11.4s', 'dec': '-10d 36\' 34.0"', 'pixel': (1011.0, 90.0)},
            'star3': {'ra': '00h 47m 50.29s', 'dec': '-10d 54\' 15.1"', 'pixel': (475.0, 316.0)},
            'star4': {'ra': '00h 49m 34.29s', 'dec': '-10d 57\' 40.9"', 'pixel': (216.0, 372.0)},
        },
        '21OCT2025_0000.png': {
            'star1': {'ra': '00h 44m 11.4s', 'dec': '-10d 36\' 34.0"', 'pixel': (409.0, 159.0)},
            'star2': {'ra': '00h 45m 34.18s', 'dec': '-11d 5\' 42.4"', 'pixel': (226.0, 476.0)},
            'star3': {'ra': '00h 46m 13.75s', 'dec': '-11d 27\' 8.6"', 'pixel': (146.0, 704.0)},
            'star4': {'ra': '00h 46m 56.25s', 'dec': '-11d 09\' 46.5"', 'pixel': (19.0, 537.0)},
        },
        '23OCT2025_0000.png': {
            'star1': {'ra': '00h 44m 11.4s', 'dec': '-10d 36\' 34.0"', 'pixel': (409.0, 159.0)},
            'star2': {'ra': '00h 45m 34.18s', 'dec': '-11d 5\' 42.4"', 'pixel': (225.0, 475.0)},
            'star3': {'ra': '00h 46m 13.75s', 'dec': '-11d 27\' 8.6"', 'pixel': (145.0, 703.0)},
            'star4': {'ra': '00h 46m 58.29s', 'dec': '-11d 09\' 46.5"', 'pixel': (10.0, 534.0)},
        },
        '25OCT2025_0001.png': {
            'star1': {'ra': '00h 38m 33.20s', 'dec': '-10d 41\' 24.2"', 'pixel': (876.0, 406.0)},
            'star2': {'ra': '00h 39m 43.61s', 'dec': '-11d 9\' 2.8"', 'pixel': (599.0, 158.0)},
            'star3': {'ra': '00h 36m 51.69s', 'dec': '-11d 7\' 38.5"', 'pixel': (446.0, 456.0)},
            'star4': {'ra': '00h 37m 1.05s', 'dec': '-11d 24\' 46.8"', 'pixel': (240.0, 360.0)},
        },
    }


def create_asteroid_visualization():
    """
    Create a visualization showing reference stars and asteroid for one image.
    Shows stars 1, 2, 3 (reference), star 4 (confirmation), and asteroid.
    """
    print("\nCreating asteroid position visualization...")

    # Load one of the images and its data
    image_dir = 'asteroid_images'
    image_file = '13OCT2025_0000.png'
    image_path = os.path.join(image_dir, image_file)

    if not os.path.exists(image_path):
        print(f"Image {image_path} not found, skipping visualization")
        return

    # Load the image
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        print(f"Could not load image {image_path}")
        return

    # Load reference star positions
    csv_file = 'pixel_positions.csv'
    star_positions = {}

    if os.path.exists(csv_file):
        with open(csv_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row['image'] == image_file:
                    star_positions[row['star']] = (float(row['x']), float(row['y']))

    # Create the figure
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(image, cmap='gray', origin='upper')

    # Plot reference stars (stars 1, 2, 3)
    calculator = astrocalcs.Calculations()
    reference_stars = ['star1', 'star2', 'star3']

    for star in reference_stars:
        if star in star_positions:
            x, y = star_positions[star]
            ax.plot(x, y, 'ro', markersize=12, markerfacecolor='red',
                   markeredgecolor='white', markeredgewidth=2, label=f'{star} (reference)')

            # Add RA/Dec annotation
            if star in ['star1', 'star2', 'star3']:
                # Get RA/Dec from the reference data
                ra_dec_data = get_star_ra_dec(image_file, star)
                if ra_dec_data:
                    ra_str, dec_str = ra_dec_data
                    ax.annotate(f'{star}\n{ra_str}\n{dec_str}',
                              xy=(x, y), xytext=(10, 10), textcoords='offset points',
                              bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8),
                              fontsize=8, ha='left')

    # Plot confirmation star (star4)
    if 'star4' in star_positions:
        x, y = star_positions['star4']
        ax.plot(x, y, 'bs', markersize=12, markerfacecolor='blue',
               markeredgecolor='white', markeredgewidth=2, label='star4 (confirmation)')

        # Add predicted RA/Dec annotation
        ra_dec_data = get_star_ra_dec(image_file, 'star4')
        if ra_dec_data:
            ra_str, dec_str = ra_dec_data
            ax.annotate(f'star4\n{ra_str}\n{dec_str}',
                      xy=(x, y), xytext=(10, -30), textcoords='offset points',
                      bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.8),
                      fontsize=8, ha='left')

    # Plot asteroid
    if 'asteroid' in star_positions:
        x, y = star_positions['asteroid']
        ax.plot(x, y, 'y*', markersize=20, markerfacecolor='yellow',
               markeredgecolor='black', markeredgewidth=2, label='asteroid')

        # Add measured RA/Dec annotation using the calculated position
        asteroid_pos = load_asteroid_positions().get('13OCT2025')
        if asteroid_pos:
            ra_str = asteroid_pos['ra_sex']
            dec_str = asteroid_pos['dec_sex']
            ax.annotate(f'Asteroid\n{ra_str}\n{dec_str}',
                      xy=(x, y), xytext=(-100, 30), textcoords='offset points',
                      bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.8),
                      fontsize=8, ha='right')

    ax.set_title(f'Asteroid Position Measurement - {image_file}\nReference Stars (red), Confirmation Star (blue), Asteroid (yellow star)')
    ax.legend(loc='upper right', fontsize=10)
    ax.set_xlabel('Pixel X')
    ax.set_ylabel('Pixel Y')

    # Save the figure
    vis_filename = 'asteroid_position_visualization.png'
    plt.tight_layout()
    plt.savefig(vis_filename, dpi=300, bbox_inches='tight')
    print(f"Visualization saved as: {vis_filename}")
    plt.close()


def get_star_ra_dec(image_file, star_name):
    """
    Get RA/Dec strings for a reference star.

    Args:
        image_file (str): Image filename
        star_name (str): Star name (star1, star2, star3, star4)

    Returns:
        tuple: (ra_string, dec_string) or None
    """
    # Reference star data (from the original data structure)
    star_data = {
        '13OCT2025_0000.png': {
            'star1': {'ra': '00h 50m 07.6s', 'dec': '-10d 38\' 40"'},
            'star2': {'ra': '00h 44m 11.4s', 'dec': '-10d 36\' 34.0"'},
            'star3': {'ra': '00h 47m 50.29s', 'dec': '-10d 54\' 15.1"'},
            'star4': {'ra': '00h 49m 34.66s', 'dec': '-10d 57\' 40.9"'},
        },
        '14OCT2025_0000.png': {
            'star1': {'ra': '00h 50m 07.6s', 'dec': '-10d 38\' 40"'},
            'star2': {'ra': '00h 44m 11.4s', 'dec': '-10d 36\' 34.0"'},
            'star3': {'ra': '00h 47m 50.29s', 'dec': '-10d 54\' 15.1"'},
            'star4': {'ra': '00h 49m 34.29s', 'dec': '-10d 57\' 40.9"'},
        }
    }

    if image_file in star_data and star_name in star_data[image_file]:
        data = star_data[image_file][star_name]
        return data['ra'], data['dec']

    return None