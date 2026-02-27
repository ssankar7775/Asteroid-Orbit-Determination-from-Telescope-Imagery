"""
PROBLEM 4: ASTEROID IDENTIFICATION
Compare measured orbital elements against known asteroid database.
Identify target asteroid using weighted distance metric.
"""

import matplotlib.pyplot as plt
import numpy as np
import os
import cv2
import csv

# ============================================================================
# SECTION 1: KNOWN ASTEROID DATABASE
# ============================================================================

KNOWN_ASTEROIDS = {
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

# Reference star data for pixel-to-RA/Dec conversion
REFERENCE_STARS = {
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
    },
    '21OCT2025_0000.png': {
        'star1': {'ra': '00h 44m 11.4s', 'dec': '-10d 36\' 34.0"'},
        'star2': {'ra': '00h 45m 34.18s', 'dec': '-11d 5\' 42.4"'},
        'star3': {'ra': '00h 46m 13.75s', 'dec': '-11d 27\' 8.6"'},
        'star4': {'ra': '00h 46m 56.25s', 'dec': '-11d 09\' 46.5"'},
    },
    '23OCT2025_0000.png': {
        'star1': {'ra': '00h 44m 11.4s', 'dec': '-10d 36\' 34.0"'},
        'star2': {'ra': '00h 45m 34.18s', 'dec': '-11d 5\' 42.4"'},
        'star3': {'ra': '00h 46m 13.75s', 'dec': '-11d 27\' 8.6"'},
        'star4': {'ra': '00h 46m 58.29s', 'dec': '-11d 09\' 46.5"'},
    },
    '25OCT2025_0001.png': {
        'star1': {'ra': '00h 38m 33.20s', 'dec': '-10d 41\' 24.2"'},
        'star2': {'ra': '00h 39m 43.61s', 'dec': '-11d 9\' 2.8"'},
        'star3': {'ra': '00h 36m 51.69s', 'dec': '-11d 7\' 38.5"'},
        'star4': {'ra': '00h 37m 1.05s', 'dec': '-11d 24\' 46.8"'},
    },
}


# ============================================================================
# SECTION 2: POSITION LOADING & CONVERSION
# ============================================================================

def load_asteroid_positions():
    """
    Load asteroid positions from pixel_positions.csv and compute RA/Dec.
    
    Algorithm:
    1. Read pixel positions from CSV file
    2. Compute pixel-to-RA/Dec mappings using reference stars
    3. Convert asteroid pixel positions to RA/Dec
    4. Calculate Julian Dates for each observation
    """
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

    # Import coordinate transformation utilities from set_pixel_positions
    from set_pixel_positions import Calculations
    calculator = Calculations()

    # Get reference star data
    reference_stars_full = _get_reference_star_data()

    # Compute mappings for each image
    mappings = {}
    for img_file in pixel_positions:
        if img_file in reference_stars_full:
            mappings[img_file] = calculator.compute_mapping(reference_stars_full[img_file])

    # Convert asteroid pixel positions to RA/Dec
    positions = {}
    oct_2025_images = ['13OCT2025_0000.png', '14OCT2025_0000.png', '21OCT2025_0000.png',
                       '23OCT2025_0000.png', '25OCT2025_0001.png', '26NOV2025_0000.png']

    for img_file in oct_2025_images:
        if img_file in pixel_positions and 'asteroid' in pixel_positions[img_file]:
            pixel_x, pixel_y = pixel_positions[img_file]['asteroid']

            # Convert pixel to RA/Dec
            if img_file in mappings and mappings[img_file] is not None:
                ra_deg, dec_deg = calculator.pixel_to_ra_dec(pixel_x, pixel_y, mappings[img_file])

                if ra_deg is not None:
                    ra_sex, dec_sex = calculator.degrees_to_sexagesimal(ra_deg, dec_deg)

                    # Extract date
                    date_key = img_file.replace('_0000.png', '').replace('_0001.png', '')

                    # Compute Julian Date
                    jd = _date_string_to_jd(date_key)

                    positions[date_key] = {
                        'ra_deg': ra_deg,
                        'dec_deg': dec_deg,
                        'ra_sex': ra_sex,
                        'dec_sex': dec_sex,
                        'pixel': (pixel_x, pixel_y),
                        'jd': jd
                    }

    return positions


def _date_string_to_jd(date_str):
    """
    Convert date string like '13OCT2025' to Julian Date.
    """
    if 'OCT' in date_str:
        month = 10
        day_str, year_str = date_str.split('OCT')
    elif 'NOV' in date_str:
        month = 11
        day_str, year_str = date_str.split('NOV')
    else:
        return None
    
    day = int(day_str)
    year = int(year_str)
    
    # Approximate JD calculation
    jd = 367 * year - (7 * (year + (month + 9) // 12)) // 4 + (275 * month) // 9 + day + 1721013.5
    return jd


def _get_reference_star_data():
    """
    Get full reference star data including pixel positions and RA/Dec.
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


def get_asteroid_positions():
    """Get asteroid positions for orbit determination."""
    return load_asteroid_positions()


# ============================================================================
# SECTION 3: ASTEROID IDENTIFICATION MATCHING
# ============================================================================

def identify_asteroid(calc_a, calc_e, calc_i):
    """
    Match calculated orbital elements to known asteroids using weighted distance metric.
    
    Algorithm:
    1. For each known asteroid, compute weighted Euclidean distance
    2. Weight factors: Δa/(0.1 AU), Δe/0.01, Δi/1°
    3. Return best match and comparison information
    """
    best_match = None
    best_distance = float('inf')
    all_distances = {}

    for name, elements in KNOWN_ASTEROIDS.items():
        # Weighted Euclidean distance in parameter space
        da = abs(calc_a - elements['a'])
        de = abs(calc_e - elements['e'])
        di = abs(calc_i - elements['i'])
        
        # Weight factors: semi-major axis (0.1 AU), eccentricity (0.01), inclination (1°)
        distance = np.sqrt((da / 0.1)**2 + (de / 0.01)**2 + (di / 1)**2)
        all_distances[name] = {
            'distance': distance,
            'da': da,
            'de': de,
            'di': di,
            'elements': elements
        }
        
        if distance < best_distance:
            best_distance = distance
            best_match = name

    return best_match, best_distance, all_distances


# ============================================================================
# SECTION 4: VISUALIZATION
# ============================================================================

def create_asteroid_visualization():
    """
    Create visualization showing reference stars and asteroid on image.
    
    Features:
    - Red circles: Reference stars (star1, star2, star3)
    - Blue square: Confirmation star (star4)
    - Yellow star: Detected asteroid
    - Annotations: RA/Dec for each object
    """
    print("\nCreating asteroid position visualization...")

    image_dir = 'asteroid_images'
    image_file = '13OCT2025_0000.png'
    image_path = os.path.join(image_dir, image_file)

    if not os.path.exists(image_path):
        print(f"Image {image_path} not found, skipping visualization")
        return

    # Load image
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        print(f"Could not load image {image_path}")
        return

    # Load star positions from CSV
    csv_file = 'pixel_positions.csv'
    star_positions = {}

    if os.path.exists(csv_file):
        with open(csv_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row['image'] == image_file:
                    star_positions[row['star']] = (float(row['x']), float(row['y']))

    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(image, cmap='gray', origin='upper')

    # Plot reference stars (stars 1, 2, 3)
    reference_stars = ['star1', 'star2', 'star3']
    for star in reference_stars:
        if star in star_positions:
            x, y = star_positions[star]
            ax.plot(x, y, 'ro', markersize=12, markerfacecolor='red',
                   markeredgecolor='white', markeredgewidth=2, label=f'{star} (reference)')
            
            # Add RA/Dec annotation
            if star in REFERENCE_STARS.get(image_file, {}):
                ra_str = REFERENCE_STARS[image_file][star]['ra']
                dec_str = REFERENCE_STARS[image_file][star]['dec']
                ax.annotate(f'{star}\n{ra_str}\n{dec_str}',
                          xy=(x, y), xytext=(10, 10), textcoords='offset points',
                          bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8),
                          fontsize=8, ha='left')

    # Plot confirmation star (star4)
    if 'star4' in star_positions:
        x, y = star_positions['star4']
        ax.plot(x, y, 'bs', markersize=12, markerfacecolor='blue',
               markeredgecolor='white', markeredgewidth=2, label='star4 (confirmation)')
        
        if 'star4' in REFERENCE_STARS.get(image_file, {}):
            ra_str = REFERENCE_STARS[image_file]['star4']['ra']
            dec_str = REFERENCE_STARS[image_file]['star4']['dec']
            ax.annotate(f'star4\n{ra_str}\n{dec_str}',
                      xy=(x, y), xytext=(10, -30), textcoords='offset points',
                      bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.8),
                      fontsize=8, ha='left')

    # Plot asteroid
    if 'asteroid' in star_positions:
        x, y = star_positions['asteroid']
        ax.plot(x, y, 'y*', markersize=20, markerfacecolor='yellow',
               markeredgecolor='black', markeredgewidth=2, label='asteroid')
        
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

    # Save figure
    vis_filename = 'asteroid_position_visualization.png'
    plt.tight_layout()
    plt.savefig(vis_filename, dpi=300, bbox_inches='tight')
    print(f"Visualization saved as: {vis_filename}")
    plt.close()


# ============================================================================
# SECTION 5: MAIN ENTRY POINT
# ============================================================================

def run_identify_asteroid(calc_a=None, calc_e=None, calc_i=None):
    """
    Main function to identify asteroid from measurements and orbital elements.
    
    Pipeline:
    1. Display measured asteroid positions from all observations
    2. If orbital elements provided:
       - Match against known asteroid database
       - Compute weighted distances
       - Identify best match
    3. Create visualization
    4. Display report
    """
    print("\n" + "="*70)
    print("PROBLEM 4: ASTEROID IDENTIFICATION")
    print("="*70)

    # Load and display measured positions (if available)
    asteroid_positions = load_asteroid_positions()

    if asteroid_positions:
        # Display position table
        print("\nASTEROID POSITION MEASUREMENTS")
        print("-" * 80)
        print(f"{'Date':<20} {'Right Ascension':<20} {'Declination':<25}")
        print("-" * 80)

        for date, pos in sorted(asteroid_positions.items()):
            ra_sex, dec_sex = pos['ra_sex'], pos['dec_sex']
            print(f"{date:<20} {ra_sex:<20} {dec_sex:<25}")

    # Identify asteroid if orbital elements provided
    if calc_a is not None and calc_e is not None and calc_i is not None:
        print(f"\n" + "-"*70)
        print("CALCULATED ORBITAL ELEMENTS")
        print(f"Semi-major axis: {calc_a:.6f} AU")
        print(f"Eccentricity: {calc_e:.8f}")
        print(f"Inclination: {calc_i:.4f}°")

        # Match to database
        best_match, best_distance, all_matches = identify_asteroid(calc_a, calc_e, calc_i)

        print(f"\n" + "-"*70)
        print("DATABASE MATCHING RESULTS")
        print(f"Best match: {best_match} (distance: {best_distance:.4f})")

        if best_match in KNOWN_ASTEROIDS:
            elements = KNOWN_ASTEROIDS[best_match]
            print(f"\nKnown elements for {best_match}:")
            print(f"  a = {elements['a']:.6f} AU (measured: {calc_a:.6f} AU, Δa = {abs(calc_a - elements['a']):.6f} AU)")
            print(f"  e = {elements['e']:.8f} (measured: {calc_e:.8f}, Δe = {abs(calc_e - elements['e']):.8f})")
            print(f"  i = {elements['i']:.4f}° (measured: {calc_i:.4f}°, Δi = {abs(calc_i - elements['i']):.4f}°)")

            # Print top 5 matches for context
            print(f"\nTop 5 closest matches in database:")
            sorted_matches = sorted(all_matches.items(), key=lambda x: x[1]['distance'])
            for i, (name, data) in enumerate(sorted_matches[:5], 1):
                print(f"  {i}. {name}: distance = {data['distance']:.4f}")

            # Determine identification confidence
            if best_distance < 3.0:
                print(f"\n✓ CONFIDENT MATCH: Orbital elements consistent with {best_match}")
                print(f"   The observed asteroid is an approximation of {best_match}")
            elif best_distance < 5.0:
                print(f"\n~ POSSIBLE MATCH: Orbital elements somewhat match {best_match}")
            else:
                print(f"\n✗ NO CLEAR MATCH: Measured orbit does not match known asteroids closely")

    # Create visualization
    create_asteroid_visualization()

    print("\n" + "="*70)
    print("ASTEROID IDENTIFICATION COMPLETE")
    print("="*70)


if __name__ == "__main__":
    run_identify_asteroid()
