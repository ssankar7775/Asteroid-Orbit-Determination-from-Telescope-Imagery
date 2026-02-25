import processing as process
import astrocalcs as calc
import csv
import os

def run_process_telescope_images():
    """
    Process telescope images to identify reference stars, compute pixel-to-RA/Dec mappings,
    validate mappings using star4, and generate difference images for asteroid detection.
    
    Returns:
        mappings (dict): Pixel-to-RA/Dec transformation coefficients for each image
        reference_stars (dict): Reference star data including RA/Dec and refined pixel positions
    """
    # Directory containing the images
    image_dir = 'asteroid_images'

    # Instantiate processors
    processor = process.ImageProcessor(image_dir)
    calculator = calc.Calculations()

    # Reference stars RA/Dec and pixel positions
    reference_stars = {
        '13OCT2025_0000.png': {
            'star1': {'ra': '00h 50m 07.6s', 'dec': '-10d 38’ 40”', 'pixel': (None, None)},
            'star2': {'ra': '00h 44m 11.4s', 'dec': '-10d 36’ 34.0”', 'pixel': (None, None)},
            'star3': {'ra': '00h 47m 50.29s', 'dec': '-10d 54’ 15.1”', 'pixel': (None, None)},
            'star4': {'ra': '00h 49m 34.66s', 'dec': '-10d 57’ 40.9”', 'pixel': (None, None)},
        },
        '14OCT2025_0000.png': {
            'star1': {'ra': '00h 50m 07.6s', 'dec': '-10d 38’ 40”', 'pixel': (None, None)},
            'star2': {'ra': '00h 44m 11.4s', 'dec': '-10d 36’ 34.0”', 'pixel': (None, None)},
            'star3': {'ra': '00h 47m 50.29s', 'dec': '-10d 54’ 15.1”', 'pixel': (None, None)},
            'star4': {'ra': '00h 49m 34.29s', 'dec': '-10d 57’ 40.9”', 'pixel': (None, None)},
        },
        '21OCT2025_0000.png': {
            'star1': {'ra': '00h 44m 11.4s', 'dec': '-10d 36’ 34.0”', 'pixel': (None, None)},
            'star2': {'ra': '00h 45m 34.18s', 'dec': '-11d 5’ 42.4”', 'pixel': (None, None)},
            'star3': {'ra': '00h 46m 13.75s', 'dec': '-11d 27’ 8.6”', 'pixel': (None, None)},
            'star4': {'ra': '00h 46m 56.25s', 'dec': '-11d 09’ 46.5”', 'pixel': (None, None)},
        },
        '23OCT2025_0000.png': {
            'star1': {'ra': '00h 44m 11.4s', 'dec': '-10d 36’ 34.0”', 'pixel': (None, None)},
            'star2': {'ra': '00h 45m 34.18s', 'dec': '-11d 5’ 42.4”', 'pixel': (None, None)},
            'star3': {'ra': '00h 46m 13.75s', 'dec': '-11d 27’ 8.6”', 'pixel': (None, None)},
            'star4': {'ra': '00h 46m 58.29s', 'dec': '-11d 09’ 46.5”', 'pixel': (None, None)},
        },
        '25OCT2025_0001.png': {
            'star1': {'ra': '00h 38m 33.20s', 'dec': '-10d 41’ 24.2”', 'pixel': (None, None)},
            'star2': {'ra': '00h 39m 43.61s', 'dec': '-11d 9’ 2.8”', 'pixel': (None, None)},
            'star3': {'ra': '00h 36m 51.69s', 'dec': '-11d 7’ 38.5”', 'pixel': (None, None)},
            'star4': {'ra': '00h 37m 1.05s', 'dec': '-11d 24’ 46.8”', 'pixel': (None, None)},
        },
        '26NOV2025_0000.png': {
            'star1': {'ra': '00h 38m 33.20s', 'dec': '-10d 41’ 24.2”', 'pixel': (None, None)},
            'star2': {'ra': '00h 39m 43.61s', 'dec': '-11d 9’ 2.8”', 'pixel': (None, None)},
            'star3': {'ra': '00h 36m 51.69s', 'dec': '-11d 7’ 38.5”', 'pixel': (None, None)},
            'star4': {'ra': '00h 37m 0.84s', 'dec': '-11d 24’ 46.8”', 'pixel': (None, None)},
        },
    }

    # Load pixel positions from CSV
    if os.path.exists('pixel_positions.csv'):
        with open('pixel_positions.csv', 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                img, star, x, y = row['image'], row['star'], float(row['x']), float(row['y'])
                if img in reference_stars and star in reference_stars[img]:
                    reference_stars[img][star]['pixel'] = (x, y)

    # Image pairs for animations
    pairs = [
        ('13OCT2025_0000.png', '14OCT2025_0000.png'),
        ('21OCT2025_0000.png', '23OCT2025_0000.png'),
        ('25OCT2025_0001.png', '26NOV2025_0000.png')
    ]

    # Get pixel positions interactively if not set
    for img_file in processor.image_files:
        stars = reference_stars[img_file]
        detected = processor.detect_stars(processor.images[img_file])
        if len(detected) < 4:
            print(f"Not enough stars detected in {img_file}, skipping interactive selection.")
            continue
        # Use saved pixel positions as initial, or detected if not available
        initial_positions = []
        for star in ['star1', 'star2', 'star3', 'star4']:
            if stars[star]['pixel'][0] is not None:
                initial_positions.append(stars[star]['pixel'])
            else:
                # Fallback to detected, but since loaded, should not happen
                initial_positions.append((detected[len(initial_positions)][0], detected[len(initial_positions)][1]))
        print(f"For {img_file}, drag the red (star1), blue (star2), green (star3), black (star4) X markers to the correct positions.")
        positions = processor.get_pixel_coords_draggable(processor.images[img_file], img_file, initial_positions)
        for i, star in enumerate(['star1', 'star2', 'star3', 'star4']):
            stars[star]['pixel'] = positions[i]
            print(f"Set {star} to {positions[i]}")

    # Compute mappings
    mappings = {}
    for img_file in processor.image_files:
        mappings[img_file] = calculator.compute_mapping(reference_stars[img_file])

    # Refine star4 pixel positions to match known RA/Dec using the mapping from star1,2,3
    for img_file in processor.image_files:
        if 'star4' in reference_stars[img_file] and reference_stars[img_file]['star4']['pixel'][0] is not None:
            mapping = mappings[img_file]
            if mapping is None:
                continue
            star = reference_stars[img_file]['star4']
            known_ra, known_dec = calculator.parse_ra_dec(star['ra'], star['dec'])
            a, b, c = mapping['coeffs_ra']
            d, e, f = mapping['coeffs_dec']
            # Solve: a*x - b*y + c = known_ra
            #        d*x - e*y + f = known_dec
            # So: a*x - b*y = known_ra - c
            #     d*x - e*y = known_dec - f
            import numpy as np
            A = np.array([[a, -b], [d, -e]])
            B = np.array([known_ra - c, known_dec - f])
            try:
                x, y = np.linalg.solve(A, B)
                reference_stars[img_file]['star4']['pixel'] = (int(x), int(y))
                print(f"Refined star4 pixel for {img_file} to ({int(x)}, {int(y)})")
            except np.linalg.LinAlgError:
                print(f"Cannot refine star4 for {img_file}, singular matrix")

    # Run animations
    processor.compute_diffs_and_animate(pairs, reference_stars)

    # Save updated pixel positions to CSV
    with open('pixel_positions.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['image', 'star', 'x', 'y'])
        for img, stars in reference_stars.items():
            for star, data in stars.items():
                x, y = data['pixel']
                writer.writerow([img, star, x, y])
    print("Pixel positions saved to pixel_positions.csv")
    
    return mappings, reference_stars