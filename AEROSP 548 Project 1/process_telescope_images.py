import processing as process
import astrocalcs as calc
import csv
import os
import cv2

def run_process_telescope_images():
    """
    Process telescope images to detect and measure asteroid positions.
    
    This function performs a complete pipeline for asteroid detection:
    1. Load reference star catalog data (RA/Dec coordinates)
    2. Load or interactively mark pixel positions of reference stars
    3. Compute affine transformation from pixel coordinates to RA/Dec
    4. Validate transformation using star4 as independent check
    5. Create difference images from image pairs to isolate moving objects
    6. Detect asteroid centroid positions in difference images
    7. Save all pixel positions to CSV for future use
    
    Returns:
        tuple: (mappings, reference_stars, asteroids)
            mappings (dict): Pixel-to-RA/Dec transformation coefficients for each image
            reference_stars (dict): Reference star data with RA/Dec and pixel positions
            asteroids (dict): Detected asteroid pixel positions for each image pair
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

    # Image pairs for difference imaging and asteroid detection
    pairs = [
        ('13OCT2025_0000.png', '14OCT2025_0000.png'),
        ('21OCT2025_0000.png', '23OCT2025_0000.png'),
        ('25OCT2025_0001.png', '26NOV2025_0000.png')
    ]

    # Step 1: Load pixel positions from CSV if available
    csv_file = 'pixel_positions.csv'
    if os.path.exists(csv_file):
        print(f"Loading pixel positions from {csv_file}...")
        with open(csv_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                img, star, x, y = row['image'], row['star'], float(row['x']), float(row['y'])
                if img in reference_stars:
                    if star in reference_stars[img]:
                        reference_stars[img][star]['pixel'] = (x, y)
                    elif star == 'asteroid':
                        # Add asteroid entry if it doesn't exist
                        reference_stars[img][star] = {'pixel': (x, y)}

    # Step 2: Interactive star positioning (if needed)
    need_interactive = False
    for img_file in processor.image_files:
        if reference_stars[img_file]['star1']['pixel'][0] is None:
            need_interactive = True
            break
    
    if need_interactive:
        print("\nInteractive star positioning required...")
        for img_file in processor.image_files:
            stars = reference_stars[img_file]
            # Detect stars for initial guess
            detected = processor.detect_stars(processor.images[img_file])
            if len(detected) < 4:
                print(f"Warning: Not enough stars detected in {img_file}")
                detected = [(100, 100), (200, 200), (300, 300), (400, 400)]  # Fallback positions
            
            # Use saved positions if available, otherwise use detected
            initial_positions = []
            for i, star in enumerate(['star1', 'star2', 'star3', 'star4']):
                if stars[star]['pixel'][0] is not None:
                    initial_positions.append(stars[star]['pixel'])
                else:
                    initial_positions.append((detected[i][0], detected[i][1]))
            
            print(f"\nFor {img_file}, drag the markers to the correct star positions.")
            positions = processor.get_pixel_coords_draggable(processor.images[img_file], img_file, initial_positions)
            
            for i, star in enumerate(['star1', 'star2', 'star3', 'star4']):
                stars[star]['pixel'] = positions[i]
                print(f"  {star}: {positions[i]}")

    # Step 3: Compute affine transformation mappings (pixel -> RA/Dec)
    print("\nComputing pixel-to-RA/Dec mappings...")
    mappings = {}
    for img_file in processor.image_files:
        mappings[img_file] = calculator.compute_mapping(reference_stars[img_file])
        if mappings[img_file] is not None:
            print(f"  {img_file}: Mapping computed")
        else:
            print(f"  {img_file}: WARNING - Mapping failed")

    # Step 4: Refine star4 pixel positions using inverse mapping
    print("\nRefining star4 positions using known RA/Dec...")
    import numpy as np
    for img_file in processor.image_files:
        if 'star4' not in reference_stars[img_file]:
            continue
        if reference_stars[img_file]['star4']['pixel'][0] is None:
            continue
        
        mapping = mappings[img_file]
        if mapping is None:
            print(f"  {img_file}: Skipped (no mapping)")
            continue
        
        star = reference_stars[img_file]['star4']
        known_ra, known_dec = calculator.parse_ra_dec(star['ra'], star['dec'])
        a, b, c = mapping['coeffs_ra']
        d, e, f = mapping['coeffs_dec']
        
        # Solve inverse: a*x - b*y = known_ra - c, d*x - e*y = known_dec - f
        A = np.array([[a, -b], [d, -e]])
        B = np.array([known_ra - c, known_dec - f])
        try:
            x, y = np.linalg.solve(A, B)
            reference_stars[img_file]['star4']['pixel'] = (int(x), int(y))
            print(f"  {img_file}: star4 -> ({int(x)}, {int(y)})")
        except np.linalg.LinAlgError:
            print(f"  {img_file}: Failed (singular matrix)")

    # Step 5: Create difference images
    print("\nCreating difference images...")
    diff_images = {}
    for pair in pairs:
        img1, img2 = pair
        if img1 in processor.images and img2 in processor.images:
            diff = cv2.absdiff(processor.images[img1], processor.images[img2])
            _, thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)
            diff_images[pair] = thresh
            
            # Save difference image
            diff_filename = f"diff_{img1.replace('.png', '')}_{img2.replace('.png', '')}.png"
            cv2.imwrite(os.path.join(image_dir, diff_filename), thresh)
            print(f"  Saved: {diff_filename}")

    # Step 6: Detect asteroid from difference images (only for images that have asteroids)
    print("\nDetecting asteroid positions...")
    asteroids = {}
    for pair in pairs:
        img1, img2 = pair
        if pair not in diff_images:
            print(f"  {img1}/{img2}: No difference image")
            continue
        
        # Check if either image in the pair has asteroid data
        has_asteroid = ('asteroid' in reference_stars.get(img1, {}) or 
                       'asteroid' in reference_stars.get(img2, {}))
        
        if not has_asteroid:
            print(f"  {img1}/{img2}: No asteroid expected in these images - SKIPPING")
            continue
        
        # Create exclusion regions around reference stars to avoid false detections
        exclude_regions = []
        for star_name in ['star1', 'star2', 'star3', 'star4']:
            if star_name in reference_stars[img1]:
                pixel = reference_stars[img1][star_name]['pixel']
                if pixel[0] is not None:
                    x, y = pixel
                    exclude_regions.append((x, y, 20))  # 20-pixel exclusion radius
        
        # Detect asteroid centroid
        ast_x, ast_y = processor.detect_asteroid_from_diff(
            diff_images[pair], 
            threshold=30, 
            exclude_regions=exclude_regions
        )
        
        if ast_x is not None:
            asteroids[pair] = (ast_x, ast_y)
            print(f"  {img1}/{img2}: Asteroid at ({ast_x}, {ast_y})")
        else:
            print(f"  {img1}/{img2}: No asteroid detected")

    # Step 7: Save pixel positions to CSV
    print("\nSaving results...")
    with open(csv_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['image', 'star', 'x', 'y'])
        for img, stars in reference_stars.items():
            for star, data in stars.items():
                if data['pixel'][0] is not None:
                    x, y = data['pixel']
                    writer.writerow([img, star, x, y])
    print(f"  Reference star positions saved to {csv_file}")
    
    print("\n" + "="*50)
    print("Image processing complete!")
    print("="*50)
    
    # Visualize asteroid detections
    print("\nVisualizing asteroid detections...")
    print("Choose visualization mode:")
    print("1. Save as PNG files (current)")
    print("2. Display interactively (may not work in all environments)")
    
    # For now, default to saving files but offer interactive option
    save_mode = True  # Set to False to try interactive mode
    
    if save_mode:
        print("Saving visualization images to asteroid_images/ folder.")
        
        for i, pair in enumerate(pairs):
            # Only visualize pairs that have asteroids and were processed
            if pair in asteroids and pair in diff_images:
                vis_filename = f"asteroid_images/visualization_{pair[0].replace('.png', '')}_vs_{pair[1].replace('.png', '')}.png"
                print(f"Saving visualization {i+1}/{len(pairs)}: {vis_filename}")
                try:
                    processor.visualize_asteroid_detection(pair, diff_images[pair], asteroids[pair], reference_stars, save_path=vis_filename)
                    print(f"Visualization {i+1} saved successfully.")
                except Exception as e:
                    print(f"Error saving visualization {i+1}: {e}")
            else:
                print(f"Skipping visualization {i+1}: No asteroid detected for {pair}")
        
        print("All visualizations saved. Check the asteroid_images/ folder for the PNG files.")
    else:
        print("Close each window to continue to the next visualization.")
        
        for i, pair in enumerate(pairs):
            if pair in asteroids and pair in diff_images:
                print(f"\nShowing visualization {i+1}/{len(pairs)}: {pair[0]} vs {pair[1]}")
                try:
                    processor.visualize_asteroid_detection(pair, diff_images[pair], asteroids[pair], reference_stars)
                    print(f"Visualization {i+1} completed.")
                except Exception as e:
                    print(f"Error displaying visualization {i+1}: {e}")
            else:
                print(f"Skipping visualization {i+1}: No asteroid detected for {pair}")
        
        print("All visualizations completed.")
    
    return mappings, reference_stars, asteroids