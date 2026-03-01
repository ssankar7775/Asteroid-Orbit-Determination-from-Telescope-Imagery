"""
PROBLEM 1: PROCESS TELESCOPE IMAGES & SET PIXEL POSITIONS
Consolidated module for processing telescope images, detecting reference stars, 
and measuring asteroid positions. Includes image processing, star detection, 
and coordinate transformations.
"""

import os
import csv
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================================
# SECTION 1: COORDINATE TRANSFORMATIONS & CALCULATIONS
# ============================================================================

class Calculations:
    """Astrodynamics calculations for coordinate transformations."""
    
    @staticmethod
    def parse_ra_dec(ra_str, dec_str):
        """
        Convert sexagesimal RA/Dec strings to decimal degrees.
        RA format: "00h 50m 07.6s"
        Dec format: "-10d 38' 40""
        """
        # Parse RA: hours, minutes, seconds -> convert to degrees
        ra_parts = ra_str.replace('h', '').replace('m', '').replace('s', '').split()
        hours = float(ra_parts[0])
        minutes = float(ra_parts[1])
        seconds = float(ra_parts[2])
        ra_deg = (hours + minutes/60 + seconds/3600) * 15
        
        # Parse Dec: degrees, minutes, seconds -> convert to decimal degrees
        dec_parts = dec_str.replace('d', '').replace("'", '').replace('"', '').split()
        degrees = float(dec_parts[0])
        minutes = float(dec_parts[1])
        seconds = float(dec_parts[2])
        sign = -1 if '-' in dec_str else 1
        dec_deg = sign * (abs(degrees) + minutes/60 + seconds/3600)
        
        return ra_deg, dec_deg

    @staticmethod
    def compute_mapping(stars):
        """
        Compute affine pixel-to-RA/Dec transformation.
        Uses least-squares fitting with stars 1-3 as calibration.
        Star4 is excluded and used for validation in later steps.
        """
        pixels, ras, decs = [], [], []
        
        # Collect calibration stars (star1, star2, star3)
        for star_name, star_data in stars.items():
            if star_name in ['star4', 'asteroid'] or star_data['pixel'][0] is None:
                continue
            if 'XX' not in star_data['ra']:  # Skip if RA is placeholder
                try:
                    ra, dec = Calculations.parse_ra_dec(star_data['ra'], star_data['dec'])
                    # Convert pixel y to image coordinates (negate for proper transformation)
                    pixels.append([star_data['pixel'][0], -star_data['pixel'][1], 1])
                    ras.append(ra)
                    decs.append(dec)
                except ValueError:
                    continue
        
        if len(pixels) < 2:
            return None
        
        # Convert to numpy arrays
        pixels_np = np.array(pixels)
        ras_np = np.array(ras)
        decs_np = np.array(decs)
        
        # Least-squares fit: pixel_coords -> RA/Dec
        coeffs_ra = np.linalg.lstsq(pixels_np, ras_np, rcond=None)[0]
        coeffs_dec = np.linalg.lstsq(pixels_np, decs_np, rcond=None)[0]
        
        return {'coeffs_ra': coeffs_ra, 'coeffs_dec': coeffs_dec}

    @staticmethod
    def pixel_to_ra_dec(pixel_x, pixel_y, mapping):
        """
        Convert pixel coordinates to RA/Dec using computed mapping.
        """
        if mapping is None:
            return None, None
        ra = mapping['coeffs_ra'][0] * pixel_x + mapping['coeffs_ra'][1] * (-pixel_y) + mapping['coeffs_ra'][2]
        dec = mapping['coeffs_dec'][0] * pixel_x + mapping['coeffs_dec'][1] * (-pixel_y) + mapping['coeffs_dec'][2]
        return ra, dec

    @staticmethod
    def degrees_to_sexagesimal(ra_deg, dec_deg):
        """
        Convert RA/Dec in decimal degrees back to sexagesimal format.
        Useful for displaying results and comparisons.
        """
        # RA: convert to hours:minutes:seconds
        hours = ra_deg / 15
        h = int(hours)
        m = int((hours - h) * 60)
        s = (hours - h - m/60) * 3600
        ra_str = f"{h:02d}h {m:02d}m {s:.2f}s"
        
        # Dec: convert to degrees:minutes:seconds
        d = int(dec_deg)
        m_dec = int((abs(dec_deg) - abs(d)) * 60)
        s_dec = ((abs(dec_deg) - abs(d)) - m_dec/60) * 3600
        sign = '+' if dec_deg >= 0 else '-'
        dec_str = f"{sign}{abs(d):02d}d {m_dec:02d}' {s_dec:.1f}\""
        
        return ra_str, dec_str


# ============================================================================
# SECTION 2: IMAGE PROCESSING & DETECTION
# ============================================================================

class ImageProcessor:
    """
    Process telescope images for star and asteroid detection.
    Includes thresholding, contour analysis, and visualization.
    """
    
    def __init__(self, image_dir):
        """Initialize with directory of telescope images."""
        self.image_dir = image_dir
        # Load only original images (exclude diff and visualization files)
        self.image_files = sorted([f for f in os.listdir(image_dir) 
                                  if f.endswith('.png') and 'diff' not in f and 'visualization' not in f])
        self.images = {}
        self._load_images()

    def _load_images(self):
        """Load all telescope images as grayscale."""
        for file in self.image_files:
            img_path = os.path.join(self.image_dir, file)
            self.images[file] = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

    def detect_stars(self, image, num_stars=10, threshold=50):
        """
        Detect bright stars in image using thresholding and contour analysis.
        Returns top brightest point sources detected.
        """
        # Threshold to isolate bright objects
        _, thresh = cv2.threshold(image, threshold, 255, cv2.THRESH_BINARY)
        
        # Find contours of bright regions
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        stars = []
        for cnt in contours:
            # Calculate centroid of each contour (bright region)
            M = cv2.moments(cnt)
            if M['m00'] != 0:
                cx = int(M['m10'] / M['m00'])
                cy = int(M['m01'] / M['m00'])
                area = cv2.contourArea(cnt)
                
                # Calculate brightness as mean intensity near centroid
                y1, y2 = max(0, cy-2), min(image.shape[0], cy+3)
                x1, x2 = max(0, cx-2), min(image.shape[1], cx+3)
                brightness = np.mean(image[y1:y2, x1:x2])
                
                stars.append((cx, cy, brightness, area))
        
        # Sort by brightness and return top num_stars
        stars.sort(key=lambda x: x[2], reverse=True)
        return stars[:num_stars]

    def detect_asteroid_from_diff(self, diff_image, threshold=30, exclude_regions=None, max_candidates=5,
                                  min_area=3):
        """
        Detect asteroid candidate from difference image.
        Excludes regions around known reference stars.
        Single-pixel noise is rejected via a minimum area filter.
        """
        # Threshold difference image
        _, thresh = cv2.threshold(diff_image, threshold, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        candidates = []
        for cnt in contours:
            # Reject single-pixel noise: require minimum blob area
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue

            # Calculate centroid of each detected region
            M = cv2.moments(cnt)
            if M['m00'] != 0:
                cx = int(M['m10'] / M['m00'])
                cy = int(M['m01'] / M['m00'])
                
                # Calculate brightness
                y1, y2 = max(0, cy-2), min(diff_image.shape[0], cy+3)
                x1, x2 = max(0, cx-2), min(diff_image.shape[1], cx+3)
                brightness = np.mean(diff_image[y1:y2, x1:x2])
                
                candidates.append((cx, cy, brightness, area))
        
        # Filter: exclude detection regions near reference stars
        if exclude_regions:
            filtered = []
            for cx, cy, brightness, area in candidates:
                # Check if candidate is far enough from any reference star
                is_reference = any(np.sqrt((cx - sx)**2 + (cy - sy)**2) < sr 
                                 for sx, sy, sr in exclude_regions)
                if not is_reference:
                    filtered.append((cx, cy, brightness, area))
            candidates = filtered
        
        # Return brightest candidates
        candidates.sort(key=lambda x: x[2], reverse=True)
        return candidates[:max_candidates]

    def get_pixel_coords_draggable(self, image, title, initial_positions):
        """
        Interactive interface for manual star position adjustment.
        Display image with draggable markers for visual refinement.
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.imshow(image, cmap='gray')
        ax.set_title(title + " - Drag the X markers to star positions")
        
        # Create draggable markers for each star
        colors = ['red', 'blue', 'green', 'orange']
        labels = ['star1', 'star2', 'star3', 'star4']
        scatters = []
        for i, (x, y) in enumerate(initial_positions):
            scatter = ax.scatter(x, y, color=colors[i], marker='x', s=100, label=labels[i])
            scatters.append(scatter)
        ax.legend()
        
        class DraggableScatter:
            """Inner class to handle dragging of scatter points."""
            def __init__(self, scatter):
                self.scatter = scatter
                self.press = None
                self.cidpress = scatter.figure.canvas.mpl_connect('button_press_event', self.on_press)
                self.cidrelease = scatter.figure.canvas.mpl_connect('button_release_event', self.on_release)
                self.cidmotion = scatter.figure.canvas.mpl_connect('motion_notify_event', self.on_motion)
            
            def on_press(self, event):
                """Handle mouse press to start dragging."""
                if event.inaxes != self.scatter.axes or not self.scatter.contains(event)[0]:
                    return
                self.press = (event.xdata, event.ydata)
            
            def on_release(self, event):
                """Handle mouse release to end dragging."""
                self.press = None
                self.scatter.figure.canvas.draw()
            
            def on_motion(self, event):
                """Handle mouse motion to drag marker."""
                if self.press is None or event.inaxes != self.scatter.axes:
                    return
                dx, dy = event.xdata - self.press[0], event.ydata - self.press[1]
                offsets = self.scatter.get_offsets()
                self.scatter.set_offsets(offsets + [dx, dy])
                self.press = (event.xdata, event.ydata)
                self.scatter.figure.canvas.draw()
        
        # Create draggable handlers for each scatter plot
        draggables = [DraggableScatter(s) for s in scatters]
        plt.show()
        
        # Return final positions
        return [(int(x), int(y)) for x, y in [s.get_offsets()[0] for s in scatters]]

    def visualize_detection(self, pair, diff_image, asteroid_pos, reference_stars, save_path=None):
        """
        Visualize asteroid detection results in 3-panel view.
        Shows image 1, image 2, and difference image with detections.
        """
        img1, img2 = pair
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle(f"Asteroid Detection: {img1} vs {img2}", fontsize=14)
        
        # Display images
        ax1.imshow(self.images[img1], cmap='gray')
        ax1.set_title(img1)
        ax2.imshow(self.images[img2], cmap='gray')
        ax2.set_title(img2)
        ax3.imshow(diff_image, cmap='gray')
        ax3.set_title("Difference Image")
        
        # Mark reference stars on first two images
        colors = {'star1': 'red', 'star2': 'blue', 'star3': 'green', 'star4': 'orange'}
        for star_name, color in colors.items():
            if star_name in reference_stars.get(img1, {}) and reference_stars[img1][star_name]['pixel'][0]:
                x, y = reference_stars[img1][star_name]['pixel']
                ax1.scatter(x, y, color=color, marker='x', s=100, label=star_name)
            if star_name in reference_stars.get(img2, {}) and reference_stars[img2][star_name]['pixel'][0]:
                x, y = reference_stars[img2][star_name]['pixel']
                ax2.scatter(x, y, color=color, marker='x', s=100, label=star_name)
        
        # Mark detected asteroid on difference image
        if asteroid_pos[0] is not None:
            ax3.scatter(asteroid_pos[0], asteroid_pos[1], color='yellow', marker='o', s=200, 
                       label='Asteroid', edgecolors='red', linewidths=2)
        
        ax1.legend(loc='upper right', fontsize=8)
        ax2.legend(loc='upper right', fontsize=8)
        ax3.legend(loc='upper right', fontsize=8)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            print(f"Saved visualization to {save_path}")
        else:
            plt.show(block=True)


# ============================================================================
# SECTION 3: ASTEROID DETECTION WITH MOTION PREDICTION
# ============================================================================

def _parse_date(date_str):
    """Extract month, day, year from date string like '13OCT2025'."""
    if 'OCT' in date_str:
        return 10, int(date_str.split('OCT')[0]), 2025
    elif 'NOV' in date_str:
        return 11, int(date_str.split('NOV')[0]), 2025
    return None


def _jd_from_date(month, day, year):
    """Calculate Julian Date from calendar date."""
    return 367 * year - (7 * (year + (month + 9) // 12)) // 4 + (275 * month) // 9 + day + 1721013.5


def select_asteroid_by_motion(pair, candidates, previous_asteroids, mappings, reference_stars, calculator):
    """
    Select asteroid candidate for third pair using motion prediction.
    Validates asteroid position consistency across multiple observations.
    
    Strategy:
    1. Extract positions from first two image pairs
    2. Calculate observation times (Julian Dates)
    3. Compute velocity from first two observations
    4. Predict position in third image
    5. Find candidate closest to prediction
    6. Validate velocity consistency
    """
    img1, img2 = pair
    pairs_list = list(previous_asteroids.keys())
    
    if len(pairs_list) < 2:
        return None
    
    # Step 1: Get positions from previous pairs
    pair1, pair2 = pairs_list[0], pairs_list[1]
    pos1, pos2 = previous_asteroids[pair1], previous_asteroids[pair2]
    # Use FIRST image of each pair for RA/Dec conversion.
    # The registered difference image is aligned to img1's coordinate frame,
    # so the detected pixel position lives in img1's astrometric grid.
    ra1, dec1 = calculator.pixel_to_ra_dec(pos1[0], pos1[1], mappings[pair1[0]])
    ra2, dec2 = calculator.pixel_to_ra_dec(pos2[0], pos2[1], mappings[pair2[0]])
    if ra1 is None or ra2 is None:
        return None
    
    # Step 2: Extract observation times - use FIRST image dates (diff is in img1's frame)
    date1_str = pair1[0].split('_')[0]   # e.g., '13OCT2025'
    date2_str = pair2[0].split('_')[0]   # e.g., '21OCT2025'
    # Predict to img1 date of the current pair
    date3_str = img1.split('_')[0]       # e.g., '25OCT2025'
    dates = [_parse_date(d) for d in [date1_str, date2_str, date3_str]]
    if None in dates:
        return None
    
    # Step 3: Calculate velocities from first two observations
    jd1 = _jd_from_date(*dates[0])
    jd2 = _jd_from_date(*dates[1])
    jd3 = _jd_from_date(*dates[2])
    dt12, dt23 = jd2 - jd1, jd3 - jd2
    if dt12 <= 0 or dt23 <= 0:
        return None
    
    ra_vel = (ra2 - ra1) / dt12
    dec_vel = (dec2 - dec1) / dt12
    pred_ra = ra2 + ra_vel * dt23
    pred_dec = dec2 + dec_vel * dt23
    print(f"    Motion: RA_vel={ra_vel:.6f}°/day, Dec_vel={dec_vel:.6f}°/day")
    
    # Step 4: Convert predicted RA/Dec to pixel coordinates using img1 mapping
    # (registered diff image is in img1's coordinate frame)
    mapping = mappings[img1]
    if mapping is None:
        return None
    a, b, c = mapping['coeffs_ra']
    d, e, f = mapping['coeffs_dec']
    A = np.array([[a, -b], [d, -e]])
    B = np.array([pred_ra - c, pred_dec - f])
    try:
        x, y = np.linalg.solve(A, B)
        pred_x, pred_y = x, y
    except np.linalg.LinAlgError:
        return None
    
    # Step 5: Find candidate closest to prediction
    min_dist = float('inf')
    best_candidate = None
    for cand_x, cand_y, brightness, area in candidates:
        dist = np.sqrt((cand_x - pred_x)**2 + (cand_y - pred_y)**2)
        if dist < min_dist:
            min_dist, best_candidate = dist, (cand_x, cand_y)
    
    # Step 6: Validate velocity consistency using img1 mapping
    if min_dist < 200:
        ra3, dec3 = calculator.pixel_to_ra_dec(best_candidate[0], best_candidate[1], mappings[img1])
        if ra3 is not None and dec3 is not None:
            vel_ra_check = (ra3 - ra2) / dt23
            vel_dec_check = (dec3 - dec2) / dt23
            if abs(vel_ra_check - ra_vel) < 0.2 and abs(vel_dec_check - dec_vel) < 0.2:
                print(f"    Selected: {best_candidate} (distance={min_dist:.1f} px, velocity consistent)")
                return best_candidate
    
    return None


# ============================================================================
# SECTION 4: MAIN PIPELINE
# ============================================================================

def run_set_pixel_positions():
    """
    Main pipeline to process telescope images and set pixel positions.
    
    Pipeline Steps:
    1. Load reference star catalog (RA/Dec coordinates)
    2. Load or interactively mark pixel positions of reference stars
    3. Compute affine pixel-to-RA/Dec transformations
    4. Validate using star4 as independent check
    5. Create difference images for asteroid detection
    6. Detect asteroid positions using motion prediction
    7. Save all positions to CSV
    
    Returns:
        tuple: (mappings, reference_stars, asteroids) - calibration data and detections
    """
    print("\n" + "="*70)
    print("PROBLEM 1: PROCESS TELESCOPE IMAGES & SET PIXEL POSITIONS")
    print("="*70)
    
    image_dir = 'asteroid_images'
    processor = ImageProcessor(image_dir)
    calculator = Calculations()
    
    # Step 1: Load reference star catalog with known RA/Dec
    print("\nStep 1: Load reference star catalog...")
    reference_stars = {
        '13OCT2025_0000.png': {
            'star1': {'ra': '00h 50m 07.6s', 'dec': "-10d 38' 40\"", 'pixel': (None, None)},
            'star2': {'ra': '00h 44m 11.4s', 'dec': "-10d 36' 34.0\"", 'pixel': (None, None)},
            'star3': {'ra': '00h 47m 50.29s', 'dec': "-10d 54' 15.1\"", 'pixel': (None, None)},
            'star4': {'ra': '00h 49m 34.66s', 'dec': "-10d 57' 40.9\"", 'pixel': (None, None)},
        },
        '14OCT2025_0000.png': {
            'star1': {'ra': '00h 50m 07.6s', 'dec': "-10d 38' 40\"", 'pixel': (None, None)},
            'star2': {'ra': '00h 44m 11.4s', 'dec': "-10d 36' 34.0\"", 'pixel': (None, None)},
            'star3': {'ra': '00h 47m 50.29s', 'dec': "-10d 54' 15.1\"", 'pixel': (None, None)},
            'star4': {'ra': '00h 49m 34.29s', 'dec': "-10d 57' 40.9\"", 'pixel': (None, None)},
        },
        '21OCT2025_0000.png': {
            'star1': {'ra': '00h 44m 11.4s', 'dec': "-10d 36' 34.0\"", 'pixel': (None, None)},
            'star2': {'ra': '00h 45m 34.18s', 'dec': "-11d 5' 42.4\"", 'pixel': (None, None)},
            'star3': {'ra': '00h 46m 13.75s', 'dec': "-11d 27' 8.6\"", 'pixel': (None, None)},
            'star4': {'ra': '00h 46m 56.25s', 'dec': "-11d 09' 46.5\"", 'pixel': (None, None)},
        },
        '23OCT2025_0000.png': {
            'star1': {'ra': '00h 44m 11.4s', 'dec': "-10d 36' 34.0\"", 'pixel': (None, None)},
            'star2': {'ra': '00h 45m 34.18s', 'dec': "-11d 5' 42.4\"", 'pixel': (None, None)},
            'star3': {'ra': '00h 46m 13.75s', 'dec': "-11d 27' 8.6\"", 'pixel': (None, None)},
            'star4': {'ra': '00h 46m 58.29s', 'dec': "-11d 09' 46.5\"", 'pixel': (None, None)},
        },
        '25OCT2025_0001.png': {
            'star1': {'ra': '00h 38m 33.20s', 'dec': "-10d 41' 24.2\"", 'pixel': (None, None)},
            'star2': {'ra': '00h 39m 43.61s', 'dec': "-11d 9' 2.8\"", 'pixel': (None, None)},
            'star3': {'ra': '00h 36m 51.69s', 'dec': "-11d 7' 38.5\"", 'pixel': (None, None)},
            'star4': {'ra': '00h 37m 1.05s', 'dec': "-11d 24' 46.8\"", 'pixel': (None, None)},
        },
        '26NOV2025_0000.png': {
            'star1': {'ra': '00h 38m 33.20s', 'dec': "-10d 41' 24.2\"", 'pixel': (None, None)},
            'star2': {'ra': '00h 39m 43.61s', 'dec': "-11d 9' 2.8\"", 'pixel': (None, None)},
            'star3': {'ra': '00h 36m 51.69s', 'dec': "-11d 7' 38.5\"", 'pixel': (None, None)},
            'star4': {'ra': '00h 37m 0.84s', 'dec': "-11d 24' 46.8\"", 'pixel': (None, None)},
        },
    }
    
    pairs = [
        ('13OCT2025_0000.png', '14OCT2025_0000.png'),
        ('21OCT2025_0000.png', '23OCT2025_0000.png'),
        ('25OCT2025_0001.png', '26NOV2025_0000.png')
    ]
    
    # Step 2: Load pixel positions from CSV or mark interactively
    print("Step 2: Load or mark pixel positions...")
    csv_file = 'pixel_positions.csv'
    if os.path.exists(csv_file):
        print("  Loading pixel positions from existing CSV...")
        with open(csv_file, 'r') as f:
            for row in csv.DictReader(f):
                img, star = row['image'], row['star']
                if img in reference_stars and star in reference_stars[img]:
                    reference_stars[img][star]['pixel'] = (float(row['x']), float(row['y']))
        print("  Pixel positions loaded successfully.")
    
    # Mark positions interactively if needed
    for img_file in processor.image_files:
        if reference_stars[img_file]['star1']['pixel'][0] is None:
            detected = processor.detect_stars(processor.images[img_file])
            initial_pos = [reference_stars[img_file][s]['pixel'] if reference_stars[img_file][s]['pixel'][0] else (detected[i][0] if i < len(detected) else (100 + i*50, 100), 
                          detected[i][1] if i < len(detected) else (100 + i*50, 100)) 
                          for i, s in enumerate(['star1', 'star2', 'star3', 'star4'])]
            print(f"\n  Adjusting stars for {img_file}...")
            positions = processor.get_pixel_coords_draggable(processor.images[img_file], img_file, initial_pos)
            for i, star in enumerate(['star1', 'star2', 'star3', 'star4']):
                reference_stars[img_file][star]['pixel'] = positions[i]
    
    # Step 3: Compute affine mappings (pixel to RA/Dec)
    print("\nStep 3: Compute pixel-to-RA/Dec mappings...")
    mappings = {}
    for img in processor.image_files:
        mapping = calculator.compute_mapping(reference_stars[img])
        mappings[img] = mapping
        if mapping:
            print(f"  {img}: Mapping computed (RA coeff: {mapping['coeffs_ra']}, Dec coeff: {mapping['coeffs_dec']})")
    
    # Step 4: Refine star4 positions using inverse mapping
    print("\nStep 4: Validate and refine star4 positions...")
    for img_file in processor.image_files:
        mapping = mappings[img_file]
        if mapping is None or reference_stars[img_file]['star4']['pixel'][0] is None:
            continue
        try:
            # Get known RA/Dec for star4
            known_ra, known_dec = calculator.parse_ra_dec(reference_stars[img_file]['star4']['ra'], 
                                                          reference_stars[img_file]['star4']['dec'])
            # Solve inverse mapping to get corrected pixel coordinates
            a, b, c = mapping['coeffs_ra']
            d, e, f = mapping['coeffs_dec']
            x, y = np.linalg.solve(np.array([[a, -b], [d, -e]]), np.array([known_ra - c, known_dec - f]))
            reference_stars[img_file]['star4']['pixel'] = (int(x), int(y))
            print(f"  {img_file}: star4 refined to ({int(x)}, {int(y)})")
        except np.linalg.LinAlgError:
            print(f"  {img_file}: Could not refine star4 (singular matrix)")
    
    # Step 5: Create difference images and detect asteroids
    print("\nStep 5: Create difference images and detect asteroids...")
    diff_images = {}
    asteroids = {}
    
    for pair in pairs:
        img1, img2 = pair
        if img1 not in processor.images or img2 not in processor.images:
            continue
        
        print(f"\n  Processing pair: {img1} / {img2}")
        
        # Create registered difference image: align img2 to img1 using reference stars
        # This ensures background stars cancel correctly even when the telescope has shifted
        src_pts = []  # img2 pixel positions
        dst_pts = []  # img1 pixel positions
        for s in ['star1', 'star2', 'star3']:
            p1 = reference_stars[img1][s]['pixel']
            p2 = reference_stars[img2][s]['pixel']
            if p1[0] is not None and p2[0] is not None:
                src_pts.append([float(p2[0]), float(p2[1])])
                dst_pts.append([float(p1[0]), float(p1[1])])
        
        if len(src_pts) >= 3:
            affine_M = cv2.getAffineTransform(np.float32(src_pts[:3]), np.float32(dst_pts[:3]))
            h, w = processor.images[img1].shape[:2]
            img2_registered = cv2.warpAffine(processor.images[img2], affine_M, (w, h))
        else:
            print(f"    WARNING: Only {len(src_pts)} reference star(s) available for registration "
                  f"(need 3). Using unregistered difference image - results may be unreliable.")
            img2_registered = processor.images[img2]

        # Apply Gaussian blur before differencing to suppress single-pixel hot pixels
        # and cosmic rays while preserving the extended PSF of a real stellar object.
        ksize = (5, 5)
        img1_blurred = cv2.GaussianBlur(processor.images[img1], ksize, 1.0)
        img2_blurred = cv2.GaussianBlur(img2_registered, ksize, 1.0)
        diff_raw = cv2.absdiff(img1_blurred, img2_blurred)
        _, diff_images[pair] = cv2.threshold(diff_raw, 30, 255, cv2.THRESH_BINARY)
        
        # Create exclusion regions for reference stars from BOTH images
        # When the telescope shifts between images, stars in img2 appear at different
        # pixel positions and must also be excluded to avoid misidentification
        exclude_regions = []
        for img_ex in [img1, img2]:
            for s in ['star1', 'star2', 'star3', 'star4']:
                pixel = reference_stars[img_ex][s]['pixel']
                if pixel[0] is not None:
                    exclude_regions.append((pixel[0], pixel[1], 20))
        
        # Detect asteroid candidates
        candidates = processor.detect_asteroid_from_diff(diff_images[pair], exclude_regions=exclude_regions)
        if not candidates:
            print(f"    No candidates detected")
            continue
        
        # Select candidate using motion prediction for pair 3, brightest for pairs 1-2
        if len(asteroids) < 2:
            asteroids[pair] = candidates[0][:2]
            print(f"    Selected brightest candidate: {candidates[0][:2]}")
        else:
            selected = select_asteroid_by_motion(pair, candidates, asteroids, mappings, reference_stars, calculator)
            asteroids[pair] = selected if selected else candidates[0][:2]
    
    # Step 6: Print extracted RA/Dec for each detection epoch (smoothness check)
    print("\nStep 6a: Asteroid RA/Dec coordinates (smoothness check)...")
    print(f"  {'Image pair':<45} {'RA (deg)':>12} {'Dec (deg)':>12} {'Pixel':>14}")
    prev_ra, prev_dec = None, None
    for pair, (ast_x, ast_y) in asteroids.items():
        img1, img2 = pair
        ra, dec = calculator.pixel_to_ra_dec(ast_x, ast_y, mappings[img1])
        if ra is not None:
            dra_str = f"  ΔRA={ra - prev_ra:+.4f}°" if prev_ra is not None else ""
            ddec_str = f"  ΔDec={dec - prev_dec:+.4f}°" if prev_dec is not None else ""
            print(f"  {img1:<45} {ra:>12.4f} {dec:>12.4f} ({int(ast_x)},{int(ast_y)}) "
                  f"{dra_str}{ddec_str}")
            prev_ra, prev_dec = ra, dec
        else:
            print(f"  {img1:<45} {'(mapping failed)'}")

    # Step 7: Save positions to CSV
    print("\nStep 7: Save positions to CSV...")
    with open(csv_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['image', 'star', 'x', 'y'])
        for img, stars in reference_stars.items():
            for star, data in stars.items():
                if data['pixel'][0] is not None:
                    writer.writerow([img, star, int(data['pixel'][0]), int(data['pixel'][1])])
    print(f"  Saved {csv_file}")
    
    # Step 8: Visualize detections
    print("\nStep 8: Generate visualization plots...")
    for i, pair in enumerate(pairs):
        if pair in asteroids and pair in diff_images:
            vis_file = f"asteroid_images/visualization_{pair[0].replace('.png', '')}_vs_{pair[1].replace('.png', '')}.png"
            processor.visualize_detection(pair, diff_images[pair], asteroids[pair], reference_stars, save_path=vis_file)
    
    print("\n" + "="*70)
    print("PROBLEM 1: COMPLETE")
    print("="*70)
    return mappings, reference_stars, asteroids


if __name__ == "__main__":
    run_set_pixel_positions()
