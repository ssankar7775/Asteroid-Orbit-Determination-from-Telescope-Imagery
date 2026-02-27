"""
Interactive Pixel Position Setter for Reference Stars and Asteroid

This script allows you to manually set pixel positions for reference stars (star1-star4)
and the asteroid in each telescope image by dragging markers to the center of each object.

Usage:
    python set_pixel_positions.py

The script will:
1. Load each telescope image
2. Display draggable markers for star1 (red), star2 (blue), star3 (green), star4 (orange), asteroid (yellow)
3. Allow you to drag markers to correct positions
4. Save all positions to pixel_positions.csv when done

Controls:
- Drag markers to position them over star centers and asteroid
- Close the window to save and move to next image
- The script will process all images sequentially
"""

import os
import csv
import numpy as np
import matplotlib.pyplot as plt
import cv2

class InteractiveStarPositioner:
    def __init__(self, image_dir='asteroid_images'):
        self.image_dir = image_dir
        # Only load original telescope images
        self.image_files = [f for f in os.listdir(image_dir)
                           if f.endswith('.png') and 'diff' not in f and 'visualization' not in f]
        self.image_files.sort()
        print(f"Images to process: {self.image_files}")
        self.images = {}
        self.load_images()

        # Reference stars and asteroid data structure
        self.reference_stars = {
            '13OCT2025_0000.png': {
                'star1': {'ra': '00h 50m 07.6s', 'dec': '-10d 38’ 40”', 'pixel': (None, None)},
                'star2': {'ra': '00h 44m 11.4s', 'dec': '-10d 36’ 34.0”', 'pixel': (None, None)},
                'star3': {'ra': '00h 47m 50.29s', 'dec': '-10d 54’ 15.1”', 'pixel': (None, None)},
                'star4': {'ra': '00h 49m 34.66s', 'dec': '-10d 57’ 40.9”', 'pixel': (None, None)},
                'asteroid': {'pixel': (None, None)},
            },
            '14OCT2025_0000.png': {
                'star1': {'ra': '00h 50m 07.6s', 'dec': '-10d 38’ 40”', 'pixel': (None, None)},
                'star2': {'ra': '00h 44m 11.4s', 'dec': '-10d 36’ 34.0”', 'pixel': (None, None)},
                'star3': {'ra': '00h 47m 50.29s', 'dec': '-10d 54’ 15.1”', 'pixel': (None, None)},
                'star4': {'ra': '00h 49m 34.29s', 'dec': '-10d 57’ 40.9”', 'pixel': (None, None)},
                'asteroid': {'pixel': (None, None)},
            },
            '21OCT2025_0000.png': {
                'star1': {'ra': '00h 44m 11.4s', 'dec': '-10d 36’ 34.0”', 'pixel': (None, None)},
                'star2': {'ra': '00h 45m 34.18s', 'dec': '-11d 5’ 42.4”', 'pixel': (None, None)},
                'star3': {'ra': '00h 46m 13.75s', 'dec': '-11d 27’ 8.6”', 'pixel': (None, None)},
                'star4': {'ra': '00h 46m 56.25s', 'dec': '-11d 09’ 46.5”', 'pixel': (None, None)},
                'asteroid': {'pixel': (None, None)},
            },
            '23OCT2025_0000.png': {
                'star1': {'ra': '00h 44m 11.4s', 'dec': '-10d 36’ 34.0”', 'pixel': (None, None)},
                'star2': {'ra': '00h 45m 34.18s', 'dec': '-11d 5’ 42.4”', 'pixel': (None, None)},
                'star3': {'ra': '00h 46m 13.75s', 'dec': '-11d 27’ 8.6”', 'pixel': (None, None)},
                'star4': {'ra': '00h 46m 58.29s', 'dec': '-11d 09’ 46.5”', 'pixel': (None, None)},
                'asteroid': {'pixel': (None, None)},
            },
            '25OCT2025_0001.png': {
                'star1': {'ra': '00h 38m 33.20s', 'dec': '-10d 41’ 24.2”', 'pixel': (None, None)},
                'star2': {'ra': '00h 39m 43.61s', 'dec': '-11d 9’ 2.8”', 'pixel': (None, None)},
                'star3': {'ra': '00h 36m 51.69s', 'dec': '-11d 7’ 38.5”', 'pixel': (None, None)},
                'star4': {'ra': '00h 37m 1.05s', 'dec': '-11d 24’ 46.8”', 'pixel': (None, None)},
                'asteroid': {'pixel': (None, None)},
            },
            '26NOV2025_0000.png': {
                'star1': {'ra': '00h 38m 33.20s', 'dec': '-10d 41’ 24.2”', 'pixel': (None, None)},
                'star2': {'ra': '00h 39m 43.61s', 'dec': '-11d 9’ 2.8”', 'pixel': (None, None)},
                'star3': {'ra': '00h 36m 51.69s', 'dec': '-11d 7’ 38.5”', 'pixel': (None, None)},
                'star4': {'ra': '00h 37m 0.84s', 'dec': '-11d 24’ 46.8”', 'pixel': (None, None)},
                'asteroid': {'pixel': (None, None)},
            },
        }

        # Load existing pixel positions from CSV
        self.load_existing_positions()

        # Base colors for markers
        self.base_colors = ['red', 'blue', 'green', 'orange', 'yellow']

    def load_images(self):
        """Load all telescope images"""
        for file in self.image_files:
            img_path = os.path.join(self.image_dir, file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            self.images[file] = img
            print(f"Loaded {file}: shape {img.shape}")

    def load_existing_positions(self):
        """Load existing pixel positions from CSV file"""
        csv_file = 'pixel_positions.csv'
        if os.path.exists(csv_file):
            print(f"Loading existing pixel positions from {csv_file}...")
            with open(csv_file, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    img, star, x, y = row['image'], row['star'], float(row['x']), float(row['y'])
                    if img in self.reference_stars and star in self.reference_stars[img]:
                        self.reference_stars[img][star]['pixel'] = (x, y)
            print("Existing positions loaded.")
        else:
            print("No existing pixel_positions.csv found. Starting fresh.")

    def get_pixel_coords_interactive(self, image, title, initial_positions, labels, colors):
        """
        Display image with draggable markers for star and asteroid positioning

        Args:
            image: Grayscale image array
            title: Window title
            initial_positions: List of (x, y) tuples for initial marker positions
            labels: List of labels for each marker
            colors: List of colors for each marker

        Returns:
            List of final (x, y) positions
        """
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.imshow(image, cmap='gray')
        ax.set_title(title)

        scatters = []
        dots = []
        texts = []

        # Create draggable markers
        for i, (x, y) in enumerate(initial_positions):
            scatter = ax.scatter(x, y, facecolors='none', edgecolors=colors[i], marker='o', s=300,
                               label=labels[i], linewidths=4, alpha=0.9)
            scatters.append(scatter)
            # Center dot
            dot = ax.scatter(x, y, color='black', marker='.', s=20, zorder=10)
            dots.append(dot)
            # Add text label below marker
            text = ax.text(x, y-50, labels[i], color='white', fontsize=10, ha='center', va='top', 
                         fontweight='bold', fontfamily='monospace', bbox=dict(boxstyle='round,pad=0.2', facecolor=colors[i], alpha=0.8))
            texts.append(text)

        ax.legend(loc='upper right', fontsize=10, framealpha=0.8)

        # Draggable marker class
        class DraggableMarker:
            def __init__(self, scatter, dot, text, label):
                self.scatter = scatter
                self.dot = dot
                self.text = text
                self.label = label
                self.press = None

                # Connect event handlers
                self.cidpress = scatter.figure.canvas.mpl_connect('button_press_event', self.on_press)
                self.cidrelease = scatter.figure.canvas.mpl_connect('button_release_event', self.on_release)
                self.cidmotion = scatter.figure.canvas.mpl_connect('motion_notify_event', self.on_motion)

            def on_press(self, event):
                if event.inaxes != self.scatter.axes:
                    return

                contains, _ = self.scatter.contains(event)
                if not contains:
                    return

                self.press = (event.xdata, event.ydata)

            def on_release(self, event):
                self.press = None
                self.scatter.figure.canvas.draw()

            def on_motion(self, event):
                if self.press is None:
                    return
                if event.inaxes != self.scatter.axes:
                    return

                # Calculate new position
                dx = event.xdata - self.press[0]
                dy = event.ydata - self.press[1]

                # Update marker position
                offsets = self.scatter.get_offsets()
                offsets[0, 0] += dx
                offsets[0, 1] += dy
                self.scatter.set_offsets(offsets)
                self.dot.set_offsets(offsets)

                # Update text position
                pos = offsets[0]
                self.text.set_position((pos[0], pos[1] - 50))

                # Update press position for next motion
                self.press = (event.xdata, event.ydata)

                # Redraw
                self.scatter.figure.canvas.draw()

        # Create draggable markers
        draggables = [DraggableMarker(scatter, dot, text, label) for scatter, dot, text, label in zip(scatters, dots, texts, labels)]

        # Instructions text
        color_label_str = ', '.join([f"{color.capitalize()}={label}" for color, label in zip(colors, labels)])
        instruction_text = (f"Drag the colored circle outline markers (with center dots) to the center of each object.\n"
                          f"{color_label_str}\n"
                          "Use the toolbar to zoom/pan for precise positioning.\n"
                          "Close this window when done positioning markers.")
        ax.text(0.02, 0.98, instruction_text, transform=ax.transAxes,
                fontsize=10, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        # Enable toolbar for zoom/pan
        fig.canvas.toolbar_visible = True
        fig.canvas.toolbar.pan()

        plt.tight_layout()
        plt.show()

        # Get final positions
        positions = [scatter.get_offsets()[0] for scatter in scatters]
        return [(int(x), int(y)) for x, y in positions]

    def run_interactive_positioning(self):
        """Run the interactive positioning for all images"""
        print("\n" + "="*60)
        print("INTERACTIVE STAR AND ASTEROID POSITIONING TOOL")
        print("="*60)
        print("This tool will help you manually position reference stars and asteroid.")
        print("For each image, drag the colored circle outline markers (with center dots) to the center of each object.")
        print("Use the matplotlib toolbar to zoom and pan for precise positioning.")
        print("Close each window to save and continue to the next image.")
        print("="*60)

        try:
            for img_file in self.image_files:
                if img_file not in self.images:
                    print(f"Warning: {img_file} not found, skipping.")
                    continue

                stars = self.reference_stars[img_file]
                objects = list(stars.keys())
                # For 26NOV, exclude asteroid since no asteroid in that image
                if img_file == '26NOV2025_0000.png':
                    objects = [o for o in objects if o != 'asteroid']

                # Get initial positions (use existing if available, otherwise use default positions)
                initial_positions = []
                for obj_name in objects:
                    if stars[obj_name]['pixel'][0] is not None:
                        # Use existing position
                        initial_positions.append(stars[obj_name]['pixel'])
                    else:
                        # Use default position
                        initial_positions.append((100 + len(initial_positions) * 50, 100))

                print(f"\nPositioning for: {img_file}")
                print(f"Objects: {', '.join(objects)}")
                print("Instructions: Drag circle outline markers (with center dots) to the center of each object, use zoom/pan for precision, then close the window.")
                colors = self.base_colors[:len(objects)]
                # Get user-adjusted positions
                positions = self.get_pixel_coords_interactive(
                    self.images[img_file],
                    f"Position Objects: {img_file}",
                    initial_positions,
                    objects,
                    colors
                )

                # Save positions
                for i, obj_name in enumerate(objects):
                    self.reference_stars[img_file][obj_name]['pixel'] = positions[i]
                    print(f"  {obj_name}: ({int(positions[i][0])}, {int(positions[i][1])})")

                # Save after each image to avoid losing work
                self.save_positions()

        except Exception as e:
            print(f"Error during positioning: {e}")
            print("Saving partial results...")

        # Save all positions to CSV
        self.save_positions()
        print("\n" + "="*60)
        print("POSITIONING COMPLETE!")
        print("All star and asteroid positions saved to pixel_positions.csv")
        print("="*60)

    def detect_stars_simple(self, image, num_stars=4):
        """Simple star detection for initial positioning"""
        _, thresh = cv2.threshold(image, 50, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        stars = []
        for cnt in contours:
            M = cv2.moments(cnt)
            if M['m00'] != 0:
                cx = int(M['m10'] / M['m00'])
                cy = int(M['m01'] / M['m00'])
                area = cv2.contourArea(cnt)
                y1, y2 = max(0, cy-2), min(image.shape[0], cy+3)
                x1, x2 = max(0, cx-2), min(image.shape[1], cx+3)
                brightness = np.mean(image[y1:y2, x1:x2])
                stars.append((cx, cy, brightness, area))

        stars.sort(key=lambda x: x[2], reverse=True)
        return stars[:num_stars]

    def save_positions(self):
        """Save all pixel positions to CSV"""
        csv_file = 'pixel_positions.csv'
        print(f"\nSaving pixel positions to {csv_file}...")

        saved_count = 0
        with open(csv_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['image', 'star', 'x', 'y'])

            for img, stars in self.reference_stars.items():
                for star, data in stars.items():
                    if data['pixel'][0] is not None:
                        x, y = data['pixel']
                        writer.writerow([img, star, x, y])
                        saved_count += 1

        print(f"Positions saved successfully! ({saved_count} positions saved to {csv_file})")


def main():
    """Main function to run the interactive positioning tool"""
    print("Starting Interactive Star and Asteroid Positioning Tool...")

    # Configure matplotlib
    import matplotlib
    matplotlib.use('TkAgg')  # Use Tkinter backend for interactive plots

    # Create positioner and run
    positioner = InteractiveStarPositioner()
    positioner.run_interactive_positioning()


if __name__ == "__main__":
    main()