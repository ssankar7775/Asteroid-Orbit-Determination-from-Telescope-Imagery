import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import cv2

class ImageProcessor:
    """
    Handles telescope image processing including star detection, pixel selection GUI,
    and difference image generation for asteroid detection.
    """
    
    def __init__(self, image_dir):
        """
        Initialize the image processor with a directory of images.
        
        Args:
            image_dir (str): Path to directory containing PNG images
        """
        self.image_dir = image_dir
        self.image_files = [f for f in os.listdir(image_dir) if f.endswith('.png') and 'diff' not in f]
        self.image_files.sort()
        self.images = {}
        self.load_images()

    def load_images(self):
        for file in self.image_files:
            img_path = os.path.join(self.image_dir, file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            self.images[file] = img
            # print(f"Loaded {file}: shape {img.shape}")

    def get_pixel_coords_draggable(self, image, title, initial_positions):
        """
        Display GUI for manually selecting star pixel positions by dragging markers.
        
        Args:
            image (numpy.ndarray): Grayscale image array
            title (str): Window title
            initial_positions (list): List of (x,y) tuples for initial marker positions
            
        Returns:
            list: Final (x,y) positions after user adjustment
        """
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.imshow(image, cmap='gray')
        ax.set_title(title + " - Drag the X markers to the correct star positions")
        
        # Create draggable markers for star1, star2, star3, star4
        colors = ['red', 'blue', 'green', 'black']
        labels = ['star1', 'star2', 'star3', 'star4']
        scatters = []
        for i, (x, y) in enumerate(initial_positions):
            scatter = ax.scatter(x, y, color=colors[i], marker='x', s=100, label=labels[i])
            scatters.append(scatter)
        
        ax.legend()
        
        # Draggable class
        class DraggableScatter:
            def __init__(self, scatter):
                self.scatter = scatter
                self.press = None
                self.cidpress = scatter.figure.canvas.mpl_connect('button_press_event', self.on_press)
                self.cidrelease = scatter.figure.canvas.mpl_connect('button_release_event', self.on_release)
                self.cidmotion = scatter.figure.canvas.mpl_connect('motion_notify_event', self.on_motion)
            
            def on_press(self, event):
                if event.inaxes != self.scatter.axes: return
                contains, _ = self.scatter.contains(event)
                if not contains: return
                self.press = (event.xdata, event.ydata)
            
            def on_release(self, event):
                self.press = None
                self.scatter.figure.canvas.draw()
            
            def on_motion(self, event):
                if self.press is None: return
                if event.inaxes != self.scatter.axes: return
                dx = event.xdata - self.press[0]
                dy = event.ydata - self.press[1]
                offsets = self.scatter.get_offsets()
                new_offsets = offsets + [dx, dy]
                self.scatter.set_offsets(new_offsets)
                self.press = (event.xdata, event.ydata)
                self.scatter.figure.canvas.draw()
        
        draggables = [DraggableScatter(s) for s in scatters]
        
        plt.show()
        
        # Get final positions
        positions = [s.get_offsets()[0] for s in scatters]
        return [(int(x), int(y)) for x, y in positions]

    def detect_stars(self, image, num_stars=10, threshold=50):
        """
        Detect bright stars in an image using thresholding and contour detection.
        
        Args:
            image (numpy.ndarray): Grayscale image
            num_stars (int): Maximum number of stars to return
            threshold (int): Brightness threshold for detection
            
        Returns:
            list: List of (x, y, brightness, area) tuples for detected stars
        """
        # Threshold to find bright spots
        _, thresh = cv2.threshold(image, threshold, 255, cv2.THRESH_BINARY)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        stars = []
        for cnt in contours:
            # Compute centroid
            M = cv2.moments(cnt)
            if M['m00'] != 0:
                cx = int(M['m10'] / M['m00'])
                cy = int(M['m01'] / M['m00'])
                area = cv2.contourArea(cnt)
                # Average brightness in a small region around center
                y1, y2 = max(0, cy-2), min(image.shape[0], cy+3)
                x1, x2 = max(0, cx-2), min(image.shape[1], cx+3)
                brightness = np.mean(image[y1:y2, x1:x2])
                stars.append((cx, cy, brightness, area))
        
        # Sort by brightness descending
        stars.sort(key=lambda x: x[2], reverse=True)
        return stars[:num_stars]

    def compute_diffs_and_animate(self, pairs, reference_stars):
        """
        Generate difference images between image pairs and create animations
        to visualize moving objects (asteroids).
        
        Args:
            pairs (list): List of (img1, img2) filename tuples
            reference_stars (dict): Reference star data with pixel positions
        """
        for pair in pairs:
            if pair[0] in self.images and pair[1] in self.images:
                diff = cv2.absdiff(self.images[pair[0]], self.images[pair[1]])
                _, thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)
                
                diff_filename = f"diff_{pair[0].replace('.png', '')}_{pair[1].replace('.png', '')}.png"
                cv2.imwrite(os.path.join(self.image_dir, diff_filename), thresh)
                print(f"Saved difference image: {diff_filename}")
                
                # Animation with flipping difference and still individual pictures
                fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
                im1 = ax1.imshow(self.images[pair[0]], cmap='gray')
                ax1.set_title(pair[0])
                im2 = ax2.imshow(self.images[pair[0]], cmap='gray')
                ax2.set_title(f"Static {pair[0]}")
                im3 = ax3.imshow(self.images[pair[1]], cmap='gray')
                ax3.set_title(f"Static {pair[1]}")
                
                # Highlight known star pixels
                stars0 = reference_stars.get(pair[0], {})
                stars1 = reference_stars.get(pair[1], {})
                
                # For ax1 (flipping, markers for pair[0])
                for star, color in [('star1', 'red'), ('star2', 'blue'), ('star3', 'green')]:
                    if star in stars0 and stars0[star]['pixel'][0] is not None:
                        ax1.scatter(*stars0[star]['pixel'], color=color, marker='x', s=50, label=star)
                
                # For ax2 (static pair[0])
                for star, color in [('star1', 'red'), ('star2', 'blue'), ('star3', 'green')]:
                    if star in stars0 and stars0[star]['pixel'][0] is not None:
                        ax2.scatter(*stars0[star]['pixel'], color=color, marker='x', s=50, label=star)
                
                # For ax3 (static pair[1])
                for star, color in [('star1', 'red'), ('star2', 'blue'), ('star3', 'green')]:
                    if star in stars1 and stars1[star]['pixel'][0] is not None:
                        ax3.scatter(*stars1[star]['pixel'], color=color, marker='x', s=50, label=star)
                
                # Add legends
                ax1.legend()
                ax2.legend()
                ax3.legend()
                
                def animate(frame):
                    if frame % 2 == 0:
                        im1.set_data(self.images[pair[0]])
                        ax1.set_title(pair[0])
                    else:
                        im1.set_data(self.images[pair[1]])
                        ax1.set_title(pair[1])
                    return im1
                
                ani = animation.FuncAnimation(fig, animate, frames=100, interval=100, blit=False)
                plt.show()