class Calculations:
    """
    Astrodynamics calculations for coordinate transformations and orbit determination.
    """
    
    def parse_ra_dec(self, ra_str, dec_str):
        """
        Parse RA and Dec strings in sexagesimal format to decimal degrees.
        
        Args:
            ra_str (str): Right ascension in format "00h 00m 00.00s"
            dec_str (str): Declination in format "+00d 00' 00.0\""
            
        Returns:
            tuple: (ra_deg, dec_deg) in decimal degrees
        """
        # Parse RA
        ra_parts = ra_str.replace('h', '').replace('m', '').replace('s', '').split()
        hours = float(ra_parts[0])
        minutes = float(ra_parts[1])
        seconds = float(ra_parts[2])
        ra_deg = (hours + minutes/60 + seconds/3600) * 15
        
        # Parse Dec (Fixed for negative values)
        dec_parts = dec_str.replace('d', '').replace('’', '').replace('”', '').replace("'", "").replace('"', "").split()
        degrees = float(dec_parts[0])
        minutes = float(dec_parts[1])
        seconds = float(dec_parts[2])
        
        sign = -1 if '-' in dec_str else 1
        dec_deg = sign * (abs(degrees) + minutes/60 + seconds/3600)
        
        return ra_deg, dec_deg

    def compute_mapping(self, stars):
        """
        Compute affine transformation mapping from pixel coordinates to RA/Dec.
        Uses reference stars (excluding star4 for validation) to fit the transformation.
        
        Args:
            stars (dict): Dictionary of star data with pixel positions and RA/Dec
            
        Returns:
            dict: Mapping coefficients {'coeffs_ra': [a,b,c], 'coeffs_dec': [d,e,f]}
                  or None if insufficient data
        """
        pixels = []
        ras = []
        decs = []
        for star_name, star_data in stars.items():
            if star_name == 'star4' or star_name == 'asteroid':  # Skip star4 for validation and asteroids
                continue
            if star_data['pixel'][0] is not None and 'XX' not in star_data['ra']:
                x, y = star_data['pixel']
                try:
                    ra, dec = self.parse_ra_dec(star_data['ra'], star_data['dec'])
                    pixels.append([x, -y, 1])  # for affine: x, -y, 1 (flip y for celestial coordinates)
                    ras.append(ra)
                    decs.append(dec)
                except ValueError:
                    # Skip invalid RA/Dec
                    continue
        
        if len(pixels) < 2:
            return None
        
        import numpy as np
        
        # Fit for RA: ra = a*x + b*y + c
        pixels_np = np.array(pixels)
        ras_np = np.array(ras)
        coeffs_ra = np.linalg.lstsq(pixels_np, ras_np, rcond=None)[0]
        
        # Fit for Dec: dec = d*x + e*y + f
        decs_np = np.array(decs)
        coeffs_dec = np.linalg.lstsq(pixels_np, decs_np, rcond=None)[0]
        
        return {
            'coeffs_ra': coeffs_ra,  # [a, b, c]
            'coeffs_dec': coeffs_dec  # [d, e, f]
        }

    def pixel_to_ra_dec(self, pixel_x, pixel_y, mapping):
        """
        Convert pixel coordinates to RA/Dec using the computed mapping.
        
        Args:
            pixel_x, pixel_y (float): Pixel coordinates
            mapping (dict): Mapping coefficients from compute_mapping
            
        Returns:
            tuple: (ra_deg, dec_deg) or (None, None) if mapping is invalid
        """
        if mapping is None:
            return None, None
        
        ra = mapping['coeffs_ra'][0] * pixel_x + mapping['coeffs_ra'][1] * (-pixel_y) + mapping['coeffs_ra'][2]
        dec = mapping['coeffs_dec'][0] * pixel_x + mapping['coeffs_dec'][1] * (-pixel_y) + mapping['coeffs_dec'][2]
        return ra, dec

    def degrees_to_sexagesimal(self, ra_deg, dec_deg):
        """
        Convert RA/Dec from decimal degrees to sexagesimal format.
        
        Args:
            ra_deg, dec_deg (float): Coordinates in decimal degrees
            
        Returns:
            tuple: (ra_str, dec_str) in sexagesimal format
        """
        # Convert RA degrees to HMS
        hours = ra_deg / 15
        h = int(hours)
        m = int((hours - h) * 60)
        s = (hours - h - m/60) * 3600
        ra_str = f"{h:02d}h {m:02d}m {s:.2f}s"
        
        # Convert Dec degrees to DMS
        d = int(dec_deg)
        m_dec = int((abs(dec_deg) - abs(d)) * 60)
        s_dec = ((abs(dec_deg) - abs(d)) - m_dec/60) * 3600
        sign = '+' if dec_deg >= 0 else '-'
        dec_str = f"{sign}{abs(d):02d}d {m_dec:02d}' {s_dec:.1f}\""
        
        return ra_str, dec_str