"""
Sensor module for 2D car simulation
Implements raycast-based distance sensors
"""

import math
import numpy as np
try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False

import settings


class SensorArray:
    """
    Array of distance sensors using raycast detection
    """
    
    def __init__(self, angles_deg, max_range, noise_std=0.0):
        """
        Initialize sensor array
        
        Args:
            angles_deg: List of sensor angles in degrees relative to car heading
            max_range: Maximum detection range in pixels
            noise_std: Standard deviation of Gaussian noise to add to readings
        """
        self.angles_deg = angles_deg
        self.max_range = max_range
        self.noise_std = noise_std
        
        # Storage for visualization
        self.last_distances = []  # Raw distances in pixels
        self.last_hits = []  # Hit points (x, y) or None
        
        # Convert angles to radians for computation
        self.angles_rad = [math.radians(angle) for angle in angles_deg]
    
    def sense(self, car, world) -> np.ndarray:
        """
        Perform raycast sensing from car position
        
        Args:
            car: Car object with x, y, angle attributes
            world: World dictionary with walls and obstacles
        
        Returns:
            np.ndarray: Array of sensor readings (normalized or raw distances)
        """
        readings = []
        self.last_distances = []
        self.last_hits = []
        
        # Car position
        origin_x = car.x
        origin_y = car.y
        car_angle = car.angle
        
        # Cast ray for each sensor
        for angle_offset in self.angles_rad:
            # Compute world angle
            ray_angle = car_angle + angle_offset
            
            # Ray direction vector
            ray_dx = math.cos(ray_angle)
            ray_dy = math.sin(ray_angle)
            
            # Find closest intersection
            min_distance = self.max_range
            hit_point = None
            
            # Check intersections with walls (segments)
            walls = world.get("walls", [])
            for segment in walls:
                p1, p2 = segment
                distance = self._ray_segment_intersection(
                    origin_x, origin_y, ray_dx, ray_dy,
                    p1[0], p1[1], p2[0], p2[1]
                )
                
                if distance is not None and 0 <= distance < min_distance:
                    min_distance = distance
                    hit_point = (origin_x + distance * ray_dx, 
                                origin_y + distance * ray_dy)
            
            # Check intersections with obstacles (rectangles)
            obstacles = world.get("obstacles", [])
            for obstacle in obstacles:
                rect = obstacle.get("rect")
                if rect:
                    distance = self._ray_rect_intersection(
                        origin_x, origin_y, ray_dx, ray_dy, rect
                    )
                    
                    if distance is not None and 0 <= distance < min_distance:
                        min_distance = distance
                        hit_point = (origin_x + distance * ray_dx,
                                    origin_y + distance * ray_dy)
            
            # Apply sensor noise if enabled
            if self.noise_std > 0:
                noise = np.random.normal(0, self.noise_std)
                min_distance = np.clip(min_distance + noise, 0, self.max_range)
                
                # Recompute hit point with noisy distance
                if hit_point is not None or min_distance < self.max_range:
                    hit_point = (origin_x + min_distance * ray_dx,
                                origin_y + min_distance * ray_dy)
            
            # Store raw distance and hit point for visualization
            self.last_distances.append(min_distance)
            self.last_hits.append(hit_point)
            
            # Normalize reading if enabled
            normalize = getattr(settings, 'SENSOR_NORMALIZE', True)
            if normalize:
                # 1.0 = no hit (max range), 0.0 = contact
                normalized = min_distance / self.max_range
                readings.append(normalized)
            else:
                readings.append(min_distance)
        
        return np.array(readings, dtype=np.float32)
    
    def _ray_segment_intersection(self, rx, ry, rdx, rdy, 
                                   sx1, sy1, sx2, sy2):
        """
        Compute ray-segment intersection using parametric form
        
        Args:
            rx, ry: Ray origin
            rdx, rdy: Ray direction (unit vector)
            sx1, sy1: Segment start point
            sx2, sy2: Segment end point
        
        Returns:
            float or None: Distance along ray to intersection, or None if no intersection
        """
        # Segment direction
        sdx = sx2 - sx1
        sdy = sy2 - sy1
        
        # Solve for ray parameter t and segment parameter u:
        # ray: (rx, ry) + t * (rdx, rdy)
        # segment: (sx1, sy1) + u * (sdx, sdy)
        
        # Cross product for parallel check
        denominator = rdx * sdy - rdy * sdx
        
        if abs(denominator) < 1e-10:
            # Ray and segment are parallel
            return None
        
        # Compute parameters
        dx = sx1 - rx
        dy = sy1 - ry
        
        t = (dx * sdy - dy * sdx) / denominator
        u = (dx * rdy - dy * rdx) / denominator
        
        # Check if intersection is valid
        if t >= 0 and 0 <= u <= 1:
            return t
        
        return None
    
    def _ray_rect_intersection(self, rx, ry, rdx, rdy, rect):
        """
        Compute ray-rectangle intersection by testing all four edges
        
        Args:
            rx, ry: Ray origin
            rdx, rdy: Ray direction
            rect: Rectangle tuple (x, y, w, h)
        
        Returns:
            float or None: Distance to closest intersection, or None if no hit
        """
        x, y, w, h = rect
        
        # Four edges of rectangle
        edges = [
            ((x, y), (x + w, y)),          # Top edge
            ((x + w, y), (x + w, y + h)),  # Right edge
            ((x + w, y + h), (x, y + h)),  # Bottom edge
            ((x, y + h), (x, y))           # Left edge
        ]
        
        min_distance = None
        
        for edge in edges:
            p1, p2 = edge
            distance = self._ray_segment_intersection(
                rx, ry, rdx, rdy,
                p1[0], p1[1], p2[0], p2[1]
            )
            
            if distance is not None:
                if min_distance is None or distance < min_distance:
                    min_distance = distance
        
        return min_distance
    
    def draw(self, surface, car, world) -> None:
        """
        Draw sensor rays and hit points on pygame surface
        
        Args:
            surface: Pygame surface to draw on
            car: Car object
            world: World dictionary (not used, kept for API consistency)
        """
        if not PYGAME_AVAILABLE or surface is None:
            return
        
        # Get colors from settings
        color_sensor = getattr(settings, 'COLOR_SENSOR', (139, 233, 253))
        color_hit = getattr(settings, 'COLOR_SENSOR_HIT', (255, 121, 198))
        line_width = getattr(settings, 'SENSOR_LINE_WIDTH', 2)
        hit_radius = getattr(settings, 'SENSOR_HIT_RADIUS', 4)
        
        # Car position
        origin_x = int(car.x)
        origin_y = int(car.y)
        
        # Draw each sensor ray
        for i, angle_offset in enumerate(self.angles_rad):
            # Compute ray angle
            ray_angle = car.angle + angle_offset
            ray_dx = math.cos(ray_angle)
            ray_dy = math.sin(ray_angle)
            
            # Determine endpoint
            if i < len(self.last_hits) and self.last_hits[i] is not None:
                # Draw to hit point
                hit_x, hit_y = self.last_hits[i]
                end_x = int(hit_x)
                end_y = int(hit_y)
                
                # Draw ray line
                pygame.draw.line(surface, color_sensor,
                               (origin_x, origin_y),
                               (end_x, end_y),
                               line_width)
                
                # Draw hit point indicator
                pygame.draw.circle(surface, color_hit,
                                 (end_x, end_y),
                                 hit_radius)
            else:
                # Draw to max range (no hit)
                distance = self.last_distances[i] if i < len(self.last_distances) else self.max_range
                end_x = int(origin_x + distance * ray_dx)
                end_y = int(origin_y + distance * ray_dy)
                
                # Draw ray line with slightly transparent color
                pygame.draw.line(surface, color_sensor,
                               (origin_x, origin_y),
                               (end_x, end_y),
                               max(1, line_width - 1))
    
    def get_last_readings(self) -> np.ndarray:
        """
        Get last sensor readings
        
        Returns:
            np.ndarray: Last computed sensor readings
        """
        normalize = getattr(settings, 'SENSOR_NORMALIZE', True)
        if normalize:
            return np.array([d / self.max_range for d in self.last_distances], dtype=np.float32)
        else:
            return np.array(self.last_distances, dtype=np.float32)
