"""
Car module for 2D simulation
Implements car physics, collision detection, and rendering
"""

import math
try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False

import settings


class Car:
    """
    2D car with top-down physics, collision detection, and rendering
    """
    
    def __init__(self, x: float, y: float, angle: float = 0.0):
        """
        Initialize car at position (x, y) with given angle
        
        Args:
            x: Initial x position
            y: Initial y position
            angle: Initial angle in radians (0 = pointing right/east)
        """
        # Position and orientation
        self.x = x
        self.y = y
        self.angle = angle  # Radians
        
        # Velocity components
        self.vx = 0.0
        self.vy = 0.0
        self.speed = 0.0
        
        # State flags
        self.alive = True
        self.collided = False
        
        # Statistics tracking
        self.total_distance = 0.0
        self.time_alive = 0
        self.last_pos = (x, y)
        
        # Car dimensions from settings
        self.width = getattr(settings, 'CAR_WIDTH', 20)
        self.height = getattr(settings, 'CAR_HEIGHT', 40)
        self.radius = getattr(settings, 'CAR_RADIUS', 20)
        
        # Physics parameters from settings
        self.max_speed = getattr(settings, 'MAX_SPEED', 8.0)
        self.acceleration = getattr(settings, 'ACCELERATION', 0.5)
        self.brake_decel = getattr(settings, 'BRAKE_DECELERATION', 0.8)
        self.friction = getattr(settings, 'FRICTION', 0.98)
        self.turn_rate = getattr(settings, 'TURN_RATE', 5.0)  # degrees/frame
        self.turn_rate_min = getattr(settings, 'TURN_RATE_MIN', 2.0)
        self.speed_turn_factor = getattr(settings, 'SPEED_TURN_FACTOR', 0.6)
    
    def reset(self, spawn: dict) -> None:
        """
        Reset car to spawn position and state
        
        Args:
            spawn: Dictionary with "pos" (x, y) and "angle" (float)
        """
        pos = spawn.get("pos", (100, 400))
        angle = spawn.get("angle", 0.0)
        
        self.x = float(pos[0])
        self.y = float(pos[1])
        self.angle = float(angle)
        
        self.vx = 0.0
        self.vy = 0.0
        self.speed = 0.0
        
        self.alive = True
        self.collided = False
        
        self.total_distance = 0.0
        self.time_alive = 0
        self.last_pos = (self.x, self.y)
    
    def step(self, steer: float, throttle: float, dt: float, world: dict) -> bool:
        """
        Update car physics and check collisions
        
        Args:
            steer: Steering input in [-1, 1] (left/right)
            throttle: Throttle input in [-1, 1] (accelerate/brake)
            dt: Time step (usually settings.DT)
            world: World dictionary with walls and obstacles
        
        Returns:
            bool: True if collision occurred this step
        """
        if not self.alive:
            return self.collided
        
        # Clamp inputs
        steer = max(-1.0, min(1.0, steer))
        throttle = max(-1.0, min(1.0, throttle))
        
        # Update rotation based on steering and speed
        speed_ratio = min(1.0, self.speed / self.max_speed) if self.max_speed > 0 else 0.0
        
        # Effective turn rate: slower at low speeds
        turn_rate_effective = (
            self.turn_rate_min + 
            (self.turn_rate - self.turn_rate_min) * speed_ratio * self.speed_turn_factor +
            (1.0 - self.speed_turn_factor) * self.turn_rate_min
        )
        
        # Convert degrees to radians for rotation
        rotation_radians = steer * turn_rate_effective * (math.pi / 180.0)
        self.angle += rotation_radians
        
        # Normalize angle to [-pi, pi]
        while self.angle > math.pi:
            self.angle -= 2 * math.pi
        while self.angle < -math.pi:
            self.angle += 2 * math.pi
        
        # Update velocity based on throttle
        if throttle > 0:
            # Acceleration
            acceleration_magnitude = self.acceleration * throttle
            
            # Apply acceleration in current heading direction
            self.vx += acceleration_magnitude * math.cos(self.angle)
            self.vy += acceleration_magnitude * math.sin(self.angle)
        
        elif throttle < 0:
            # Braking - reduce speed magnitude
            brake_factor = 1.0 - self.brake_decel * abs(throttle) * dt * 60.0  # Scale by 60 for frame-rate independence
            brake_factor = max(0.0, brake_factor)
            self.vx *= brake_factor
            self.vy *= brake_factor
        
        # Apply friction
        self.vx *= self.friction
        self.vy *= self.friction
        
        # Calculate speed magnitude
        self.speed = math.sqrt(self.vx * self.vx + self.vy * self.vy)
        
        # Clamp to max speed
        if self.speed > self.max_speed:
            scale = self.max_speed / self.speed
            self.vx *= scale
            self.vy *= scale
            self.speed = self.max_speed
        
        # Update position
        old_x, old_y = self.x, self.y
        self.x += self.vx
        self.y += self.vy
        
        # Update distance traveled
        dx = self.x - self.last_pos[0]
        dy = self.y - self.last_pos[1]
        self.total_distance += math.sqrt(dx * dx + dy * dy)
        self.last_pos = (self.x, self.y)
        
        # Update time alive
        self.time_alive += 1
        
        # Check collisions
        collision_detected = self._check_collisions(world)
        
        if collision_detected:
            self.collided = True
            self.alive = False
            # Optionally revert position
            # self.x, self.y = old_x, old_y
        
        return collision_detected
    
    def _check_collisions(self, world: dict) -> bool:
        """
        Check collisions with world walls and obstacles
        
        Args:
            world: World dictionary
        
        Returns:
            bool: True if collision detected
        """
        # Collision with walls (segments)
        walls = world.get("walls", [])
        wall_thickness = getattr(settings, 'WALL_THICKNESS', 5)
        collision_threshold = self.radius + wall_thickness / 2
        
        for segment in walls:
            p1, p2 = segment
            distance = self._distance_point_to_segment(
                self.x, self.y,
                p1[0], p1[1],
                p2[0], p2[1]
            )
            
            if distance < collision_threshold:
                return True
        
        # Collision with obstacles (rectangles)
        obstacles = world.get("obstacles", [])
        
        for obstacle in obstacles:
            rect = obstacle.get("rect")
            if rect and self._circle_rect_collision(self.x, self.y, self.radius, rect):
                return True
        
        return False
    
    def _distance_point_to_segment(self, px: float, py: float, 
                                   x1: float, y1: float, 
                                   x2: float, y2: float) -> float:
        """
        Compute minimum distance from point to line segment
        
        Args:
            px, py: Point coordinates
            x1, y1: Segment start
            x2, y2: Segment end
        
        Returns:
            float: Minimum distance
        """
        dx = x2 - x1
        dy = y2 - y1
        
        if dx == 0 and dy == 0:
            # Segment is a point
            return math.sqrt((px - x1)**2 + (py - y1)**2)
        
        # Parameter t of closest point on segment
        t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)))
        
        # Closest point on segment
        closest_x = x1 + t * dx
        closest_y = y1 + t * dy
        
        return math.sqrt((px - closest_x)**2 + (py - closest_y)**2)
    
    def _circle_rect_collision(self, cx: float, cy: float, radius: float, rect: tuple) -> bool:
        """
        Check if circle intersects rectangle
        
        Args:
            cx, cy: Circle center
            radius: Circle radius
            rect: Rectangle (x, y, w, h)
        
        Returns:
            bool: True if collision
        """
        rx, ry, rw, rh = rect
        
        # Find closest point on rectangle to circle center
        closest_x = max(rx, min(cx, rx + rw))
        closest_y = max(ry, min(cy, ry + rh))
        
        # Distance from circle center to closest point
        dx = cx - closest_x
        dy = cy - closest_y
        distance_squared = dx * dx + dy * dy
        
        return distance_squared < (radius * radius)
    
    def draw(self, surface) -> None:
        """
        Draw car on pygame surface
        
        Args:
            surface: Pygame surface to draw on
        """
        if not PYGAME_AVAILABLE or surface is None:
            return
        
        # Choose color based on state
        if self.alive:
            color = getattr(settings, 'COLOR_CAR_ALIVE', (80, 250, 123))
        else:
            color = getattr(settings, 'COLOR_CAR_DEAD', (255, 85, 85))
        
        # Draw oriented rectangle (car body)
        half_width = self.width / 2
        half_height = self.height / 2
        
        # Car corners in local coordinates (before rotation)
        corners_local = [
            (-half_width, -half_height),
            (half_width, -half_height),
            (half_width, half_height),
            (-half_width, half_height)
        ]
        
        # Rotate and translate corners to world coordinates
        cos_a = math.cos(self.angle)
        sin_a = math.sin(self.angle)
        
        corners_world = []
        for lx, ly in corners_local:
            # Rotate
            wx = lx * cos_a - ly * sin_a
            wy = lx * sin_a + ly * cos_a
            # Translate
            wx += self.x
            wy += self.y
            corners_world.append((int(wx), int(wy)))
        
        # Draw car body
        pygame.draw.polygon(surface, color, corners_world)
        
        # Draw direction indicator (front of car)
        front_length = self.height * 0.6
        front_x = self.x + front_length * math.cos(self.angle)
        front_y = self.y + front_length * math.sin(self.angle)
        
        indicator_color = (255, 255, 255) if self.alive else (200, 200, 200)
        pygame.draw.line(surface, indicator_color,
                        (int(self.x), int(self.y)),
                        (int(front_x), int(front_y)),
                        2)
        
        # Draw center point
        pygame.draw.circle(surface, indicator_color,
                          (int(self.x), int(self.y)),
                          3)
    
    def get_rect(self):
        """
        Get bounding rectangle for collision detection
        
        Returns:
            pygame.Rect or tuple: Bounding rectangle (x, y, w, h)
        """
        x = int(self.x - self.radius)
        y = int(self.y - self.radius)
        w = int(self.radius * 2)
        h = int(self.radius * 2)
        
        if PYGAME_AVAILABLE:
            return pygame.Rect(x, y, w, h)
        else:
            return (x, y, w, h)
    
    def get_center(self) -> tuple:
        """
        Get car center position
        
        Returns:
            tuple: (x, y)
        """
        return (self.x, self.y)
    
    def get_state(self) -> dict:
        """
        Get car state as dictionary
        
        Returns:
            dict: Car state information
        """
        return {
            "x": self.x,
            "y": self.y,
            "angle": self.angle,
            "vx": self.vx,
            "vy": self.vy,
            "speed": self.speed,
            "alive": self.alive,
            "collided": self.collided,
            "total_distance": self.total_distance,
            "time_alive": self.time_alive
        }
