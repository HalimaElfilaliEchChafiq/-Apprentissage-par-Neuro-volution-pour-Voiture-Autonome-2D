"""
Main module for 2D Car Reinforcement Learning Project
Implements training, play, evaluation, and visualization modes
"""

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from typing import Optional

import numpy as np

try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

import settings
from simulation.car import Car
from simulation.sensor import SensorArray
from ai.neural_network import NeuralNetwork, make_network
from ai.evolution import GeneticAlgorithm


# ============================================================================
# HELPER FUNCTIONS FOR TRACK GENERATION
# ============================================================================

def _generate_centerline_easy(config, margin, screen_w, screen_h):
    """Generate simple oval/rounded rectangle centerline for easy track"""
    w = screen_w - 2 * margin
    h = screen_h - 2 * margin
    
    # Create rounded rectangle path
    cx = screen_w / 2
    cy = screen_h / 2
    rx = w / 2 - 100
    ry = h / 2 - 100
    
    points = []
    num_points = 80
    for i in range(num_points):
        angle = 2 * math.pi * i / num_points
        # Superellipse-like shape for smooth oval
        x = cx + rx * math.cos(angle)
        y = cy + ry * math.sin(angle)
        points.append((x, y))
    
    points.append(points[0])  # Close the loop
    return points


def _generate_centerline_medium(config, margin, screen_w, screen_h):
    """Generate slalom/sinusoidal centerline for medium track"""
    points = []
    
    start_x = margin + 50
    start_y = screen_h / 2
    
    # Create slalom pattern
    length = config.get("length", 1800)
    num_points = 100
    amplitude = (screen_h - 2 * margin) / 3
    frequency = 6  # Number of waves
    
    for i in range(num_points):
        t = i / (num_points - 1)
        
        # Horizontal progression
        x = start_x + (screen_w - 2 * margin - 100) * t
        
        # Sinusoidal vertical movement
        y = start_y + amplitude * math.sin(frequency * math.pi * t)
        
        points.append((x, y))
    
    return points


def _generate_centerline_hard(config, margin, screen_w, screen_h):
    """Generate complex path with sharp turns and chicanes for hard track"""
    points = []
    
    # Start position
    x, y = margin + 50, screen_h / 2
    points.append((x, y))
    
    # Define waypoints for complex path with sharp turns
    waypoints = [
        (margin + 50, screen_h / 2),
        (screen_w / 3, margin + 100),
        (screen_w / 2, screen_h / 2 - 100),
        (2 * screen_w / 3, margin + 80),
        (screen_w - margin - 100, screen_h / 3),
        (screen_w - margin - 50, screen_h / 2),
        (2 * screen_w / 3, screen_h - margin - 100),
        (screen_w / 2, screen_h - margin - 80),
        (screen_w / 3, screen_h - margin - 120),
        (margin + 80, 2 * screen_h / 3),
        (margin + 50, screen_h / 2),
    ]
    
    # Interpolate between waypoints with segments
    for i in range(len(waypoints) - 1):
        p1 = waypoints[i]
        p2 = waypoints[i + 1]
        
        segments = 15
        for j in range(segments):
            t = j / segments
            x = p1[0] * (1 - t) + p2[0] * t
            y = p1[1] * (1 - t) + p2[1] * t
            points.append((x, y))
    
    return points


def _smooth_centerline(points, iterations=2):
    """Apply simple smoothing to centerline"""
    if len(points) < 3:
        return points
    
    smoothed = points[:]
    for _ in range(iterations):
        new_points = [smoothed[0]]
        for i in range(1, len(smoothed) - 1):
            prev = smoothed[i - 1]
            curr = smoothed[i]
            next_p = smoothed[i + 1]
            
            # Simple average smoothing
            x = (prev[0] + curr[0] + next_p[0]) / 3
            y = (prev[1] + curr[1] + next_p[1]) / 3
            new_points.append((x, y))
        
        new_points.append(smoothed[-1])
        smoothed = new_points
    
    return smoothed


def _compute_normal(p1, p2):
    """Compute normalized perpendicular vector to segment p1->p2"""
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    length = math.sqrt(dx * dx + dy * dy)
    
    if length < 1e-6:
        return (0, 1)
    
    # Perpendicular vector (rotate 90 degrees)
    nx = -dy / length
    ny = dx / length
    
    return (nx, ny)


def _create_offset_polylines(centerline, offset_distance):
    """Create left and right offset polylines from centerline"""
    left_line = []
    right_line = []
    
    n = len(centerline)
    
    for i in range(n):
        p = centerline[i]
        
        # Compute normal using adjacent points
        if i == 0:
            p1 = centerline[-2]  # Avoid last point if it's same as first
            p2 = centerline[i + 1]
        elif i == n - 1:
            p1 = centerline[i - 1]
            p2 = centerline[1]  # Wrap around
        else:
            p1 = centerline[i - 1]
            p2 = centerline[i + 1]
        
        nx, ny = _compute_normal(p1, p2)
        
        # Create offset points
        left_x = p[0] + nx * offset_distance
        left_y = p[1] + ny * offset_distance
        right_x = p[0] - nx * offset_distance
        right_y = p[1] - ny * offset_distance
        
        left_line.append((left_x, left_y))
        right_line.append((right_x, right_y))
    
    return left_line, right_line


def _polyline_to_segments(polyline):
    """Convert polyline (list of points) to list of segments (p1, p2)"""
    segments = []
    for i in range(len(polyline) - 1):
        segments.append((polyline[i], polyline[i + 1]))
    return segments


def _place_obstacles(centerline, obstacles_count, corridor_width, seed):
    """Place obstacles along the track"""
    if obstacles_count == 0:
        return []
    
    rng = random.Random(seed + 1000)
    obstacles = []
    
    # Sample points along centerline
    step = max(1, len(centerline) // (obstacles_count + 1))
    
    for i in range(obstacles_count):
        idx = (i + 1) * step
        if idx >= len(centerline):
            idx = len(centerline) - 1
        
        cx, cy = centerline[idx]
        
        # Offset obstacle to side of track
        offset = rng.choice([-1, 1]) * corridor_width * 0.3
        
        # Compute normal at this point
        if idx > 0 and idx < len(centerline) - 1:
            nx, ny = _compute_normal(centerline[idx - 1], centerline[idx + 1])
        else:
            nx, ny = (0, 1)
        
        ox = cx + nx * offset
        oy = cy + ny * offset
        
        # Obstacle size
        w = rng.randint(20, 40)
        h = rng.randint(20, 40)
        
        obstacles.append({
            "rect": (int(ox - w/2), int(oy - h/2), int(w), int(h))
        })
    
    return obstacles


def _place_checkpoints(centerline, num_checkpoints, checkpoint_radius):
    """Place checkpoints uniformly along centerline"""
    checkpoints = []
    
    if num_checkpoints == 0:
        return checkpoints
    
    step = len(centerline) // num_checkpoints
    
    for i in range(num_checkpoints):
        idx = i * step
        if idx >= len(centerline):
            idx = len(centerline) - 1
        
        cx, cy = centerline[idx]
        checkpoints.append({
            "pos": (cx, cy),
            "radius": checkpoint_radius
        })
    
    return checkpoints


def _distance_point_to_segment(px, py, x1, y1, x2, y2):
    """Compute minimum distance from point (px, py) to segment (x1,y1)-(x2,y2)"""
    dx = x2 - x1
    dy = y2 - y1
    
    if dx == 0 and dy == 0:
        # Segment is a point
        return math.sqrt((px - x1)**2 + (py - y1)**2)
    
    # Parameter t of closest point on line
    t = max(0, min(1, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)))
    
    # Closest point on segment
    closest_x = x1 + t * dx
    closest_y = y1 + t * dy
    
    return math.sqrt((px - closest_x)**2 + (py - closest_y)**2)


def _rect_intersects_rect(r1, r2):
    """Check if two rectangles (x, y, w, h) intersect"""
    x1, y1, w1, h1 = r1
    x2, y2, w2, h2 = r2
    
    return not (x1 + w1 < x2 or x2 + w2 < x1 or y1 + h1 < y2 or y2 + h2 < y1)


def _get_car_position(car):
    """Extract car position using duck typing"""
    if hasattr(car, 'pos'):
        if isinstance(car.pos, (tuple, list)):
            return car.pos[0], car.pos[1]
        return car.pos.x, car.pos.y
    elif hasattr(car, 'x') and hasattr(car, 'y'):
        return car.x, car.y
    elif hasattr(car, 'position'):
        return car.position[0], car.position[1]
    else:
        return 0, 0


def _get_car_radius(car):
    """Extract car radius using duck typing"""
    if hasattr(car, 'radius'):
        return car.radius
    elif hasattr(car, 'width') and hasattr(car, 'height'):
        return max(car.width, car.height) / 2
    else:
        # Fallback to settings
        return getattr(settings, 'CAR_RADIUS', 20)


# ============================================================================
# MAIN TRACK FUNCTIONS
# ============================================================================

def build_track(track_id: str) -> dict:
    """
    Build a complete track world from track_id
    
    Args:
        track_id: Track identifier ("easy", "medium", "hard")
    
    Returns:
        dict: World dictionary containing all track data
    """
    # Get configuration
    if track_id not in settings.TRACK_CONFIGS:
        raise ValueError(f"Unknown track_id: {track_id}")
    
    config = settings.TRACK_CONFIGS[track_id]
    
    # Set random seeds for determinism
    seed = config.get("seed", 42)
    random.seed(seed)
    np.random.seed(seed)
    
    # Get screen dimensions and margin
    screen_w = getattr(settings, 'SCREEN_WIDTH', 1200)
    screen_h = getattr(settings, 'SCREEN_HEIGHT', 800)
    margin = getattr(settings, 'TRACK_MARGIN', 50)
    wall_thickness = getattr(settings, 'WALL_THICKNESS', 5)
    
    # Generate centerline based on difficulty
    if track_id == "easy":
        centerline = _generate_centerline_easy(config, margin, screen_w, screen_h)
    elif track_id == "medium":
        centerline = _generate_centerline_medium(config, margin, screen_w, screen_h)
    elif track_id == "hard":
        centerline = _generate_centerline_hard(config, margin, screen_w, screen_h)
    else:
        centerline = _generate_centerline_easy(config, margin, screen_w, screen_h)
    
    # Smooth centerline
    centerline = _smooth_centerline(centerline, iterations=2)
    
    # Create offset polylines for walls
    corridor_width = config.get("corridor_width", 100)
    corridor_half = corridor_width / 2
    
    left_line, right_line = _create_offset_polylines(centerline, corridor_half)
    
    # Convert to segments
    left_segments = _polyline_to_segments(left_line)
    right_segments = _polyline_to_segments(right_line)
    walls = left_segments + right_segments
    
    # Place obstacles
    obstacles_count = config.get("obstacles_count", 0)
    obstacles = _place_obstacles(centerline, obstacles_count, corridor_width, seed)
    
    # Place checkpoints
    num_checkpoints = config.get("num_checkpoints", 8)
    checkpoint_radius = max(25, int(corridor_width * 0.25))
    checkpoints = _place_checkpoints(centerline, num_checkpoints, checkpoint_radius)
    
    # Define spawn point
    start_pos = config.get("start_pos", centerline[0])
    start_angle = config.get("start_angle", 0)
    
    spawn = {
        "pos": start_pos,
        "angle": start_angle
    }
    
    # Define goal (last checkpoint or separate)
    if checkpoints:
        goal_pos = checkpoints[-1]["pos"]
    else:
        goal_pos = centerline[-1]
    
    goal_radius = int(checkpoint_radius * 1.5)
    goal = {
        "pos": goal_pos,
        "radius": goal_radius
    }
    
    # Build world dictionary
    world = {
        "track_id": track_id,
        "config": config,
        "walls": walls,
        "obstacles": obstacles,
        "checkpoints": checkpoints,
        "spawn": spawn,
        "goal": goal,
        "meta": {
            "corridor_width": corridor_width,
            "checkpoint_radius": checkpoint_radius,
            "goal_radius": goal_radius,
            "next_checkpoint_index": 0,
            "seed": seed,
            "centerline": centerline  # Keep for reference
        }
    }
    
    return world


def draw_track(surface, world: dict) -> None:
    """
    Draw track on pygame surface
    
    Args:
        surface: Pygame surface to draw on
        world: World dictionary from build_track()
    """
    if not PYGAME_AVAILABLE or surface is None:
        return
    
    # Get colors from settings
    color_walls = getattr(settings, 'COLOR_WALLS', (248, 248, 242))
    color_checkpoint = getattr(settings, 'COLOR_CHECKPOINT', (241, 250, 140))
    color_obstacle = (200, 200, 200)
    color_goal = (255, 121, 198)
    color_spawn = (139, 233, 253)
    
    wall_thickness = getattr(settings, 'WALL_THICKNESS', 5)
    
    # Draw walls (segments)
    for segment in world["walls"]:
        p1, p2 = segment
        pygame.draw.line(surface, color_walls, 
                        (int(p1[0]), int(p1[1])), 
                        (int(p2[0]), int(p2[1])), 
                        wall_thickness)
    
    # Draw obstacles
    for obstacle in world["obstacles"]:
        rect = obstacle["rect"]
        pygame.draw.rect(surface, color_obstacle, rect)
    
    # Draw checkpoints
    for checkpoint in world["checkpoints"]:
        pos = checkpoint["pos"]
        radius = checkpoint["radius"]
        pygame.draw.circle(surface, color_checkpoint, 
                          (int(pos[0]), int(pos[1])), 
                          radius, 2)
    
    # Draw goal
    goal = world["goal"]
    pygame.draw.circle(surface, color_goal, 
                      (int(goal["pos"][0]), int(goal["pos"][1])), 
                      goal["radius"], 3)
    
    # Draw spawn point (small circle)
    spawn = world["spawn"]
    pygame.draw.circle(surface, color_spawn, 
                      (int(spawn["pos"][0]), int(spawn["pos"][1])), 
                      8, 2)


def collision_check(car, world: dict) -> bool:
    """
    Check if car collides with track walls or obstacles
    
    Args:
        car: Car object (duck typed)
        world: World dictionary
    
    Returns:
        bool: True if collision detected
    """
    # Try to use car's own collision method if available
    if hasattr(car, 'check_collision') and callable(car.check_collision):
        return car.check_collision(world)
    
    # Get car position and radius
    car_x, car_y = _get_car_position(car)
    car_radius = _get_car_radius(car)
    
    wall_thickness = getattr(settings, 'WALL_THICKNESS', 5)
    collision_threshold = car_radius + wall_thickness / 2
    
    # Check collision with walls (segments)
    for segment in world["walls"]:
        p1, p2 = segment
        dist = _distance_point_to_segment(car_x, car_y, 
                                          p1[0], p1[1], 
                                          p2[0], p2[1])
        if dist < collision_threshold:
            return True
    
    # Check collision with obstacles (rectangles)
    if hasattr(car, 'get_rect') and callable(car.get_rect):
        car_rect = car.get_rect()
        car_rect_tuple = (car_rect.x, car_rect.y, car_rect.width, car_rect.height)
    elif hasattr(car, 'rect'):
        car_rect = car.rect
        car_rect_tuple = (car_rect.x, car_rect.y, car_rect.width, car_rect.height)
    else:
        # Approximate car as rectangle
        car_rect_tuple = (int(car_x - car_radius), 
                         int(car_y - car_radius), 
                         int(car_radius * 2), 
                         int(car_radius * 2))
    
    for obstacle in world["obstacles"]:
        if _rect_intersects_rect(car_rect_tuple, obstacle["rect"]):
            return True
    
    return False


def progress_signal(car, world: dict) -> dict:
    """
    Compute progress signal for car in world
    
    Args:
        car: Car object
        world: World dictionary
    
    Returns:
        dict: Progress information
    """
    # Get car position
    car_x, car_y = _get_car_position(car)
    
    # Get checkpoint tracking state
    meta = world["meta"]
    next_idx = meta.get("next_checkpoint_index", 0)
    checkpoints = world["checkpoints"]
    goal = world["goal"]
    
    # Initialize return values
    progress = 0.0
    passed_checkpoint = False
    success = False
    
    # Check if all checkpoints passed
    if next_idx >= len(checkpoints):
        success = True
        checkpoint_index = len(checkpoints)
    else:
        # Check if next checkpoint is passed
        checkpoint = checkpoints[next_idx]
        cp_x, cp_y = checkpoint["pos"]
        cp_radius = checkpoint["radius"]
        
        dist_to_cp = math.sqrt((car_x - cp_x)**2 + (car_y - cp_y)**2)
        
        if dist_to_cp <= cp_radius:
            # Checkpoint passed
            passed_checkpoint = True
            progress = 1.0
            next_idx += 1
            meta["next_checkpoint_index"] = next_idx
            
            # Check if this was last checkpoint
            if next_idx >= len(checkpoints):
                success = True
        
        checkpoint_index = next_idx
    
    # Distance to goal
    goal_x, goal_y = goal["pos"]
    distance_to_goal = math.sqrt((car_x - goal_x)**2 + (car_y - goal_y)**2)
    
    return {
        "progress": progress,
        "passed_checkpoint": passed_checkpoint,
        "checkpoint_index": checkpoint_index,
        "success": success,
        "distance_to_goal": distance_to_goal
    }


# ============================================================================
# AGENT CONTROLLERS
# ============================================================================

def select_action_discrete(action_idx: int) -> tuple[float, float]:
    """
    Convert discrete action index to (steer, throttle) values
    
    Args:
        action_idx: Discrete action (0=NO_OP, 1=ACCELERATE, 2=TURN_LEFT, 3=TURN_RIGHT)
    
    Returns:
        tuple: (steer, throttle) values
    """
    if action_idx == 0:  # NO_OP
        return 0.0, 0.0
    elif action_idx == 1:  # ACCELERATE
        return 0.0, 1.0
    elif action_idx == 2:  # TURN_LEFT
        return -1.0, 0.5
    elif action_idx == 3:  # TURN_RIGHT
        return 1.0, 0.5
    else:
        return 0.0, 0.0


def agent_random() -> int:
    """Random agent: select random action"""
    return random.randint(0, 3)


def agent_heuristic(sensors: np.ndarray) -> int:
    """
    Simple heuristic agent based on sensor readings
    
    Args:
        sensors: Normalized sensor readings (1.0 = max range, 0.0 = contact)
    
    Returns:
        int: Action index
    """
    # Sensor indices: 0=far left, 1=left, 2=center, 3=right, 4=far right
    if len(sensors) < 5:
        # Fallback if sensor count is different
        return 1  # ACCELERATE
    
    left = sensors[0]
    center = sensors[2]
    right = sensors[4]
    
    # If front is blocked, turn to more open side
    if center < 0.3:
        if left > right:
            return 2  # TURN_LEFT
        else:
            return 3  # TURN_RIGHT
    
    # If front is clear but side is too close, adjust
    if left < 0.4:
        return 3  # TURN_RIGHT
    elif right < 0.4:
        return 2  # TURN_LEFT
    
    # Otherwise accelerate forward
    return 1  # ACCELERATE


def agent_neuro(network: NeuralNetwork, state: np.ndarray) -> int:
    """
    Neural network agent
    
    Args:
        network: Neural network
        state: State vector
    
    Returns:
        int: Action index (argmax of logits)
    """
    logits = network.forward(state)
    return int(np.argmax(logits))


def get_state(car: Car, sensors: SensorArray, world: dict) -> np.ndarray:
    """
    Extract state vector from car and sensors
    
    Args:
        car: Car object
        sensors: Sensor array
        world: World dictionary
    
    Returns:
        np.ndarray: State vector
    """
    # Get sensor readings
    sensor_readings = sensors.sense(car, world)
    
    # Normalize velocity
    vx_norm = car.vx / getattr(settings, 'STATE_NORM_VELOCITY', 8.0)
    vy_norm = car.vy / getattr(settings, 'STATE_NORM_VELOCITY', 8.0)
    
    # Normalize angle to [-1, 1]
    angle_norm = car.angle / getattr(settings, 'STATE_NORM_ANGLE', np.pi)
    
    # Concatenate state components
    state = np.concatenate([
        sensor_readings,
        [vx_norm, vy_norm, angle_norm]
    ])
    
    return state.astype(np.float32)


# ============================================================================
# EPISODE EXECUTION
# ============================================================================

def run_episode(car: Car, sensors: SensorArray, world: dict, 
                agent_type: str, network: Optional[NeuralNetwork] = None,
                render: bool = False, surface=None) -> dict:
    """
    Run a single episode
    
    Args:
        car: Car object
        sensors: Sensor array
        world: World dictionary
        agent_type: Agent type ("random", "heuristic", "neuro")
        network: Neural network (required for "neuro" agent)
        render: Whether to render
        surface: Pygame surface for rendering
    
    Returns:
        dict: Episode statistics
    """
    # Reset car to spawn
    spawn = world["spawn"]
    car.reset(spawn)
    
    # Reset checkpoint tracking
    world["meta"]["next_checkpoint_index"] = 0
    
    # Episode variables
    total_reward = 0.0
    time_alive = 0
    stuck_frames = 0
    last_distance = 0.0
    max_steps = getattr(settings, 'MAX_TIME_STEPS', 1500)
    
    done = False
    success = False
    
    while not done and time_alive < max_steps:
        # Get state
        state = get_state(car, sensors, world)
        
        # Select action
        if agent_type == "random":
            action_idx = agent_random()
        elif agent_type == "heuristic":
            action_idx = agent_heuristic(state[:len(sensors.angles_deg)])
        elif agent_type == "neuro":
            if network is None:
                action_idx = agent_random()
            else:
                action_idx = agent_neuro(network, state)
        else:
            action_idx = 1  # Default: ACCELERATE
        
        # Convert to continuous controls
        steer, throttle = select_action_discrete(action_idx)
        
        # Step car
        car.step(steer, throttle, getattr(settings, 'DT', 1.0/60.0), world)
        
        # Compute reward
        step_reward = 0.0
        
        # Survival reward
        step_reward += getattr(settings, 'REWARD_SURVIVAL', 0.05)
        
        # Progress reward (checkpoint)
        prog = progress_signal(car, world)
        if prog["passed_checkpoint"]:
            step_reward += getattr(settings, 'REWARD_CHECKPOINT', 100.0)
        
        # Distance progress reward
        current_distance = car.total_distance
        delta_distance = current_distance - last_distance
        last_distance = current_distance
        step_reward += delta_distance * getattr(settings, 'REWARD_PROGRESS_SCALE', 0.1)
        
        # Directional bonus (optional)
        if getattr(settings, 'USE_DIRECTIONAL_BONUS', False):
            next_idx = world["meta"].get("next_checkpoint_index", 0)
            if next_idx < len(world["checkpoints"]):
                cp = world["checkpoints"][next_idx]
                cp_x, cp_y = cp["pos"]
                dx = cp_x - car.x
                dy = cp_y - car.y
                dist = math.sqrt(dx*dx + dy*dy)
                if dist > 0:
                    # Dot product with velocity
                    dot = (dx * car.vx + dy * car.vy) / dist
                    step_reward += dot * getattr(settings, 'DIRECTIONAL_BONUS_SCALE', 0.2)
        
        # Check termination conditions
        if collision_check(car, world):
            step_reward += getattr(settings, 'PENALTY_COLLISION', -50.0)
            done = True if getattr(settings, 'DONE_ON_COLLISION', True) else False
            car.alive = False
            car.collided = True
        
        # Check success
        if prog["success"]:
            success = True
            done = True if getattr(settings, 'DONE_ON_SUCCESS', True) else False
        
        # Check stuck
        if car.speed < getattr(settings, 'MIN_SPEED_STUCK', 0.1):
            stuck_frames += 1
        else:
            stuck_frames = 0
        
        if stuck_frames >= getattr(settings, 'STUCK_FRAMES_LIMIT', 200):
            step_reward += getattr(settings, 'PENALTY_IDLE', -20.0)
            done = True if getattr(settings, 'DONE_ON_STUCK', True) else False
        
        total_reward += step_reward
        time_alive += 1
        
        # Render if needed
        if render and surface is not None and PYGAME_AVAILABLE:
            surface.fill(getattr(settings, 'COLOR_BACKGROUND', (40, 42, 54)))
            draw_track(surface, world)
            car.draw(surface)
            if getattr(settings, 'DRAW_SENSORS', True):
                sensors.draw(surface, car, world)
            pygame.display.flip()
    
    # Return episode statistics
    return {
        "total_reward": total_reward,
        "success": success,
        "distance": car.total_distance,
        "time_alive": time_alive,
        "checkpoints": world["meta"].get("next_checkpoint_index", 0)
    }


def evaluate_genome(theta: np.ndarray, network_template: NeuralNetwork,
                    car: Car, sensors: SensorArray, world: dict,
                    agent_type: str, num_episodes: int = 1) -> float:
    """
    Evaluate a genome (theta) over multiple episodes
    
    Args:
        theta: Parameter vector
        network_template: Network template for setting parameters
        car: Car object
        sensors: Sensor array
        world: World dictionary
        agent_type: Agent type
        num_episodes: Number of episodes to average
    
    Returns:
        float: Average fitness
    """
    # Set network parameters
    if agent_type == "neuro":
        network_template.set_params_flat(theta)
        network = network_template
    else:
        network = None
    
    total_fitness = 0.0
    
    for _ in range(num_episodes):
        episode_result = run_episode(car, sensors, world, agent_type, network, render=False)
        total_fitness += episode_result["total_reward"]
    
    return total_fitness / num_episodes


# ============================================================================
# TRAINING MODE
# ============================================================================

def train_mode(track: str, agent: str, seed: int, headless: bool):
    """
    Training mode: neuroevolution with GA
    
    Args:
        track: Track identifier
        agent: Agent type
        seed: Random seed
        headless: Run without rendering
    """
    print(f"[TRAIN] Starting training on track '{track}' with agent '{agent}'")
    print(f"[TRAIN] Seed: {seed}, Headless: {headless}")
    
    # Create project directories
    for dir_path in getattr(settings, 'PROJECT_DIRS', []):
        os.makedirs(dir_path, exist_ok=True)
    
    # Set seeds
    random.seed(seed)
    np.random.seed(seed)
    
    # Build world
    world = build_track(track)
    spawn = world["spawn"]
    
    # Initialize car
    car = Car(spawn["pos"][0], spawn["pos"][1], spawn["angle"])
    
    # Initialize sensors
    sensor_angles = getattr(settings, 'SENSOR_ANGLES_DEG', [-60, -30, 0, 30, 60])
    sensor_range = getattr(settings, 'SENSOR_MAX_RANGE', 200)
    sensor_noise = getattr(settings, 'SENSOR_NOISE_STD', 0.0)
    sensors = SensorArray(sensor_angles, sensor_range, sensor_noise)
    
    # Initialize neural network template
    state_dim = getattr(settings, 'STATE_DIM', len(sensor_angles) + 3)
    network = make_network(state_dim)
    param_size = network.param_size()
    
    print(f"[TRAIN] Network: {state_dim} -> {settings.NN_HIDDEN_SIZES} -> {settings.NN_OUTPUT_DIM} ({param_size} params)")
    
    # Initialize GA
    ga = GeneticAlgorithm(param_size, seed)
    
    # Training hyperparameters
    generations = getattr(settings, 'GENERATIONS', 150)
    episodes_per_genome = getattr(settings, 'EPISODES_PER_GENOME', 3)
    population_size = getattr(settings, 'POPULATION_SIZE', 50)
    
    # Logging
    log_file = settings.TRAIN_LOG_TEMPLATE.format(track=track)
    with open(log_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['generation', 'best', 'mean', 'std', 'success_rate', 'avg_distance'])
    
    print(f"[TRAIN] Logging to: {log_file}")
    print(f"[TRAIN] Population: {population_size}, Generations: {generations}")
    print(f"[TRAIN] Episodes per genome: {episodes_per_genome}")
    print()
    
    # Training loop
    best_fitness_ever = -np.inf
    
    for gen in range(generations):
        gen_start = time.time()
        
        # Get population
        population = ga.ask()
        
        # Evaluate population
        fitnesses = []
        success_count = 0
        total_distance = 0.0
        
        for i, theta in enumerate(population):
            fitness = 0.0
            genome_success = False
            genome_distance = 0.0
            
            for ep in range(episodes_per_genome):
                result = evaluate_genome(theta, network, car, sensors, world, agent, 1)
                fitness += result
                
                # Run one more time to get detailed stats
                network.set_params_flat(theta) if agent == "neuro" else None
                episode_result = run_episode(car, sensors, world, agent, network if agent == "neuro" else None, False)
                
                if episode_result["success"]:
                    genome_success = True
                genome_distance = max(genome_distance, episode_result["distance"])
            
            fitness /= episodes_per_genome
            fitnesses.append(fitness)
            
            if genome_success:
                success_count += 1
            total_distance += genome_distance
        
        # Update GA
        stats = ga.tell(fitnesses)
        
        # Compute aggregate stats
        success_rate = success_count / population_size
        avg_distance = total_distance / population_size
        
        gen_time = time.time() - gen_start
        
        # Log stats
        with open(log_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([gen, stats['best'], stats['mean'], stats['std'], success_rate, avg_distance])
        
        # Print progress
        print(f"Gen {gen:3d} | Best: {stats['best']:8.2f} | Mean: {stats['mean']:7.2f} | Std: {stats['std']:6.2f} | "
              f"Success: {success_rate*100:5.1f}% | Dist: {avg_distance:6.1f} | Time: {gen_time:.1f}s")
        
        # Save best model
        if stats['best'] > best_fitness_ever:
            best_fitness_ever = stats['best']
            
            if getattr(settings, 'SAVE_BEST', True):
                best_theta, _ = ga.get_best()
                network.set_params_flat(best_theta)
                
                best_model_path = settings.BEST_MODEL_TEMPLATE.format(track=track)
                model_data = {
                    "network": network.to_dict(),
                    "meta": {
                        "track": track,
                        "generation": gen,
                        "fitness": float(best_fitness_ever),
                        "seed": seed,
                        "agent": agent
                    }
                }
                
                with open(best_model_path, 'w') as f:
                    json.dump(model_data, f, indent=2)
                
                print(f"  ✓ Saved best model: {best_model_path}")
        
        # Save checkpoint periodically
        save_every = getattr(settings, 'SAVE_EVERY_GEN', 10)
        if (gen + 1) % save_every == 0:
            checkpoint_path = settings.CHECKPOINT_TEMPLATE.format(track=track, gen=gen)
            checkpoint_data = {
                "ga_state": ga.state_dict(),
                "meta": {
                    "track": track,
                    "generation": gen,
                    "best_fitness": float(best_fitness_ever),
                    "seed": seed
                }
            }
            
            with open(checkpoint_path, 'w') as f:
                json.dump(checkpoint_data, f)
            
            print(f"  ✓ Saved checkpoint: {checkpoint_path}")
    
    print()
    print(f"[TRAIN] Training complete! Best fitness: {best_fitness_ever:.2f}")


# ============================================================================
# PLAY MODE
# ============================================================================

def play_mode(track: str, agent: str, seed: int):
    """
    Play mode: visualize trained agent
    
    Args:
        track: Track identifier
        agent: Agent type
        seed: Random seed
    """
    if not PYGAME_AVAILABLE:
        print("[PLAY] Error: Pygame is required for play mode")
        return
    
    print(f"[PLAY] Starting play mode on track '{track}' with agent '{agent}'")
    
    # Set seeds
    random.seed(seed)
    np.random.seed(seed)
    
    # Build world
    world = build_track(track)
    spawn = world["spawn"]
    
    # Initialize car
    car = Car(spawn["pos"][0], spawn["pos"][1], spawn["angle"])
    
    # Initialize sensors
    sensor_angles = getattr(settings, 'SENSOR_ANGLES_DEG', [-60, -30, 0, 30, 60])
    sensor_range = getattr(settings, 'SENSOR_MAX_RANGE', 200)
    sensor_noise = getattr(settings, 'SENSOR_NOISE_STD', 0.0)
    sensors = SensorArray(sensor_angles, sensor_range, sensor_noise)
    
    # Load network if agent is neuro
    network = None
    best_fitness = None
    
    if agent == "neuro":
        best_model_path = settings.BEST_MODEL_TEMPLATE.format(track=track)
        
        if os.path.exists(best_model_path):
            print(f"[PLAY] Loading model: {best_model_path}")
            with open(best_model_path, 'r') as f:
                model_data = json.load(f)
            
            network = NeuralNetwork.from_dict(model_data["network"])
            best_fitness = model_data["meta"].get("fitness")
            print(f"[PLAY] Model loaded. Fitness: {best_fitness}")
        else:
            print(f"[PLAY] Warning: No trained model found at {best_model_path}")
            print(f"[PLAY] Using random agent instead")
            agent = "random"
    
    # Initialize pygame
    pygame.init()
    screen = pygame.display.set_mode((settings.SCREEN_WIDTH, settings.SCREEN_HEIGHT))
    pygame.display.set_caption(f"2D Car RL - {track.upper()} - {agent.upper()}")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont('monospace', settings.FONT_SIZE)
    
    # Game state
    running = True
    paused = False
    draw_sensors_flag = getattr(settings, 'DRAW_SENSORS', True)
    
    # Episode state
    episode_reward = 0.0
    time_alive = 0
    episode_num = 0
    
    # Reset episode
    car.reset(spawn)
    world["meta"]["next_checkpoint_index"] = 0
    episode_reward = 0.0
    time_alive = 0
    last_distance = 0.0
    
    # Main loop
    while running:
        # Handle events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    # Reset episode
                    car.reset(spawn)
                    world["meta"]["next_checkpoint_index"] = 0
                    episode_reward = 0.0
                    time_alive = 0
                    last_distance = 0.0
                    episode_num += 1
                elif event.key == pygame.K_t:
                    draw_sensors_flag = not draw_sensors_flag
        
        if not paused:
            # Get state
            state = get_state(car, sensors, world)
            
            # Select action
            if agent == "random":
                action_idx = agent_random()
            elif agent == "heuristic":
                action_idx = agent_heuristic(state[:len(sensor_angles)])
            elif agent == "neuro" and network is not None:
                action_idx = agent_neuro(network, state)
            else:
                action_idx = 1
            
            # Convert to controls
            steer, throttle = select_action_discrete(action_idx)
            
            # Step car
            car.step(steer, throttle, settings.DT, world)
            
            # Compute reward (same as training)
            step_reward = settings.REWARD_SURVIVAL
            
            prog = progress_signal(car, world)
            if prog["passed_checkpoint"]:
                step_reward += settings.REWARD_CHECKPOINT
            
            current_distance = car.total_distance
            delta_distance = current_distance - last_distance
            last_distance = current_distance
            step_reward += delta_distance * settings.REWARD_PROGRESS_SCALE
            
            if collision_check(car, world):
                step_reward += settings.PENALTY_COLLISION
                car.alive = False
                car.collided = True
            
            episode_reward += step_reward
            time_alive += 1
            
            # Auto-reset on collision or success
            if not car.alive or prog["success"]:
                time.sleep(1.0)  # Pause before reset
                car.reset(spawn)
                world["meta"]["next_checkpoint_index"] = 0
                episode_reward = 0.0
                time_alive = 0
                last_distance = 0.0
                episode_num += 1
        
        # Render
        screen.fill(settings.COLOR_BACKGROUND)
        draw_track(screen, world)
        car.draw(screen)
        
        if draw_sensors_flag:
            sensors.draw(screen, car, world)
        
        # HUD
        if getattr(settings, 'SHOW_HUD', True):
            hud_lines = [
                f"Agent: {agent.upper()}",
                f"Track: {track.upper()}",
                f"Episode: {episode_num}",
                f"Reward: {episode_reward:.1f}",
                f"Checkpoints: {world['meta'].get('next_checkpoint_index', 0)}/{len(world['checkpoints'])}",
                f"Time: {time_alive}",
                f"FPS: {clock.get_fps():.0f}",
            ]
            
            if best_fitness is not None:
                hud_lines.append(f"Best Fitness: {best_fitness:.1f}")
            
            if paused:
                hud_lines.append("PAUSED")
            
            y_offset = settings.HUD_PADDING
            for line in hud_lines:
                text_surf = font.render(line, True, settings.COLOR_TEXT)
                screen.blit(text_surf, (settings.HUD_PADDING, y_offset))
                y_offset += settings.HUD_LINE_HEIGHT
        
        pygame.display.flip()
        clock.tick(settings.FPS)
    
    pygame.quit()
    print("[PLAY] Exiting play mode")


# ============================================================================
# EVAL MODE
# ============================================================================

def eval_mode(track: str, agent: str, seed: int):
    """
    Evaluation mode: test agent over multiple episodes
    
    Args:
        track: Track identifier
        agent: Agent type
        seed: Random seed
    """
    print(f"[EVAL] Starting evaluation on track '{track}' with agent '{agent}'")
    
    # Set seeds
    random.seed(seed)
    np.random.seed(seed)
    
    # Build world
    world = build_track(track)
    spawn = world["spawn"]
    
    # Initialize car
    car = Car(spawn["pos"][0], spawn["pos"][1], spawn["angle"])
    
    # Initialize sensors
    sensor_angles = getattr(settings, 'SENSOR_ANGLES_DEG', [-60, -30, 0, 30, 60])
    sensor_range = getattr(settings, 'SENSOR_MAX_RANGE', 200)
    sensor_noise = getattr(settings, 'SENSOR_NOISE_STD', 0.0)
    sensors = SensorArray(sensor_angles, sensor_range, sensor_noise)
    
    # Load network if neuro
    network = None
    if agent == "neuro":
        best_model_path = settings.BEST_MODEL_TEMPLATE.format(track=track)
        
        if os.path.exists(best_model_path):
            print(f"[EVAL] Loading model: {best_model_path}")
            with open(best_model_path, 'r') as f:
                model_data = json.load(f)
            network = NeuralNetwork.from_dict(model_data["network"])
        else:
            print(f"[EVAL] Warning: No trained model found")
            agent = "random"
    
    # Evaluation settings
    num_episodes = getattr(settings, 'EVAL_EPISODES', 100)
    
    print(f"[EVAL] Running {num_episodes} episodes...")
    
    # Run episodes
    rewards = []
    successes = []
    distances = []
    
    for ep in range(num_episodes):
        result = run_episode(car, sensors, world, agent, network, render=False)
        
        rewards.append(result["total_reward"])
        successes.append(result["success"])
        distances.append(result["distance"])
        
        if (ep + 1) % 10 == 0:
            print(f"  Episode {ep+1}/{num_episodes}")
    
    # Compute statistics
    mean_reward = np.mean(rewards)
    std_reward = np.std(rewards)
    success_rate = np.mean(successes)
    mean_distance = np.mean(distances)
    
    print()
    print(f"[EVAL] Results:")
    print(f"  Mean Reward: {mean_reward:.2f} ± {std_reward:.2f}")
    print(f"  Success Rate: {success_rate*100:.1f}%")
    print(f"  Mean Distance: {mean_distance:.1f}")


# ============================================================================
# PLOT MODE
# ============================================================================

def plot_mode(track: str):
    """
    Plot training curves from log file
    
    Args:
        track: Track identifier
    """
    if not MATPLOTLIB_AVAILABLE:
        print("[PLOT] Error: Matplotlib is required for plot mode")
        print("[PLOT] Install with: pip install matplotlib")
        return
    
    log_file = settings.TRAIN_LOG_TEMPLATE.format(track=track)
    
    if not os.path.exists(log_file):
        print(f"[PLOT] Error: Log file not found: {log_file}")
        return
    
    print(f"[PLOT] Reading log: {log_file}")
    
    # Read CSV
    data = []
    with open(log_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            data.append(row)
    
    if len(data) == 0:
        print("[PLOT] Error: No data in log file")
        return
    
    # Extract columns
    generations = [int(row['generation']) for row in data]
    best_fitness = [float(row['best']) for row in data]
    mean_fitness = [float(row['mean']) for row in data]
    success_rate = [float(row['success_rate']) * 100 for row in data]
    
    # Create plots
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Fitness
    ax1 = axes[0]
    ax1.plot(generations, best_fitness, label='Best', linewidth=2, color='#50fa7b')
    ax1.plot(generations, mean_fitness, label='Mean', linewidth=2, color='#8be9fd', alpha=0.7)
    ax1.fill_between(generations, mean_fitness, alpha=0.2, color='#8be9fd')
    ax1.set_xlabel('Generation')
    ax1.set_ylabel('Fitness')
    ax1.set_title(f'Training Progress - {track.upper()}')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Success Rate
    ax2 = axes[1]
    ax2.plot(generations, success_rate, linewidth=2, color='#ff79c6')
    ax2.fill_between(generations, success_rate, alpha=0.3, color='#ff79c6')
    ax2.set_xlabel('Generation')
    ax2.set_ylabel('Success Rate (%)')
    ax2.set_title('Success Rate Over Time')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    plot_dir = getattr(settings, 'PLOT_DIR', 'results/plots')
    os.makedirs(plot_dir, exist_ok=True)
    plot_path = os.path.join(plot_dir, f'training_{track}.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"[PLOT] Saved plot: {plot_path}")
    
    plt.show()


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main():
    """Main entry point with argument parsing"""
    parser = argparse.ArgumentParser(description='2D Car Reinforcement Learning')
    
    parser.add_argument('--mode', type=str, 
                       choices=['train', 'play', 'eval', 'plot'],
                       default=getattr(settings, 'DEFAULT_MODE', 'train'),
                       help='Execution mode')
    
    parser.add_argument('--agent', type=str,
                       choices=['random', 'heuristic', 'neuro'],
                       default=getattr(settings, 'DEFAULT_AGENT', 'neuro'),
                       help='Agent type')
    
    parser.add_argument('--track', type=str,
                       choices=['easy', 'medium', 'hard'],
                       default=getattr(settings, 'DEFAULT_TRACK', 'medium'),
                       help='Track difficulty')
    
    parser.add_argument('--seed', type=int,
                       default=getattr(settings, 'GLOBAL_SEED', 42),
                       help='Random seed')
    
    parser.add_argument('--headless', action='store_true',
                       help='Run training without rendering')
    
    parser.add_argument('--plot', action='store_true',
                       help='Shortcut for plotting training curves')
    
    args = parser.parse_args()
    
    # Handle --plot shortcut (takes priority)
    if args.plot:
        plot_mode(args.track)
        return
    
    # Dispatch to appropriate mode
    if args.mode == 'train':
        train_mode(args.track, args.agent, args.seed, args.headless)
    elif args.mode == 'play':
        play_mode(args.track, args.agent, args.seed)
    elif args.mode == 'eval':
        eval_mode(args.track, args.agent, args.seed)
    elif args.mode == 'plot':
        plot_mode(args.track)
    else:
        print(f"Unknown mode: {args.mode}")
        sys.exit(1)


if __name__ == "__main__":
    main()
