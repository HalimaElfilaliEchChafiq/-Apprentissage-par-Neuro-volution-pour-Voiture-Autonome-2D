"""
Settings module for 2D Car Reinforcement Learning Project
Centralizes all hyperparameters, configurations, and constants
"""

import os
import numpy as np

# ============================================================================
# A) GENERAL / MODES
# ============================================================================

# Default execution mode
DEFAULT_MODE = "train"  # Options: train, play, eval, plot
MODES = ("train", "play", "eval", "plot")

# Agent types available
AGENT_TYPES = ("random", "heuristic", "neuro")
DEFAULT_AGENT = "neuro"

# Track difficulty levels
TRACK_DIFFICULTIES = ("easy", "medium", "hard")
DEFAULT_TRACK = "medium"

# Rendering and display flags
RENDER = True  # Enable Pygame rendering
HEADLESS_TRAIN = False  # Run training without display for speed
DRAW_SENSORS = True  # Visualize sensor rays
SHOW_HUD = True  # Display statistics overlay
CAPTURE_STATS = True  # Log statistics during execution

# Random seeds for reproducibility
GLOBAL_SEED = 42
SEEDS = [42, 123, 456]  # Multiple seeds for experiments
N_SEEDS = len(SEEDS)


# ============================================================================
# B) WINDOW / TIMING / PYGAME
# ============================================================================

# Display dimensions
SCREEN_WIDTH = 1200
SCREEN_HEIGHT = 800

# Timing configuration
FPS = 60
DT = 1.0 / FPS  # Timestep for physics simulation

# Episode timeout (frames)
MAX_TIME_STEPS = 1500  # ~25 seconds at 60 FPS

# Color palette (RGB)
COLOR_BACKGROUND = (40, 42, 54)
COLOR_WALLS = (248, 248, 242)
COLOR_CAR_ALIVE = (80, 250, 123)
COLOR_CAR_DEAD = (255, 85, 85)
COLOR_SENSOR = (139, 233, 253)
COLOR_SENSOR_HIT = (255, 121, 198)
COLOR_CHECKPOINT = (241, 250, 140)
COLOR_TEXT = (248, 248, 242)
COLOR_HUD_BG = (68, 71, 90)

# UI configuration
FONT_SIZE = 18
HUD_PADDING = 10
HUD_LINE_HEIGHT = 25


# ============================================================================
# C) CAR PHYSICS (Top-down 2D dynamics)
# ============================================================================

# Car dimensions
CAR_WIDTH = 20
CAR_HEIGHT = 40
CAR_RADIUS = max(CAR_WIDTH, CAR_HEIGHT) / 2  # For collision approximation

# Movement parameters
MAX_SPEED = 8.0  # Maximum velocity magnitude
ACCELERATION = 0.5  # Acceleration rate when gas is pressed
BRAKE_DECELERATION = 0.8  # Deceleration when braking
FRICTION = 0.98  # Velocity decay per frame (0.98 = 2% loss)

# Rotation parameters
TURN_RATE = 5.0  # Degrees per frame at max speed
TURN_RATE_MIN = 2.0  # Minimum turn rate at low speed
SPEED_TURN_FACTOR = 0.6  # Turn rate scales with speed

# Stuck detection (for termination)
MIN_SPEED_STUCK = 0.1  # Speed threshold to consider car stuck
STUCK_FRAMES_LIMIT = 200  # Consecutive frames below threshold before termination


# ============================================================================
# D) SENSORS (Raycast configuration)
# ============================================================================

# Number of sensors and their angular distribution
SENSOR_COUNT = 5
SENSOR_ANGLES_DEG = [-60, -30, 0, 30, 60]  # Degrees relative to car heading

# Sensor properties
SENSOR_MAX_RANGE = 200  # Maximum detection distance (pixels)
SENSOR_NOISE_STD = 0.0  # Gaussian noise standard deviation (0 = no noise)
SENSOR_NORMALIZE = True  # Normalize distances to [0, 1] range

# Visual properties
SENSOR_LINE_WIDTH = 2
SENSOR_HIT_RADIUS = 4


# ============================================================================
# E) MDP / REINFORCEMENT LEARNING
# ============================================================================

# --- State Space Definition ---
# State components: [sensor_1, ..., sensor_n, velocity_x, velocity_y, angle]
STATE_COMPONENTS = ["sensors", "velocity", "angle"]
STATE_DIM = SENSOR_COUNT + 3  # sensors + vx + vy + theta (normalized)

# Normalization ranges for state components
STATE_NORM_VELOCITY = MAX_SPEED  # Normalize velocity by max speed
STATE_NORM_ANGLE = np.pi  # Normalize angle to [-1, 1]


# --- Action Space Definition (DISCRETE) ---
ACTION_SPACE_TYPE = "discrete"
ACTION_DIM = 4

# Action mapping
ACTION_NO_OP = 0
ACTION_ACCELERATE = 1
ACTION_TURN_LEFT = 2
ACTION_TURN_RIGHT = 3

ACTION_NAMES = {
    0: "NO_OP",
    1: "ACCELERATE",
    2: "TURN_LEFT",
    3: "TURN_RIGHT"
}


# --- Reward Shaping ---
# Progress reward (per unit distance traveled forward)
REWARD_PROGRESS_SCALE = 0.1

# Survival reward (per frame alive)
REWARD_SURVIVAL = 0.05

# Checkpoint bonus (when passing a checkpoint)
REWARD_CHECKPOINT = 100.0

# Collision penalty
PENALTY_COLLISION = -50.0

# Idle/stuck penalty (if stuck for too long)
PENALTY_IDLE = -20.0

# Progress record bonus (when achieving new max distance)
BONUS_RECORD_PROGRESS = 10.0

# Directional alignment bonus (optional)
DIRECTIONAL_BONUS_SCALE = 0.2  # Bonus for moving toward next checkpoint
USE_DIRECTIONAL_BONUS = True


# --- Termination Conditions ---
DONE_ON_COLLISION = True
DONE_ON_TIMEOUT = True
DONE_ON_STUCK = True
DONE_ON_SUCCESS = True

# Success criterion
SUCCESS_CRITERION = "all_checkpoints_passed"  # Complete circuit


# ============================================================================
# F) TRACK CONFIGURATIONS (Procedural Generation)
# ============================================================================

# Track generation parameters
WALL_THICKNESS = 5
TRACK_MARGIN = 50  # Distance from screen edges

# Predefined track configurations
TRACK_CONFIGS = {
    "easy": {
        "name": "Easy Oval",
        "difficulty": 1,
        "corridor_width": 150,  # Wide track
        "length": 1200,  # Total path length
        "turn_sharpness": 0.3,  # Low curvature
        "num_checkpoints": 8,
        "obstacles_count": 0,
        "seed": 42,
        "start_pos": (100, 400),
        "start_angle": 0,
    },
    "medium": {
        "name": "Medium Slalom",
        "difficulty": 2,
        "corridor_width": 100,
        "length": 1800,
        "turn_sharpness": 0.6,
        "num_checkpoints": 12,
        "obstacles_count": 3,
        "seed": 123,
        "start_pos": (100, 400),
        "start_angle": 0,
    },
    "hard": {
        "name": "Hard Circuit",
        "difficulty": 3,
        "corridor_width": 80,  # Narrow track
        "length": 2500,
        "turn_sharpness": 0.9,  # Sharp turns
        "num_checkpoints": 16,
        "obstacles_count": 5,
        "seed": 456,
        "start_pos": (100, 400),
        "start_angle": 0,
    }
}

# Default track for training
DEFAULT_TRACK_CONFIG = TRACK_CONFIGS[DEFAULT_TRACK]


# ============================================================================
# G) NEUROEVOLUTION (Genetic Algorithm / EANN)
# ============================================================================

# Population parameters
POPULATION_SIZE = 50
GENERATIONS = 150
EPISODES_PER_GENOME = 3  # Evaluate each genome multiple times for robustness

# Elite preservation
ELITE_FRACTION = 0.04  # Top 4% preserved
ELITE_COUNT = max(2, int(POPULATION_SIZE * ELITE_FRACTION))

# Selection parameters
SELECTION_METHOD = "tournament"  # Options: tournament, roulette
TOURNAMENT_K = 5  # Tournament size

# Genetic operators
CROSSOVER_RATE = 0.7  # Probability of crossover between parents
MUTATION_RATE = 0.15  # Probability of mutating each weight
MUTATION_STRENGTH = 0.3  # Standard deviation of mutation noise

# Early stopping
EARLY_STOPPING_ENABLED = True
EARLY_STOPPING_PATIENCE = 30  # Generations without improvement
EARLY_STOPPING_MIN_IMPROVEMENT = 1e-3  # Minimum fitness improvement threshold


# ============================================================================
# H) NEURAL NETWORK CONFIGURATION
# ============================================================================

# Network architecture
NN_INPUT_DIM = STATE_DIM  # Input layer size
NN_HIDDEN_SIZES = [16, 12]  # Hidden layer sizes [layer1, layer2, ...]
NN_OUTPUT_DIM = ACTION_DIM  # Output layer size (4 discrete actions)

# Activation functions
NN_ACTIVATION = "tanh"  # Options: tanh, relu, sigmoid
OUTPUT_ACTIVATION = "linear"  # Output layer (logits for argmax)

# Weight initialization
WEIGHT_INIT_MEAN = 0.0
WEIGHT_INIT_STD = 0.5

# Output mode
OUTPUT_MODE = "logits"  # Neural network outputs raw logits, action = argmax


# ============================================================================
# I) EXPERIMENTS / LOGGING / RESULTS
# ============================================================================

# Directory paths
LOG_DIR = "logs"
MODEL_DIR = "models"
RESULT_DIR = "results"
PLOT_DIR = os.path.join(RESULT_DIR, "plots")
CHECKPOINT_DIR = os.path.join(MODEL_DIR, "checkpoints")

# Ensure directories exist (handled by logger/main)
PROJECT_DIRS = [LOG_DIR, MODEL_DIR, RESULT_DIR, PLOT_DIR, CHECKPOINT_DIR]

# Log file templates
TRAIN_LOG_TEMPLATE = os.path.join(LOG_DIR, "train_{track}.csv")
EVAL_LOG_FILE = os.path.join(LOG_DIR, "eval.csv")
ABLATION_LOG_FILE = os.path.join(LOG_DIR, "ablation.csv")

# CSV logging schema
CSV_HEADER = [
    "timestamp",
    "mode",
    "agent",
    "track",
    "seed",
    "generation",
    "episode",
    "fitness",
    "distance",
    "time_alive",
    "checkpoints",
    "collision",
    "success",
    "best_fitness",
    "mean_fitness",
    "std_fitness"
]

# Model saving configuration
SAVE_BEST = True  # Save best model during training
SAVE_EVERY_GEN = 10  # Save checkpoint every N generations
BEST_MODEL_TEMPLATE = os.path.join(MODEL_DIR, "best_{track}.json")
CHECKPOINT_TEMPLATE = os.path.join(CHECKPOINT_DIR, "checkpoint_{track}_gen{gen}.json")

# Evaluation configuration
EVAL_EPISODES = 100  # Number of episodes for evaluation
EVAL_RENDER = True  # Render during evaluation


# ============================================================================
# J) ABLATION STUDY CONFIGURATIONS
# ============================================================================

ABLATION_CONFIGS = {
    # Ablation 1: Mutation rate sensitivity
    "mutation_rate": {
        "values": [0.05, 0.15, 0.30, 0.50],
        "default": MUTATION_RATE,
        "label": "Mutation Rate",
        "metric": "best_fitness"
    },
    
    # Ablation 2: Sensor count impact
    "sensor_counts": {
        "values": [3, 5, 7, 9],
        "default": SENSOR_COUNT,
        "label": "Number of Sensors",
        "angles": {
            3: [-45, 0, 45],
            5: [-60, -30, 0, 30, 60],
            7: [-90, -60, -30, 0, 30, 60, 90],
            9: [-120, -90, -60, -30, 0, 30, 60, 90, 120]
        },
        "metric": "mean_distance"
    },
    
    # Ablation 3: Hidden layer architecture
    "hidden_sizes": {
        "values": [
            [8],           # Shallow narrow
            [12],          # Shallow medium
            [16, 12],      # Medium (default)
            [32, 24],      # Deep wide
            [16, 16, 12]   # Deeper
        ],
        "default": NN_HIDDEN_SIZES,
        "label": "Network Architecture",
        "metric": "convergence_speed"
    }
}

# Ablation experiment settings
ABLATION_GENERATIONS = 100  # Reduced for faster ablation studies
ABLATION_SEEDS = SEEDS
ABLATION_RUNS_PER_CONFIG = 3  # Runs per configuration


# ============================================================================
# K) PLOTTING / VISUALIZATION
# ============================================================================

# Plot configuration
PLOT_DPI = 150
PLOT_FIGSIZE = (10, 6)
PLOT_STYLE = "seaborn-v0_8-darkgrid"  # Matplotlib style

# Smoothing for fitness curves
PLOT_SMOOTH_WINDOW = 10  # Moving average window size

# Colors for agent comparison plots
AGENT_COLORS = {
    "random": "#FF6B6B",
    "heuristic": "#4ECDC4",
    "neuro": "#45B7D1"
}

TRACK_COLORS = {
    "easy": "#95E77D",
    "medium": "#FFD93D",
    "hard": "#FF6B9D"
}


# ============================================================================
# L) UTILITY FUNCTIONS
# ============================================================================

def get_track_config(track_name: str) -> dict:
    """Retrieve track configuration by name"""
    if track_name not in TRACK_CONFIGS:
        raise ValueError(f"Unknown track: {track_name}. Available: {list(TRACK_CONFIGS.keys())}")
    return TRACK_CONFIGS[track_name]


def get_sensor_angles(sensor_count: int) -> list:
    """Get sensor angles for given count (for ablation studies)"""
    if sensor_count in ABLATION_CONFIGS["sensor_counts"]["angles"]:
        return ABLATION_CONFIGS["sensor_counts"]["angles"][sensor_count]
    else:
        # Generate evenly distributed angles
        span = 120  # Total angular span in degrees
        step = span / (sensor_count - 1) if sensor_count > 1 else 0
        return [int(-span/2 + i*step) for i in range(sensor_count)]


def get_log_file_path(mode: str, track: str = None) -> str:
    """Generate log file path based on mode and track"""
    if mode == "train" and track:
        return TRAIN_LOG_TEMPLATE.format(track=track)
    elif mode == "eval":
        return EVAL_LOG_FILE
    elif mode == "ablation":
        return ABLATION_LOG_FILE
    else:
        return os.path.join(LOG_DIR, f"{mode}.csv")


def get_model_path(track: str, best: bool = True, generation: int = None) -> str:
    """Generate model file path"""
    if best:
        return BEST_MODEL_TEMPLATE.format(track=track)
    else:
        return CHECKPOINT_TEMPLATE.format(track=track, gen=generation)


def validate_action(action: int) -> bool:
    """Validate action is within discrete action space"""
    return 0 <= action < ACTION_DIM


def normalize_state_component(value: float, max_value: float) -> float:
    """Normalize state component to [-1, 1] or [0, 1] range"""
    return np.clip(value / max_value, -1.0, 1.0)


# ============================================================================
# M) EXPERIMENT PRESETS
# ============================================================================

# Quick test configuration (for debugging)
QUICK_TEST_CONFIG = {
    "POPULATION_SIZE": 10,
    "GENERATIONS": 5,
    "MAX_TIME_STEPS": 300,
    "SAVE_EVERY_GEN": 1,
    "HEADLESS_TRAIN": True,
    "EPISODES_PER_GENOME": 1
}

# Full training configuration (for final experiments)
FULL_TRAIN_CONFIG = {
    "POPULATION_SIZE": 50,
    "GENERATIONS": 150,
    "MAX_TIME_STEPS": 1500,
    "SAVE_EVERY_GEN": 10,
    "EPISODES_PER_GENOME": 3
}


# ============================================================================
# N) VERBOSE / DEBUG
# ============================================================================

VERBOSE = True  # Print training progress
DEBUG = False  # Enable debug prints
LOG_EVERY_GEN = 1  # Console logging frequency (generations)


# ============================================================================
# CONFIGURATION VALIDATION
# ============================================================================

def validate_config():
    """Validate configuration consistency"""
    errors = []
    
    # Check sensor count matches angles
    if len(SENSOR_ANGLES_DEG) != SENSOR_COUNT:
        errors.append(f"SENSOR_ANGLES_DEG length ({len(SENSOR_ANGLES_DEG)}) != SENSOR_COUNT ({SENSOR_COUNT})")
    
    # Check state dimension calculation
    expected_state_dim = SENSOR_COUNT + 3  # sensors + vx + vy + theta
    if STATE_DIM != expected_state_dim:
        errors.append(f"STATE_DIM ({STATE_DIM}) != expected ({expected_state_dim})")
    
    # Check NN architecture consistency
    if NN_INPUT_DIM != STATE_DIM:
        errors.append(f"NN_INPUT_DIM ({NN_INPUT_DIM}) != STATE_DIM ({STATE_DIM})")
    
    if NN_OUTPUT_DIM != ACTION_DIM:
        errors.append(f"NN_OUTPUT_DIM ({NN_OUTPUT_DIM}) != ACTION_DIM ({ACTION_DIM})")
    
    # Check elite count
    if ELITE_COUNT > POPULATION_SIZE:
        errors.append(f"ELITE_COUNT ({ELITE_COUNT}) > POPULATION_SIZE ({POPULATION_SIZE})")
    
    # Check tournament size
    if TOURNAMENT_K > POPULATION_SIZE:
        errors.append(f"TOURNAMENT_K ({TOURNAMENT_K}) > POPULATION_SIZE ({POPULATION_SIZE})")
    
    if errors:
        raise ValueError("Configuration validation failed:\n" + "\n".join(errors))


# Run validation on import
if __name__ != "__main__":
    validate_config()


# ============================================================================
# END OF CONFIGURATION
# ============================================================================
