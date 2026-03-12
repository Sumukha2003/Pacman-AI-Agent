import pygame
import sys
import time
import math
import random
import heapq
from pathlib import Path
from collections import deque

import numpy as np
import torch
import torch.nn as nn

# ================================================================
# CONFIG
# ================================================================

CELL = 28
FPS = 60
SCREEN_BG = (8, 8, 24)
WALL_COLOR = (20, 20, 120)
PELLET_COLOR = (240, 240, 240)
POWER_COLOR = (255, 255, 255)
PLAYER_COLOR = (255, 220, 20)

GHOST_COLORS = {
    "blinky": (255, 0, 0),
    "pinky": (255, 184, 255),
    "inky": (0, 255, 255),
    "clyde": (255, 184, 82),
}

FONT_NAME = None

PLAYER_SPEED = 140
GHOST_SPEED = 100
SCARED_SPEED = 60

POPUP_DURATION = 30  # frames
BASE = Path(__file__).parent
AUDIO_PATH = BASE / "assets"

DIFFICULTY_CONFIG = {
    # Easy: Pacman NEVER dies (ghosts cannot kill him)
    "Easy":   {"ghost_speed_mul": 0.7, "no_death": True},
    "Medium": {"ghost_speed_mul": 1.0, "no_death": False},
    "Hard":   {"ghost_speed_mul": 1.3, "no_death": False},
}


# ================================================================
# BASIC LOADERS & RL MODEL
# ================================================================

def load_level(path: str):
    """Load maze text file into a 2D grid."""
    with open(path, "r") as f:
        lines = [line.rstrip("\n") for line in f if line.strip() != ""]
    width = max(len(row) for row in lines)
    grid = [list(row.ljust(width, " ")) for row in lines]
    return grid


class DQN(nn.Module):
    """Same architecture as used in train_dqn.py."""
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, output_dim),
        )

    def forward(self, x):
        return self.net(x)


def load_model(model_path: Path, input_dim: int, output_dim: int):
    """
    Load trained RL model if exists and shape matches.
    If anything is wrong, returns None and game runs without RL.
    """
    if not model_path.exists():
        print("[INFO] model.pth not found — AI mode will run without RL model.")
        return None

    model = DQN(input_dim, output_dim)
    try:
        # For PyTorch >= 2.6 ensure weights_only=False
        state = torch.load(model_path, map_location="cpu", weights_only=False)
        if not isinstance(state, dict):
            print("[WARNING] model.pth is not a state_dict — ignoring.")
            return None

        # Quick sanity check on first layer shape if present
        w0 = state.get("net.0.weight", None)
        if w0 is not None and w0.shape[1] != input_dim:
            print("[WARNING] model.pth input size mismatch "
                  f"(model {w0.shape[1]} vs expected {input_dim}) — ignoring RL model.")
            return None

        model.load_state_dict(state)
        model.eval()
        print("[INFO] RL model loaded successfully.")
        return model
    except Exception as e:
        print("[WARNING] Could not load RL model:", e)
        print("[INFO] Falling back to heuristic/manual AI only.")
        return None


# ================================================================
# PATHFINDING (A*)
# ================================================================

def astar(start, goal, grid):
    """Returns A* path as list of grid positions."""
    w, h = len(grid[0]), len(grid)

    def h_cost(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    open_list = []
    heapq.heappush(open_list, (0, start))
    came = {}
    gscore = {start: 0}
    visited = set()

    while open_list:
        _, current = heapq.heappop(open_list)

        if current == goal:
            path = [current]
            while current in came:
                current = came[current]
                path.append(current)
            return list(reversed(path))

        if current in visited:
            continue
        visited.add(current)

        x, y = current
        for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h and grid[ny][nx] != "#":
                tentative = gscore[current] + 1
                if (nx, ny) not in gscore or tentative < gscore[(nx, ny)]:
                    gscore[(nx, ny)] = tentative
                    priority = tentative + h_cost((nx, ny), goal)
                    heapq.heappush(open_list, (priority, (nx, ny)))
                    came[(nx, ny)] = current

    return None


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


# ================================================================
# POPUP ANIMATION
# ================================================================

class ScorePopup:
    def __init__(self, text, x, y, font):
        self.text = text
        self.x = x
        self.y = y
        self.timer = POPUP_DURATION
        self.font = font

    def update(self):
        self.timer -= 1
        self.y -= 0.4  # float up slowly
        return self.timer > 0

    def draw(self, surface):
        alpha = int(255 * (self.timer / POPUP_DURATION))
        surf = self.font.render(self.text, True, (255, 255, 0))
        surf.set_alpha(alpha)
        surface.blit(surf, (int(self.x), int(self.y)))


# ================================================================
# ENTITY CLASSES
# ================================================================

class SmoothMover:
    """Base for any grid-based object that moves by pixel interpolation."""
    def __init__(self, grid_pos):
        self.grid_pos = tuple(grid_pos)
        self.dest = self.grid_pos
        self.pixel_pos = (
            self.grid_pos[0] * CELL + CELL // 2,
            self.grid_pos[1] * CELL + CELL // 2,
        )
        self.speed = PLAYER_SPEED

    def set_dest(self, target):
        self.dest = (int(target[0]), int(target[1]))

    def update(self, dt, grid):
        """Pixel interpolation toward destination tile."""
        tx = self.dest[0] * CELL + CELL // 2
        ty = self.dest[1] * CELL + CELL // 2

        x, y = self.pixel_pos
        dx, dy = tx - x, ty - y

        distance = math.hypot(dx, dy)
        if distance < 1e-3:
            self.pixel_pos = (tx, ty)
            self.grid_pos = self.dest
            return

        max_step = self.speed * dt
        if distance <= max_step:
            self.pixel_pos = (tx, ty)
            self.grid_pos = self.dest
        else:
            self.pixel_pos = (x + dx / distance * max_step,
                              y + dy / distance * max_step)


class Player(SmoothMover):
    def __init__(self, pos):
        super().__init__(pos)
        self.next_dir = (0, 0)
        self.dir = (0, 0)
        self.speed = PLAYER_SPEED
        self.score = 0
        self.lives = 3
        self.anim_phase = 0.0

    def request_move(self, d, grid):
        tx, ty = self.grid_pos[0] + d[0], self.grid_pos[1] + d[1]
        if 0 <= tx < len(grid[0]) and 0 <= ty < len(grid) and grid[ty][tx] != "#":
            self.next_dir = d

    def update(self, dt, grid):
        if self.grid_pos == self.dest:
            if self.next_dir != (0, 0):
                tx = self.grid_pos[0] + self.next_dir[0]
                ty = self.grid_pos[1] + self.next_dir[1]
                if 0 <= tx < len(grid[0]) and 0 <= ty < len(grid) and grid[ty][tx] != "#":
                    self.dir = self.next_dir
                    self.set_dest((tx, ty))

            if self.dir != (0, 0):
                tx = self.grid_pos[0] + self.dir[0]
                ty = self.grid_pos[1] + self.dir[1]
                if 0 <= tx < len(grid[0]) and 0 <= ty < len(grid) and grid[ty][tx] != "#":
                    self.set_dest((tx, ty))

        super().update(dt, grid)
        self.anim_phase = (self.anim_phase + dt * 12) % (2 * math.pi)


class Ghost(SmoothMover):
    def __init__(self, pos, role):
        super().__init__(pos)
        self.role = role
        self.start = pos
        self.color = GHOST_COLORS.get(role, (200, 200, 200))
        self.speed = GHOST_SPEED

        self.frightened = False
        self.fright_timer = 0.0
        self.mode = "scatter"
        self.path = []
        self.path_i = 0

    def reset(self):
        self.grid_pos = self.start
        self.pixel_pos = (
            self.start[0] * CELL + CELL // 2,
            self.start[1] * CELL + CELL // 2,
        )
        self.dest = self.grid_pos
        self.frightened = False
        self.fright_timer = 0.0
        self.mode = "scatter"
        self.path = []
        self.path_i = 0

    def random_wander(self, grid):
        """Simple wandering — choose a random valid neighbor when standing on tile."""
        if self.grid_pos != self.dest:
            return
        choices = []
        x, y = self.grid_pos
        for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < len(grid[0]) and 0 <= ny < len(grid) and grid[ny][nx] != "#":
                choices.append((nx, ny))
        if choices:
            self.set_dest(random.choice(choices))

    def update_ai(self, dt, grid, player, ghosts, chase_active=True):
        """Handles ghost movement logic & frightened behavior.

        If chase_active is False, the ghost will not chase the player and will
        instead wander randomly. No pathfinding or chase targets are set.
        """
        if not chase_active:
            # If frightened, decrement frightened timer so frightened state still times out.
            if self.frightened:
                self.fright_timer -= dt
                if self.fright_timer <= 0:
                    self.frightened = False
            # Wander while idle (no chasing)
            self.random_wander(grid)
            return

        # If frightened, move away from player
        if self.frightened:
            self.speed = SCARED_SPEED
            best = None
            best_d = -1
            for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                nx, ny = self.grid_pos[0] + dx, self.grid_pos[1] + dy
                if 0 <= nx < len(grid[0]) and 0 <= ny < len(grid) and grid[ny][nx] != "#":
                    d = manhattan((nx, ny), player.grid_pos)
                    if d > best_d:
                        best_d = d
                        best = (nx, ny)
            if best:
                self.set_dest(best)
            return

        # Normal chase speed (difficulty scaling applied outside)
        # Target logic: simple Pac-Man style
        if self.role == "blinky":
            target = player.grid_pos
        elif self.role == "pinky":
            target = (
                player.grid_pos[0] + player.dir[0] * 3,
                player.grid_pos[1] + player.dir[1] * 3,
            )
        elif self.role == "inky":
            target = (
                player.grid_pos[0] + (self.start[0] - player.grid_pos[0]) // 2,
                player.grid_pos[1] + (self.start[1] - player.grid_pos[1]) // 2,
            )
        else:  # clyde
            d = manhattan(self.grid_pos, player.grid_pos)
            if d > 8:
                target = player.grid_pos
            else:
                target = self.start

        path = astar(self.grid_pos, target, grid)
        if path and len(path) >= 2:
            self.path = path
            self.path_i = 1
            self.set_dest(self.path[1])

    def follow_path(self):
        if not self.path:
            return
        if self.grid_pos == self.dest and self.path_i + 1 < len(self.path):
            self.path_i += 1
            self.set_dest(self.path[self.path_i])

    def update(self, dt, grid, player):
        if self.frightened:
            self.fright_timer -= dt
            if self.fright_timer <= 0:
                self.frightened = False

        self.follow_path()
        super().update(dt, grid)


# ================================================================
# DRAWING
# ================================================================

def draw_pacman(surface, pixel_pos, radius, direction, phase):
    x, y = int(pixel_pos[0]), int(pixel_pos[1])
    pygame.draw.circle(surface, PLAYER_COLOR, (x, y), radius)

    dx, dy = direction
    angle = 0 if (dx, dy) == (0, 0) else math.degrees(math.atan2(dy, dx))

    mouth = 25 + math.sin(phase) * 20
    start = angle + mouth / 2
    end = angle - mouth / 2

    p1 = (
        int(x + radius * math.cos(math.radians(start))),
        int(y + radius * math.sin(math.radians(start))),
    )
    p2 = (
        int(x + radius * math.cos(math.radians(end))),
        int(y + radius * math.sin(math.radians(end))),
    )

    pygame.draw.polygon(surface, SCREEN_BG, [(x, y), p1, p2])


def draw_ghost(surface, pixel_pos, radius, color, frightened, eye_dir):
    x, y = int(pixel_pos[0]), int(pixel_pos[1])

    # Head
    pygame.draw.circle(surface, color, (x, y - radius // 4), radius)

    # Body bumps
    base_y = int(y + radius // 2)
    bump_step = max(2, radius // 3)
    for i in range(-radius, radius, bump_step):
        pygame.draw.circle(surface, color, (x + i, base_y), bump_step // 2)

    # Eyes
    eye_r = radius // 5
    offset = radius // 3
    left_eye = (x - offset, y - radius // 6)
    right_eye = (x + offset, y - radius // 6)

    pygame.draw.circle(surface, (255, 255, 255), left_eye, eye_r)
    pygame.draw.circle(surface, (255, 255, 255), right_eye, eye_r)

    pupil_dx = int(eye_dir[0] * eye_r / 2)
    pupil_dy = int(eye_dir[1] * eye_r / 2)

    pygame.draw.circle(
        surface, (0, 0, 80),
        (left_eye[0] + pupil_dx, left_eye[1] + pupil_dy),
        eye_r // 2,
    )
    pygame.draw.circle(
        surface, (0, 0, 80),
        (right_eye[0] + pupil_dx, right_eye[1] + pupil_dy),
        eye_r // 2,
    )

    if frightened:
        s = pygame.Surface((radius * 2, radius * 2), pygame.SRCALPHA)
        pygame.draw.circle(s, (80, 160, 255, 120), (radius, radius), radius)
        surface.blit(s, (x - radius, y - radius))


# ================================================================
# GAME CLASS
# ================================================================

class Game:
    def __init__(self, level_files, model=None):
        pygame.init()
        pygame.font.init()
        try:
            pygame.mixer.init()
        except Exception:
            print("[WARNING] pygame.mixer.init() failed — audio disabled.")
        self.model = model

        self.level_files = level_files
        self.level_index = 0

        self.grid = None
        self.player = None
        self.ghosts = []
        self.pellets = set()
        self.power = set()
        self.score_popups = []

        self.screen = None
        self.clock = pygame.time.Clock()
        self.fullscreen = False

        self.manual_mode = True
        self.ai_mode = False

        # New: ghosts are passive until chase_active is True
        self.chase_active = False

        self.base_width = 0
        self.base_height = 0
        self.base_surface = None

        self.difficulty = "Medium"
        self.diff_cfg = DIFFICULTY_CONFIG[self.difficulty]
        self.no_death = self.diff_cfg["no_death"]

        self.initial_pellet_count = 0
        self.start_tile = (1, 1)

        self.sounds = {}
        self.load_sounds()

        # First load of level to know size
        self.load_level(self.level_files[self.level_index])

        # UI flow
        self.start_screen()
        self.difficulty_menu()  # sets final difficulty & applies speeds

        # Auto fullscreen
        try:
            self.toggle_fullscreen()
        except Exception:
            pass

    # ------------------------------------------------------------
    # AUDIO
    # ------------------------------------------------------------

    def load_sounds(self):
        names = ["waka", "pellet", "power", "eatghost",
                 "death", "click", "win"]
        for name in names:
            path = AUDIO_PATH / f"{name}.wav"
            if path.exists():
                try:
                    snd = pygame.mixer.Sound(str(path))
                    snd.set_volume(0.6)
                    self.sounds[name] = snd
                except Exception:
                    self.sounds[name] = None
                    print(f"[WARNING] Could not load sound {name}.wav")
            else:
                self.sounds[name] = None

    def play_sound(self, name):
        s = self.sounds.get(name)
        if s is not None:
            try:
                s.play()
            except Exception:
                pass

    # ------------------------------------------------------------
    # FULLSCREEN
    # ------------------------------------------------------------

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        if self.fullscreen:
            info = pygame.display.Info()
            self.screen = pygame.display.set_mode(
                (info.current_w, info.current_h), pygame.FULLSCREEN
            )
        else:
            self.screen = pygame.display.set_mode(
                (self.base_width, self.base_height)
            )

    # ------------------------------------------------------------
    # START SCREEN (with background image)
    # ------------------------------------------------------------

    def start_screen(self):
        w = max(len(self.grid[0]) * CELL, 600)
        h = len(self.grid) * CELL + 60
        self.screen = pygame.display.set_mode((w, h))

        font_big = pygame.font.SysFont(FONT_NAME, 60)
        font_small = pygame.font.SysFont(FONT_NAME, 28)

        button = pygame.Rect(0, 0, 260, 80)
        button.center = (w // 2, h // 2)

        bg = None
        bg_path = AUDIO_PATH / "start_bg.jpg"
        if bg_path.exists():
            try:
                bg_raw = pygame.image.load(str(bg_path))
                bg = pygame.transform.smoothscale(bg_raw, (w, h))
            except Exception:
                bg = None

        waiting = True
        while waiting:
            mx, my = pygame.mouse.get_pos()
            hover = button.collidepoint((mx, my))

            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()
                if ev.type == pygame.MOUSEBUTTONDOWN and hover:
                    self.play_sound("click")
                    waiting = False
                if ev.type == pygame.KEYDOWN and ev.key == pygame.K_RETURN:
                    self.play_sound("click")
                    waiting = False

            if bg is not None:
                self.screen.blit(bg, (0, 0))
            else:
                self.screen.fill((5, 5, 20))

            title = font_big.render("PACMAN AI RL", True, (255, 220, 120))
            self.screen.blit(title, (w // 2 - title.get_width() // 2, 120))

            color = (90, 170, 255) if hover else (50, 130, 210)
            pygame.draw.rect(self.screen, color, button, border_radius=12)

            txt = font_big.render("PLAY", True, (10, 10, 20))
            self.screen.blit(
                txt,
                (button.centerx - txt.get_width() // 2,
                 button.centery - txt.get_height() // 2),
            )

            hint = font_small.render(
                "Press ENTER or click PLAY", True, (220, 220, 220)
            )
            self.screen.blit(
                hint,
                (w // 2 - hint.get_width() // 2, h - 80),
            )

            pygame.display.flip()
            self.clock.tick(40)

    # ------------------------------------------------------------
    # DIFFICULTY MENU
    # ------------------------------------------------------------

    def difficulty_menu(self):
        w = max(len(self.grid[0]) * CELL, 600)
        h = len(self.grid) * CELL + 60
        self.screen = pygame.display.set_mode((w, h))

        font_big = pygame.font.SysFont(FONT_NAME, 48)
        font_med = pygame.font.SysFont(FONT_NAME, 32)

        buttons = {
            "Easy": pygame.Rect(w // 2 - 140, 200, 280, 60),
            "Medium": pygame.Rect(w // 2 - 140, 280, 280, 60),
            "Hard": pygame.Rect(w // 2 - 140, 360, 280, 60),
        }

        choosing = True
        while choosing:
            mx, my = pygame.mouse.get_pos()

            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()
                if ev.type == pygame.MOUSEBUTTONDOWN:
                    for diff, rect in buttons.items():
                        if rect.collidepoint(ev.pos):
                            self.difficulty = diff
                            self.diff_cfg = DIFFICULTY_CONFIG[self.difficulty]
                            self.no_death = self.diff_cfg["no_death"]
                            choosing = False

            self.screen.fill((5, 5, 20))

            title = font_big.render("SELECT DIFFICULTY", True, (255, 240, 180))
            self.screen.blit(title, (w // 2 - title.get_width() // 2, 100))

            for diff, rect in buttons.items():
                hover = rect.collidepoint((mx, my))
                color = (80, 180, 255) if hover else (40, 120, 200)
                pygame.draw.rect(self.screen, color, rect, border_radius=12)

                label = font_med.render(diff, True, (10, 10, 30))
                self.screen.blit(
                    label,
                    (rect.centerx - label.get_width() // 2,
                     rect.centery - label.get_height() // 2),
                )

            pygame.display.flip()
            self.clock.tick(40)

        # Apply difficulty scaling to ghosts
        self.apply_difficulty_to_ghosts()

    def apply_difficulty_to_ghosts(self):
        mul = self.diff_cfg["ghost_speed_mul"]
        for g in self.ghosts:
            g.speed = GHOST_SPEED * mul

    # ------------------------------------------------------------
    # LEVEL LOAD
    # ------------------------------------------------------------

    def load_level(self, path):
        self.grid = load_level(path)

        h = len(self.grid)
        w = len(self.grid[0])
        self.base_width = w * CELL
        self.base_height = h * CELL + 48
        self.base_surface = pygame.Surface((self.base_width, self.base_height))

        self.pellets.clear()
        self.power.clear()
        self.ghosts.clear()
        self.score_popups.clear()

        player_start = None
        ghost_positions = []

        for y, row in enumerate(self.grid):
            for x, ch in enumerate(row):
                if ch == ".":
                    self.pellets.add((x, y))
                    self.grid[y][x] = " "
                elif ch == "o":
                    self.power.add((x, y))
                    self.grid[y][x] = " "
                elif ch == "P":
                    player_start = (x, y)
                    self.grid[y][x] = " "
                elif ch == "G":
                    ghost_positions.append((x, y))
                    self.grid[y][x] = " "

        if not player_start:
            player_start = (1, 1)

        self.start_tile = player_start
        self.player = Player(player_start)
        self.initial_pellet_count = len(self.pellets) + len(self.power)

        roles = ["blinky", "pinky", "inky", "clyde"]
        for i, role in enumerate(roles):
            pos = ghost_positions[i] if i < len(ghost_positions) else (w // 2, h // 2)
            g = Ghost(pos, role)
            self.ghosts.append(g)

        # Apply difficulty speed scaling if already selected
        self.diff_cfg = DIFFICULTY_CONFIG.get(self.difficulty, DIFFICULTY_CONFIG["Medium"])
        self.no_death = self.diff_cfg["no_death"]
        self.apply_difficulty_to_ghosts()

        self.state = "playing"
        self.level_start_time = time.time()

    # ------------------------------------------------------------
    # RL AI PLAYER
    # ------------------------------------------------------------

    def update_ai_player(self):
        if self.model is None:
            # No RL model => simple heuristic: A* to nearest pellet
            if self.player.grid_pos == self.player.dest:
                if self.pellets or self.power:
                    targets = list(self.pellets) + list(self.power)
                    best_path = None
                    best_len = 99999
                    for t in targets:
                        p = astar(self.player.grid_pos, t, self.grid)
                        if p and len(p) < best_len:
                            best_len = len(p)
                            best_path = p
                    if best_path and len(best_path) >= 2:
                        self.player.set_dest(best_path[1])
            return

        # Build observation vector (same as pacman_env)
        obs = self.build_observation()
        obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            q_values = self.model(obs_tensor)
            action = int(torch.argmax(q_values).item())

        # 0=up,1=down,2=left,3=right
        if action == 0:
            self.player.request_move((0, -1), self.grid)
        elif action == 1:
            self.player.request_move((0, 1), self.grid)
        elif action == 2:
            self.player.request_move((-1, 0), self.grid)
        elif action == 3:
            self.player.request_move((1, 0), self.grid)

    def build_observation(self):
        h = len(self.grid)
        w = len(self.grid[0])

        flat = []
        for y in range(h):
            for x in range(w):
                if (x, y) in self.pellets or (x, y) in self.power:
                    flat.append(1.0)
                elif self.grid[y][x] == "#":
                    flat.append(1.0)
                else:
                    flat.append(0.0)

        px, py = self.player.grid_pos
        ghost_pos = []
        for g in self.ghosts:
            ghost_pos.append(g.grid_pos[0])
            ghost_pos.append(g.grid_pos[1])

        return np.array(flat + [px, py] + ghost_pos, dtype=np.float32)

    # ------------------------------------------------------------
    # PELLET CONSUMPTION
    # ------------------------------------------------------------

    def consume_pellets(self):
        gp = self.player.grid_pos

        def popup(text):
            px, py = self.player.pixel_pos
            self.add_popup(text, (px, py))

        if gp in self.pellets:
            self.pellets.remove(gp)
            self.player.score += 10
            popup("+10")
            self.play_sound("waka")

        if gp in self.power:
            self.power.remove(gp)
            self.player.score += 50
            popup("+50")
            self.play_sound("power")

            for g in self.ghosts:
                g.frightened = True
                g.fright_timer = 6.0
                g.path = []
                g.path_i = 0

    def add_popup(self, text, pixel_pos):
        x, y = int(pixel_pos[0]), int(pixel_pos[1])
        font = pygame.font.SysFont(FONT_NAME, 22)
        self.score_popups.append(ScorePopup(text, x, y, font))

    # ------------------------------------------------------------
    # RESPAWN (for Medium/Hard only)
    # ------------------------------------------------------------

    def respawn_player(self):
        lives = self.player.lives
        score = self.player.score
        self.player = Player(self.start_tile)
        self.player.lives = lives
        self.player.score = score
        for g in self.ghosts:
            g.reset()
        self.apply_difficulty_to_ghosts()

    # ------------------------------------------------------------
    # UPDATE
    # ------------------------------------------------------------

    def update(self, dt):
        if self.state != "playing":
            return

        # AI or manual movement
        if self.ai_mode:
            self.update_ai_player()

        self.player.update(dt, self.grid)

        # Pass chase_active to ghost AI so they don't chase until activation
        for g in self.ghosts:
            g.update_ai(dt, self.grid, self.player, self.ghosts, chase_active=self.chase_active)

        for g in self.ghosts:
            g.update(dt, self.grid, self.player)

        # Pellets
        self.consume_pellets()

        # Ghost collisions
        for g in self.ghosts:
            if g.grid_pos == self.player.grid_pos:
                # If chase is not active, ignore collisions entirely
                if not self.chase_active:
                    continue

                if g.frightened:
                    # Eat ghost
                    self.player.score += 200
                    self.add_popup("+200", g.pixel_pos)
                    self.play_sound("eatghost")
                    g.reset()
                    self.apply_difficulty_to_ghosts()
                    continue

                # Normal collision
                if self.no_death:
                    # EASY MODE: Pacman never dies; just ignore collision
                    continue
                else:
                    # Medium/Hard: Pacman loses life
                    self.player.lives -= 1
                    self.play_sound("death")
                    if self.player.lives <= 0:
                        self.state = "dead"
                    else:
                        self.respawn_player()
                    return

        # Level complete?
        if not self.pellets and not self.power:
            self.state = "complete"
            self.play_sound("win")

    # ------------------------------------------------------------
    # DRAW
    # ------------------------------------------------------------

    def draw(self):
        surface = self.base_surface
        surface.fill(SCREEN_BG)

        # Maze
        for y, row in enumerate(self.grid):
            for x, ch in enumerate(row):
                rx, ry = x * CELL, y * CELL
                if ch == "#":
                    pygame.draw.rect(surface, WALL_COLOR, (rx, ry, CELL, CELL))
                if (x, y) in self.pellets:
                    pygame.draw.circle(
                        surface,
                        PELLET_COLOR,
                        (rx + CELL // 2, ry + CELL // 2),
                        max(2, CELL // 9),
                    )
                if (x, y) in self.power:
                    pygame.draw.circle(
                        surface,
                        POWER_COLOR,
                        (rx + CELL // 2, ry + CELL // 2),
                        max(5, CELL // 4),
                    )

        # Ghosts
        for g in self.ghosts:
            px, py = g.pixel_pos
            dx = self.player.grid_pos[0] - g.grid_pos[0]
            dy = self.player.grid_pos[1] - g.grid_pos[1]
            if abs(dx) > abs(dy):
                eye_dir = (1 if dx > 0 else -1, 0)
            else:
                eye_dir = (0, 1 if dy > 0 else -1)

            draw_ghost(
                surface,
                (px, py),
                CELL // 2 - 2,
                (100, 100, 100) if g.frightened else g.color,
                g.frightened,
                eye_dir,
            )

        # Pac-Man
        direction = self.player.dir if self.player.dir != (0, 0) else self.player.next_dir
        draw_pacman(surface, self.player.pixel_pos, CELL // 2 - 2,
                    direction, self.player.anim_phase)

        # Popups
        for popup in self.score_popups[:]:
            if popup.update():
                popup.draw(surface)
            else:
                self.score_popups.remove(popup)

        # HUD
        hud_y = len(self.grid) * CELL
        pygame.draw.rect(surface, (10, 10, 40),
                         (0, hud_y, self.base_width, 48))

        font = pygame.font.SysFont(FONT_NAME, 20)
        mode = "AI" if self.ai_mode else "Manual"
        chase_state = "ON" if self.chase_active else "OFF"
        hud = (
            f"Score: {self.player.score}   "
            f"Lives: {self.player.lives}   "
            f"Mode: {mode}   "
            f"Chase: {chase_state}   "
            f"Difficulty: {self.difficulty}"
        )
        surface.blit(font.render(hud, True, (220, 220, 220)), (10, hud_y + 14))

        # Scale to screen
        sw, sh = self.screen.get_size()
        if (sw, sh) != (self.base_width, self.base_height):
            scaled = pygame.transform.smoothscale(surface, (sw, sh))
            self.screen.blit(scaled, (0, 0))
        else:
            self.screen.blit(surface, (0, 0))

        # Overlays
        big = pygame.font.SysFont(FONT_NAME, 50)

        if self.state == "dead":
            msg = big.render(f"GAME OVER  |  SCORE: {self.player.score}",
                             True, (255, 120, 120))
            self.screen.blit(
                msg,
                (sw // 2 - msg.get_width() // 2,
                 sh // 2 - msg.get_height() // 2),
            )

        if self.state == "complete":
            msg = big.render(f"LEVEL COMPLETE  |  SCORE: {self.player.score}",
                             True, (120, 255, 120))
            self.screen.blit(
                msg,
                (sw // 2 - msg.get_width() // 2,
                 sh // 2 - msg.get_height() // 2),
            )

        pygame.display.flip()

    # ------------------------------------------------------------
    # EVENTS
    # ------------------------------------------------------------

    def handle_event(self, event):
        if event.type == pygame.QUIT:
            pygame.quit()
            sys.exit()

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                pygame.quit()
                sys.exit()

            if event.key == pygame.K_F11:
                self.toggle_fullscreen()

            if event.key == pygame.K_r:
                # Restart current level
                self.load_level(self.level_files[self.level_index])

            # Manual vs AI switch
            if event.key == pygame.K_m:
                self.manual_mode = True
                self.ai_mode = False
                # Activate chase when switching modes (user requested)
                self.chase_active = True
            if event.key == pygame.K_c:
                self.manual_mode = False
                self.ai_mode = True
                # Activate chase when switching modes (user requested)
                self.chase_active = True

            # Manual arrows
            if self.manual_mode and self.state == "playing":
                if event.key == pygame.K_LEFT:
                    self.player.request_move((-1, 0), self.grid)
                elif event.key == pygame.K_RIGHT:
                    self.player.request_move((1, 0), self.grid)
                elif event.key == pygame.K_UP:
                    self.player.request_move((0, -1), self.grid)
                elif event.key == pygame.K_DOWN:
                    self.player.request_move((0, 1), self.grid)

    # ------------------------------------------------------------
    # MAIN LOOP
    # ------------------------------------------------------------

    def run(self):
        while True:
            dt = self.clock.tick(FPS) / 1000.0
            for ev in pygame.event.get():
                self.handle_event(ev)
            self.update(dt)
            self.draw()


# ================================================================
# LEVEL DISCOVERY
# ================================================================

def find_levels(directory: Path):
    directory = Path(directory)
    levels = sorted([str(p) for p in directory.glob("*.txt")])
    if not levels:
        raise FileNotFoundError("No level files found in /mazes folder.")
    return levels


# ================================================================
# MAIN ENTRY
# ================================================================

if __name__ == "__main__":
    print("Launching Pac-Man RL Game...")

    try:
        level_files = find_levels(BASE / "mazes")
    except Exception as e:
        print(e)
        sys.exit(1)

    sample_grid = load_level(level_files[0])
    h = len(sample_grid)
    w = len(sample_grid[0])

    grid_size = w * h
    player_dim = 2
    ghost_dim = 8  # 4 ghosts * 2 coords
    input_dim = grid_size + player_dim + ghost_dim
    output_dim = 4  # up/down/left/right

    model_path = BASE / "model.pth"
    model = load_model(model_path, input_dim, output_dim)

    Game(level_files, model=model).run()
