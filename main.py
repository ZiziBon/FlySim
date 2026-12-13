"""3D Fly Brain Interactive Simulation.

Controls:
  Mouse              - look around (free camera)
  W/A/S/D            - move camera
  E / Q              - camera up / down
  Left Shift         - camera sprint
  Left click         - spawn food on the ground where you're looking
  Shift + Left click - spawn water where you're looking
  Right click (hold) - a threat follows your crosshair (looming -> escape)
  Space              - swat at the fly (knockback + nociceptive/escape burst)
  Arrow keys         - adjust wind vector (feeds the mechanosensory/ascending pathway)
  Tab                - cycle view: split / world-only / brain-only
  Esc                - quit
"""
import math
import sys

import numpy as np
import pygame
from OpenGL.GL import (
    GL_AMBIENT,
    GL_BLEND,
    GL_COLOR_BUFFER_BIT,
    GL_COLOR_MATERIAL,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_TEST,
    GL_DIFFUSE,
    GL_FOG,
    GL_FOG_COLOR,
    GL_FOG_END,
    GL_FOG_MODE,
    GL_FOG_START,
    GL_LIGHT0,
    GL_LIGHTING,
    GL_LINEAR,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_POSITION,
    GL_RGBA,
    GL_SCISSOR_TEST,
    GL_SRC_ALPHA,
    GL_UNSIGNED_BYTE,
    glBlendFunc,
    glClear,
    glClearColor,
    glDisable,
    glDrawPixels,
    glEnable,
    glFogf,
    glFogfv,
    glFogi,
    glLightfv,
    glLoadIdentity,
    glMatrixMode,
    glScissor,
    glViewport,
    glWindowPos2d,
)
from OpenGL.GL import GL_MODELVIEW, GL_PROJECTION
from OpenGL.GLU import gluLookAt, gluPerspective

import connectome_loader
import fly_renderer
from brain_model import BrainModel
from brain_visualizer import BrainVisualizer, draw_brain_hull
from fly_physics import FlyBody
from world_sim import World

WINDOW_SIZE = (1280, 720)
SKY_COLOR = (0.55, 0.75, 0.95, 1.0)
BRAIN_BG_COLOR = (0.04, 0.05, 0.08, 1.0)
MOUSE_SENSITIVITY = 0.0028
CAM_SPEED = 4.5
FEED_RATE = 0.35


class FreeCamera:
    def __init__(self, position, yaw=math.pi, pitch=-0.25):
        self.position = np.array(position, dtype=np.float64)
        self.yaw = yaw
        self.pitch = pitch

    def forward(self):
        return np.array(
            [
                math.cos(self.pitch) * math.sin(self.yaw),
                math.sin(self.pitch),
                math.cos(self.pitch) * math.cos(self.yaw),
            ]
        )

    def right(self):
        return np.array([math.cos(self.yaw), 0.0, -math.sin(self.yaw)])

    def look(self, dx, dy):
        self.yaw += dx * MOUSE_SENSITIVITY
        self.pitch = float(np.clip(self.pitch - dy * MOUSE_SENSITIVITY, -1.5, 1.5))

    def move(self, keys, dt):
        f, r = self.forward(), self.right()
        delta = np.zeros(3)
        if keys[pygame.K_w]:
            delta += f
        if keys[pygame.K_s]:
            delta -= f
        if keys[pygame.K_d]:
            delta += r
        if keys[pygame.K_a]:
            delta -= r
        if keys[pygame.K_e]:
            delta[1] += 1.0
        if keys[pygame.K_q]:
            delta[1] -= 1.0
        norm = np.linalg.norm(delta)
        if norm > 1e-6:
            delta /= norm
        boost = 2.6 if keys[pygame.K_LSHIFT] else 1.0
        self.position += delta * CAM_SPEED * boost * dt


def setup_gl_common():
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_LIGHTING)
    glEnable(GL_LIGHT0)
    glEnable(GL_COLOR_MATERIAL)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glLightfv(GL_LIGHT0, GL_POSITION, (5.0, 10.0, 5.0, 1.0))
    glLightfv(GL_LIGHT0, GL_DIFFUSE, (1.0, 1.0, 0.95, 1.0))
    glLightfv(GL_LIGHT0, GL_AMBIENT, (0.4, 0.42, 0.38, 1.0))
    glFogi(GL_FOG_MODE, GL_LINEAR)
    glFogfv(GL_FOG_COLOR, SKY_COLOR)
    glFogf(GL_FOG_START, 10.0)
    glFogf(GL_FOG_END, 45.0)


def set_world_camera(cam, viewport):
    glViewport(*viewport)
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    gluPerspective(70.0, viewport[2] / max(viewport[3], 1), 0.05, 200.0)
    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()
    look_at = cam.position + cam.forward()
    gluLookAt(*cam.position, *look_at, 0, 1, 0)


def set_brain_camera(viewport, angle):
    glViewport(*viewport)
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    gluPerspective(50.0, viewport[2] / max(viewport[3], 1), 0.1, 50.0)
    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()
    radius = 6.5
    cam_pos = (radius * math.sin(angle), 2.2, radius * math.cos(angle))
    gluLookAt(cam_pos[0], cam_pos[1], cam_pos[2], 0, 0, 0, 0, 1, 0)


def ray_plane_intersection(origin, direction, plane_y):
    if abs(direction[1]) < 1e-6:
        return None
    t = (plane_y - origin[1]) / direction[1]
    if t < 0:
        return None
    return origin + direction * t


def build_hud_text(clock, view_mode, world, fly, brain):
    status = "eating" if fly.eating else ("landed" if fly.landed else "flying")
    lines = [
        f"FPS {clock.get_fps():4.0f}  view[TAB]={view_mode}  nodes={brain.n}  fly={status}",
        "WASD+mouse look | E/Q up/down | LMB food, Shift+LMB water | RMB threat | SPACE swat | arrows wind",
        f"wind=({world.wind[0]:+.1f},{world.wind[1]:+.1f},{world.wind[2]:+.1f})"
        f"  giant-fiber={brain.giant_fiber_activation():.2f}  sources={len(world.foods)}",
    ]
    return lines


def draw_hud(font, lines, window_size):
    surf = pygame.Surface(window_size, pygame.SRCALPHA)
    y = 8
    for line in lines:
        text_surf = font.render(line, True, (235, 235, 235))
        surf.blit(text_surf, (10, y))
        y += 20
    data = pygame.image.tobytes(surf, "RGBA", True)
    glWindowPos2d(0, window_size[1] - surf.get_height())
    glDrawPixels(window_size[0], window_size[1], GL_RGBA, GL_UNSIGNED_BYTE, data)


def main():
    pygame.init()
    pygame.display.set_mode(WINDOW_SIZE, pygame.OPENGL | pygame.DOUBLEBUF)
    pygame.display.set_caption("3D Fly Brain Interactive Simulation")
    pygame.event.set_grab(True)
    pygame.mouse.set_visible(False)
    pygame.mouse.get_rel()
    font = pygame.font.SysFont("consolas", 16)
    clock = pygame.time.Clock()

    subgraph = connectome_loader.load_subgraph()
    brain = BrainModel(subgraph)
    fly = FlyBody(position=(0.0, 1.0, 0.0))
    world = World()
    visualizer = BrainVisualizer(brain)
    camera = FreeCamera(position=(0.0, 2.0, 4.0))

    setup_gl_common()

    view_mode = "split"
    brain_cam_angle = 0.0
    threat_active = False

    running = True
    while running:
        dt = min(clock.tick(60) / 1000.0, 1.0 / 20.0)
        dx, dy = pygame.mouse.get_rel()

        world_viewport = (0, 0, WINDOW_SIZE[0] // 2, WINDOW_SIZE[1])
        if view_mode == "world":
            world_viewport = (0, 0, WINDOW_SIZE[0], WINDOW_SIZE[1])

        camera.look(dx, dy)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_TAB:
                    view_mode = {"split": "world", "world": "brain", "brain": "split"}[view_mode]
                elif event.key == pygame.K_SPACE:
                    fly.swat(-fly.forward_vector() * 2.5 + np.array([0.0, 1.5, 0.0]))
                    if brain.giant_fiber_mask.any():
                        brain.activation[brain.giant_fiber_mask] = 1.0
                    brain.activation[brain.groups["ascending"]] = np.maximum(
                        brain.activation[brain.groups["ascending"]], 0.85
                    )
            elif event.type == pygame.MOUSEBUTTONDOWN and view_mode in ("split", "world"):
                if event.button == 1:
                    hit = ray_plane_intersection(camera.position, camera.forward(), plane_y=0.05)
                    if hit is not None:
                        kind = "water" if pygame.key.get_mods() & pygame.KMOD_SHIFT else "food"
                        world.spawn_food(hit, kind=kind)
                elif event.button == 3:
                    threat_active = True
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 3:
                threat_active = False
                world.clear_threat()

        if threat_active and view_mode in ("split", "world"):
            hit = ray_plane_intersection(camera.position, camera.forward(), plane_y=float(fly.position[1]))
            if hit is not None:
                world.set_threat(hit)

        keys = pygame.key.get_pressed()
        camera.move(keys, dt)

        wind_delta = np.zeros(3)
        if keys[pygame.K_LEFT]:
            wind_delta[0] -= 1.0
        if keys[pygame.K_RIGHT]:
            wind_delta[0] += 1.0
        if keys[pygame.K_UP]:
            wind_delta[2] -= 1.0
        if keys[pygame.K_DOWN]:
            wind_delta[2] += 1.0
        if np.any(wind_delta):
            world.set_wind(world.wind + wind_delta * dt * 1.5)
        else:
            world.set_wind(world.wind * 0.98)

        world.update(dt)
        ext_input = world.sensory_input(brain, fly, dt)
        brain.step(dt, ext_input)
        visualizer.update_history()

        left_wing, right_wing, leg_drive = brain.motor_readout()
        giant_fiber = brain.giant_fiber_activation()
        target = world.nearest_source(fly.position)
        target_pos = target["pos"] if target is not None else None
        fly.apply_motor_output(
            left_wing, right_wing, leg_drive, giant_fiber, world.wind, dt, nearby_target=target_pos
        )
        if fly.landed and fly.eating and target is not None:
            world.consume(target, FEED_RATE, dt)

        brain_cam_angle += dt * 0.25

        glEnable(GL_SCISSOR_TEST)

        if view_mode in ("split", "world"):
            glScissor(*world_viewport)
            glClearColor(*SKY_COLOR)
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
            glEnable(GL_LIGHTING)
            glEnable(GL_FOG)
            set_world_camera(camera, world_viewport)
            fly_renderer.draw_ground()
            fly_renderer.draw_environment_props()
            fly_renderer.draw_food_markers(world.foods)
            fly_renderer.draw_threat_marker(world.threat_pos, world.time)
            fly_renderer.draw_fly(fly)
            glDisable(GL_FOG)

        if view_mode == "split":
            brain_viewport = (WINDOW_SIZE[0] // 2, 0, WINDOW_SIZE[0] // 2, WINDOW_SIZE[1])
        elif view_mode == "brain":
            brain_viewport = (0, 0, WINDOW_SIZE[0], WINDOW_SIZE[1])
        else:
            brain_viewport = None

        if brain_viewport is not None:
            glScissor(*brain_viewport)
            glClearColor(*BRAIN_BG_COLOR)
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
            glDisable(GL_LIGHTING)
            set_brain_camera(brain_viewport, brain_cam_angle)
            draw_brain_hull()
            visualizer.draw_activity()

        glDisable(GL_SCISSOR_TEST)

        glViewport(0, 0, WINDOW_SIZE[0], WINDOW_SIZE[1])
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        from OpenGL.GLU import gluOrtho2D

        gluOrtho2D(0, WINDOW_SIZE[0], 0, WINDOW_SIZE[1])
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        glDisable(GL_LIGHTING)
        if brain_viewport is not None:
            graph_x = brain_viewport[0] + 20
            visualizer.draw_line_graph(graph_x, 20, brain_viewport[2] - 40, 110)

        draw_hud(font, build_hud_text(clock, view_mode, world, fly, brain), WINDOW_SIZE)

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    sys.exit(main())
