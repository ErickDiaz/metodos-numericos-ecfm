"""
Simulación de péndulo simple y doble.
Algoritmos seleccionables: RK4, Euler, Euler Simpléctico, Velocity Verlet.
Péndulo doble: presets de régimen caótico + péndulo sombra (δθ₁=0.001 rad).

Controles:
  TAB       — alterna simple / doble
  A         — cambia algoritmo de integración
  C         — cambia preset caótico  (solo péndulo doble)
  S         — muestra/oculta péndulo sombra  (solo péndulo doble)
  SPACE     — pausa / reanuda
  ↑ / ↓    — sube / baja velocidad
  R         — reinicia con preset actual
  Q / ESC   — salir
"""

import pygame
import numpy as np
import sys

# ── Parámetros globales ───────────────────────────────────────────────────────
G      = 9.81
DT     = 0.005          # paso de integración (s) — más pequeño = más estable
SCALE  = 170            # px / m
W, H   = 1080, 720
ORIGIN = (430, 240)     # punto de pivote en pantalla

SPEED_LEVELS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
BASE_STEPS   = 8        # sub-pasos / frame a velocidad 1×

ALGORITHMS = ["RK4", "Euler", "Euler Simp.", "Velocity Verlet"]

# Condiciones iniciales del péndulo doble ordenadas de regular a caótico.
# La perturbación δθ₁ = 0.001 rad del péndulo sombra es invisible al inicio
# pero el caos la amplifica exponencialmente.
CHAOS_PRESETS = [
    {"name": "Ordenado",       "t1":  20, "t2":  20,
     "desc": "Movimiento casi-periódico, sin caos"},
    {"name": "Transición",     "t1":  80, "t2":  80,
     "desc": "Cuasi-periódico, trayectorias cerradas"},
    {"name": "Caótico",        "t1": 120, "t2": 150,
     "desc": "Caos débil — sombra diverge lentamente"},
    {"name": "Caos fuerte",    "t1": 160, "t2": 170,
     "desc": "Caos intenso — divergencia rápida"},
    {"name": "Casi invertido", "t1": 175, "t2": 179,
     "desc": "Caos máximo — extremadamente sensible"},
]
SHADOW_DELTA = 0.001    # perturbación inicial (rad) para el péndulo sombra


# ── Integradores genéricos ────────────────────────────────────────────────────

def step_rk4(f, t, y, dt):
    k1 = f(t,        y)
    k2 = f(t + dt/2, y + dt/2 * k1)
    k3 = f(t + dt/2, y + dt/2 * k2)
    k4 = f(t + dt,   y + dt   * k3)
    return y + (dt / 6) * (k1 + 2*k2 + 2*k3 + k4)


def step_euler(f, t, y, dt):
    return y + dt * f(t, y)


def step_symplectic(f_accel, t, y, dt):
    """
    Euler simpléctico para ẋ=v, v̇=a(x,v).
    Estado empaquetado como [q0, v0, q1, v1, ...] (índices pares=pos, impares=vel).
    Actualiza velocidad con aceleración en posición actual, luego posición con
    velocidad nueva — preserva el volumen del espacio de fase (Liouville).
    """
    q = y[::2].copy()
    v = y[1::2].copy()
    a = f_accel(t, q, v)
    v_new = v + dt * a
    q_new = q + dt * v_new
    out = np.empty_like(y)
    out[::2]  = q_new
    out[1::2] = v_new
    return out


def step_verlet(f_accel, t, y, dt):
    """
    Velocity Verlet: q_{n+1} = q + v·dt + ½a·dt², v_{n+1} = v + ½(a+a_new)·dt.
    Para el péndulo doble la aceleración depende de ω, por lo que a_new se evalúa
    con la velocidad anterior (aproximación estándar cuando el acoplamiento es débil).
    """
    q = y[::2].copy()
    v = y[1::2].copy()
    a = f_accel(t, q, v)
    q_new = q + v * dt + 0.5 * a * dt**2
    a_new = f_accel(t + dt, q_new, v)   # velocidad antigua — aproximación
    v_new = v + 0.5 * (a + a_new) * dt
    out = np.empty_like(y)
    out[::2]  = q_new
    out[1::2] = v_new
    return out


# ── Péndulo simple ────────────────────────────────────────────────────────────

class SimplePendulum:
    """Estado: [θ, ω] — índices pares=posición, impares=velocidad."""

    def __init__(self, L=1.0, theta0=np.pi/4, omega0=0.0,
                 color=(50, 200, 255)):
        self.L = L
        self.color = color
        self._init = np.array([theta0, omega0], dtype=float)
        self.state  = self._init.copy()
        self.trail: list[tuple[int, int]] = []

    def _ode(self, t, y):
        return np.array([y[1], -(G / self.L) * np.sin(y[0])])

    def _accel(self, t, q, v):
        return np.array([-(G / self.L) * np.sin(q[0])])

    def reset(self):
        self.state = self._init.copy()
        self.trail.clear()

    def step(self, t, algo):
        if algo == "RK4":
            self.state = step_rk4(self._ode, t, self.state, DT)
        elif algo == "Euler":
            self.state = step_euler(self._ode, t, self.state, DT)
        elif algo == "Euler Simp.":
            self.state = step_symplectic(self._accel, t, self.state, DT)
        else:  # Velocity Verlet
            self.state = step_verlet(self._accel, t, self.state, DT)

    def position(self):
        th = self.state[0]
        return (int(ORIGIN[0] + self.L * SCALE * np.sin(th)),
                int(ORIGIN[1] + self.L * SCALE * np.cos(th)))

    def energy(self, m=1.0):
        th, om = self.state
        return 0.5 * m * self.L**2 * om**2 - m * G * self.L * np.cos(th)

    def draw(self, surf):
        px, py = self.position()
        self.trail.append((px, py))
        if len(self.trail) > 500:
            self.trail.pop(0)
        if len(self.trail) > 2:
            pygame.draw.lines(surf, (*self.color, 60), False, self.trail, 1)
        pygame.draw.line(surf, (200, 200, 200), ORIGIN, (px, py), 2)
        pygame.draw.circle(surf, self.color, (px, py), 14)


# ── Péndulo doble ─────────────────────────────────────────────────────────────

class DoublePendulum:
    """
    Estado: [θ1, ω1, θ2, ω2] — ecuaciones de Euler-Lagrange exactas.
    Índices pares=[θ1,θ2], impares=[ω1,ω2] para compatibilidad con integradores.
    """

    def __init__(self, L1=1.0, L2=0.8, m1=1.0, m2=1.0,
                 theta1=np.pi/2, theta2=np.pi/2,
                 color=(255, 130, 50)):
        self.L1, self.L2 = L1, L2
        self.m1, self.m2 = m1, m2
        self.color = color
        self._theta1_0 = theta1
        self._theta2_0 = theta2
        self._init = np.array([theta1, 0.0, theta2, 0.0], dtype=float)
        self.state  = self._init.copy()
        self.trail: list[tuple[int, int]] = []

    def _angular_accels(self, t, q, v):
        """q=[θ1,θ2], v=[ω1,ω2] → [α1,α2]."""
        t1, t2 = q
        w1, w2 = v
        L1, L2, m1, m2 = self.L1, self.L2, self.m1, self.m2
        d = t1 - t2
        cd, sd = np.cos(d), np.sin(d)

        denom = (m1 + m2) * L1 - m2 * L1 * cd**2

        a1 = (m2 * L1 * w1**2 * sd * cd
              + m2 * G  * np.sin(t2) * cd
              + m2 * L2 * w2**2 * sd
              - (m1 + m2) * G * np.sin(t1)) / denom

        a2 = (-m2 * L2 * w2**2 * sd * cd
              + (m1 + m2) * (G * np.sin(t1) * cd
                             - L1 * w1**2 * sd
                             - G * np.sin(t2))) / ((L2 / L1) * denom)

        return np.array([a1, a2])

    def _ode(self, t, y):
        q, v = y[::2], y[1::2]
        a = self._angular_accels(t, q, v)
        out = np.empty_like(y)
        out[::2]  = v
        out[1::2] = a
        return out

    def set_init(self, theta1_deg, theta2_deg):
        t1 = np.radians(theta1_deg)
        t2 = np.radians(theta2_deg)
        self._init = np.array([t1, 0.0, t2, 0.0], dtype=float)

    def reset(self, delta=0.0):
        s = self._init.copy()
        s[0] += delta
        self.state = s
        self.trail.clear()

    def step(self, t, algo):
        if algo == "RK4":
            self.state = step_rk4(self._ode, t, self.state, DT)
        elif algo == "Euler":
            self.state = step_euler(self._ode, t, self.state, DT)
        elif algo == "Euler Simp.":
            self.state = step_symplectic(self._angular_accels, t, self.state, DT)
        else:  # Velocity Verlet
            self.state = step_verlet(self._angular_accels, t, self.state, DT)

    def positions(self):
        t1, _, t2, _ = self.state
        x1 = ORIGIN[0] + self.L1 * SCALE * np.sin(t1)
        y1 = ORIGIN[1] + self.L1 * SCALE * np.cos(t1)
        x2 = x1 + self.L2 * SCALE * np.sin(t2)
        y2 = y1 + self.L2 * SCALE * np.cos(t2)
        return (int(x1), int(y1)), (int(x2), int(y2))

    def bob2_pos_m(self):
        """Posición del segundo bob en metros (para calcular separación)."""
        t1, _, t2, _ = self.state
        x1 = self.L1 * np.sin(t1)
        y1 = self.L1 * np.cos(t1)
        return np.array([x1 + self.L2 * np.sin(t2),
                         y1 + self.L2 * np.cos(t2)])

    def draw(self, surf, ghost=False, ghost_color=None):
        p1, p2 = self.positions()
        c_main = ghost_color if ghost_color else self.color

        if not ghost:
            self.trail.append(p2)
            if len(self.trail) > 900:
                self.trail.pop(0)
            if len(self.trail) > 2:
                pygame.draw.lines(surf, (*c_main, 55), False, self.trail, 1)

        c_rod  = (100, 100, 100) if ghost else (200, 200, 200)
        c_bob1 = (70,  70,  70)  if ghost else (180, 180, 180)
        c_bob2 = tuple(max(0, x - 140) for x in c_main) if ghost else c_main
        r1 = 7 if ghost else 10
        r2 = 9 if ghost else 14

        pygame.draw.line(surf, c_rod, ORIGIN, p1, 1 if ghost else 2)
        pygame.draw.line(surf, c_rod, p1, p2,  1 if ghost else 2)
        pygame.draw.circle(surf, c_bob1, p1, r1)
        pygame.draw.circle(surf, c_bob2, p2, r2)


# ── HUD ───────────────────────────────────────────────────────────────────────

HUD_X = 640   # columna izquierda del panel de información

def _text(surf, font, txt, x, y, color=(210, 210, 210)):
    surf.blit(font.render(txt, True, color), (x, y))


def draw_hud(surf, font, font_sm, sim_time, mode, algo_idx,
             speed, paused, preset_idx, show_shadow,
             separation, energy0, energy_now):
    algo  = ALGORITHMS[algo_idx]
    x, dy = HUD_X, 26

    # ── título del panel ──────────────────────────────────────────────────
    pygame.draw.rect(surf, (30, 30, 45), (x - 10, 5, 430, H - 10), border_radius=8)

    y = 18
    _text(surf, font, "Péndulo — ECFM", x, y, (180, 200, 255))
    y += dy + 4

    # ── modo ──────────────────────────────────────────────────────────────
    mode_lbl = "Simple" if mode == "simple" else "Doble"
    _text(surf, font, f"Modo:       {mode_lbl}   [TAB]", x, y)
    y += dy

    # ── algoritmo ─────────────────────────────────────────────────────────
    algo_color = {
        "RK4":             (100, 220, 100),
        "Euler":           (255, 110, 110),
        "Euler Simp.":     (100, 200, 255),
        "Velocity Verlet": (255, 210,  80),
    }[algo]
    _text(surf, font, f"Algoritmo:  ", x, y)
    _text(surf, font, f"{algo}   [A]", x + 150, y, algo_color)
    y += dy

    # ── velocidad ─────────────────────────────────────────────────────────
    _text(surf, font, f"Velocidad:  {speed:.2f}×   [↑ ↓]", x, y)
    y += dy

    # ── pausa ─────────────────────────────────────────────────────────────
    if paused:
        _text(surf, font, "  ⏸  PAUSADO   [SPACE]", x, y, (255, 220, 60))
    else:
        _text(surf, font, "Estado:     corriendo  [SPACE]", x, y)
    y += dy

    # ── tiempo ────────────────────────────────────────────────────────────
    _text(surf, font, f"Tiempo:     {sim_time:7.2f} s", x, y)
    y += dy + 10

    # ── sección péndulo doble ─────────────────────────────────────────────
    if mode == "double":
        pygame.draw.line(surf, (60, 60, 80), (x - 5, y), (x + 415, y), 1)
        y += 12

        preset = CHAOS_PRESETS[preset_idx]
        _text(surf, font, "── Régimen Caótico ──", x, y, (180, 200, 255))
        y += dy

        _text(surf, font, f"Preset:     {preset['name']}   [C]", x, y, (255, 200, 100))
        y += dy

        t1 = CHAOS_PRESETS[preset_idx]["t1"]
        t2 = CHAOS_PRESETS[preset_idx]["t2"]
        _text(surf, font_sm, f"θ₁={t1}°  θ₂={t2}°    R = reiniciar", x, y, (170, 170, 170))
        y += 22

        _text(surf, font_sm, preset["desc"], x, y, (150, 180, 150))
        y += 28

        # ── péndulo sombra ─────────────────────────────────────────────
        shadow_lbl = "visible" if show_shadow else "oculto"
        shadow_clr = (200, 120, 200) if show_shadow else (120, 120, 120)
        _text(surf, font, f"Sombra:     {shadow_lbl}   [S]", x, y, shadow_clr)
        y += dy

        if show_shadow and separation is not None:
            # barra de separación (log-scale, 0..1 m → ancho de barra)
            sep_log = min(1.0, np.log10(max(separation, 1e-6) + 1) / np.log10(2.0))
            bar_w   = int(sep_log * 360)
            bar_color = (
                int(255 * sep_log),
                int(255 * (1 - sep_log)),
                60,
            )
            pygame.draw.rect(surf, (50, 50, 60), (x, y, 360, 14), border_radius=4)
            if bar_w > 0:
                pygame.draw.rect(surf, bar_color, (x, y, bar_w, 14), border_radius=4)
            y += 18
            chaos_str = "CAÓTICO" if separation > 0.1 else f"{separation:.4f} m"
            chaos_clr = (255, 80, 80) if separation > 0.1 else (150, 220, 150)
            _text(surf, font, f"Separación: {chaos_str}", x, y, chaos_clr)
            y += dy

    # ── energía ───────────────────────────────────────────────────────────
    pygame.draw.line(surf, (60, 60, 80), (x - 5, y + 4), (x + 415, y + 4), 1)
    y += 16

    if energy0 is not None and energy_now is not None:
        dE = energy_now - energy0
        dE_color = (255, 80, 80) if abs(dE) > 0.1 else (150, 220, 150)
        _text(surf, font, f"E₀:         {energy0:+.4f} J", x, y)
        y += dy
        _text(surf, font, f"ΔE:         {dE:+.6f} J", x, y, dE_color)
        y += dy

    # ── controles ─────────────────────────────────────────────────────────
    pygame.draw.line(surf, (60, 60, 80), (x - 5, y + 4), (x + 415, y + 4), 1)
    y += 16
    controls = [
        "TAB  simple/doble   A    algoritmo",
        "C    preset caótico S    sombra",
        "↑↓   velocidad      SPACE pausa",
        "R    reiniciar      Q/ESC salir",
    ]
    for line in controls:
        _text(surf, font_sm, line, x, y, (130, 130, 150))
        y += 20


# ── Energía del péndulo doble (conservada por las ecuaciones de Lagrange) ─────

def energy_double(dp: DoublePendulum):
    t1, w1, t2, w2 = dp.state
    L1, L2, m1, m2 = dp.L1, dp.L2, dp.m1, dp.m2
    # Energía cinética
    T = (0.5 * (m1 + m2) * L1**2 * w1**2
         + 0.5 * m2 * L2**2 * w2**2
         + m2 * L1 * L2 * w1 * w2 * np.cos(t1 - t2))
    # Energía potencial
    V = -(m1 + m2) * G * L1 * np.cos(t1) - m2 * G * L2 * np.cos(t2)
    return T + V


# ── Loop principal ────────────────────────────────────────────────────────────

def main():
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Péndulo Simple / Doble — ECFM")
    clock    = pygame.time.Clock()
    font     = pygame.font.SysFont("monospace", 17)
    font_sm  = pygame.font.SysFont("monospace", 14)

    mode        = "double"
    algo_idx    = 0          # RK4 por defecto
    speed_idx   = 2          # 1× por defecto
    paused      = False
    preset_idx  = 0
    show_shadow = True

    def make_simple():
        return SimplePendulum(L=1.0, theta0=np.pi / 3)

    def make_double(preset_i, delta=0.0):
        p = CHAOS_PRESETS[preset_i]
        dp = DoublePendulum(L1=1.0, L2=0.8)
        dp.set_init(p["t1"], p["t2"])
        dp.reset(delta=delta)
        return dp

    sp  = make_simple()
    dp  = make_double(preset_idx)
    dps = make_double(preset_idx, delta=SHADOW_DELTA)   # péndulo sombra

    # energía inicial (para calcular deriva)
    e0_simple = sp.energy()
    e0_double = energy_double(dp)

    sim_time = 0.0

    running = True
    while running:
        algo = ALGORITHMS[algo_idx]

        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key in (pygame.K_q, pygame.K_ESCAPE):
                    running = False

                elif ev.key == pygame.K_TAB:
                    mode = "simple" if mode == "double" else "double"

                elif ev.key == pygame.K_a:
                    algo_idx = (algo_idx + 1) % len(ALGORITHMS)
                    # reinicia con mismo preset para comparar limpio
                    sp  = make_simple()
                    dp  = make_double(preset_idx)
                    dps = make_double(preset_idx, delta=SHADOW_DELTA)
                    e0_simple = sp.energy()
                    e0_double = energy_double(dp)
                    sim_time  = 0.0

                elif ev.key == pygame.K_c and mode == "double":
                    preset_idx = (preset_idx + 1) % len(CHAOS_PRESETS)
                    dp  = make_double(preset_idx)
                    dps = make_double(preset_idx, delta=SHADOW_DELTA)
                    e0_double = energy_double(dp)
                    sim_time  = 0.0

                elif ev.key == pygame.K_s and mode == "double":
                    show_shadow = not show_shadow

                elif ev.key == pygame.K_SPACE:
                    paused = not paused

                elif ev.key == pygame.K_UP:
                    speed_idx = min(speed_idx + 1, len(SPEED_LEVELS) - 1)
                elif ev.key == pygame.K_DOWN:
                    speed_idx = max(speed_idx - 1, 0)

                elif ev.key == pygame.K_r:
                    sp  = make_simple()
                    dp  = make_double(preset_idx)
                    dps = make_double(preset_idx, delta=SHADOW_DELTA)
                    e0_simple = sp.energy()
                    e0_double = energy_double(dp)
                    sim_time  = 0.0

        # ── avanzar física ────────────────────────────────────────────────
        if not paused:
            steps = max(1, round(BASE_STEPS * SPEED_LEVELS[speed_idx]))
            for _ in range(steps):
                sp.step(sim_time, algo)
                dp.step(sim_time, algo)
                dps.step(sim_time, algo)
                sim_time += DT

        # ── separación sombra vs principal ────────────────────────────────
        separation = None
        if mode == "double" and show_shadow:
            diff = dp.bob2_pos_m() - dps.bob2_pos_m()
            separation = float(np.linalg.norm(diff))

        # ── energía actual ────────────────────────────────────────────────
        if mode == "simple":
            energy_now = sp.energy()
            energy0    = e0_simple
        else:
            energy_now = energy_double(dp)
            energy0    = e0_double

        # ── dibujar ───────────────────────────────────────────────────────
        screen.fill((15, 15, 25))

        # línea divisoria panel
        pygame.draw.line(screen, (40, 40, 55), (HUD_X - 14, 0), (HUD_X - 14, H), 1)

        if mode == "simple":
            sp.draw(screen)
        else:
            if show_shadow:
                # sombra: péndulo perturbado en rojo apagado
                dps.draw(screen, ghost=True, ghost_color=(200, 80, 80))
            dp.draw(screen)

        draw_hud(screen, font, font_sm, sim_time, mode, algo_idx,
                 SPEED_LEVELS[speed_idx], paused, preset_idx, show_shadow,
                 separation, energy0, energy_now)

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
