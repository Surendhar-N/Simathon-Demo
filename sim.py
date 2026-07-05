import taichi as ti
import numpy as np
import math

try:
    ti.init(arch=ti.gpu)
except Exception:
    ti.init(arch=ti.cpu)
    print("Running on CPU, expect lower FPS. Lower the particle count if it crawls.")

# =============================================================================
# SIMULATION PARAMETERS & CONSTANTS
# =============================================================================
# Screen size
res_x, res_y = 1280, 800

# Physics constants
GM = 1.0        # Gravitational constant * Mass of black hole
c = 1.0         # Speed of light
rg = 2.0        # Schwarzschild radius (2 * GM / c^2)

# Particle count
num_particles = 60000

# Accretion Disk bounds
disk_r_in = 3.0   # Inner edge (corresponds to photon sphere / ISCO area)
disk_r_out = 13.0  # Outer edge of the visible disk

# Accumulation Grid (for smooth gas visualization)
grid_res = 512
grid_boundary = 15.0

# Dynamic parameters updated on CPU and read by GPU
cam_x = ti.field(dtype=ti.f32, shape=())
cam_y = ti.field(dtype=ti.f32, shape=())
cam_z = ti.field(dtype=ti.f32, shape=())
fov = ti.field(dtype=ti.f32, shape=())
max_ray_steps = ti.field(dtype=ti.i32, shape=())
d_lambda = ti.field(dtype=ti.f32, shape=())
opacity_scale = ti.field(dtype=ti.f32, shape=())
mouse_pos_ti = ti.Vector.field(3, dtype=ti.f32, shape=())
mouse_pressed_ti = ti.field(dtype=ti.i32, shape=())

# Particle state fields
pos_field = ti.Vector.field(3, dtype=ti.f32, shape=num_particles)
vel_field = ti.Vector.field(3, dtype=ti.f32, shape=num_particles)
color_field = ti.Vector.field(3, dtype=ti.f32, shape=num_particles)
temp_field = ti.field(dtype=ti.f32, shape=num_particles)
type_field = ti.field(dtype=ti.i32, shape=num_particles)  # 0: Disk particle, 1: Jet particle

# 2D Grids for Accretion Disk projection
grid_density = ti.field(dtype=ti.f32, shape=(grid_res, grid_res))
grid_color = ti.Vector.field(3, dtype=ti.f32, shape=(grid_res, grid_res))
grid_density_blur = ti.field(dtype=ti.f32, shape=(grid_res, grid_res))
grid_color_blur = ti.Vector.field(3, dtype=ti.f32, shape=(grid_res, grid_res))

# Final output pixels
pixels = ti.Vector.field(3, dtype=ti.f32, shape=(res_x, res_y))

# Circular buffer index to spawn matter
spawn_idx = ti.field(dtype=ti.i32, shape=())

# =============================================================================
# MATH & NOISE HELPERS
# =============================================================================
@ti.func
def hash_3d(p):
    # Fast pseudo-random 3D hash
    h = ti.sin(p.dot(ti.Vector([127.1, 311.7, 74.7]))) * 43758.5453123
    return h - ti.floor(h)

@ti.func
def mix(x, y, a):
    return x * (1.0 - a) + y * a

@ti.func
def noise_3d(p):
    ip = ti.floor(p)
    fp = p - ip
    # Smooth Hermite interpolation
    fp = fp * fp * (3.0 - 2.0 * fp)
    
    # 8 grid corners
    n000 = hash_3d(ip + ti.Vector([0.0, 0.0, 0.0]))
    n100 = hash_3d(ip + ti.Vector([1.0, 0.0, 0.0]))
    n010 = hash_3d(ip + ti.Vector([0.0, 1.0, 0.0]))
    n110 = hash_3d(ip + ti.Vector([1.0, 1.0, 0.0]))
    n001 = hash_3d(ip + ti.Vector([0.0, 0.0, 1.0]))
    n101 = hash_3d(ip + ti.Vector([1.0, 0.0, 1.0]))
    n011 = hash_3d(ip + ti.Vector([0.0, 1.0, 1.0]))
    n111 = hash_3d(ip + ti.Vector([1.0, 1.0, 1.0]))
    
    # Trilinear mix
    nx00 = mix(n000, n100, fp.x)
    nx10 = mix(n010, n110, fp.x)
    nx01 = mix(n001, n101, fp.x)
    nx11 = mix(n011, n111, fp.x)
    
    nxy0 = mix(nx00, nx10, fp.y)
    nxy1 = mix(nx01, nx11, fp.y)
    
    return mix(nxy0, nxy1, fp.z)

@ti.func
def noise_2d(p):
    ip = ti.floor(p)
    fp = p - ip
    fp = fp * fp * (3.0 - 2.0 * fp)
    
    n00 = hash_3d(ti.Vector([ip.x, ip.y, 0.0]))
    n10 = hash_3d(ti.Vector([ip.x + 1.0, ip.y, 0.0]))
    n01 = hash_3d(ti.Vector([ip.x, ip.y + 1.0, 0.0]))
    n11 = hash_3d(ti.Vector([ip.x + 1.0, ip.y + 1.0, 0.0]))
    
    nx0 = mix(n00, n10, fp.x)
    nx1 = mix(n01, n11, fp.x)
    return mix(nx0, nx1, fp.y)

@ti.func
def fbm_2d(p, time):
    val = 0.0
    amp = 0.5
    freq = 1.0
    for _ in range(3):
        val += amp * noise_2d(p * freq + ti.Vector([time, time * 0.3]))
        freq *= 2.0
        amp *= 0.5
    return val

@ti.func
def sample_disk_noise(pos_xz, time):
    r = pos_xz.norm()
    theta = ti.atan2(pos_xz.y, pos_xz.x)
    # Dynamic Keplerian rotation for the noise coordinate space
    theta_rot = theta - time * 1.5 / (ti.sqrt(r * r * r) + 1e-3)
    rot_pos = ti.Vector([r * ti.cos(theta_rot), r * ti.sin(theta_rot)])
    return fbm_2d(rot_pos * 1.2, time * 0.4)

# =============================================================================
# PARTICLE DYNAMICS FUNCTIONS
# =============================================================================
@ti.func
def respawn_disk_particle(i):
    # Uniform-ish distribution in the circular disk
    theta = ti.random() * 2.0 * math.pi
    r = disk_r_in + ti.random() * (disk_r_out - disk_r_in)
    pos_field[i] = ti.Vector([
        r * ti.cos(theta),
        (ti.random() - 0.5) * 0.15,  # slight thickness
        r * ti.sin(theta)
    ])
    # Keplerian velocity magnitude v = sqrt(GM * r / (r - rg)^2) in Paczynski-Wiita
    v_circ_mag = ti.sqrt(GM * r / ((r - rg) * (r - rg) + 1e-3))
    # Tangential direction vector (clockwise)
    tang_vec = ti.Vector([-pos_field[i][2], 0.0, pos_field[i][0]])
    tangent = tang_vec / (tang_vec.norm() + 1e-5)
    vel_field[i] = tangent * v_circ_mag + ti.Vector([
        (ti.random() - 0.5) * 0.08,
        (ti.random() - 0.5) * 0.04,
        (ti.random() - 0.5) * 0.08
    ])
    type_field[i] = 0
    temp_field[i] = 0.5
    color_field[i] = ti.Vector([1.0, 0.3, 0.0])

@ti.kernel
def init_particles():
    spawn_idx[None] = 0
    for i in range(num_particles):
        respawn_disk_particle(i)

@ti.kernel
def update_particles(dt: ti.f32):
    for i in range(num_particles):
        pos = pos_field[i]
        vel = vel_field[i]
        ptype = type_field[i]
        r = pos.norm()
        
        # 1. Event horizon absorption & Jet launching rules
        if r < 1.15 * rg:
            # Gravity wins. Some are consumed, some launch into the Relativistic Jet
            if ti.random() < 0.25:
                # Eject particle as high-speed jet along rotation axis (y-axis)
                type_field[i] = 1
                direction = 1.0 if ti.random() > 0.5 else -1.0
                pos_field[i] = ti.Vector([
                    (ti.random() - 0.5) * 0.1,
                    direction * (rg * 1.1),
                    (ti.random() - 0.5) * 0.1
                ])
                # Shoot vertically upwards/downwards at near speed of light
                vel_field[i] = ti.Vector([
                    (ti.random() - 0.5) * 0.3,
                    direction * 11.0,
                    (ti.random() - 0.5) * 0.3
                ])
                color_field[i] = ti.Vector([0.2, 0.5, 1.0])
                temp_field[i] = 2.0
            else:
                # Absorbed into singularity and respawned in outer accretion disk
                respawn_disk_particle(i)
        elif r > 25.0:
            # Drifted too far out, recycle back to the accretion disk
            respawn_disk_particle(i)
        else:
            # Standard simulation physics forces
            a = ti.Vector([0.0, 0.0, 0.0])
            
            # Paczynski-Wiita potential (GR approximation for Schwarzschild metrics)
            # F_grav = - GM / (r - rg)^2
            if r > rg:
                a_grav_mag = GM / ((r - rg) * (r - rg) + 1e-3)
                a += -a_grav_mag * (pos / r)
            
            if ptype == 0:  # Accretion Disk Physics
                # Target circular Keplerian speed
                v_circ_mag = ti.sqrt(GM * r / ((r - rg) * (r - rg) + 1e-3))
                tang_vec = ti.Vector([-pos[2], 0.0, pos[0]])
                tangent = tang_vec / (tang_vec.norm() + 1e-5)
                v_target = tangent * v_circ_mag
                
                # Dynamic viscosity (pulls velocity to Keplerian state)
                a += -1.8 * (vel - v_target)
                # Inward accretion drift (viscous energy loss forcing inward spiral)
                a += -0.12 * (pos / r)
                # Flatness restoring vertical force (keeps accretion disk compact)
                a[1] += -6.0 * pos[1] - 1.2 * vel[1]
                
                # Local gas temperature heats up closer to the horizon (T ~ r^-0.75)
                temp = 1.0 * ti.pow(rg / r, 0.75)
                temp_field[i] = temp
                # Blackbody temperature-to-color mapping (Orange -> Gold -> White)
                color_field[i] = ti.Vector([
                    ti.min(1.0, temp * 1.6),
                    ti.min(1.0, temp * temp * 0.95),
                    ti.min(1.0, temp * temp * temp * 0.4)
                ])
            else:  # Relativistic Jet Physics
                # Jets cool down as they move away from the black hole
                temp_field[i] = 2.0 * ti.exp(-pos[1] * pos[1] * 0.015)
                # Magnetic confinement: slight inward radial force to keep jet collimated
                rad_xz = ti.Vector([pos[0], pos[2]])
                dist_xz = rad_xz.norm()
                if dist_xz > 1e-3:
                    a[0] -= 1.0 * pos[0] / dist_xz
                    a[2] -= 1.0 * pos[2] / dist_xz
                # Drag slowing down jet particles
                a += -0.08 * vel
                
                t = temp_field[i]
                # Electric violet/blue colors
                color_field[i] = ti.Vector([
                    t * 0.35,
                    t * 0.65,
                    t * 1.0
                ])
                
            # 2. Interactive mouse forces (attractor/repeller)
            if mouse_pressed_ti[None] == 1:
                # Gravity-well pull from mouse cursor
                d_mouse = mouse_pos_ti[None] - pos
                dist_mouse = d_mouse.norm()
                if dist_mouse > 1e-3:
                    a += 18.0 * d_mouse / (dist_mouse * dist_mouse + 1.2)
            
            # Semi-implicit Euler integration (maintains orbit stability)
            vel_field[i] += a * dt
            pos_field[i] += vel_field[i] * dt

@ti.kernel
def spawn_matter(pos: ti.types.vector(3, ti.f32), vel: ti.types.vector(3, ti.f32), count: ti.i32):
    # Add external matter at specific position
    base = spawn_idx[None]
    for i in range(count):
        idx = (base + i) % num_particles
        # Small sphere distribution
        theta = ti.random() * 2.0 * math.pi
        phi = ti.random() * math.pi
        r = ti.random() * 0.25
        pos_offset = ti.Vector([
            r * ti.sin(phi) * ti.cos(theta),
            r * ti.sin(phi) * ti.sin(theta),
            r * ti.cos(phi)
        ])
        pos_field[idx] = pos + pos_offset
        vel_field[idx] = vel + ti.Vector([
            (ti.random() - 0.5) * 0.5,
            (ti.random() - 0.5) * 0.2,
            (ti.random() - 0.5) * 0.5
        ])
        type_field[idx] = 0
        temp_field[idx] = 0.8
        color_field[idx] = ti.Vector([1.0, 0.4, 0.1])
        
    spawn_idx[None] = (base + count) % num_particles

# =============================================================================
# RENDER GRID ACCUMULATION
# =============================================================================
@ti.kernel
def splat_particles():
    # Reset grid values
    for i, j in grid_density:
        grid_density[i, j] = 0.0
        grid_color[i, j] = ti.Vector([0.0, 0.0, 0.0])
        
    # Splat accretion disk particles onto 2D coordinate space
    for i in range(num_particles):
        if type_field[i] == 0:
            pos = pos_field[i]
            col = color_field[i]
            
            # Map pos to grid coords
            gx = (pos.x + grid_boundary) / (2.0 * grid_boundary) * grid_res
            gz = (pos.z + grid_boundary) / (2.0 * grid_boundary) * grid_res
            
            if 1.0 <= gx < grid_res - 2.0 and 1.0 <= gz < grid_res - 2.0:
                x0 = ti.cast(ti.floor(gx), ti.i32)
                z0 = ti.cast(ti.floor(gz), ti.i32)
                wx = gx - x0
                wz = gz - z0
                
                # Bilinear footprint accumulation
                w00 = (1.0 - wx) * (1.0 - wz)
                w10 = wx * (1.0 - wz)
                w01 = (1.0 - wx) * wz
                w11 = wx * wz
                
                grid_density[x0, z0] += w00 * 0.65
                grid_density[x0+1, z0] += w10 * 0.65
                grid_density[x0, z0+1] += w01 * 0.65
                grid_density[x0+1, z0+1] += w11 * 0.65
                
                grid_color[x0, z0] += w00 * col * 0.85
                grid_color[x0+1, z0] += w10 * col * 0.85
                grid_color[x0, z0+1] += w01 * col * 0.85
                grid_color[x0+1, z0+1] += w11 * col * 0.85

@ti.kernel
def blur_grid():
    # Box filter to smooth out discrete particles into a continuous fluid
    for i, j in grid_density:
        if 1 <= i < grid_res - 1 and 1 <= j < grid_res - 1:
            dens_sum = 0.0
            col_sum = ti.Vector([0.0, 0.0, 0.0])
            
            for di in range(-1, 2):
                for dj in range(-1, 2):
                    w = 1.0 if (di == 0 and dj == 0) else 0.5
                    dens_sum += grid_density[i + di, j + dj] * w
                    col_sum += grid_color[i + di, j + dj] * w
                    
            grid_density_blur[i, j] = dens_sum / 5.0
            grid_color_blur[i, j] = col_sum / 5.0

# =============================================================================
# RAY TRACER AND PROCEDURAL EFFECTS
# =============================================================================
@ti.func
def sample_starfield(dir):
    # Creates lensed galactic stars & procedural nebula bands
    val = 0.0
    
    # Milky way plane alignment
    milky_way = ti.exp(-dir.y * dir.y / 0.02) * 0.28
    
    # Discrete star rendering
    scale = 350.0
    grid_cell = ti.floor(dir * scale)
    h = hash_3d(grid_cell)
    
    if h > 0.9982:
        val += (h - 0.9982) / 0.0018 * 1.5
        
    color = ti.Vector([val, val * 0.95, val * 0.9])
    
    # Nebula band (purple/pink glow)
    color += ti.Vector([milky_way * 0.85, milky_way * 0.5, milky_way * 1.1])
    
    # Cosmic dust absorption lanes
    dust_n = noise_3d(dir * 12.0)
    color *= (0.15 + 0.85 * dust_n)
    
    return color

@ti.func
def sample_disk(gx, gz):
    # Bilinear sample from the smoothed particle accumulation grid
    x0 = ti.cast(ti.floor(gx), ti.i32)
    z0 = ti.cast(ti.floor(gz), ti.i32)
    wx = gx - x0
    wz = gz - z0
    
    d00 = grid_density_blur[x0, z0]
    d10 = grid_density_blur[x0+1, z0]
    d01 = grid_density_blur[x0, z0+1]
    d11 = grid_density_blur[x0+1, z0+1]
    
    dens = (1.0 - wx) * (1.0 - wz) * d00 + \
           wx * (1.0 - wz) * d10 + \
           (1.0 - wx) * wz * d01 + \
           wx * wz * d11
           
    c00 = grid_color_blur[x0, z0]
    c10 = grid_color_blur[x0+1, z0]
    c01 = grid_color_blur[x0, z0+1]
    c11 = grid_color_blur[x0+1, z0+1]
    
    col = (1.0 - wx) * (1.0 - wz) * c00 + \
          wx * (1.0 - wz) * c10 + \
          (1.0 - wx) * wz * c01 + \
          wx * wz * c11
          
    return dens, col

@ti.kernel
def render_screen(time: ti.f32):
    for px, py in pixels:
        # Standardize screen dimensions
        u = (px - res_x * 0.5) / (res_y * 0.5)
        v = (py - res_y * 0.5) / (res_y * 0.5)
        
        # Setup Camera Space vectors
        c_pos = ti.Vector([cam_x[None], cam_y[None], cam_z[None]])
        cam_forward = (-c_pos).normalized()
        cam_right = cam_forward.cross(ti.Vector([0.0, 1.0, 0.0])).normalized()
        cam_up = cam_right.cross(cam_forward).normalized()
        
        # Generate initial ray direction
        fov_scale = ti.tan(fov[None] * 0.5 * 3.14159 / 180.0)
        p = (cam_forward + u * cam_right * fov_scale + v * cam_up * fov_scale).normalized()
        x = c_pos
        
        accum_color = ti.Vector([0.0, 0.0, 0.0])
        transmission = 1.0
        
        steps = 0
        max_steps = max_ray_steps[None]
        d_lam = d_lambda[None]
        
        # Relativistic ray propagation
        while steps < max_steps and transmission > 0.01:
            r = x.norm()
            if r < rg:
                # Inside Event Horizon, light cannot escape
                transmission = 0.0
                break
            
            if r > 28.0:
                # Escaped to deep space
                break
                
            # Geodesic bend acceleration equation: a = -1.5 * rg * L^2 * x / r^5
            # L^2 = |x cross p|^2
            x_cross_p = x.cross(p)
            L2 = x_cross_p.dot(x_cross_p)
            a = -1.5 * rg * L2 * x / (r * r * r * r * r + 1e-4)
            
            # Step size adaptation: slow down ray steps near gravity well
            step_size = d_lam * ti.min(1.0, (r - rg + 0.08) * 0.28)
            
            # Update photon direction vector
            p += a * step_size
            p = p.normalized()  # Photon velocity is always c = 1
            
            x_next = x + p * step_size
            
            # 1. Jet volumetric rendering (Analytic Cylinder with dynamic scrolling noise)
            r_xz2 = x.x * x.x + x.z * x.z
            if r_xz2 < 3.5:
                r_xz = ti.sqrt(r_xz2)
                # Animate jet plasma upwards
                noise_coord = ti.Vector([x.x * 2.2, x.y * 0.4 - time * 6.5, x.z * 2.2])
                jet_n = noise_3d(noise_coord)
                
                # Shape collimated jet profile
                jet_w = 0.25 + 0.05 * ti.abs(x.y)
                jet_profile = ti.exp(-r_xz * r_xz / (jet_w * jet_w)) * ti.exp(-ti.abs(x.y) * 0.075)
                density_jet = 2.4 * jet_profile * (0.15 + 0.85 * jet_n)
                
                # Apply absorption/emission
                opacity_jet = 1.0 - ti.exp(-density_jet * step_size)
                if opacity_jet > 0.001:
                    col_jet = ti.Vector([0.25, 0.55, 1.0])
                    # Blue emission + purple hues near boundaries
                    col_jet += ti.Vector([0.15, 0.0, 0.25]) * (1.0 - jet_profile)
                    accum_color += transmission * opacity_jet * col_jet
                    transmission *= (1.0 - opacity_jet)
            
            # 2. Thin accretion disk plane (y=0) intersection detection
            if x.y * x_next.y < 0.0:
                t_cross = x.y / (x.y - x_next.y + 1e-5)
                x_cross = x + t_cross * (x_next - x)
                dist_cross = ti.sqrt(x_cross.x * x_cross.x + x_cross.z * x_cross.z)
                
                if disk_r_in < dist_cross < disk_r_out:
                    # Convert to grid coordinate mapping
                    gx = (x_cross.x + grid_boundary) / (2.0 * grid_boundary) * grid_res
                    gz = (x_cross.z + grid_boundary) / (2.0 * grid_boundary) * grid_res
                    
                    if 0.0 <= gx < grid_res - 1.0 and 0.0 <= gz < grid_res - 1.0:
                        density, color_val = sample_disk(gx, gz)
                        
                        # Add high-frequency orbital turbulence noise to disk
                        noise_val = sample_disk_noise(ti.Vector([x_cross.x, x_cross.z]), time)
                        density *= (0.25 + 1.25 * noise_val)
                        
                        opacity = 1.0 - ti.exp(-density * opacity_scale[None])
                        accum_color += transmission * opacity * color_val
                        transmission *= (1.0 - opacity)
                        
            x = x_next
            steps += 1
            
        if transmission > 0.01:
            # Sample background stars
            accum_color += transmission * sample_starfield(p)
            
        # Write output pixel
        pixels[px, py] = accum_color

# =============================================================================
# MAIN INTERACTIVE EXECUTION
# =============================================================================
def main():
    print("================================================================")
    print("         GRAVITATIONAL LENSING & SCHWARZSCHILD BLACK HOLE       ")
    print("================================================================")
    print(" CONTROLS:")
    print("  [LMB] (Left Click Mouse)  : Spawn glowing matter at cursor")
    print("  [RMB] (Right Click Mouse) : Gravitationally pull particles")
    print("  [SPACEBAR]                : Pause / Resume simulation")
    print("  [UP] / [DOWN]             : Increase / Decrease speed of time")
    print("  [R Key]                   : Reset simulation disk")
    print("  [A] / [D] Keys            : Orbit camera Horizontally")
    print("  [W] / [S] Keys            : Orbit camera Vertically")
    print("  [Q] / [E] Keys            : Zoom camera In / Out")
    print("================================================================")

    # Initialize simulation states
    init_particles()
    
    # Interactive variables
    cam_theta = 0.0
    cam_phi = 0.28
    cam_r = 14.5
    
    fov_val = 55.0
    max_steps_val = 55
    d_lambda_val = 0.28
    
    # Detect CPU run and apply conservative default optimizations
    is_gpu = ti.lang.impl.current_cfg().arch == ti.gpu
    if not is_gpu:
        max_steps_val = 25
        d_lambda_val = 0.45
        print("Note: Running on CPU. Ray step resolution reduced to maintain interactivity.")
        
    time_sim = 0.0
    dt_base = 0.012
    time_scale = 1.0
    paused = False
    
    # UI Setup
    window = ti.ui.Window("Schwarzschild Black Hole Simulator", res=(res_x, res_y), vsync=True)
    canvas = window.get_canvas()
    
    while window.running:
        # Camera orbit key updates
        if window.is_pressed('a'): cam_theta -= 0.02
        if window.is_pressed('d'): cam_theta += 0.02
        if window.is_pressed('w'): cam_phi = max(0.04, min(np.pi / 2 - 0.04, cam_phi + 0.02))
        if window.is_pressed('s'): cam_phi = max(0.04, min(np.pi / 2 - 0.04, cam_phi - 0.02))
        if window.is_pressed('q'): cam_r = max(5.0, cam_r - 0.15)
        if window.is_pressed('e'): cam_r = min(35.0, cam_r + 0.15)
        
        # Simulation speed controls
        if window.is_pressed(ti.ui.UP):
            time_scale = min(4.0, time_scale + 0.05)
        if window.is_pressed(ti.ui.DOWN):
            time_scale = max(0.0, time_scale - 0.05)
            
        # Reset keys
        if window.is_pressed('r'):
            init_particles()
            time_sim = 0.0
            time_scale = 1.0
            
        # Check pause
        for event in window.get_events(ti.ui.PRESS):
            if event.key == ti.ui.SPACE:
                paused = not paused
                
        # Camera matrices calculations (CPU Side)
        cam_x_val = cam_r * np.cos(cam_theta) * np.cos(cam_phi)
        cam_y_val = cam_r * np.sin(cam_phi)
        cam_z_val = cam_r * np.sin(cam_theta) * np.cos(cam_phi)
        
        # Interactive mouse calculations
        mx, my = window.get_cursor_pos()
        # Convert mouse coords [0, 1] to Normalized Device Coords
        u = (mx - 0.5) * 2.0 * (res_x / res_y)
        v = (my - 0.5) * 2.0
        
        c_pos = np.array([cam_x_val, cam_y_val, cam_z_val])
        c_fwd = -c_pos / np.linalg.norm(c_pos)
        c_rgt = np.cross(c_fwd, np.array([0.0, 1.0, 0.0]))
        c_rgt = c_rgt / np.linalg.norm(c_rgt)
        c_up = np.cross(c_rgt, c_fwd)
        
        fov_scale = np.tan(fov_val * 0.5 * 3.14159 / 180.0)
        r_dir = c_fwd + u * c_rgt * fov_scale + v * c_up * fov_scale
        r_dir = r_dir / np.linalg.norm(r_dir)
        
        # Intersect with the accretion disk plane (y=0) to find mouse world coordinates
        mouse_world = np.zeros(3)
        if abs(r_dir[1]) > 1e-4:
            t_int = -c_pos[1] / r_dir[1]
            if t_int > 0:
                mouse_world = c_pos + t_int * r_dir
                
        # Write to fields for kernel consumption
        mouse_pos_ti[None] = ti.Vector([mouse_world[0], mouse_world[1], mouse_world[2]])
        
        is_lmb = window.is_pressed(ti.ui.LMB)
        is_rmb = window.is_pressed(ti.ui.RMB)
        mouse_pressed_ti[None] = 1 if is_rmb else 0
        
        # Spawn new matter if user Left-Clicks
        if is_lmb:
            # Check if mouse is on the disk
            r_mouse = np.linalg.norm(mouse_world)
            if r_mouse < 25.0:
                # Add tangential velocity so spawned matter orbits rather than falling in immediately
                tangent_m = np.array([-mouse_world[2], 0.0, mouse_world[0]])
                norm_tangent = np.linalg.norm(tangent_m)
                vel_spawn = np.zeros(3)
                if norm_tangent > 1e-3:
                    v_mag = np.sqrt(GM * r_mouse / ((r_mouse - rg)**2 + 1e-3))
                    vel_spawn = (tangent_m / norm_tangent) * v_mag
                
                spawn_matter(
                    ti.Vector([mouse_world[0], mouse_world[1], mouse_world[2]]),
                    ti.Vector([vel_spawn[0], vel_spawn[1], vel_spawn[2]]),
                    350
                )
        
        # Send dynamic values to GPU
        cam_x[None] = cam_x_val
        cam_y[None] = cam_y_val
        cam_z[None] = cam_z_val
        fov[None] = fov_val
        max_ray_steps[None] = max_steps_val
        d_lambda[None] = d_lambda_val
        opacity_scale[None] = 0.70
        
        # Physics update steps (if not paused)
        if not paused and time_scale > 0:
            dt = dt_base * time_scale
            update_particles(dt)
            time_sim += dt
            
        # Splat and blur to create dynamic volumetric gas grids
        splat_particles()
        blur_grid()
        
        # Render the Schwarzschild ray-traced pixels
        render_screen(time_sim)
        
        # Draw and display the frame
        canvas.set_image(pixels)
        window.show()

if __name__ == '__main__':
    main()
