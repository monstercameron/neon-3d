-- range_game.lua - all gameplay of the interactive shooting range (weapon, damage, mechanisms, particles, lights).
-- The engine supplies physics, rays, drawing primitives and input; every rule and reaction below is Lua.
--
-- Controls: WASD move, Shift sprint, Ctrl crouch, Space jump, Left mouse fire, Right mouse aim, R reload,
--           G grenade, T push, V moon gravity, X / F5 reset the range, M music, K all sound, [ ] mouse speed.
-- Entity kinds are authored by scripts/build_shoothouse_v2.py in mask bits 10..15:
--   1-4 bottle (green amber blue clear)  5 vase  6 terracotta  7 can  8 propane  9 drum  10 wood crate  11 ammo crate
--   12 cardboard  13 cone  14 rack plate  15 gong  16 swinging bullseye  17 chain  18 rail target  19 trolley
--   20 wheel disc  21 wheel hub  22 silhouette  23 lit paper  24 belt  25 belt slat  26 lantern  27 case  28 lamp
--   32-35 glass shards  36 glazed sherds  37 terracotta sherds  38 splinters  40-43 bottle necks  44-47 bottle bases

-- Per-entity state (index = entity id)
local kd = {}      -- kind
local st = {}      -- 0 intact, 1 gone (respawning), 2 fuse lit, 3 queued for the conveyor, 4 knocked down
local tm = {}      -- state timer
local bx = {}      -- authored position
local by = {}
local bz = {}
local hp = {}      -- hits left / leak timer for cans
local aa = {}      -- mechanism angle (or leak direction)
local av = {}      -- mechanism angular velocity
local ab = {}      -- second angle
local aw = {}      -- second angular velocity
local li = {}      -- ids of loose shootables
local mi = {}      -- ids of mechanism parts
-- Debris pools: 16 kinds (32..47) x up to 14 pieces
local pl = {}
local pc = {}
local pn = {}
-- Particles (ring of 256)
local px = {}
local py = {}
local pz = {}
local vx = {}
local vy = {}
local vz = {}
local lf = {}      -- life left
local lm = {}      -- life span
local ps = {}      -- size
local pk = {}      -- 1 spark 2 smoke 3 droplet 4 chip 5 splinter 6 fire 7 glint 8 flake (paper, paint, lint) 9 dust thrown out by a hit
local cr = {}
local cg = {}
local cb = {}
-- Decals (64): da = entity, local x, y, z   db = local normal x, y, z, type
local bl = {}      -- 0..63 projectile component of the BULLET entities: momentum left 0..1, vx, vy, vz, age (8 slots of 8)
                   -- 200..247: earliest time each sound may play again
                   -- 64..95 blast component of the BLAST entities: active, front radius, reach, strength, entity (4 slots of 8)
local da = {}
local db = {}

time_now = 0
n_li = 0
n_mi = 0
p_next = 0
d_next = 0

score = 0
combo = 0
combo_t = 0
run_t = 0
running = 0
mag = 15
reserve = 60
fire_cd = 0
trigger = 0
want_shot = 0      -- a pull of the trigger that could not fire yet waits this long (s)
want_jump = 0
bloom = 0          -- rapid fire opens the group (rad)
spread = 0
reload_t = 0
reload_len = 2.16
reload_done = 0
rel_empty = 0
alt_fire = 0
moon = 0
grav = 9.81
gr_n = 0
bl_n = 0
bl_next = 0
ads = 0
focus = 0.1
ads_key = 0
-- recoil of the view: t = where it is going, s = what stays, o = what the view has taken so far
kick_t = 0
kick_s = 0
kick_o = 0
kyaw_t = 0
kyaw_s = 0
kyaw_o = 0
-- springs of the gun and arms, position and velocity: back / up / roll / height, and the lag behind the view
gun_z = 0
gun_zv = 0
gun_p = 0
gun_pv = 0
gun_r = 0
gun_rv = 0
gun_y = 0
gun_yv = 0
sway_x = 0
sway_xv = 0
sway_y = 0
sway_yv = 0
lean = 0
fall_v = 0
ads_t = 0
shk_x = 0
shk_y = 0
mouse_k = 1
bob = 0
bob_a = 0
run_a = 0
was_ground = 1
last_yaw = 0
last_pitch = 0
mvx = 0
mvz = 0
hit_a = 0
hit_k = 1
flash_t = 0
flash_x = 0
flash_y = 0
flash_z = 0
flash_r = 0
shake = 0
wheel_a = 0
wheel_v = 0.7
wheel_x = 0
wheel_y = 0
wheel_z = 0
feed_t = 0
belt_v = 0.42
slat_o = 0
rail_t = 0
lamp_l = 1
lamp_r = 1
lamp_t = 1
ex_n = 0
clack_t = 0
heat = 0
wisp_t = 0
rel_stage = 0
music = 1
music_on = 1
sound_on = 1
-- scratch "return values"
rx = 0
ry = 0
rz = 0
qx = 0
qy = 0
qz = 0
qw = 1

function rnd()
    return math.random() * 2 - 1
end

function clamp(v, a, b)
    return math.max(a, math.min(b, v))
end

-- what is left of 1 after decaying at rate * dt = x: exp(-x) to 1 % up to x = 1, and never negative. The same second takes the same time at any frame rate
function fade(x)
    return 1 / (1 + x * (1 + x * (0.5 + x * (0.1667 + x * 0.0417))))
end

function approach(v, target, rate)
    return target + (v - target) * fade(rate)
end

-- rotate (x, y, z) by quaternion (a, b, c, d) into rx, ry, rz
function qrot(x, y, z, a, b, c, d)
    local tx = 2 * (b * z - c * y)
    local ty = 2 * (c * x - a * z)
    local tz = 2 * (a * y - b * x)
    rx = x + d * tx + b * tz - c * ty
    ry = y + d * ty + c * tx - a * tz
    rz = z + d * tz + a * ty - b * tx
end

-- q = q * (a, b, c, d)
function qmul(a, b, c, d)
    local x = qw * a + qx * d + qy * c - qz * b
    local y = qw * b - qx * c + qy * d + qz * a
    local z = qw * c + qx * b - qy * a + qz * d
    qw = qw * d - qx * a - qy * b - qz * c
    qx = x
    qy = y
    qz = z
end

------------------------------------------------------------------------------------------------ sound
-- clips: 0 shot 1 slide 2 brass 3 steel 4 concrete 5 mag out 6 rack 7 step 11 landing 12 mag in 17/18 glass 19 tinkle 20 pottery
--        21 wood knock 22 wood breaking 23 metal hit 24 metal clank 25 gong 26 dry trigger 27 chain 28 explosion 29 whoosh 30 gas jet
--        bullets: 31/32 concrete 33 wood 34 sheet metal 35 can 36 card and paper 37 plastic 38 cloth 39/40 ricochet 41 thick steel
-- one sound in the world; the same clip not again within gap seconds, so that a pile coming down is a clatter and not a wall of noise
function cue(clip, x, y, z, vol, pitch, gap)
    if time_now < bl[200 + clip] then return end
    bl[200 + clip] = time_now + gap
    audio.play_3d(clip, x, y, z, vol, pitch * (0.95 + math.random() * 0.10))
end

-- what a body of kind k sounds like when it meets something at v m/s
function thump(k, x, y, z, v)
    local g = clamp(v * 0.16, 0.05, 0.9)
    if k <= 4 or k == 26 or k == 28 or (k >= 32 and k <= 35) or (k >= 40 and k <= 47) then
        cue(19, x, y, z, g * 0.7, 0.95, 0.06)
    elseif k == 5 or k == 6 or k == 36 or k == 37 then
        cue(19, x, y, z, g * 0.7, 0.62, 0.07)
    elseif k == 7 then
        cue(23, x, y, z, g * 0.6, 1.55, 0.08)
    elseif k == 8 or k == 9 or k == 11 or k == 27 then
        cue(23, x, y, z, g * 1.2, 0.72, 0.09)
    elseif k == 10 then
        cue(21, x, y, z, g * 1.1, 0.72, 0.08)
    elseif k == 38 then
        cue(21, x, y, z, g * 0.5, 1.45, 0.08)
    elseif k == 48 then
        cue(2, x, y, z, clamp(v * 0.13, 0.05, 0.42), 1.0, 0.035)
    elseif k == 49 then
        cue(2, x, y, z, clamp(v * 0.05, 0.02, 0.12), 1.7, 0.05)
    elseif k == 12 or k == 13 or k == 23 then
        cue(4, x, y, z, g * 0.5, 1.35, 0.09)
    end
end

function boom(x, y, z, size)
    cue(28, x, y, z, 2.6 * size, 1.12 - size * 0.12, 0.05)
    music = music * 0.25
end

-- rx, ry, rz = where the muzzle is seen, d metres ahead. The gun has a longer lens than the hall, so this is not where its model says
function muzzle(d)
    local x, y, z = fps.get_pos()
    local fx_, fy_, fz_ = fps.get_forward()
    local yaw = fps.get_look()
    local sy = math.sin(yaw)
    local cy = math.cos(yaw)
    local a = 0.180 * d * (1 - ads)
    local b = d * (0.045 + 0.090 * (1 - ads))
    rx = x + fx_ * d + cy * a + fy_ * sy * b
    ry = y + fy_ * d - math.sqrt(math.max(0, 1 - fy_ * fy_)) * b
    rz = z + fz_ * d - sy * a + fy_ * cy * b
end

-- after a few quick shots the barrel smokes for a second or two
function step_barrel(dt)
    heat = math.max(0, heat - dt * 1.3)
    wisp_t = wisp_t - dt
    if wisp_t > 0 or heat < 0.4 then return end
    wisp_t = 0.040
    muzzle(0.95)
    local i = part(10, rx, ry, rz, 0.80, 0.018)
    pvel(i, rnd() * 0.05 + mvx * 0.6, 0.16, rnd() * 0.05 + mvz * 0.6)
    pcol(i, 0.60, 0.60, 0.60)
    lm[i] = 0.80 + 0.9 / (0.6 + heat)
end

function update_sound(dt)
    if clack_t > 0 then
        clack_t = clack_t - dt
        if clack_t <= 0 then audio.play(1, 0.30, 0.38, 0.97 + math.random() * 0.06) end
    end
    -- the music steps back behind an explosion and returns
    music = approach(music, music_on, dt * 0.9)
    audio.mode(1, sound_on, music)
end

function is_breakable(k)
    if k >= 1 and k <= 6 then return 1 end
    if k == 10 or k == 12 or k == 26 or k == 28 then return 1 end
    return 0
end

------------------------------------------------------------------------------------------------ particles
function part(kind, x, y, z, life, size)
    local i = p_next
    p_next = (i + 1) % 256
    pk[i] = kind
    px[i] = x
    py[i] = y
    pz[i] = z
    lf[i] = life
    lm[i] = life
    ps[i] = size
    return i
end

function pvel(i, x, y, z)
    vx[i] = x
    vy[i] = y
    vz[i] = z
end

function pcol(i, r, g, b)
    cr[i] = r
    cg[i] = g
    cb[i] = b
end

-- spray of n particles around a direction
function burst(kind, n, x, y, z, spd, size)
    for j = 1, n do
        local i = part(kind, x, y, z, 0.35 + math.random() * 0.4, size * (0.6 + math.random() * 0.8))
        pvel(i, rx * spd * 0.5 + rnd() * spd * 0.6, ry * spd * 0.5 + (math.random() * 1.2 - 0.3) * spd * 0.6, rz * spd * 0.5 + rnd() * spd * 0.6)
        if kind == 1 then
            pcol(i, 1.0, 0.62, 0.22)
        end
    end
end

function sparks(x, y, z, nx, ny, nz, n)
    rx = nx
    ry = ny
    rz = nz
    burst(1, n, x, y, z, 4.6, 0.0045)
    local i = part(7, x, y, z, 0.09, 0.10)
    pvel(i, 0, 0, 0)
    pcol(i, 1.0, 0.75, 0.4)
end

function puff(x, y, z, size, life, shade)
    local i = part(2, x, y, z, life, size)
    pvel(i, rnd() * 0.25, 0.25 + math.random() * 0.25, rnd() * 0.25)
    pcol(i, shade, shade * 0.98, shade * 0.94)
end

function chips(n, x, y, z, r, g, b)
    for j = 1, n do
        local i = part(4, x + rnd() * 0.03, y + rnd() * 0.05, z + rnd() * 0.03, 1.0 + math.random() * 1.2, 0.003 + math.random() * 0.006)
        pvel(i, rx * 1.3 + rnd() * 2.0, ry * 1.0 + 0.8 + math.random() * 2.2, rz * 1.3 + rnd() * 2.0)
        local s = 0.65 + math.random() * 0.6
        pcol(i, r * s, g * s, b * s)
    end
end

function drops(n, x, y, z, r, g, b)
    for j = 1, n do
        local i = part(3, x, y, z, 0.9, 0.003 + math.random() * 0.005)
        pvel(i, rx * 1.6 + rnd() * 1.5, 0.8 + math.random() * 2.4, rz * 1.6 + rnd() * 1.5)
        pcol(i, r, g, b)
    end
end

-- throw particle i into a cone round (rx, ry, rz): v m/s along it, spread as a share of v
function throw(i, v, spread)
    local q = v * spread
    pvel(i, rx * v + rnd() * q, ry * v + rnd() * q, rz * v + rnd() * q)
end

function dust(n, x, y, z, v, size, life, r, g, b)
    for j = 1, n do
        local i = part(9, x, y, z, life * (0.7 + math.random() * 0.6), size * (0.7 + math.random() * 0.6))
        throw(i, v * j / n, 0.16)
        local s = 0.85 + math.random() * 0.3
        pcol(i, r * s, g * s, b * s)
    end
end

-- n solid bits of one kind (4 grit, 5 splinter, 8 flake), v0..v1 m/s
function bits(kind, n, x, y, z, v0, v1, spread, size, life, r, g, b)
    for j = 1, n do
        local i = part(kind, x, y, z, life * (0.6 + math.random() * 0.8), size * (0.4 + math.random() * 1.0))
        throw(i, v0 + math.random() * (v1 - v0), spread)
        local s = 0.7 + math.random() * 0.5
        pcol(i, r * s, g * s, b * s)
    end
end

function hot(n, x, y, z, v, spread, size, life)
    for j = 1, n do
        local i = part(1, x, y, z, life * (0.5 + math.random()), size * (0.6 + math.random() * 0.8))
        throw(i, v * (0.4 + math.random() * 0.8), spread)
        pcol(i, 1.0, 0.62, 0.22)
    end
end

function glint(x, y, z, size)
    local i = part(7, x, y, z, 0.07, size)
    pvel(i, 0, 0, 0)
    pcol(i, 1.0, 0.75, 0.4)
end

-- A bullet arrives. m says what it met, (r, g, b) the colour of what comes off; everything flies out along the normal,
-- leaning to the side the bullet was travelling, as it does from a real strike:
--   1 concrete   a jet of dust, grit, a few sparks              5 card, paper   flakes on both sides, hardly any dust
--   2 wood       long splinters and sawdust                     6 plastic       shards on both sides
--   3 steel      lead splashes out flat along the plate         7 cloth         lint, most of it carried through
--   4 sheet      sparks, flakes of paint, a wisp of smoke       8 can           like sheet, but light
function impact(m, x, y, z, nx, ny, nz, vol, pitch, r, g, b)
    local c = 0 - (shot_x * nx + shot_y * ny + shot_z * nz)             -- 1 square on, 0 grazing
    local gx = shot_x + c * nx                                          -- the part of the flight along the surface
    local gy = shot_y + c * ny
    local gz = shot_z + c * nz
    vol = vol * 2.0                                                     -- the blast of the shot itself is still in the air
    rx = nx + gx * 0.8
    ry = ny + gy * 0.8
    rz = nz + gz * 0.8
    x = x + nx * 0.012
    y = y + ny * 0.012
    z = z + nz * 0.012
    if m == 1 then
        cue(31 + math.floor(math.random() * 1.99), x, y, z, vol, pitch, 0.02)
        dust(7, x, y, z, 7.5, 0.050, 1.05, r * 1.65, g * 1.60, b * 1.50)
        bits(4, 14, x, y, z, 1.4, 5.5, 0.45, 0.0065, 1.3, r * 1.2, g * 1.2, b * 1.2)
        bits(4, 4, x, y, z, 0.8, 2.6, 0.45, 0.0125, 1.8, r, g, b)
        hot(4, x, y, z, 6.0, 0.5, 0.0042, 0.20)
    elseif m == 2 then
        cue(33, x, y, z, vol, pitch, 0.02)
        dust(5, x, y, z, 5.0, 0.038, 0.90, r * 1.45 + 0.08, g * 1.55 + 0.08, b * 1.7 + 0.06)
        bits(5, 12, x, y, z, 1.2, 4.6, 0.45, 0.0034, 1.6, r * 1.5 + 0.06, g * 1.6 + 0.05, b * 1.6 + 0.03)
        bits(4, 7, x, y, z, 0.8, 3.4, 0.5, 0.0055, 1.2, r * 1.2, g * 1.25, b * 1.2)
    elseif m == 3 then
        cue(41, x, y, z, vol, pitch, 0.02)
        glint(x, y, z, 0.17)
        for j = 1, 22 do
            -- anywhere in the plane of the plate: a random vector with its share along the normal taken out
            local a = rnd()
            local d = rnd()
            local e = rnd()
            local f = a * nx + d * ny + e * nz - 0.14
            local v = 3.5 + math.random() * 5.5
            local i = part(1, x, y, z, 0.12 + math.random() * 0.28, 0.0036 + math.random() * 0.0040)
            pvel(i, (a - f * nx + gx) * v, (d - f * ny + gy) * v, (e - f * nz + gz) * v)
            pcol(i, 1.0, 0.62, 0.22)
        end
        dust(3, x, y, z, 2.6, 0.036, 0.7, 0.46, 0.46, 0.48)
        bits(4, 5, x, y, z, 1.0, 3.0, 0.7, 0.0045, 1.0, 0.42, 0.42, 0.45)
    elseif m == 4 or m == 8 then
        cue(34 + math.floor(m / 8), x, y, z, vol, pitch, 0.02)
        glint(x, y, z, 0.12)
        hot(16 - m, x, y, z, 6.5, 0.55, 0.0044, 0.28)
        bits(8, 8, x, y, z, 1.5, 6.0, 0.6, 0.0070, 1.8, r, g, b)
        dust(3, x, y, z, 3.0, 0.030, 0.6, 0.50, 0.50, 0.52)
    elseif m == 5 or m == 6 then
        cue(31 + m, x, y, z, vol, pitch, 0.02)
        for j = 1, 2 do
            if m == 5 then
                bits(8, 7, x, y, z, 2.0, 7.5, 0.5, 0.0095, 2.4, r, g, b)
            else
                bits(4, 7, x, y, z, 1.0, 4.2, 0.55, 0.0070, 1.3, r, g, b)
            end
            dust(8 - m, x, y, z, 3.6, 0.026, 0.55, r * 0.9, g * 0.9, b * 0.9)
            -- and out of the back with the bullet
            rx = shot_x * 1.3
            ry = shot_y * 1.3
            rz = shot_z * 1.3
            x = x + shot_x * 0.05
            y = y + shot_y * 0.05
            z = z + shot_z * 0.05
        end
    elseif m == 7 then
        cue(38, x, y, z, vol, pitch, 0.02)
        bits(8, 5, x, y, z, 1.0, 4.0, 0.6, 0.0060, 2.4, r * 1.4, g * 1.4, b * 1.4)
        rx = shot_x
        ry = shot_y
        rz = shot_z
        bits(8, 9, x + shot_x * 0.03, y + shot_y * 0.03, z + shot_z * 0.03, 2.0, 9.0, 0.35, 0.0060, 2.6, r * 1.4, g * 1.4, b * 1.4)
        dust(4, x + shot_x * 0.03, y + shot_y * 0.03, z + shot_z * 0.03, 4.5, 0.030, 0.8, r + 0.14, g + 0.14, b + 0.14)
        rx = 0 - shot_x
        ry = 0 - shot_y
        rz = 0 - shot_z
        dust(2, x, y, z, 2.5, 0.028, 0.6, r + 0.14, g + 0.14, b + 0.14)
    end
    -- a shallow hit on something hard skips off, whining
    if c < 0.40 and (m == 1 or m == 3) then
        cue(39 + math.floor(math.random() * 1.99), x, y, z, vol * 0.7, 1.0, 0.12)
        local i = part(1, x, y, z, 0.22, 0.0060)
        pvel(i, (gx + c * nx) * 45, (gy + c * ny) * 45, (gz + c * nz) * 45)
        pcol(i, 1.0, 0.70, 0.30)
    end
end

function step_particles(dt)
    for i = 0, 255 do
        local l = lf[i]
        if l > 0 then
            l = l - dt
            lf[i] = l
            local k = pk[i]
            local x = px[i]
            local y = py[i]
            local z = pz[i]
            local u = vx[i]
            local v = vy[i]
            local w = vz[i]
            local t = math.max(0, l / lm[i])
            if k == 2 or k == 6 then
                local d = 1 - math.min(1, dt * 2.6)
                u = u * d
                v = v * d + dt * 0.35
                w = w * d
            elseif k == 10 then
                -- powder smoke: the air stops it at once, then it rises and curls
                local d = fade(dt * 6.5)
                u = u * d + math.sin(l * 7 + i) * dt * 0.45
                v = v * d + dt * 0.85
                w = w * d + math.cos(l * 6 + i) * dt * 0.45
            elseif k == 8 then
                -- a flake is nearly all air drag: it stops at once, then sinks at about 0.8 m/s and sways
                local d = 1 - math.min(1, dt * 9)
                u = u * d + math.sin(l * 9 + i) * dt * 2.2
                v = v * d - grav * 0.75 * dt
                w = w * d + math.cos(l * 8 + i) * dt * 2.2
            elseif k == 9 then
                -- a jet of dust leaves fast, is stopped by the air within a hand's breadth and hangs there
                local d = 1 - math.min(1, dt * 7.5)
                u = u * d
                v = v * d - 0.10 * dt
                w = w * d
            elseif k ~= 7 then
                v = v - grav * 0.92 * dt
            end
            x = x + u * dt
            y = y + v * dt
            z = z + w * dt
            if y < -1.245 and k ~= 2 and k ~= 9 and k ~= 10 then
                y = -1.243
                if k == 3 then
                    lf[i] = 0
                elseif k == 8 then
                    u = 0
                    v = 0
                    w = 0
                else
                    v = 0 - v * 0.32
                    u = u * 0.55
                    w = w * 0.55
                end
            end
            px[i] = x
            py[i] = y
            pz[i] = z
            vx[i] = u
            vy[i] = v
            vz[i] = w
            local s = ps[i]
            local r = cr[i]
            local g = cg[i]
            local b = cb[i]
            if k == 1 then
                fx.add(0, x, y, z, x - u * 0.022, y - v * 0.022, z - w * 0.022, s, r * t * 4, g * t * t * 4, b * t * t * 4, 1)
            elseif k == 2 then
                if r < 0.1 then
                    -- soot straight out of a fireball still burns: orange, then dull red, then black
                    local h = clamp((t - 0.66) * 2.9, 0, 1)
                    r = r + h * 1.15
                    g = g + h * 0.56
                    b = b + h * h * 0.10
                end
                fx.add(1, x, y, z, x, y, z, s * (1.9 - t), r, g, b, t * (1 - t) * 1.5)
            elseif k == 3 then
                fx.add(3, x, y, z, x - u * 0.012, y - v * 0.012, z - w * 0.012, s, r, g, b, 0.85)
            elseif k == 4 then
                fx.add(3, x, y, z, x + math.sin(l * 31) * s * 1.6, y + math.cos(l * 27) * s * 1.2, z, s, r, g, b, math.min(1, t * 4))
            elseif k == 5 then
                -- a splinter is long and thin and turns end over end
                local a = l * 23 + i
                local q = s * 7
                fx.add(3, x - math.sin(a) * q, y - math.cos(a) * q, z - math.sin(a * 0.7) * q, x + math.sin(a) * q, y + math.cos(a) * q, z + math.sin(a * 0.7) * q, s, r, g, b, math.min(1, t * 4))
            elseif k == 8 then
                -- flakes show their face, then their edge
                local a = l * 11 + i
                local q = s * math.abs(math.sin(a))
                fx.add(3, x - math.cos(a) * s, y - q * 0.6, z, x + math.cos(a) * s, y + q * 0.6, z, s * 0.35 + q * 0.5, r, g, b, math.min(1, t * 4))
            elseif k == 9 then
                fx.add(1, x, y, z, x, y, z, s * (3.4 - 2.6 * t), r, g, b, t * 0.70)
            elseif k == 10 then
                fx.add(1, x, y, z, x, y, z, s * (4.2 - 3.2 * t), r, g, b, t * 0.36)
            elseif k == 6 then
                fx.add(0, x, y, z, x, y + s * 0.4, z, s * (1.7 - t), 1.25 * t, 0.66 * t * (0.3 + 0.7 * t), 0.14 * t * t * t, 1)
            else
                fx.add(0, x, y, z, x, y, z, s, r * t, g * t, b * t, 1)
            end
        end
    end
end

------------------------------------------------------------------------------------------------ decals
-- types: 1 crater in concrete, 2 splintered wood, 3 lead splash on steel, 4 scorch, 5 wet stain, 6 hole in paper / card / plastic, 7 hole in sheet metal
-- (tile numbers and sizes of the marks: KINDS in scripts/decal_assets.py)
function decal(e, x, y, z, nx, ny, nz, typ)
    local i = d_next * 4
    d_next = (d_next + 1) % 64
    da[i] = e
    if e >= 0 then
        local cx, cy, cz = ecs.get_pos(e)
        local a, b, c, d = ecs.get_quat(e)
        qrot(x - cx, y - cy, z - cz, 0 - a, 0 - b, 0 - c, d)
        da[i + 1] = rx
        da[i + 2] = ry
        da[i + 3] = rz
        qrot(nx, ny, nz, 0 - a, 0 - b, 0 - c, d)
        db[i] = rx
        db[i + 1] = ry
        db[i + 2] = rz
    else
        da[i + 1] = x
        da[i + 2] = y
        da[i + 3] = z
        db[i] = nx
        db[i + 1] = ny
        db[i + 2] = nz
    end
    db[i + 3] = typ
end

function draw_decals()
    for n = 0, 63 do
        -- oldest first, so that new marks lie on top; the ten oldest fade before they are reused
        local d = (d_next + n) % 64
        local i = d * 4
        local typ = db[i + 3]
        local fade = math.min(1, (n + 1) * 0.1)
        if typ > 0 then
            local e = da[i]
            local x = da[i + 1]
            local y = da[i + 2]
            local z = da[i + 3]
            local nx = db[i]
            local ny = db[i + 1]
            local nz = db[i + 2]
            -- tangent in the frame of the thing that was hit: along the grain for wood, any angle otherwise
            local tx = nz
            local ty = 0
            local tz = 0 - nx
            if math.abs(ny) > 0.7 then
                tx = ny
                ty = 0 - nx
                tz = 0
            end
            local tl = 1 / math.sqrt(tx * tx + ty * ty + tz * tz)
            tx = tx * tl
            ty = ty * tl
            tz = tz * tl
            if typ ~= 2 then
                local ca = math.cos(d * 2.4)
                local sa = math.sin(d * 2.4)
                local bx = ny * tz - nz * ty
                local by = nz * tx - nx * tz
                local bz = nx * ty - ny * tx
                tx = tx * ca + bx * sa
                ty = ty * ca + by * sa
                tz = tz * ca + bz * sa
            end
            if e >= 0 then
                if st[e] == 1 or st[e] == 3 then
                    db[i + 3] = 0
                    typ = 0
                else
                    local cx, cy, cz = ecs.get_pos(e)
                    local a, b, c, w = ecs.get_quat(e)
                    qrot(nx, ny, nz, a, b, c, w)
                    nx = rx
                    ny = ry
                    nz = rz
                    qrot(tx, ty, tz, a, b, c, w)
                    tx = rx
                    ty = ry
                    tz = rz
                    qrot(x, y, z, a, b, c, w)
                    x = cx + rx
                    y = cy + ry
                    z = cz + rz
                end
            end
            if typ == 1 then
                fx.mark(x, y, z, nx, ny, nz, 0.115, tx, ty, tz, d % 3, fade)
            elseif typ == 2 then
                fx.mark(x, y, z, nx, ny, nz, 0.062, tx, ty, tz, 3 + d % 2, fade)
            elseif typ == 3 then
                fx.mark(x, y, z, nx, ny, nz, 0.060, tx, ty, tz, 5 + d % 2, fade)
            elseif typ == 6 then
                fx.mark(x, y, z, nx, ny, nz, 0.028, tx, ty, tz, 7 + d % 2, fade)
            elseif typ == 7 then
                fx.mark(x, y, z, nx, ny, nz, 0.028, tx, ty, tz, 9, fade)
            elseif typ == 4 then
                fx.decal(x, y, z, nx, ny, nz, 0.75, 0.010, 0.009, 0.008, 0.72)
            elseif typ == 5 then
                fx.decal(x, y, z, nx, ny, nz, 0.20, 0.030, 0.018, 0.012, 0.60)
            end
        end
    end
end

------------------------------------------------------------------------------------------------ debris
-- throw one pooled piece of kind k from (x, y, z)
function piece(k, x, y, z, u, v, w, spin)
    local s = k - 32
    local n = pc[s]
    if n <= 0 then return -1 end
    local j = pn[s]
    pn[s] = (j + 1) % n
    local e = pl[s * 14 + j]
    ecs.set_body(e, 1, 0)
    ecs.warp(e, x, y, z)
    local a = rnd()
    local b = rnd()
    local c = rnd()
    local d = rnd() + 0.01
    local m = 1 / math.sqrt(a * a + b * b + c * c + d * d)
    ecs.set_quat(e, a * m, b * m, c * m, d * m)
    ecs.set_vel(e, u, v, w)
    ecs.set_angvel(e, rnd() * spin, rnd() * spin, rnd() * spin)
    st[e] = 0
    tm[e] = 13 + math.random() * 5
    return e
end

function hide(e, wait)
    ecs.zero(e)
    ecs.set_body(e, 3, 0)
    ecs.warp(e, bx[e], -9, bz[e])
    st[e] = 1
    tm[e] = wait
end

function award(points, kind)
    combo = combo + 1
    combo_t = 3.5
    score = score + points * math.min(combo, 8)
    hud.set_score(score, combo)
    hit_a = 1
    hit_k = kind
end

-- loose things resting on or against a vanished support must fall again
function wake_near(x, y, z, r)
    for i = 0, n_li - 1 do
        local e = li[i]
        if st[e] == 0 and ecs.get_flags(e) == 2 then
            local ex, ey, ez = ecs.get_pos(e)
            if math.abs(ex - x) < r and math.abs(ez - z) < r and math.abs(ey - y) < r + 0.3 then
                ecs.set_vel(e, 0, -0.05, 0)
            end
        end
    end
end

function flash(x, y, z, r, t)
    flash_x = x
    flash_y = y
    flash_z = z
    flash_r = r
    flash_t = t
end

-- shatter / burst entity e; (dx, dy, dz) is the push of whatever broke it
function shatter(e, dx, dy, dz)
    local k = kd[e]
    local x, y, z = ecs.get_pos(e)
    local u, v, w = ecs.get_vel(e)
    local hx, hy, hz = ecs.get_half(e)
    local wait = 14
    u = u * 0.7
    v = v * 0.5
    w = w * 0.7
    hide(e, wait)
    rx = dx
    ry = dy * 0.5
    rz = dz
    if k <= 4 then
        cue(17 + e % 2, x, y, z, 1.1, 1.0, 0.03)
        local r = 0.03
        local g = 0.42
        local b = 0.10
        if k == 2 then
            r = 0.85
            g = 0.38
            b = 0.04
        elseif k == 3 then
            r = 0.05
            g = 0.13
            b = 0.85
        elseif k == 4 then
            r = 0.66
            g = 0.80
            b = 0.78
        end
        chips(16, x, y, z, r, g, b)
        chips(5, x, y, z, 0.85, 0.95, 0.92)
        drops(12, x, y, z, 0.70, 0.74, 0.72)
        for j = 1, 5 do
            local i = part(7, x + rnd() * 0.12, y + rnd() * 0.18, z + rnd() * 0.08, 0.10 + math.random() * 0.18, 0.012 + math.random() * 0.02)
            pvel(i, rnd(), rnd(), rnd())
            pcol(i, 0.7 + r, 0.8 + g, 0.8 + b)
        end
        puff(x, y, z, 0.10, 0.35, 0.75)
        piece(43 + k, x, y - 0.12, z, u + dx * 0.4, v + 0.5, w + dz * 0.4, 3)
        piece(39 + k, x, y + 0.10, z, u + dx * 1.2 + rnd() * 0.5, v + 2.4, w + dz * 1.4, 13)
        for j = 1, 7 do
            local a = j * 0.9 + math.random()
            local c = math.cos(a)
            local s = math.sin(a)
            piece(31 + k, x + c * 0.05, y - 0.08 + j * 0.022, z + s * 0.05, u + c * 1.5 + dx * 1.7, v + 0.6 + math.random() * 2.2, w + s * 1.5 + dz * 1.7, 20)
        end
        if y < -1.0 then decal(-1, x, -1.25, z, 0, 1, 0, 5) end
    elseif k == 5 or k == 6 then
        cue(20, x, y, z, 1.15, 1.18 - (k - 5) * 0.25, 0.03)
        local pk_ = 36
        if k == 6 then
            pk_ = 37
            chips(16, x, y, z, 0.50, 0.17, 0.08)
            puff(x, y, z, 0.20, 0.9, 0.42)
        else
            chips(12, x, y, z, 0.80, 0.76, 0.68)
            chips(6, x, y, z, 0.10, 0.16, 0.42)
            puff(x, y, z, 0.18, 0.8, 0.70)
        end
        puff(x, y - 0.05, z, 0.14, 0.7, 0.55)
        for j = 1, 9 do
            local a = j * 0.7 + math.random() * 0.6
            local c = math.cos(a)
            local s = math.sin(a)
            piece(pk_, x + c * hx * 0.7, y + rnd() * hy * 0.7, z + s * hz * 0.7, u + c * 1.1 + dx * 1.1, v + 0.4 + math.random() * 1.3, w + s * 1.1 + dz * 1.1, 9)
        end
    elseif k == 10 then
        cue(22, x, y, z, 1.3, 0.9, 0.03)
        chips(18, x, y, z, 0.42, 0.25, 0.11)
        puff(x, y, z, 0.2, 0.7, 0.45)
        for j = 1, 9 do
            piece(38, x + rnd() * hx * 0.7, y + rnd() * hy * 0.7, z + rnd() * hz * 0.7, u + rnd() * 1.6 + dx * 1.4, v + 0.7 + math.random() * 2.0, w + rnd() * 1.6 + dz * 1.4, 11)
        end
    elseif k == 12 then
        cue(22, x, y, z, 0.55, 1.35, 0.03)
        chips(26, x, y, z, 0.36, 0.23, 0.12)
        chips(10, x, y, z, 0.80, 0.78, 0.72)
        puff(x, y, z, 0.24, 0.8, 0.5)
        for j = 1, 3 do
            piece(38, x + rnd() * hx * 0.6, y, z + rnd() * hz * 0.6, u + rnd() + dx, v + 1.0, w + rnd() + dz, 8)
        end
    elseif k == 26 or k == 28 then
        cue(17, x, y, z, 0.8, 1.12, 0.03)
        cue(22, x, y, z, 0.6, 1.3, 0.03)
        chips(10, x, y, z, 0.95, 0.80, 0.50)
        chips(8, x, y, z, 0.26, 0.14, 0.07)
        sparks(x, y, z, 0, 1, 0, 16)
        flash(x, y, z, 3.4, 0.12)
        for j = 1, 6 do
            piece(38, x + rnd() * hx * 0.7, y + rnd() * hy * 0.7, z + rnd() * hz * 0.7, u + rnd() * 1.3 + dx, v + 0.7 + math.random() * 1.5, w + rnd() * 1.3 + dz, 10)
        end
        tm[e] = 18
    end
    wake_near(x, y, z, 0.7)
end

-- propane: fireball, shockwave, chained breakage
function explode(e)
    local x, y, z = ecs.get_pos(e)
    hide(e, 18)
    award(75, 2)
    blast(x, y, z, 5.0, 170)
    boom(x, y, z, 1)
    flash(x, y + 0.3, z, 9.0, 0.45)
    for j = 1, 26 do
        local i = part(6, x + rnd() * 0.15, y + rnd() * 0.15, z + rnd() * 0.15, 0.30 + math.random() * 0.45, 0.16 + math.random() * 0.22)
        pvel(i, rnd() * 4.2, math.random() * 4.0 - 0.6, rnd() * 4.2)
        pcol(i, 1, 0.5, 0.1)
    end
    for j = 1, 9 do
        local i = part(2, x + rnd() * 0.4, y + 0.2 + rnd() * 0.3, z + rnd() * 0.4, 1.3 + math.random() * 1.2, 0.35 + math.random() * 0.3)
        pvel(i, rnd() * 1.3, 1.0 + math.random() * 1.2, rnd() * 1.3)
        pcol(i, 0.055, 0.050, 0.046)
    end
    rx = 0
    ry = 1
    rz = 0
    burst(1, 34, x, y, z, 9, 0.006)
    chips(10, x, y, z, 0.45, 0.05, 0.04)
    decal(-1, x, -1.25, z, 0, 1, 0, 4)
end

------------------------------------------------------------------------------------------------ grenades
-- a 400 g rigid body with a 1.5 s fuse: it bounces, rolls and goes off wherever it happens to lie
function throw_grenade(x, y, z, a, b, c)
    for i = 0, gr_n - 1 do
        local e = bl[96 + i]
        if st[e] ~= 2 then
            ecs.set_body(e, 1, 0)
            ecs.warp(e, x + a * 0.45, y - 0.08, z + c * 0.45)
            ecs.set_vel(e, a * 8.2 + mvx, b * 8.2 + 2.4, c * 8.2 + mvz)
            ecs.set_angvel(e, 9, 3, -6)
            st[e] = 2
            tm[e] = 1.5
            audio.play(29, 0.30, 0.36, 1.7)
            return
        end
    end
end

function step_grenades(dt)
    for i = 0, gr_n - 1 do
        local e = bl[96 + i]
        if st[e] == 2 then
            tm[e] = tm[e] - dt
            local x, y, z = ecs.get_pos(e)
            if math.random() < 0.6 then puff(x, y + 0.04, z, 0.025, 0.4, 0.6) end
            local v = phys.impact(e)
            if v > 0.5 then cue(23, x, y, z, clamp(v * 0.12, 0.08, 0.7), 1.25, 0.06) end
            if tm[e] <= 0 then
                hide(e, 0)
                blast(x, y, z, 4.8, 140)
                boom(x, y, z, 0.85)
                flash(x, y + 0.4, z, 7, 0.3)
                rx = 0
                ry = 1
                rz = 0
                burst(1, 30, x, y + 0.1, z, 8, 0.006)
                for j = 1, 14 do
                    local q = part(6, x, y + 0.1, z, 0.25 + math.random() * 0.3, 0.16)
                    pvel(q, rnd() * 3.4, math.random() * 3.2, rnd() * 3.4)
                end
                puff(x, y + 0.2, z, 0.5, 1.4, 0.06)
                if y < -1.0 then decal(-1, x, -1.25, z, 0, 1, 0, 4) end
            end
        end
    end
end

------------------------------------------------------------------------------------------------ blast system
-- start a shock front at (x, y, z): strength = impulse per exposed area at the centre (Pa s), reach = where it has died away (m)
function blast(x, y, z, reach, strength)
    local b = 64 + bl_next * 8
    bl_next = (bl_next + 1) % bl_n
    bl[b] = 1
    bl[b + 1] = 0.2
    bl[b + 2] = reach
    bl[b + 3] = strength
    ecs.warp(bl[b + 4], x, y, z)
    cloth.push(x, y, z, reach * 1.7, 0, 0.6, 0, strength * 0.06)
end

-- the front runs outwards at 48 m/s (slowed from the speed of sound so that the eye can follow it); whatever it sweeps over this frame gets its impulse, breaks or catches fire exactly then
function step_blasts(dt)
    for n = 0, bl_n - 1 do
        local b = 64 + n * 8
        if bl[b] > 0 then
            local x, y, z = ecs.get_pos(bl[b + 4])
            local r0 = bl[b + 1]
            local r1 = r0 + 48 * dt
            local reach = bl[b + 2]
            local power = bl[b + 3]
            bl[b + 1] = r1
            phys.shock(x, y, z, reach, power, r0, r1)
            local rb = 2.8 * power / 170
            for i = 0, n_li - 1 do
                local o = li[i]
                if st[o] == 0 then
                    local ox, oy, oz = ecs.get_pos(o)
                    local ax = ox - x
                    local ay = oy - y
                    local az = oz - z
                    local q = math.sqrt(ax * ax + ay * ay + az * az) + 0.01
                    if q >= r0 and q < r1 then
                        local k = kd[o]
                        if k == 8 and q < 1.55 * rb then
                            st[o] = 2
                            tm[o] = 0.10 + math.random() * 0.25
                        elseif is_breakable(k) == 1 and q < rb then
                            shatter(o, ax / q * 2.0, 0.8, az / q * 2.0)
                            award(25, 2)
                        end
                    end
                end
            end
            for i = 0, n_mi - 1 do
                local o = mi[i]
                local ox, oy, oz = ecs.get_pos(o)
                local q = math.sqrt((ox - x) * (ox - x) + (oy - y) * (oy - y) + (oz - z) * (oz - z))
                if q >= r0 and q < r1 and q < reach then
                    local k = kd[o]
                    local hx, hy, hz = ecs.get_half(o)
                    local mass = ecs.get_material(o)
                    -- J = p A, spread over the lever of the hinge or chain
                    local f = power * (1 - q / reach) * 4 * hx * math.max(hy, hz) / math.max(mass * 0.8, 1)
                    if oz < z then f = 0 - f end
                    if k == 14 or k == 15 or k == 16 then
                        av[o] = av[o] + clamp(f, -6, 6)
                    elseif k == 22 and st[o] == 0 then
                        st[o] = 4
                        tm[o] = 3.5
                        av[o] = 3
                    end
                end
            end
            local ex, ey, ez = fps.get_pos()
            local d = math.sqrt((ex - x) * (ex - x) + (ey - y) * (ey - y) + (ez - z) * (ez - z))
            if d >= r0 and d < r1 then shake = math.max(shake, clamp((1.5 - d * 0.10) * power / 170, 0.05, 1)) end
            -- dust lifted where the front runs along the floor
            local h = y + 1.25
            if r1 > h and r1 < 6 then
                local w = math.sqrt(r1 * r1 - h * h)
                for j = 1, 5 do
                    local a = math.random() * 6.2832
                    local i = part(2, x + math.cos(a) * w, -1.18, z + math.sin(a) * w, 0.5 + math.random() * 0.4, 0.10 + math.random() * 0.10)
                    pvel(i, math.cos(a) * 2.4, 0.5, math.sin(a) * 2.4)
                    pcol(i, 0.42, 0.41, 0.39)
                end
            end
            local s = clamp(1.25 - r1 / 13, 0, 1) * clamp(power / 120, 0.35, 1)
            if s > 0 then
                fx.add(4, x, y, z, x, y, z, r1, 0.26 + r1 * 0.07, 0, 0, s)
            else
                bl[b] = 0
            end
        end
    end
end

------------------------------------------------------------------------------------------------ bullets
-- one hit on entity e; returns the bullet energy left (0 stops it)
-- hand momentum j (kg m/s) along the bullet's path to body e at offset (rx_, ry_, rz_) from its centre
function push(e, j, ox, oy, oz)
    phys.apply_impulse(e, shot_x * j, shot_y * j, shot_z * j, ox, oy, oz)
end

-- a jacketed bullet that met something harder: what is left of it rebounds slowly and falls
function drop_slug(x, y, z, nx, ny, nz)
    local v = shot_x * nx + shot_y * ny + shot_z * nz
    local s = 1.2 + math.random() * 1.6
    local t = 1.5 + math.random()
    local e = piece(49, x + nx * 0.03, y + ny * 0.03, z + nz * 0.03, (shot_x - nx * v) * t + nx * s + rnd() * 0.7, (shot_y - ny * v) * t + ny * s + 0.5 + math.random() * 0.8, (shot_z - nz * v) * t + nz * s + rnd() * 0.7, 60)
end

function strike(e, x, y, z, nx, ny, nz, power)
    local dx = shot_x
    local dy = shot_y
    local dz = shot_z
    local k = kd[e]
    local cx, cy, cz = ecs.get_pos(e)
    -- a 9 mm round carries 8 g x 365 m/s = 2.9 kg m/s; the material says how much of it stays here, the mass what that does
    local mass, fr, ab, hard = ecs.get_material(e)
    local j = 2.9 * power * ab
    local left = power * (1 - ab)
    if left < 0.12 then left = 0 end
    if hard > 0.5 then drop_slug(x, y, z, nx, ny, nz) end
    if k >= 1 and k <= 4 then
        shatter(e, dx * 1.5, dy, dz * 1.5)
        award(50, 2)
        return left
    end
    if k == 5 or k == 6 then
        shatter(e, dx * 1.2, dy, dz * 1.2)
        award(40, 2)
        return left
    end
    if k == 7 then
        -- cans jump, spin and spray from the hole
        -- the burst drink adds its own kick on top of the bullet's share
        phys.apply_impulse(e, dx * j + dx * 0.25 + rnd() * 0.08, 0.72, dz * j + dz * 0.25, x - cx, y - cy, z - cz)
        decal(e, x, y, z, nx, ny, nz, 7)
        impact(8, x, y, z, nx, ny, nz, 1.5, 1.0, 0.75, 0.75, 0.78)
        rx = nx
        ry = 0.4
        rz = nz
        drops(8, x, y, z, 0.42, 0.20, 0.08)
        if hp[e] == 0 then
            hp[e] = 1.3
            cue(30, x, y, z, 0.30, 1.5, 0.1)
        end
        award(25, 1)
        return left
    end
    if k == 8 then
        decal(e, x, y, z, nx, ny, nz, 7)
        impact(4, x, y, z, nx, ny, nz, 1.6, 1.08, 0.70, 0.68, 0.64)
        push(e, j, x - cx, y - cy, z - cz)
        if st[e] == 0 then
            cue(30, x, y, z, 1.1, 1.0, 0.05)
            st[e] = 2
            tm[e] = 0.62
            aa[e] = nx
            ab[e] = nz
            hit_a = 1
            hit_k = 1
        else
            tm[e] = math.min(tm[e], 0.02)
        end
        return left
    end
    if k == 10 or k == 12 then
        if k == 10 then
            decal(e, x, y, z, nx, ny, nz, 2)
            impact(2, x, y, z, nx, ny, nz, 1.6, 0.92, 0.42, 0.25, 0.11)
        else
            decal(e, x, y, z, nx, ny, nz, 6)
            impact(5, x, y, z, nx, ny, nz, 1.5, 0.90, 0.46, 0.31, 0.17)
        end
        push(e, j, x - cx, y - cy, z - cz)
        hp[e] = hp[e] - 1
        if hp[e] <= 0 then
            shatter(e, dx * 1.3, 0.3, dz * 1.3)
            award(40, 2)
        else
            hit_a = 1
            hit_k = 1
        end
        return left
    end
    if k == 26 or k == 28 then
        shatter(e, dx, 0.3, dz)
        award(40, 2)
        return left
    end
    if k == 9 or k == 11 or k == 27 or k == 13 then
        if k == 13 then
            decal(e, x, y, z, nx, ny, nz, 6)
            impact(6, x, y, z, nx, ny, nz, 1.5, 0.95, 0.80, 0.18, 0.03)
            push(e, j, x - cx, y - cy, z - cz)
        else
            decal(e, x, y, z, nx, ny, nz, 3)
            -- a drum booms, an ammunition crate and a case are smaller and stiffer
            impact(4, x, y, z, nx, ny, nz, 1.7, 0.78 + (k % 4) * 0.10, 0.34, 0.33, 0.28)
            push(e, j, x - cx, y - cy, z - cz)
        end
        award(10, 1)
        if k == 13 then return left end
        return left
    end
    if k == 14 then
        -- hinged plate: torque from the hit height below the hinge
        decal(e, x, y, z, nx, ny, nz, 3)
        impact(3, x, y, z, nx, ny, nz, 0.5, 1.15, 0, 0, 0)
        av[e] = av[e] + dz * j * 1.25 * clamp(0.40 + (cy - y), 0.05, 0.78) / (mass * 0.193)     -- J r / I, I = m h^2 / 3; splash adds a quarter
        flash(x, y, z - 0.15, 1.6, 0.05)
        award(75, 1)
        ring(x, y, z, 1.0)
        return left
    end
    if k == 15 then
        decal(e, x, y, z, nx, ny, nz, 3)
        impact(3, x, y, z, nx, ny, nz, 0.5, 0.85, 0, 0, 0)
        local w = j * 1.25 / (mass * hp[e])                         -- steel disc on a chain of length hp: J / (m L)
        av[e] = av[e] + dz * w
        aw[e] = aw[e] + dx * w + (x - cx) * 2
        flash(x, y, z - 0.15, 1.6, 0.05)
        award(100, 1)
        cue(25, x, y, z, 2.4, 1.0, 0.02)
        ring(x, y, z, 0.5)
        return left
    end
    if k == 16 then
        decal(e, x, y, z, nx, ny, nz, 2)
        impact(2, x, y, z, nx, ny, nz, 1.9, 1.05, 0.55, 0.42, 0.26)
        local w = j / (mass * hp[e])
        av[e] = av[e] + dz * w
        aw[e] = aw[e] + dx * w + (x - cx) * 0.8
        local q = math.sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy) + (z - cz) * (z - cz))
        if q < 0.10 then
            award(150, 2)
        else
            award(75, 1)
        end
        return left
    end
    if k == 18 then
        decal(e, x, y, z, nx, ny, nz, 6)
        impact(5, x, y, z, nx, ny, nz, 1.9, 1.10, 0.80, 0.74, 0.62)
        av[e] = av[e] + dz * 7.5
        if st[e] == 0 then
            st[e] = 4
            tm[e] = 2.4
            local q = math.sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy))
            if q < 0.08 then
                award(200, 2)
            else
                award(100, 1)
            end
        end
        return left
    end
    if k == 19 then
        impact(3, x, y, z, nx, ny, nz, 1.6, 1.10, 0, 0, 0)
        decal(e, x, y, z, nx, ny, nz, 3)
        return left
    end
    if k == 20 or k == 21 then
        decal(e, x, y, z, nx, ny, nz, 3)
        impact(3, x, y, z, nx, ny, nz, 0.5, 1.25, 0, 0, 0)
        ring(x, y, z, 1.1)
        if k == 20 then
            -- red discs drive the wheel clockwise, white ones brake and reverse it: angled faces turn J into J R / I
            local w = j * 1.25 * 1.04 / (6 * mass * 1.08 + 1.2)
            if hp[e] == 1 then
                wheel_v = math.min(wheel_v + w, 6)
                award(100, 1)
            else
                wheel_v = math.max(wheel_v - w, -6)
                award(100, 1)
            end
            av[e] = 1
            flash(x, y, z - 0.2, 1.8, 0.05)
        end
        return left
    end
    if k == 22 then
        decal(e, x, y, z, nx, ny, nz, 6)
        impact(5, x, y, z, nx, ny, nz, 1.9, 0.92, 0.80, 0.74, 0.62)
        if st[e] == 0 then
            st[e] = 4
            tm[e] = 3.2
            av[e] = 2.6
            if y > cy + 0.16 then
                award(200, 2)
            else
                award(100, 1)
            end
        end
        return left
    end
    if k == 23 then
        decal(e, x, y, z, nx, ny, nz, 6)
        impact(5, x, y, z, nx, ny, nz, 1.3, 1.25, 0.95, 0.80, 0.45)
        push(e, j, x - cx, y - cy, z - cz)
        award(50, 1)
        return left
    end
    -- static world: the surface material decides between splinters, sparks and dust
    if hard < 0.3 then
        decal(-1, x, y, z, nx, ny, nz, 2)
        impact(2, x, y, z, nx, ny, nz, 1.7, 1.0, 0.40, 0.24, 0.11)
    elseif hard > 0.8 then
        decal(-1, x, y, z, nx, ny, nz, 3)
        impact(3, x, y, z, nx, ny, nz, 1.6, 0.95, 0, 0, 0)
    else
        impact_wall(x, y, z, nx, ny, nz)
    end
    return 0
end

-- struck steel plate: the pitch climbs with the combo
function ring(x, y, z, vol)
    cue(3, x, y, z, vol * 1.7, 1 + math.min(combo, 8) * 0.055, 0.02)
end

function impact_wall(x, y, z, nx, ny, nz)
    decal(-1, x, y, z, nx, ny, nz, 1)
    impact(1, x, y, z, nx, ny, nz, 1.8, 1.0, 0.36, 0.36, 0.37)
end

shot_x = 0
shot_y = 0
shot_z = 0

function start_reload()
    if reload_t > 0 or mag >= 15 or reserve <= 0 then return end
    -- as long as the two clips: an empty gun also needs its slide released
    if mag == 0 then
        reload_len = 2.16
        rel_empty = 1
        fps.play_action(4, reload_len)
    else
        reload_len = 1.86
        rel_empty = 0
        fps.play_action(9, reload_len)
    end
    reload_t = reload_len
    reload_done = 0
    rel_stage = 0
    want_shot = 0
end

function fire()
    -- a full magazine in the gun: the first shot cuts the end of the reload short
    if reload_t > 0 and mag > 0 and reload_done == 1 and reload_t < 0.16 then
        reload_t = 0
        hud.set_reload(0)
    end
    -- not ready: between two shots, reloading, or the gun still held low from a sprint. The pull is remembered for a moment
    if reload_t > 0 or fire_cd > 0 or run_a > 0.35 then return end
    want_shot = 0
    if mag <= 0 then
        audio.play(26, 0.5, 0.55, 1.0)
        start_reload()
        return
    end
    audio.play(0, 0.82, 0.90, 0.97 + math.random() * 0.06)
    clack_t = 0.03
    mag = mag - 1
    fire_cd = 0.090
    if running == 0 then running = 1 end
    fps.trigger_muzzle(0.070)
    if mag == 0 then
        fps.play_action(6, 0.46)
    else
        alt_fire = 1 - alt_fire
        fps.play_action(3 + alt_fire * 2, 0.46)
    end

    local ox, oy, oz = fps.get_pos()
    local fx_, fy_, fz_ = fps.get_forward()
    local yaw, pitch = fps.get_look()
    local sy = math.sin(yaw)
    local cy = math.cos(yaw)
    -- evenly over a disc of the size the crosshair shows
    local a = math.random() * 6.2831853
    local b = spread * math.sqrt(math.random())
    a, b = b * math.cos(a), b * math.sin(a)
    local dx = fx_ + cy * a
    local dy = fy_ + b
    local dz = fz_ - sy * a
    local m = 1 / math.sqrt(dx * dx + dy * dy + dz * dz)
    dx = dx * m
    dy = dy * m
    dz = dz * m
    shot_x = dx
    shot_y = dy
    shot_z = dz

    -- the view climbs, a little to either side but more to the right; a fifth of it stays and is the shooter's to pull back
    local hold = 1 - 0.22 * fps.is_key_down(11)
    local up = (0.0235 - ads * 0.0065) * hold * (0.90 + math.random() * 0.20)
    local rt = (rnd() * 0.0052 + 0.0016) * (1 - ads * 0.35) * hold
    kick_t = kick_t + up
    kick_s = kick_s + up * 0.20
    kyaw_t = kyaw_t + rt
    kyaw_s = kyaw_s + rt * 0.35
    bloom = math.min(0.014, bloom + 0.0042 * hold)
    -- the hands: half of the blow at once, the rest as speed for the springs
    gun_z = gun_z - 0.016
    gun_zv = gun_zv - 0.75
    gun_p = gun_p + 0.026 - ads * 0.013
    gun_pv = gun_pv + 1.55 - ads * 0.85
    gun_rv = gun_rv + rnd() * 0.75 + 0.20

    -- muzzle smoke and the ejected case
    local side = 0.155 * (1 - ads)
    local my = oy + fy_ * 0.95 - 0.14 * (1 - ads) - 0.02
    muzzle(0.95)
    for j = 0, 2 do
        local i = part(10, rx, ry, rz, 0.45 + j * 0.15, 0.080 - j * 0.012)
        local v = 4.6 - j * 1.7
        pvel(i, fx_ * v + rnd() * 0.35 + mvx, fy_ * v + 0.15 + rnd() * 0.25, fz_ * v + rnd() * 0.35 + mvz)
        pcol(i, 0.60, 0.58, 0.55)
    end
    heat = math.min(6, heat + 1)
    wisp_t = 0.16
    -- the spent case leaves the port to the right and a little back, spinning; from here on it is an ordinary rigid body
    local q = 1.7 + math.random() * 0.8
    local c = piece(48, ox + fx_ * 0.56 + cy * (side + 0.03), my + 0.04, oz + fz_ * 0.56 - sy * (side + 0.03), cy * q - fx_ * 0.5 + mvx, 1.9 + math.random() * 0.7, 0 - sy * q - fz_ * 0.5 + mvz, 34)

    -- the bullet itself: an entity with a velocity, moved by step_bullets
    local e = pl[98 + pn[7]]
    local b = pn[7] * 8
    pn[7] = (pn[7] + 1) % pc[7]
    bl[b] = 1
    bl[b + 1] = dx * 365
    bl[b + 2] = dy * 365
    bl[b + 3] = dz * 365
    bl[b + 4] = 0
    ecs.warp(e, ox, oy, oz)
end

-- projectile system: every BULLET entity falls under gravity and sweeps the segment it covers this frame, so nothing is tunnelled through
-- Chains are thin: test the path of the frame against each one (closest approach of two lines).
-- A hit rings, throws sparks and swings whatever hangs below. Returns 1 when a link was struck.
function graze_chain(x, y, z, run, p)
    for i = 0, n_mi - 1 do
        local e = mi[i]
        local k = kd[e]
        if k == 15 or k == 16 then
            local len = hp[e]
            local rad = ecs.get_half(e)
            local cx, cy, cz = ecs.get_pos(e)
            local top = by[e] + len
            local a = (cx - bx[e]) / len
            local b = (cy - top) / len
            local c = (cz - bz[e]) / len
            local ox = x - bx[e]
            local oy = y - top
            local oz = z - bz[e]
            local m = shot_x * a + shot_y * b + shot_z * c
            local f = ox * shot_x + oy * shot_y + oz * shot_z
            local g = ox * a + oy * b + oz * c
            local q = math.max(0.0001, 1 - m * m)
            local t = (m * g - f) / q                                   -- along the path
            local s = (g - m * f) / q                                   -- down the chain
            if t > 0 and t < run and s > 0 and s < len - rad then
                local u = ox + shot_x * t - a * s
                local v = oy + shot_y * t - b * s
                local w = oz + shot_z * t - c * s
                if u * u + v * v + w * w < 0.0006 then
                    local mass = ecs.get_material(e)
                    local j = p * 2.9 * 0.3 * s / (mass * len * len)
                    av[e] = av[e] + shot_z * j
                    aw[e] = aw[e] + shot_x * j
                    sparks(x + shot_x * t, y + shot_y * t, z + shot_z * t, 0, 0, -1, 14)
                    flash(x + shot_x * t, y + shot_y * t, z + shot_z * t - 0.1, 1.4, 0.05)
                    cue(27, x + shot_x * t, y + shot_y * t, z + shot_z * t, 1.8, 1.0, 0.05)
                    award(25, 1)
                    return 1
                end
            end
        end
    end
    return 0
end

-- a bullet crosses whatever banners hang in its way: each keeps a hole and is punched along the line of flight (cloth takes next to nothing off the bullet)
function pierce_cloth(x, y, z, dx, dy, dz, p)
    for n = 1, 3 do
        local k, t = cloth.shoot(x, y, z, dx, dy, dz, 5.0 + 3.0 * math.min(p, 1.5))
        if k < 0 then return end
        x = x + dx * t
        y = y + dy * t
        z = z + dz * t
        -- lint in the colour of the banner: crimson, silk, midnight, linen, brocade, wool, crimson
        local r = 0.42
        local g = 0.05
        local b = 0.06
        if k == 1 or k == 4 then
            g = 0.33
            b = 0.16
        elseif k == 2 then
            r = 0.06
            g = 0.08
            b = 0.22
        elseif k == 3 or k == 5 then
            r = 0.58
            g = 0.52
            b = 0.42
        end
        -- the side it came in on faces the shot
        impact(7, x, y, z, 0 - shot_x, 0 - shot_y, 0 - shot_z, 1.5, 1.0, r, g, b)
        dx = dx * (1 - t)
        dy = dy * (1 - t)
        dz = dz * (1 - t)
        if math.abs(dx) + math.abs(dy) + math.abs(dz) < 0.05 then return end
        x = x + shot_x * 0.02
        y = y + shot_y * 0.02
        z = z + shot_z * 0.02
    end
end

-- a draught that comes and goes through the hall, and the air a passer-by drags along
function step_cloth()
    local g = 0.55 + 0.35 * math.sin(time_now * 0.31) + 0.25 * math.sin(time_now * 0.83 + 1) + 0.25 * math.sin(time_now * 1.9) * math.sin(time_now * 0.37)
    cloth.wind(0.30 * math.sin(time_now * 0.19), 0 - g)
    if math.abs(mvx) + math.abs(mvz) > 0.5 then
        local x, y, z = fps.get_pos()
        cloth.push(x, y, z, 1.2, mvx * 0.16, 0, mvz * 0.16, 0.08)
    end
end

function step_bullets(dt)
    for i = 0, pc[7] - 1 do
        local b = i * 8
        local p = bl[b]
        if p > 0 then
            local e = pl[98 + i]
            local x, y, z = ecs.get_pos(e)
            local u = bl[b + 1]
            local v = bl[b + 2] - grav * dt
            local w = bl[b + 3]
            local sp = math.sqrt(u * u + v * v + w * w)
            shot_x = u / sp
            shot_y = v / sp
            shot_z = w / sp
            local x0 = x
            local y0 = y
            local z0 = z
            local run = sp * dt
            local n = 0
            while p > 0 and run > 0 and n < 5 do
                n = n + 1
                local o, hx, hy, hz, nx, ny, nz = phys.ray(x, y, z, shot_x, shot_y, shot_z)
                local t = 1000
                if o >= 0 then t = (hx - x) * shot_x + (hy - y) * shot_y + (hz - z) * shot_z end
                local f = 1000
                local up = 1
                if shot_y < -0.0005 then
                    f = (-1.25 - y) / shot_y
                elseif shot_y > 0.0005 then
                    f = (3.0 - y) / shot_y
                    up = -1
                end
                if f < t and f <= run then
                    x = x + shot_x * f
                    y = y + shot_y * f
                    z = z + shot_z * f
                    impact_wall(x, y, z, 0, up, 0)
                    drop_slug(x, y, z, 0, up, 0)
                    p = 0
                elseif t <= run then
                    local q = strike(o, hx, hy, hz, nx, ny, nz, p)
                    x = hx + shot_x * 0.05
                    y = hy + shot_y * 0.05
                    z = hz + shot_z * 0.05
                    run = (run - t - 0.05) * math.max(0, q) / p
                    u = u * q / p
                    v = v * q / p
                    w = w * q / p
                    p = q
                else
                    x = x + shot_x * run
                    y = y + shot_y * run
                    z = z + shot_z * run
                    run = 0
                end
            end
            if graze_chain(x0, y0, z0, (x - x0) * shot_x + (y - y0) * shot_y + (z - z0) * shot_z, p) > 0 then
                p = p * 0.7
                u = u * 0.7
                v = v * 0.7
                w = w * 0.7
            end
            pierce_cloth(x0, y0, z0, x - x0, y - y0, z - z0, bl[b])
            -- a faint glint marks its path for the frame
            fx.add(0, x0, y0 - 0.01, z0, x, y, z, 0.0035, 0.42, 0.34, 0.22, 1)
            bl[b] = p
            bl[b + 1] = u
            bl[b + 2] = v
            bl[b + 3] = w
            bl[b + 4] = bl[b + 4] + dt
            if p <= 0 or bl[b + 4] > 1.5 then
                bl[b] = 0
                ecs.warp(e, bx[e], -9, bz[e])
            else
                -- point the entity along its path: local +Y onto the direction of flight
                local m = 1 / math.sqrt(math.max(0.0002, 2 + 2 * shot_y))
                ecs.set_pose(e, x, y, z, shot_z * m, 0, 0 - shot_x * m, (1 + shot_y) * m)
                ecs.set_vel(e, u, v, w)
            end
        end
    end
end

------------------------------------------------------------------------------------------------ player, weapon feel
-- damped spring towards 0, or towards a target, in steps of at most 1/240 s: w = how fast (rad/s), z = damping (1 = no overshoot)
function springs(dt, tx, ty)
    local n = math.max(1, math.floor(dt * 240 + 0.999))
    local h = dt / n
    for i = 1, n do
        gun_zv = gun_zv - (gun_z * 784 + gun_zv * 44.8) * h
        gun_z = gun_z + gun_zv * h
        gun_pv = gun_pv - (gun_p * 625 + gun_pv * 31.0) * h
        gun_p = gun_p + gun_pv * h
        gun_rv = gun_rv - (gun_r * 400 + gun_rv * 20.0) * h
        gun_r = gun_r + gun_rv * h
        gun_yv = gun_yv - (gun_y * 196 + gun_yv * 16.0) * h
        gun_y = gun_y + gun_yv * h
        sway_xv = sway_xv + ((tx - sway_x) * 225 - sway_xv * 21.0) * h
        sway_x = sway_x + sway_xv * h
        sway_yv = sway_yv + ((ty - sway_y) * 225 - sway_yv * 21.0) * h
        sway_y = sway_y + sway_yv * h
    end
end

function update_player(dt)
    local yaw, pitch = fps.get_look()
    -- the shake of the last frame was never part of the aim
    yaw = yaw - shk_x
    pitch = pitch - shk_y
    -- aiming: the mouse moves the view as far as the magnified picture asks for, and a little finer
    local k = 1 - ads * 0.36
    local dyaw = (yaw - last_yaw) * mouse_k
    local dpitch = (pitch - last_pitch) * mouse_k
    yaw = last_yaw + dyaw * k
    pitch = last_pitch + dpitch * k
    yaw = yaw + (fps.is_key_down(13) - fps.is_key_down(12)) * 2.1 * dt * k
    pitch = pitch + (fps.is_key_down(15) - fps.is_key_down(14)) * 1.5 * dt * k

    -- recoil climbs fast and settles most of the way back
    kick_t = approach(kick_t, kick_s, dt * 8.5)
    kyaw_t = approach(kyaw_t, kyaw_s, dt * 8.5)
    local o = approach(kick_o, kick_t, dt * 42)
    pitch = pitch - (o - kick_o)
    kick_o = o
    o = approach(kyaw_o, kyaw_t, dt * 42)
    yaw = yaw + (o - kyaw_o)
    kyaw_o = o
    pitch = clamp(pitch, -1.25, 1.25)

    local fwd = fps.is_key_down(2) - fps.is_key_down(3)
    local strafe = fps.is_key_down(1) - fps.is_key_down(0)
    local sprint = fps.is_key_down(10)
    local crouch = fps.is_key_down(11)
    local spd = 3.3
    if crouch == 1 then
        spd = 1.7
    elseif sprint == 1 and fwd > 0 and ads < 0.3 and reload_t <= 0 then
        spd = 5.9
    end
    spd = spd * (1 - ads * 0.45)
    if fwd < 0 then spd = spd * 0.88 end
    if fwd ~= 0 and strafe ~= 0 then spd = spd * 0.7071 end
    if want_shot > 0 or fire_cd > 0 then sprint = 0 end
    local sy = math.sin(yaw)
    local cy = math.cos(yaw)
    local tx = (fwd * sy + strafe * cy) * spd
    local tz = (fwd * cy - strafe * sy) * spd
    -- off at once, a little longer to a stop; hardly any say in the air
    local r = dt * 14
    if fwd == 0 and strafe == 0 then r = dt * 11 end
    if fps.is_grounded() == 0 then r = dt * 2.5 end
    mvx = approach(mvx, tx, r)
    mvz = approach(mvz, tz, r)
    local ax, ay, az = fps.get_pos()
    fps.move_collide(mvx * dt, mvz * dt, crouch, dt)
    local x, y, z = fps.get_pos()
    -- speed actually travelled: no bobbing while pushing against a wall
    local real = math.sqrt((x - ax) * (x - ax) + (z - az) * (z - az)) / math.max(dt, 0.001)
    local g = fps.is_grounded()
    if g == 1 and was_ground == 0 then
        -- the harder the landing, the deeper the arms dip
        local hard = clamp(fall_v / 4.4, 0.15, 1.6)
        gun_yv = gun_yv - 0.95 * hard
        gun_pv = gun_pv - 0.90 * hard
        if time_now > 1 then audio.play(11, 0.30 + 0.20 * hard, 0.30 + 0.20 * hard, 1.06 - 0.06 * hard) end
    end
    was_ground = g
    if g == 1 then
        fall_v = 0
    else
        fall_v = approach(fall_v, (ay - y) / math.max(dt, 0.001), dt * 30)
    end
    -- a jump asked for just before touching down counts
    want_jump = math.max(0, want_jump - dt)
    if want_jump > 0 and g == 1 then
        want_jump = 0
        fps.jump(4.4 + 0.2 * moon)
        gun_yv = gun_yv - 0.35
    end

    local moving = clamp(real / 3.3, 0, 1.8)
    if g == 0 then moving = 0 end
    local foot = math.floor(bob / 3.14159265)
    -- steps get longer and quicker with speed: 1.05 m at a walk, 1.45 m at a sprint
    bob = bob + dt * (6.3 + moving * 3.6)
    if moving > 0.15 and math.floor(bob / 3.14159265) ~= foot then
        -- a boot comes down twice per sway of the gun, left and right in turn; softer when crouched
        local v = 0.10 + 0.13 * moving
        if crouch == 1 then v = v * 0.5 end
        local s = (foot % 2) * 0.35
        audio.play(7, v * (1.17 - s), v * (0.82 + s), 0.92 + math.random() * 0.16)
    end
    if bob > 628.3185 then bob = bob - 628.3185 end
    bob_a = approach(bob_a, moving, dt * 8)
    local running_now = 0
    if spd > 4 and real > 4 and sprint == 1 then running_now = 1 end
    run_a = approach(run_a, running_now, dt * (17 - 8 * running_now))

    local want = ads_key
    if reload_t > 0.12 or run_a > 0.5 then want = 0 end
    -- up in 0.19 s, down in 0.15 s, starting and ending softly
    if want == 1 then
        ads_t = math.min(1, ads_t + dt / 0.19)
    else
        ads_t = math.max(0, ads_t - dt / 0.15)
    end
    ads = ads_t * ads_t * (3 - 2 * ads_t)

    -- the gun lags behind the view by its turning speed (rad/s), tilts into a sidestep and floats in a fall
    local per = 0.0183 / math.max(dt, 0.001)
    springs(dt, clamp(dyaw * k * per, -0.05, 0.05), clamp(dpitch * k * per, -0.05, 0.05))
    lean = approach(lean, clamp((mvx * cy - mvz * sy) / 3.3, -1, 1), dt * 8)
    local float_ = clamp(fall_v, -4, 5) * 0.0042

    -- viewmodel: hip pose blended to the measured iron-sight pose, then bob, sway, recoil, sprint
    local h = 1 - ads
    local loose = h * 0.9 + 0.10
    local s1 = math.sin(bob)
    local s2 = math.cos(bob * 2)
    local breathe = math.sin(time_now * 1.7) + 0.35 * math.sin(time_now * 0.73 + 1)
    -- the gun is lowest when a boot comes down
    local vx_ = -0.12205 * ads + s1 * 0.011 * bob_a * loose - sway_x * 0.45 * loose - run_a * 0.05 - lean * 0.006 * h
    local vy_ = 0.14275 * ads - s2 * 0.007 * bob_a * loose + sway_y * 0.35 * loose + breathe * 0.0030 * h + gun_y * (0.35 + 0.65 * h) + float_ * h - run_a * 0.075
    local vz_ = -0.10 * ads + gun_z * (0.6 + 0.4 * h)
    local vp = -0.00168 * ads + breathe * 0.0036 * h - gun_p + sway_y * 0.7 * loose - run_a * 0.16
    local vw = 0.00166 * ads + sway_x * 0.8 * loose - run_a * 0.42
    local vr = -0.17463 * ads + sway_x * 1.6 * loose + s1 * 0.012 * bob_a * loose + gun_r * (0.25 + 0.75 * h) + run_a * 0.26 - lean * 0.040 * h
    fps.set_viewmodel(vx_, vy_, vz_, vp, vw, vr)
    fps.set_zoom(1 + ads * 0.38)
    -- aiming: focus follows whatever the sights rest on, hands and rear sight go soft
    if ads > 0.02 then
        local fx_, fy_, fz_ = fps.get_forward()
        local e, hx, hy, hz, nx, ny, nz = phys.ray(x, y, z, fx_, fy_, fz_)
        local d = 20
        if e >= 0 then d = math.max(1.5, (hx - x) * fx_ + (hy - y) * fy_ + (hz - z) * fz_) end
        focus = approach(focus, 1 / d, dt * 9)
    end
    fps.set_dof(1 / focus, ads * ads)
    fps.set_clip(0)
    if mag == 0 and reload_t <= 0 then fps.set_clip(8) end

    last_yaw = yaw
    last_pitch = pitch
    -- a blast shakes the view about the aim and leaves it where it was
    shk_x = 0
    shk_y = 0
    if shake > 0.01 then
        shake = shake * fade(dt * 6)
        shk_x = (math.sin(time_now * 71) + 0.5 * math.sin(time_now * 39)) * 0.010 * shake
        shk_y = (math.sin(time_now * 83 + 1) + 0.5 * math.sin(time_now * 47 + 2)) * 0.010 * shake
    end
    fps.set_look(yaw + shk_x, pitch + shk_y)

    -- where a bullet may go (rad), and the crosshair that says so (468 px per rad at 720p)
    bloom = bloom * fade(dt * 5.5)
    spread = (0.0075 + math.sqrt(mvx * mvx + mvz * mvz) * 0.0026 + (1 - g) * 0.018 + bloom) * (1 - ads) + 0.0010 + bloom * 0.12
    if crouch == 1 then spread = spread * 0.72 end
    local gap = 1.5 + spread * 468
    hud.crosshair((1 - ads) * (1 - run_a) * 0.92, gap)
end

function update_weapon(dt)
    fire_cd = math.max(0, fire_cd - dt)
    if want_shot > 0 then
        want_shot = want_shot - dt
        if want_shot > 0 then fire() end
    end
    if reload_t > 0 then
        reload_t = reload_t - dt
        local p = 1 - reload_t / reload_len
        hud.set_reload(clamp(p, 0.001, 1))
        local t = reload_len - reload_t
        -- the rounds count once the magazine is seated, in an empty gun once the slide has gone home
        if t > 1.37 + 0.45 * rel_empty and reload_done == 0 then
            reload_done = 1
            local need = math.min(15 - mag, reserve)
            mag = mag + need
            reserve = reserve - need
        end
        -- hands: magazine out, magazine in, slide racked (seconds into the clip at which the parts move)
        if rel_stage == 0 and t > 0.45 then
            rel_stage = 1
            audio.play(5, 0.55, 0.50, 1.0)
        elseif rel_stage == 1 and t > 1.31 then
            rel_stage = 2
            audio.play(12, 0.66, 0.60, 1.0)
        elseif rel_stage == 2 and t > 1.77 and rel_empty == 1 then
            rel_stage = 3
            audio.play(6, 0.62, 0.72, 1.0)
        end
        if reload_t <= 0 then
            reload_t = 0
            hud.set_reload(0)
        end
    elseif mag == 0 and reserve > 0 and fire_cd <= 0 and fps.get_action() <= 0 then
        start_reload()
    end
    -- fresh magazines wait behind the firing line
    if reserve == 0 then
        local x, y, z = fps.get_pos()
        if z < 3.9 then reserve = 60 end
    end
end

------------------------------------------------------------------------------------------------ mechanisms
-- pendulum pose about pivot (bx, by + len, bz): aa = swing in z, ab = swing in x
function hang(e, len, twist)
    local a = aa[e] * 0.5
    local b = ab[e] * 0.5
    local d = 0
    qx = 0
    qy = 0
    qz = math.sin(b)
    qw = math.cos(b)
    -- positive swing pushes the disc downrange (+z)
    qmul(0 - math.sin(a), 0, 0, math.cos(a))
    if twist ~= 0 then qmul(0, math.sin(twist * 0.5), 0, math.cos(twist * 0.5)) end
    qrot(0, 0 - len, 0, qx, qy, qz, qw)
end

function step_pendulum(e, dt, len, damp, idle)
    local w2 = grav / len
    av[e] = clamp(av[e] - (w2 * math.sin(aa[e]) + damp * av[e]) * dt, -7, 7)
    aw[e] = clamp(aw[e] - (w2 * math.sin(ab[e]) + damp * aw[e]) * dt, -5, 5)
    if idle > 0 then
        -- a small motor keeps the bullseye swinging
        if math.abs(aw[e]) < idle and math.abs(ab[e]) < 0.42 then
            local s = 1
            if aw[e] < 0 then s = -1 end
            aw[e] = aw[e] + s * 0.9 * dt
        end
    end
    aa[e] = clamp(aa[e] + av[e] * dt, -1.25, 1.25)
    ab[e] = clamp(ab[e] + aw[e] * dt, -1.0, 1.0)
end

function update_mechanisms(dt)
    rail_t = rail_t + dt
    -- wheel spins down to a lazy idle
    local idle = 0.7
    if wheel_v < 0 then idle = -0.7 end
    wheel_v = approach(wheel_v, idle, dt * 0.22)
    wheel_a = (wheel_a + wheel_v * dt) % 6.2831853
    local last = -1
    for i = 0, n_mi - 1 do
        local e = mi[i]
        local k = kd[e]
        if k == 16 or k == 15 then
            local len = hp[e]
            if k == 16 then
                step_pendulum(e, dt, len, 0.16, 1.5)
            else
                step_pendulum(e, dt, len, 0.55, 0)
            end
            hang(e, len, ab[e] * 0.9)
            local top = by[e] + len
            local cx = bx[e] + rx
            local cy = top + ry
            local cz = bz[e] + rz
            local gx = qx
            local gy = qy
            local gz = qz
            local gw = qw
            qmul(-0.70710678, 0, 0, 0.70710678)
            ecs.set_pose(e, cx, cy, cz, qx, qy, qz, qw)
            -- the chain is authored just before its disc
            local c = e - 1
            local cl = top - by[c]
            hang(e, cl, 0)
            ecs.set_pose(c, bx[c] + rx, top + ry, bz[c] + rz, qx, qy, qz, qw)
        elseif k == 14 then
            -- rack plate: hinge at the top edge, backboard 13 degrees behind it
            av[e] = av[e] - (1.73 * grav * math.sin(aa[e]) + 0.9 * av[e]) * dt
            aa[e] = aa[e] + av[e] * dt
            if aa[e] > 0.20 then
                aa[e] = 0.20
                if av[e] > 0.6 then
                    local x, y, z = ecs.get_pos(e)
                    cue(24, x, y, z, clamp(av[e] * 0.35, 0.1, 1.3), 1.5, 0.05)
                    sparks(x, y - 0.3, z + 0.03, 0, 0, -1, 3)
                end
                av[e] = 0 - av[e] * 0.72
            end
            aa[e] = math.max(aa[e], -1.9)
            local s = math.sin(aa[e])
            local c = math.cos(aa[e])
            ecs.set_pose(e, bx[e], by[e] + 0.40 - 0.40 * c, bz[e] + 0.40 * s, 0 - math.sin(aa[e] * 0.5), 0, 0, math.cos(aa[e] * 0.5))
        elseif k == 19 then
            -- trolley shuttles with an ease at each end; its target hangs from it
            local sp = 0.55
            local c0 = -0.10
            local am = 1.75
            local ph = -0.64
            if bz[e] > 8 then
                sp = 0.75
                c0 = 1.80
                am = 1.70
                ph = 0
            end
            local x = c0 + am * math.sin(rail_t * sp + ph)
            local acc = 0 - am * sp * sp * math.sin(rail_t * sp + ph)
            ecs.set_pose(e, x, by[e], bz[e], 0, 0, 0, 1)
            aa[e] = x
            ab[e] = acc
            last = e
        elseif k == 18 then
            -- hit: folds back under its hinge, then swings upright again
            local x = aa[last]
            local goal = 0
            if st[e] == 4 then
                tm[e] = tm[e] - dt
                goal = 1.45
                if tm[e] <= 0 then st[e] = 0 end
            end
            av[e] = av[e] + ((goal - ab[e]) * 60 - av[e] * 7) * dt
            ab[e] = clamp(ab[e] + av[e] * dt, -0.5, 1.6)
            local h = by[last] - by[e] - 0.10
            local s = math.sin(ab[e])
            local c = math.cos(ab[e])
            local lean = 0 - ab[last] * 0.10
            qx = 0
            qy = 0
            qz = math.sin(lean)
            qw = math.cos(lean)
            qmul(0 - math.sin(ab[e] * 0.5), 0, 0, math.cos(ab[e] * 0.5))
            ecs.set_pose(e, x + math.sin(lean * 2) * h, by[last] - 0.10 - h * c, bz[e] + h * s, qx, qy, qz, qw)
        elseif k == 21 then
            local a = wheel_a * 0.5
            wheel_x = bx[e]
            wheel_y = by[e]
            wheel_z = bz[e]
            -- face quaternion followed by a spin about the disc axis (local y)
            qx = -0.70710678
            qy = 0
            qz = 0
            qw = 0.70710678
            qmul(0, math.sin(a), 0, math.cos(a))
            ecs.set_pose(e, wheel_x, wheel_y, wheel_z, qx, qy, qz, qw)
        elseif k == 20 then
            local a = wheel_a + aa[e]
            local w = 0
            if av[e] > 0 then
                av[e] = math.max(0, av[e] - dt * 1.6)
                w = math.sin(av[e] * 34) * av[e] * 0.35
            end
            qx = 0 - math.sin(0.78539816 + w * 0.5)
            qy = 0
            qz = 0
            qw = math.cos(0.78539816 + w * 0.5)
            qmul(0, math.sin(a * 0.5), 0, math.cos(a * 0.5))
            ecs.set_pose(e, wheel_x + math.sin(a) * 1.04, wheel_y + math.cos(a) * 1.04, bz[e], qx, qy, qz, qw)
        elseif k == 22 then
            -- silhouette: hinged at the foot, drops backwards with a bounce, then the arm lifts it
            if st[e] == 4 then
                av[e] = av[e] + 11 * math.sin(aa[e] + 0.12) * dt
                aa[e] = aa[e] + av[e] * dt
                if aa[e] > 1.48 then
                    aa[e] = 1.48
                    if av[e] > 0.8 then cue(24, bx[e], by[e], bz[e], clamp(av[e] * 0.35, 0.1, 1.6), 0.95, 0.05) end
                    av[e] = 0 - av[e] * 0.34
                end
                tm[e] = tm[e] - dt
                if tm[e] <= 0 then st[e] = 0 end
            else
                av[e] = 0
                aa[e] = math.max(0, aa[e] - dt * 2.6)
            end
            local s = math.sin(aa[e])
            local c = math.cos(aa[e])
            ecs.set_pose(e, bx[e], by[e] - 0.48 + 0.48 * c, bz[e] + 0.48 * s, math.sin(aa[e] * 0.5), 0, 0, math.cos(aa[e] * 0.5))
        elseif k == 25 then
            local x = (bx[e] + 6.78 + slat_o) % 2.86
            ecs.set_pose(e, x - 6.78, by[e], bz[e], 0, 0, 0, 1)
        end
    end
    slat_o = (slat_o + belt_v * dt) % 2.86
end

------------------------------------------------------------------------------------------------ loose objects
function restore(e)
    ecs.reset_entity(e)
    ecs.zero(e)
    st[e] = 0
    tm[e] = 0
    aa[e] = 0
    ab[e] = 0
    local k = kd[e]
    hp[e] = 0
    if k == 10 then hp[e] = 3 end
    if k == 12 then hp[e] = 2 end
end

function on_belt(e)
    if bx[e] < -3.6 and bz[e] < 10.9 and by[e] > -0.2 then return 1 end
    return 0
end

function update_loose(dt)
    local ex, ey, ez = fps.get_pos()
    feed_t = feed_t - dt
    ex_n = 0
    for i = 0, n_li - 1 do
        local e = li[i]
        local s = st[e]
        local k = kd[e]
        if s == 0 or s == 2 then
            local x, y, z = ecs.get_pos(e)
            local hit, other = phys.impact(e)
            if hit > 0.8 then thump(k, x, y, z, hit) end
            if hit > 2.4 and s == 0 then
                -- collisions break fragile things, wherever the blow came from
                local limit = 99
                if k <= 4 then limit = 3.1 end
                if k == 5 then limit = 2.6 end
                if k == 6 then limit = 2.9 end
                if k == 26 or k == 28 then limit = 3.4 end
                if k == 10 then limit = 7.5 end
                if hit > limit then
                    local u, v, w = ecs.get_vel(e)
                    shatter(e, u * 0.3, 0.2, w * 0.3)
                    if y > -5 then award(25, 2) end
                    s = 1
                elseif hit > 3.0 and k ~= 13 and k ~= 12 then
                    if k == 9 or k == 11 or k == 27 then sparks(x, y - 0.1, z, 0, 1, 0, 3) end
                end
            end
            if s == 0 and k == 7 and hp[e] > 0 then
                -- pressurised can: the jet pushes it around while it lasts
                hp[e] = hp[e] - dt
                if hp[e] <= 0 then hp[e] = -1 end
                local a, b, c, d = ecs.get_quat(e)
                qrot(0, 0.2, -1, a, b, c, d)
                for j = 1, 2 do
                    local p = part(3, x + rx * 0.04, y + ry * 0.04, z + rz * 0.04, 0.6, 0.0035)
                    pvel(p, rx * 2.6 + rnd() * 0.5, ry * 2.6 + 0.8 + rnd() * 0.4, rz * 2.6 + rnd() * 0.5)
                    pcol(p, 0.55, 0.36, 0.20)
                end
                phys.apply_impulse(e, 0 - rx * 0.022, 0.006, 0 - rz * 0.022, 0.01, 0.03, 0)
                if y < -1.10 and math.random() < 0.05 then decal(-1, x, -1.25, z, 0, 1, 0, 5) end
            elseif s == 2 then
                tm[e] = tm[e] - dt
                -- burning jet from the hole until the shell gives way
                for j = 1, 2 do
                    local p = part(6, x + aa[e] * 0.17, y + 0.05, z + ab[e] * 0.17, 0.16 + math.random() * 0.12, 0.035)
                    pvel(p, aa[e] * 3.4 + rnd() * 0.6, 0.7 + rnd() * 0.4, ab[e] * 3.4 + rnd() * 0.6)
                    pcol(p, 1, 0.5, 0.1)
                end
                if tm[e] <= 0 and ex_n < 2 then
                    ex_n = ex_n + 1
                    explode(e)
                    s = 1
                end
            end
            if s == 0 then
                local dx = x - bx[e]
                local dy = y - by[e]
                local dz = z - bz[e]
                if on_belt(e) == 1 then
                    if x > -3.70 and y < -0.30 and x < -2.8 then
                        -- dropped into the catch bin: back to the feed end
                        hide(e, 0)
                        st[e] = 3
                    elseif y < -0.55 then
                        tm[e] = tm[e] + dt
                        if tm[e] > 12 then
                            hide(e, 0)
                            st[e] = 3
                        end
                    end
                elseif dx * dx + dy * dy + dz * dz > 0.16 or hp[e] == -1 then
                    -- knocked over: the range resets it after a while, never under the player's nose
                    tm[e] = tm[e] + dt
                    local qd = (ex - bx[e]) * (ex - bx[e]) + (ez - bz[e]) * (ez - bz[e])
                    if tm[e] > 26 and qd > 0.8 then
                        restore(e)
                    end
                end
                if y < -3 then hide(e, 2) end
            end
        elseif s == 1 then
            tm[e] = tm[e] - dt
            if tm[e] <= 0 then
                if on_belt(e) == 1 then
                    st[e] = 3
                else
                    local qd = (ex - bx[e]) * (ex - bx[e]) + (ez - bz[e]) * (ez - bz[e])
                    if qd > 0.8 then restore(e) end
                end
            end
        elseif s == 3 and feed_t <= 0 then
            restore(e)
            ecs.warp(e, -6.68, by[e] + 0.01, bz[e])
            ecs.set_vel(e, belt_v, 0, 0)
            feed_t = 0.92
        end
    end
    -- spent cases and slugs ring on whatever they land on
    for i = 224, 251 do
        local e = pl[i]
        if e > 0 and tm[e] > 0 then
            local v = phys.impact(e)
            if v > 0.45 then
                local x, y, z = ecs.get_pos(e)
                thump(kd[e], x, y, z, v)
            end
        end
    end
    -- debris fades away once it has had its moment
    for i = 0, 223 do
        local e = pl[i]
        if e > 0 and tm[e] > 0 then
            tm[e] = tm[e] - dt
            local v = phys.impact(e)
            if v > 0.7 then
                local x, y, z = ecs.get_pos(e)
                thump(kd[e], x, y, z, v)
            end
            if tm[e] <= 0 then
                ecs.zero(e)
                ecs.set_body(e, 3, 0)
                ecs.warp(e, bx[e], by[e], bz[e])
            end
        end
    end
end

------------------------------------------------------------------------------------------------ light and air
function lamp(i, x, y, z, r, a, b, c)
    light.set_pos(i, x, y - 1.25, z, r)
    light.set_color(i, a, b, c)
end

-- lamps follow their (possibly knocked over or broken) fixtures
function lamp_at(i, e, r, a, b, c)
    if st[e] == 0 and e > 0 then
        local x, y, z = ecs.get_pos(e)
        light.set_pos(i, x, y + 0.12, z - 0.34, r)
        light.set_color(i, a, b, c)
    else
        light.set_color(i, 0, 0, 0)
    end
end

-- volumetric emitters: strips shine down through the haze (and cast shafts), flames glow all round
function tube(i, x, z, k)
    light.beam(i, x, 2.78, z, 4.6, 0.58 * k, 0.82 * k, 1.20 * k, 0.52, 0.85)
end

function halo(i, x, y, z, reach, k)
    light.beam(i, x, y, z, reach, 2.0 * k, 1.12 * k, 0.42 * k, 0, 0)
end

function halo_at(i, e, k)
    if st[e] == 0 and e > 0 then
        local x, y, z = ecs.get_pos(e)
        halo(i, x, y + 0.1, z, 1.7, k)
    else
        halo(i, 0, 0, 0, 0, 0)
    end
end

function update_lights(dt)
    local f = 1 + 0.035 * math.sin(time_now * 11) * math.sin(time_now * 3.1)
    lamp(1, -4.30, 2.55, 5.60, 5.0, 8.0 * f, 4.8 * f, 2.3 * f)
    lamp(2, 4.30, 2.55, 5.60, 5.0, 8.0 * f, 4.8 * f, 2.3 * f)
    lamp_at(3, lamp_l, 2.7, 4.6, 2.8, 1.1)
    lamp_at(4, lamp_r, 2.2, 2.4, 1.7, 0.9)
    lamp_at(5, lamp_t, 2.5, 4.0, 2.3, 0.75)
    local m = 1
    local n = 1
    local bay = 1
    if moon == 1 then
        bay = 0.7
        m = 0.45
        n = 1.25
    end
    lamp(6, -3.1, 3.80, 5.80, 7.6, 8.4 * m, 8.1 * m, 7.8 * n)
    lamp(7, 3.1, 3.80, 5.80, 7.6, 8.4 * m, 8.1 * m, 7.8 * n)
    lamp(8, -3.1, 3.70, 11.2, 8.8, 7.8 * m, 8.4 * m, 9.2 * n)
    lamp(9, 3.1, 3.70, 11.2, 8.8, 7.8 * m, 8.4 * m, 9.2 * n)
    lamp(10, 0, 3.5, 19.0, 13.0, 9.6 * m, 11.5 * m, 14.0 * n)
    -- soft fill from behind the shooter keeps the faces of the props readable
    lamp(11, 0, 2.3, 2.60, 7.0, 4.0 * m, 3.8 * m, 3.6 * n)
    lamp(12, 0, 3.6, 27.6, 9.0, 3.8 * m, 5.8 * m, 8.4 * n)
    lamp(13, 5.95, 2.95, 10.50, 2.8, 6.0, 3.5, 1.3)
    lamp(14, -7.05, 2.35, 13.5, 3.2, 3.4 * f, 1.9 * f, 0.8 * f)
    lamp(15, 7.05, 2.35, 13.5, 3.2, 3.4 * f, 1.9 * f, 0.8 * f)
    -- bay light over the firing line; slot 0 stays dark, the renderer borrows it for the muzzle flash and for sparks
    lamp(16, 0, 4.20, 1.60, 15.5, 8.8 * bay, 8.2 * bay, 7.2 * bay)
    light.set_color(0, 0, 0, 0)
    if flash_t > 0 then
        flash_t = flash_t - dt
        light.set_pos(17, flash_x, flash_y, flash_z, flash_r)
        local g = 6 + flash_r * 3.2
        light.set_color(17, g, g * 0.62, g * 0.25)
    else
        light.set_color(17, 0, 0, 0)
    end

    -- dusty air: a beam under every strip, a halo round every flame
    for i = 0, 1 do
        local x = i * 6.2 - 3.1
        tube(i, x, 5.7, 0.085 * m)
        tube(i + 2, x, 10.5, 0.095 * m)
        tube(i + 4, x, 16.35, 0.095 * m)
        tube(i + 6, x, 21.6, 0.115 * m)
        tube(i + 8, x, 26.1, 0.14 * m)
        halo(i + 10, i * 8.76 - 4.38, 1.35, 5.50, 1.5, 0.020 * f)
        halo(i + 12, i * 14.1 - 7.05, 1.10, 13.5, 1.8, 0.022 * f)
    end
    halo(14, 5.95, 1.70, 10.50, 1.6, 0.012)
    halo_at(15, lamp_l, 0.010)
    halo_at(16, lamp_r, 0.007)
    halo_at(17, lamp_t, 0.012)
    if flash_t > 0 then
        light.beam(18, flash_x, flash_y, flash_z, flash_r, 0.10 * flash_r, 0.06 * flash_r, 0.03 * flash_r, 0, 0)
    else
        light.beam(18, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    end
    -- and dust drifting through it
    for i = 0, 17 do
        local a = time_now * 0.11 + i * 2.4
        local x = math.sin(a * 0.7 + i) * 3.6
        local y = 1.3 + math.sin(a + i * 1.7) * 1.0
        local z = 3.0 + ((i * 1.37 + time_now * 0.05) % 13)
        local b = 0.10 + 0.08 * math.sin(a * 3)
        fx.add(0, x, y, z, x, y, z, 0.0045, b, b * 0.92, b * 0.8, 1)
    end
end

------------------------------------------------------------------------------------------------ engine callbacks
-- safety net: whoever ends up outside the hall is put back on the firing line
function back_inside()
    local x, y, z = fps.get_pos()
    if x < -7.7 or x > 7.7 or z < -3.3 or z > 30.9 or y > 3.2 or y < -1.4 then
        fps.set_pos(0, 0.4, 0)
        mvx = 0
        mvz = 0
    end
end

function reset_run()
    score = 0
    combo = 0
    combo_t = 0
    run_t = 0
    running = 0
    mag = 15
    reserve = 60
    reload_t = 0
    trigger = 0
    flash_t = 0
    hit_a = 0
    shake = 0
    kick_t = 0
    kick_s = 0
    kick_o = 0
    kyaw_t = 0
    kyaw_s = 0
    kyaw_o = 0
    bloom = 0
    want_shot = 0
    wheel_v = 0.7
    cloth.mend()
    for i = 0, 255 do
        lf[i] = 0
        db[i] = 0
    end
    for i = 0, n_li - 1 do
        local e = li[i]
        restore(e)
        if on_belt(e) == 1 then ecs.set_vel(e, belt_v, 0, 0) end
    end
    for i = 0, n_mi - 1 do
        local e = mi[i]
        st[e] = 0
        tm[e] = 0
        av[e] = 0
        aw[e] = 0
        if kd[e] ~= 20 then aa[e] = 0 end
        ab[e] = 0
        if kd[e] == 16 then ab[e] = -0.38 end
        if kd[e] == 14 and bx[e] > 6.9 then aa[e] = -0.55 end
    end
    for i = 0, 223 do
        local e = pl[i]
        if e > 0 and tm[e] > 0 then tm[e] = 0.001 end
    end
    for i = 98, 251 do
        local e = pl[i]
        if e > 0 and (i < 112 or i >= 224) then hide(e, 0) end
    end
    for i = 0, gr_n - 1 do hide(bl[96 + i], 0) end
    moon = 0
    grav = 9.81
    phys.set_gravity(-9.81)
    for i = 0, 63 do bl[i] = 0 end
    for i = 0, bl_n - 1 do bl[64 + i * 8] = 0 end
    hud.set_score(0, 0)
    hud.set_reload(0)
    back_inside()
end

function on_init()
    phys.set_gravity(-9.81)
    for i = 200, 247 do bl[i] = 0 end
    clack_t = 0
    heat = 0
    audio.mode(1, 1, 1)
    moon = 0
    hud.set_mode(0)
    light.count(18)
    time_now = 0
    n_li = 0
    n_mi = 0
    rail_t = 0
    slat_o = 0
    for i = 0, 17 do
        pc[i] = 0
        pn[i] = 0
    end
    for i = 0, 251 do pl[i] = 0 end
    bl_n = 0
    gr_n = 0
    local discs = 0
    lamp_l = 0
    for e = 0, ecs.count() - 1 do
        local k = math.floor(ecs.get_mask(e) / 1024) % 64
        kd[e] = k
        st[e] = 0
        tm[e] = 0
        hp[e] = 0
        aa[e] = 0
        av[e] = 0
        ab[e] = 0
        aw[e] = 0
        local x, y, z = ecs.get_pos(e)
        bx[e] = x
        by[e] = y
        bz[e] = z
        if k >= 32 then
            local s = k - 32
            pl[s * 14 + pc[s]] = e
            pc[s] = pc[s] + 1
        elseif k == 30 then
            bl[96 + gr_n] = e
            gr_n = gr_n + 1
        elseif k == 29 then
            bl[68 + bl_n * 8] = e
            bl_n = bl_n + 1
        elseif k == 24 then
            phys.set_surface(e, belt_v, 0, 0)
        elseif k == 17 then
            tm[e] = 0
        elseif (k >= 14 and k <= 22) or k == 25 then
            mi[n_mi] = e
            n_mi = n_mi + 1
            if k == 15 or k == 16 then
                -- pendulum length: the chain above ends at the pivot
                local c = e - 1
                local hx, hy, hz = ecs.get_half(c)
                hp[e] = by[c] + hy - y
            elseif k == 20 then
                aa[e] = discs * 1.04719755
                hp[e] = 1 - discs % 2
                discs = discs + 1
            end
        elseif k > 0 then
            li[n_li] = e
            n_li = n_li + 1
            if k == 26 then
                if lamp_l == 0 then
                    lamp_l = e
                else
                    lamp_r = e
                end
            elseif k == 23 then
                lamp_t = e
            end
        end
    end
    reset_run()
    fps.set_pos(0, 0.40, 0)
    fps.set_look(0, 0.0273)
    last_yaw = 0
    last_pitch = 0.0273
    ads = 0
    ads_key = 0
    mvx = 0
    mvz = 0
    fps.play_action(7, 1.6)
end

function on_update(dt)
    dt = math.min(dt, 0.05)
    time_now = time_now + dt
    if running == 1 then run_t = run_t + dt end
    update_player(dt)
    back_inside()
    update_weapon(dt)
    if trigger == 1 and mag == 0 and reload_t <= 0 and fire_cd <= 0 then
        if reserve <= 0 then
            -- dry: the striker clicks, then a fresh set of magazines is handed over (the combo is lost)
            reserve = 60
            audio.play(26, 0.5, 0.55, 1.0)
            combo = 0
            combo_t = 0
            gun_z = gun_z - 0.006
            gun_p = gun_p - 0.010
            hud.set_score(score, combo)
        end
        start_reload()
    end
    update_mechanisms(dt)
    update_loose(dt)
    update_lights(dt)
    step_grenades(dt)
    step_blasts(dt)
    step_bullets(dt)
    step_cloth()
    step_barrel(dt)
    update_sound(dt)
    step_particles(dt)
    draw_decals()
    if combo_t > 0 then
        combo_t = combo_t - dt
        if combo_t <= 0 then
            combo = 0
            hud.set_score(score, combo)
        end
    end
    hit_a = math.max(0, hit_a - dt * 4.5)
    hud.hit(hit_a, hit_k)
    hud.set_stats(run_t, mag, reserve)
end

function on_mouse_btn(btn, down)
    if btn == 272 then
        trigger = down
        if down == 1 then
            want_shot = 0.16
            if run_a > 0.35 then want_shot = 0.28 end
            fire()
        end
    elseif btn == 273 then
        ads_key = down
    end
end

function on_key(key)
    if key == 57 then
        want_jump = 0.12
    elseif key == 19 then
        start_reload()
    elseif key == 47 then
        moon = 1 - moon
        if moon == 1 then
            grav = 1.62
            phys.set_gravity(-1.62)
        else
            grav = 9.81
            phys.set_gravity(-9.81)
        end
        for i = 0, n_li - 1 do
            if st[li[i]] == 0 and moon == 1 then ecs.set_vel(li[i], rnd() * 0.12, 0.85, rnd() * 0.12) end
        end
    elseif key == 34 or key == 20 then
        local x, y, z = fps.get_pos()
        local a, b, c = fps.get_forward()
        if key == 34 then
            throw_grenade(x, y, z, a, b, c)
        else
            blast(x + a * 2.2, y - 0.6, z + c * 2.2, 4.0, 45)
            audio.play(29, 1.0, 1.0, 0.8)
        end
    elseif key == 26 or key == 27 then
        -- [ slower, ] faster, in steps of a tenth
        if key == 26 then
            mouse_k = math.max(0.25, mouse_k / 1.1)
        else
            mouse_k = math.min(4, mouse_k * 1.1)
        end
        audio.play(26, 0.25, 0.25, 0.8 + 0.3 * mouse_k)
    elseif key == 50 then
        music_on = 1 - music_on
    elseif key == 37 then
        sound_on = 1 - sound_on
    elseif key == 45 then
        reset_run()
    end
end
