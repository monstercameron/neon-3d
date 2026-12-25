-- range_game_v2.lua — 100% Lua-Driven Realistic Shoothouse Gameplay for neon-3d!
-- Handles:
--   * WASD / Shift Sprint / Ctrl Crouch / Space Jump / Arrow Aiming + P320 Idle/Walk/Run/Fire/Reload
--   * Semantic ECS Shootable Prop Behaviors via ecs.get_mask(eid):
--       bit 4 (16)  = COMP_TARGET:    Knockdown bullseye / AR500 steel popper (+100 * combo, 3.5s respawn!)
--       bit 5 (32)  = COMP_GLASS:     Glass bottles (+50 * combo, high-spin shatter-blast launch + bright glint!)
--       bit 6 (64)  = COMP_EXPLOSIVE: Pressurized red propane canister (+75 * combo, MASSIVE chain explosion!)
--       bit 7 (128) = COMP_JUNK:      Cans, oil drums, clay pots, crates, cones (+25 kinetic knockback!)
--   * Warm realistic overhead HDR range bay lighting + reactive hit/explosion light pulses!
--   * Key V: Moon Gravity | Key G: Concussion Grenade | Key T: Kinetic Push | Key X: Full Range Reset

local target_ids    = {}  -- cached list of COMP_TARGET entity IDs (5 targets vs scanning 103 entities!)
local target_down   = {}  -- per-target knockdown respawn timer (s)
local target_base_x = {}  -- initial X coordinate for lateral sway
local target_phase  = {}  -- per-target sway phase
n_targets = 0

-- Real 16-slot 3D ejected 9mm brass shell casing physics pool (no fake fixed audio timers!)
local case_act = {}
local case_x   = {}
local case_y   = {}
local case_z   = {}
local case_vx  = {}
local case_vy  = {}
local case_vz  = {}
local case_bnc = {}
local case_pit = {}
case_cur = 0
max_cases = 16
floor_y   = -1.25

walk_speed    = 3.4
sprint_speed  = 6.4
crouch_speed  = 1.7
jump_vel      = 5.8
moon_jump_vel = 7.6
mag_size      = 15
fire_cooldown = 0.13

score       = 0
combo       = 0
combo_t     = 0
ammo        = 15
fire_cd     = 0
reloading   = 0
moon_grav   = 0
hit_flash   = 0
expl_flash  = 0
range_time  = 0

function on_init()
    score      = 0
    combo      = 0
    combo_t    = 0
    ammo       = mag_size
    fire_cd    = 0
    reloading  = 0
    moon_grav  = 0
    hit_flash  = 0
    expl_flash = 0
    range_time = 0
    phys.set_gravity(-9.81)
    hud.set_mode(0)
    hud.set_score(0, 0)

    n_targets = 0
    case_cur = 0
    for c = 0, max_cases - 1 do
        case_act[c] = 0
    end
    local n = ecs.count()
    for e = 0, n - 1 do
        local mask = ecs.get_mask(e)
        local is_tgt = math.floor(mask / 16) % 2
        if is_tgt == 1 then
            local idx = n_targets
            target_ids[idx] = e
            target_down[idx] = 0
            local x, y, z = ecs.get_pos(e)
            target_base_x[idx] = x
            target_phase[idx] = e * 1.15
            n_targets = n_targets + 1
        end
    end
end

function start_reload()
    if reloading == 1 or ammo >= mag_size then
        return
    end
    reloading = 1
    fps.play_action(4, 3.16)
end

function spawn_shell_casing()
    local c = case_cur
    case_cur = case_cur + 1
    if case_cur >= max_cases then
        case_cur = 0
    end
    local px, py, pz = fps.get_pos()
    local yaw, pitch = fps.get_look()
    local sy = math.sin(yaw)
    local cy = math.cos(yaw)
    -- Right vector = (cy, 0, -sy); Forward vector = (sy, 0, cy)
    case_x[c] = px + cy * 0.20 + sy * 0.34
    case_y[c] = py - 0.16
    case_z[c] = pz - sy * 0.20 + cy * 0.34

    -- Randomized physical P320 ejection impulse: rightward + upward arc + slight back/forward scatter
    local spd_r = 1.45 + math.random() * 1.40
    local spd_f = -0.55 + math.random() * 0.85
    case_vx[c] = cy * spd_r + sy * spd_f
    case_vy[c] = 1.05 + math.random() * 1.15
    case_vz[c] = -sy * spd_r + cy * spd_f
    case_bnc[c] = 0
    case_pit[c] = 0.90 + math.random() * 0.26
    case_act[c] = 1
end

function update_shell_casings(dt)
    local g = -9.81
    if moon_grav == 1 then
        g = -2.8
    end
    for c = 0, max_cases - 1 do
        if case_act[c] == 1 then
            local vx = case_vx[c]
            local vy = case_vy[c] + g * dt
            local vz = case_vz[c]
            local nx = case_x[c] + vx * dt
            local ny = case_y[c] + vy * dt
            local nz = case_z[c] + vz * dt

            -- Concrete room side walls (x = +/-13.5, z = -9.5..23.0)
            if nx > 13.45 then
                nx = 13.45
                vx = -vx * 0.45
                audio.play_3d(2, nx, ny, nz, 0.14, case_pit[c] * 1.06)
            elseif nx < -13.45 then
                nx = -13.45
                vx = -vx * 0.45
                audio.play_3d(2, nx, ny, nz, 0.14, case_pit[c] * 1.06)
            end
            if nz > 22.95 then
                nz = 22.95
                vz = -vz * 0.45
                audio.play_3d(2, nx, ny, nz, 0.14, case_pit[c] * 1.06)
            elseif nz < -9.45 then
                nz = -9.45
                vz = -vz * 0.45
                audio.play_3d(2, nx, ny, nz, 0.14, case_pit[c] * 1.06)
            end

            -- Concrete floor bounce at y = floor_y (-1.25)
            if ny <= floor_y then
                ny = floor_y
                local imp = math.abs(vy)
                local bnc = case_bnc[c]
                if imp > 0.42 and bnc < 4 then
                    local vol = math.min(0.24, imp * 0.044)
                    local pit = case_pit[c] + bnc * 0.045
                    audio.play_3d(2, nx, ny, nz, vol, pit)
                    local rest = 0.40 + math.random() * 0.16
                    vy = imp * rest
                    -- Random asymmetric tumble deflection on concrete
                    vx = vx * 0.68 + (math.random() - 0.5) * 0.55
                    vz = vz * 0.68 + (math.random() - 0.5) * 0.55
                    case_bnc[c] = bnc + 1
                else
                    case_act[c] = 0
                end
            end

            case_x[c] = nx
            case_y[c] = ny
            case_z[c] = nz
            case_vx[c] = vx
            case_vy[c] = vy
            case_vz[c] = vz
        end
    end
end

function fire_p320()
    if reloading == 1 or fire_cd > 0 then
        return
    end
    if ammo <= 0 then
        start_reload()
        return
    end

    ammo = ammo - 1
    fire_cd = fire_cooldown
    fps.play_action(3, 0.46)
    fps.trigger_muzzle(0.058)
    fps.set_recoil(0.024)
    spawn_shell_casing()

    local eid, hx, hy, hz, is_tgt = phys.raycast(22.0)
    if eid >= 0 then
        local flags = ecs.get_flags(eid)
        if flags > 0 then
            local mask   = ecs.get_mask(eid)
            local is_gls = math.floor(mask / 32) % 2
            local is_exp = math.floor(mask / 64) % 2
            hit_flash = 0.22

            if is_exp == 1 then
                -- RED PROPANE CANISTER: Huge fiery chain-reaction shockwave!
                combo = combo + 1
                combo_t = 4.5
                score = score + 75 * combo
                expl_flash = 0.32
                light.spark(hx, hy + 0.15, hz, 0.22)
                phys.explode(hx, hy, hz, 6.4, 32.0)
                hud.set_score(score, combo)
            elseif is_gls == 1 then
                -- GLASS BOTTLE: Snappy pop + wild tumbling impulse + bright glint spark!
                combo = combo + 1
                combo_t = 4.0
                score = score + 50 * combo
                light.spark(hx, hy, hz, 0.10)
                phys.apply_impulse(eid, (math.sin(range_time * 19.0) * 1.8), 3.6, 5.4, 0.04, 0.11, 0.03)
                hud.set_score(score, combo)
            elseif is_tgt == 1 then
                -- BULLSEYE / AR500 STEEL POPPER: Heavy knockdown + auto-respawn!
                combo = combo + 1
                combo_t = 4.0
                score = score + 100 * combo
                for i = 0, n_targets - 1 do
                    if target_ids[i] == eid then
                        target_down[i] = 3.5
                    end
                end
                light.spark(hx, hy, hz, 0.12)
                phys.apply_impulse(eid, 0, 3.8, 9.5, 0.12, 0.25, 0.0)
                hud.set_score(score, combo)
            else
                -- SHOOTABLE RANGE JUNK (Cans, Oil Drums, Pots, Crates, Cones!)
                score = score + 25
                light.spark(hx, hy, hz, 0.09)
                phys.explode(hx, hy, hz, 2.2, 9.5)
                hud.set_score(score, combo)
            end
        end
    end

    if ammo <= 0 then
        start_reload()
    end
end

function update_player(dt)
    local yaw, pitch = fps.get_look()
    local dyaw = (fps.is_key_down(13) - fps.is_key_down(12)) * 2.1 * dt
    local dpitch = (fps.is_key_down(15) - fps.is_key_down(14)) * 1.5 * dt
    if dyaw ~= 0 or dpitch ~= 0 then
        yaw = yaw + dyaw
        pitch = math.max(-1.10, math.min(1.10, pitch + dpitch))
        fps.set_look(yaw, pitch)
    end

    local fwd    = fps.is_key_down(2) - fps.is_key_down(3)
    local strafe = fps.is_key_down(1) - fps.is_key_down(0)
    local sprint = fps.is_key_down(10)
    local crouch = fps.is_key_down(11)

    local dx = 0
    local dz = 0
    if fwd ~= 0 or strafe ~= 0 then
        local spd = walk_speed
        local clip = 1
        if crouch == 1 then
            spd = crouch_speed
            clip = 1
        elseif sprint == 1 then
            spd = sprint_speed
            clip = 2
        end
        fps.set_clip(clip)

        if fwd ~= 0 and strafe ~= 0 then
            spd = spd * 0.70710678
        end
        local step = spd * dt
        local sy = math.sin(yaw)
        local cy = math.cos(yaw)
        dx = (fwd * sy + strafe * cy) * step
        dz = (fwd * cy - strafe * sy) * step
    else
        fps.set_clip(0)
    end

    fps.move_collide(dx, dz, crouch, dt)
end

function on_update(dt, elapsed)
    range_time = range_time + dt

    if fire_cd > 0 then
        fire_cd = fire_cd - dt
        if fire_cd < 0 then fire_cd = 0 end
    end
    if reloading == 1 and fps.get_action() == 0 then
        reloading = 0
        ammo = mag_size
    end

    update_player(dt)
    update_shell_casings(dt)

    if combo_t > 0 then
        combo_t = combo_t - dt
        if combo_t <= 0 then
            combo = 0
            combo_t = 0
            hud.set_score(score, combo)
        end
    end

    -- Realistic warm industrial overhead HDR bay lighting + reactive hit/explosion flare!
    if expl_flash > 0 then
        expl_flash = expl_flash - dt
        light.set_color(1, 14.5, 6.8, 1.6)
        light.set_color(4, 12.0, 5.4, 1.2)
    elseif hit_flash > 0 then
        hit_flash = hit_flash - dt
        light.set_color(1, 8.2, 7.6, 6.4)
        light.set_color(4, 8.4, 7.4, 6.0)
    elseif moon_grav == 1 then
        local pulse = 4.6 + 1.4 * math.sin(range_time * 3.5)
        light.set_color(1, 1.6, pulse, 8.2)
        light.set_color(4, 2.2, 3.8, 7.6)
    else
        -- Clean realistic warm-neutral tungsten/LED indoor range overhead fixtures!
        light.set_color(1, 7.2, 6.8, 6.2)
        light.set_color(4, 7.0, 6.6, 6.0)
    end

    -- Update ONLY cached bullseye targets (5 iterations vs 103!) & auto-respawn knocked targets
    for i = 0, n_targets - 1 do
        local e = target_ids[i]
        local tdown = target_down[i]
        if tdown > 0 then
            tdown = tdown - dt
            if tdown <= 0 then
                target_down[i] = 0
                ecs.reset_entity(e)
            else
                target_down[i] = tdown
            end
        else
            local x, y, z = ecs.get_pos(e)
            if y < -0.58 then
                target_down[i] = 3.5
            else
                local sway = math.sin(range_time * 1.45 + target_phase[i]) * 0.28
                ecs.set_pos(e, target_base_x[i] + sway, y, z)
                ecs.set_vel(e, 0, 0, 0)
                ecs.set_angvel(e, 0, 0, 0)
            end
        end
    end
end

function on_mouse_btn(btn, state)
    if btn == 272 and state == 1 then
        fire_p320()
    end
end

function on_key(keycode)
    if keycode == 57 then
        if fps.is_grounded() == 1 then
            if moon_grav == 1 then
                fps.jump(moon_jump_vel)
            else
                fps.jump(jump_vel)
            end
        end
    elseif keycode == 19 then
        start_reload()
    elseif keycode == 47 then
        if moon_grav == 0 then
            moon_grav = 1
            phys.set_gravity(-2.8)
            hud.set_mode(1)
        else
            moon_grav = 0
            phys.set_gravity(-9.81)
            hud.set_mode(0)
        end
    elseif keycode == 34 then
        local px, py, pz = fps.get_pos()
        local yaw, pitch = fps.get_look()
        local bx = px + math.sin(yaw) * 4.8
        local bz = pz + math.cos(yaw) * 4.8
        phys.explode(bx, -0.5, bz, 6.5, 28.0)
        light.spark(bx, 0.2, bz, 0.18)
        expl_flash = 0.25
    elseif keycode == 20 then
        local px, py, pz = fps.get_pos()
        local yaw, pitch = fps.get_look()
        local bx = px + math.sin(yaw) * 2.2
        local bz = pz + math.cos(yaw) * 2.2
        phys.explode(bx, py - 0.6, bz, 5.5, 22.0)
        light.spark(bx, py - 0.3, bz, 0.10)
    elseif keycode == 45 or keycode == 14 then
        ecs.reset_all()
        on_init()
    end
end
