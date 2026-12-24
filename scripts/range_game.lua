-- range_game.lua — 100% Lua-Driven FPS Player, Weapon & Shooting Range Gameplay for neon-3d!
-- The native AArch64 engine provides ONLY low-level subsystems & APIs (ecs.*, phys.*, fps.*, light.*, hud.*).
-- ALL gameplay behaviors live right here in Lua — edit, run luac_nlua.py, and press F5 to hot-reload live!
--
-- Driven 100% by Lua:
--   * WASD / Shift Sprint / Ctrl Crouch / Space Jump / Arrow Aiming + Idle/Walk/Run animation clips
--   * SIG P320 15-round magazine, fire cooldown, recoil kick, muzzle flash, tactical reload (R / auto-reload)
--   * Ballistic raycast hit detection (phys.raycast) -> +100*combo targets w/ 3.5s respawn, +25 explosive crates
--   * Swaying moving bullseye targets + emerald/gold/cyan dynamic range lights + live HUD PTS/combo
--   * Key V (47): Moon Gravity (-2.8 m/s^2 + super jump!) | Key G (34): Grenade | Key T (20): Kinetic Push | X: Reset

local target_down   = {}  -- per-entity knockdown respawn timer (s)
local target_base_x = {}  -- initial X coordinate for lateral sway
local target_phase  = {}  -- per-target sway phase

-- Tunable gameplay constants (change these & hit F5 live!)
walk_speed    = 3.4
sprint_speed  = 6.4
crouch_speed  = 1.7
jump_vel      = 5.8
moon_jump_vel = 7.6
mag_size      = 15
fire_cooldown = 0.13

-- Live gameplay state
score       = 0
combo       = 0
combo_t     = 0
ammo        = 15
fire_cd     = 0
reloading   = 0
moon_grav   = 0
hit_flash   = 0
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
    range_time = 0
    phys.set_gravity(-9.81)
    hud.set_mode(0)
    hud.set_score(0, 0)

    local n = ecs.count()
    for e = 0, n - 1 do
        target_down[e] = 0
        local x, y, z = ecs.get_pos(e)
        target_base_x[e] = x
        target_phase[e] = e * 1.15
    end
end

function start_reload()
    if reloading == 1 or ammo >= mag_size then
        return
    end
    reloading = 1
    fps.play_action(4, 3.16)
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
    fps.trigger_muzzle(0.065)
    fps.set_recoil(0.024)

    -- Call native Jolt Physics 3D raycast API and handle all gameplay consequences in Lua!
    local eid, hx, hy, hz, is_tgt = phys.raycast(22.0)
    if eid >= 0 then
        local flags = ecs.get_flags(eid)
        if flags > 0 then
            hit_flash = 0.28
            light.spark(hx, hy, hz, 0.11)
            if is_tgt == 1 then
                combo = combo + 1
                combo_t = 4.0
                score = score + 100 * combo
                target_down[eid] = 3.5
                phys.apply_impulse(eid, 0, 3.8, 9.0, 0.12, 0.25, 0.0)
                hud.set_score(score, combo)
            else
                score = score + 25
                phys.explode(hx, hy, hz, 4.2, 18.0)
                hud.set_score(score, combo)
            end
        end
    end

    if ammo <= 0 then
        start_reload()
    end
end

function update_player(dt)
    -- 1) Arrow-key camera look aiming (bits: 12=Left, 13=Right, 14=Up, 15=Down)
    local yaw, pitch = fps.get_look()
    local dyaw = (fps.is_key_down(13) - fps.is_key_down(12)) * 2.1 * dt
    local dpitch = (fps.is_key_down(15) - fps.is_key_down(14)) * 1.5 * dt
    if dyaw ~= 0 or dpitch ~= 0 then
        yaw = yaw + dyaw
        pitch = math.max(-1.10, math.min(1.10, pitch + dpitch))
        fps.set_look(yaw, pitch)
    end

    -- 2) WASD movement + Shift Sprint (bit 10) + Ctrl Crouch (bit 11) + Animation Clip State Machine
    local fwd    = fps.is_key_down(2) - fps.is_key_down(3)  -- W - S
    local strafe = fps.is_key_down(1) - fps.is_key_down(0)  -- D - A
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

        -- Normalize diagonal movement so W+D isn't 1.41x faster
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

    -- 3) Delegate low-level capsule collision + gravity + crouch eye smoothing to engine API
    fps.move_collide(dx, dz, crouch, dt)
end

function on_update(dt, elapsed)
    range_time = range_time + dt

    -- Weapon cooldown & reload completion detection
    if fire_cd > 0 then
        fire_cd = fire_cd - dt
        if fire_cd < 0 then fire_cd = 0 end
    end
    if reloading == 1 and fps.get_action() == 0 then
        reloading = 0
        ammo = mag_size
    end

    -- Drive FPS player movement, sprint/crouch, arrows & clips from Lua!
    update_player(dt)

    -- Combo decay window (4.0s)
    if combo_t > 0 then
        combo_t = combo_t - dt
        if combo_t <= 0 then
            combo = 0
            combo_t = 0
            hud.set_score(score, combo)
        end
    end

    -- Dynamic range lights driven by Lua state
    if hit_flash > 0 then
        hit_flash = hit_flash - dt
        light.set_color(1, 0.8, 6.2, 2.6)
        light.set_color(4, 6.0, 4.2, 1.0)
    elseif moon_grav == 1 then
        local pulse = 2.6 + 1.2 * math.sin(range_time * 3.5)
        light.set_color(1, 0.6, pulse, 5.2)
        light.set_color(4, 1.4, 2.2, 4.8)
    else
        light.set_color(1, 1.2, 2.4, 3.4)
        light.set_color(4, 1.0, 2.0, 1.6)
    end

    -- Update swaying bullseye targets & auto-respawn knocked targets
    local n = ecs.count()
    for e = 0, n - 1 do
        local mask = ecs.get_mask(e)
        local is_tgt = math.floor(mask / 16) % 2
        if is_tgt == 1 then
            local tdown = target_down[e]
            if tdown > 0 then
                tdown = tdown - dt
                if tdown <= 0 then
                    target_down[e] = 0
                    ecs.reset_entity(e)
                else
                    target_down[e] = tdown
                end
            else
                local x, y, z = ecs.get_pos(e)
                if y < -0.25 then
                    target_down[e] = 3.5
                else
                    local sway = math.sin(range_time * 1.6 + target_phase[e]) * 0.34
                    ecs.set_pos(e, target_base_x[e] + sway, y, z)
                    ecs.set_vel(e, 0, 0, 0)
                    ecs.set_angvel(e, 0, 0, 0)
                end
            end
        end
    end
end

function on_mouse_btn(btn, state)
    -- BTN_LEFT (272) pressed -> Lua P320 firing logic!
    if btn == 272 and state == 1 then
        fire_p320()
    end
end

function on_key(keycode)
    if keycode == 57 then
        -- Space: Jump (Lua chooses Earth vs Moon Gravity jump impulse!)
        if fps.is_grounded() == 1 then
            if moon_grav == 1 then
                fps.jump(moon_jump_vel)
            else
                fps.jump(jump_vel)
            end
        end
    elseif keycode == 19 then
        -- R: Tactical P320 Reload
        start_reload()
    elseif keycode == 47 then
        -- V: Toggle Moon Gravity (-2.8 m/s^2 vs Earth -9.81 m/s^2)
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
        -- G: Detonate concussion grenade downrange!
        local px, py, pz = fps.get_pos()
        local yaw, pitch = fps.get_look()
        local bx = px + math.sin(yaw) * 4.8
        local bz = pz + math.cos(yaw) * 4.8
        phys.explode(bx, -0.5, bz, 6.5, 28.0)
        light.spark(bx, 0.2, bz, 0.16)
    elseif keycode == 20 then
        -- T: Close-range kinetic shockwave push right in front of player!
        local px, py, pz = fps.get_pos()
        local yaw, pitch = fps.get_look()
        local bx = px + math.sin(yaw) * 2.2
        local bz = pz + math.cos(yaw) * 2.2
        phys.explode(bx, py - 0.6, bz, 5.5, 22.0)
        light.spark(bx, py - 0.3, bz, 0.09)
    elseif keycode == 45 or keycode == 14 then
        -- X / Backspace: Full range + ECS + score + ammo reset!
        ecs.reset_all()
        on_init()
    end
end
