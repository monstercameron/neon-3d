-- range_game.lua — Live Playable Tactical Shooting Range Gameplay Script for neon-3d!
-- Compiled to assets/range_game.nlua and executed natively by neon-3d's pure-zerolang AArch64 Lua VM.
--
-- Features driven 100% by Lua through the ECS, Jolt Physics, FPS, Tiled Lights & HUD APIs:
--   * Dynamic swaying bullseye targets (moving shooting gallery!)
--   * Hit detection + combo scoring (PTS displayed live in top-right HUD!)
--   * Auto-respawning knocked-down targets (pop back up cleanly after 3.5s)
--   * Explosive ammo crate chain reactions (phys.explode shockwave + HDR spark flash!)
--   * Dynamic range status lights pulsing emerald/gold on target hits
--   * Key V (evdev 47): toggle Moon Gravity (-2.8 m/s^2 vs Earth -9.81 m/s^2)!
--   * Key G (evdev 34): launch a kinetic concussion grenade right downrange!
--   * Key X (evdev 45): reset range score, combo & all 40 ECS entities!

local target_down   = {}  -- per-entity knockdown respawn countdown timer (s)
local target_base_x = {}  -- initial X coordinate for lateral sway
local target_phase  = {}  -- per-target oscillation phase offset

score      = 0
combo      = 0
combo_t    = 0
moon_grav  = 0
hit_flash  = 0
range_time = 0

function on_init()
    score = 0
    combo = 0
    combo_t = 0
    moon_grav = 0
    hit_flash = 0
    range_time = 0
    phys.set_gravity(-9.81)
    hud.set_score(0, 0)

    local n = ecs.count()
    for e = 0, n - 1 do
        target_down[e] = 0
        local x, y, z = ecs.get_pos(e)
        target_base_x[e] = x
        target_phase[e] = e * 1.15
    end
end

function on_update(dt, elapsed)
    range_time = range_time + dt

    -- Combo decay window (4.0s to chain next target hit!)
    if combo_t > 0 then
        combo_t = combo_t - dt
        if combo_t <= 0 then
            combo = 0
            combo_t = 0
            hud.set_score(score, combo)
        end
    end

    -- Dynamic range overhead light reaction (pulses emerald/gold on hit, cyan in Moon Gravity!)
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

    -- Update all 40 ECS entities: sway upright bullseye targets & auto-respawn knocked targets!
    local n = ecs.count()
    for e = 0, n - 1 do
        local mask = ecs.get_mask(e)
        -- COMP_TARGET = 16 -> check bit 4 via floor(mask / 16) % 2 == 1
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
                -- Check if target got knocked off its pedestal (y < -0.25)
                local x, y, z = ecs.get_pos(e)
                if y < -0.25 then
                    target_down[e] = 3.5
                else
                    -- Smooth tactical sway on upright targets (zero drift velocity until shot!)
                    local sway = math.sin(range_time * 1.6 + target_phase[e]) * 0.34
                    ecs.set_pos(e, target_base_x[e] + sway, y, z)
                    ecs.set_vel(e, 0, 0, 0)
                    ecs.set_angvel(e, 0, 0, 0)
                end
            end
        end
    end
end

function on_hit(eid, hx, hy, hz, is_target)
    hit_flash = 0.28
    light.spark(hx, hy, hz, 0.11)

    if is_target == 1 then
        -- Bullseye target hit! Increment combo & award points!
        combo = combo + 1
        combo_t = 4.0
        score = score + 100 * combo
        target_down[eid] = 3.5
        -- Extra dramatic vertical pop + spin!
        phys.apply_impulse(eid, 0, 3.8, 9.0, 0.12, 0.25, 0.0)
        hud.set_score(score, combo)
    else
        -- Ammo crate hit! Trigger explosive kinetic shockwave into neighboring crates!
        score = score + 25
        phys.explode(hx, hy, hz, 4.2, 18.0)
        hud.set_score(score, combo)
    end
end

function on_key(keycode)
    -- Key V (evdev 47): Toggle Moon Gravity (-2.8 m/s^2 vs Earth -9.81 m/s^2)!
    if keycode == 47 then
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
        -- Key G (evdev 34): Detonate kinetic shockwave downrange!
        local px, py, pz = fps.get_pos()
        local yaw, pitch = fps.get_look()
        local bx = px + math.sin(yaw) * 4.8
        local bz = pz + math.cos(yaw) * 4.8
        phys.explode(bx, -0.5, bz, 6.5, 28.0)
        light.spark(bx, 0.2, bz, 0.16)
    elseif keycode == 45 or keycode == 14 then
        -- Key X / Backspace: Reset range score & timers alongside ECS reset!
        on_init()
    end
end
