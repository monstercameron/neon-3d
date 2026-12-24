@echo off
cd /d "%~dp0"
if "%~1"=="" (
    .\build\neon3d_win64.exe assets/pistol_fps.obj --fps --tex assets/pistol_albedo.ppm --orm assets/pistol_orm.ppm --normal assets/pistol_normal.ppm --anim assets/pistol.skl --ecs assets/pistol_range.ecs --lua assets/range_game.nlua --fx-ultra --res 1280x720 -j 12
) else (
    .\build\neon3d_win64.exe %*
)
