@echo off
cd /d "%~dp0"
if "%~1"=="" (
    .\build\neon3d_n1x.exe assets/pistol_fps.obj --fps --tex assets/pistol_range.n3vt --anim assets/pistol.skl --ecs assets/pistol_range.ecs --lua assets/range_game.nlua --fx-ultra --res 1280x720 -j 20
) else (
    .\build\neon3d_n1x.exe %*
)
