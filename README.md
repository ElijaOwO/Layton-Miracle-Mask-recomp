# Professor Layton and the Miracle Mask – Recomp
A native Windows port of Professor Layton and the Miracle Mask (Nintendo 3DS) made by static recompilation. The game's ARM11 code is translated ahead of time into C and compiled into a regular Windows program. No emulator runs at runtime.


**This repository and its releases contain no game code and no game data. You need your own copy of the game. The launcher turns your dump into the playable port on your PC.**
> This is an unofficial fan project. Not affiliated with or endorsed by LEVEL-5, Nintendo or any other rights holder of Professor Layton.


# Features
- Runs natively on Windows 10/11 with a Direct3D 11 renderer
- Internal resolution 1x–4x, texture filters (none / linear / xBRZ-style)
- Fullscreen, volume and FPS display in an in-game settings menu (right-click or F1; F11 toggles fullscreen)
- Keyboard, mouse as stylus, XInput gamepads
- Saves compatible with the game's own save format

# Requirements
Windows 10 or 11 (64-bit) and a Direct3D 11 capable GPU
A decrypted dump of the game as .3ds / .cci, made from your own cartridge.
About 3.5 GB free disk space during the build, about 1.6 GB afterwards
8 GB RAM or more

# Getting started
Download Layton Miracle Mask Recomp.exe from the Releases page.
Start it. The file is not code-signed, so Windows SmartScreen may warn: click "More info", then "Run anyway".
Click Select dump... and choose your decrypted .3ds file. The launcher checks region, encryption and game.
Click Build. The bundled tools recompile the game on your PC (typically 5–20 minutes, depending on your CPU).

Saves (out\savedata) and settings (out\port.ini) live inside the game folder and are never touched by builds or updates.

Building from source
Requires Python 3.10+ and:
```
pip install pyctr capstone ziglang
```
The C compiler comes with `ziglang`. Then:

```powershell
python tools/builder.py check "<dump>.3ds"
python tools/builder.py build "<dump>.3ds" --game <game folder>
```

The result is `<game folder>\out\port.exe`.

The release exe (launcher plus bundled toolchain) is made with tools/package.py.


# License
GPL-3.0. Third-party licenses are listed in THIRD_PARTY_NOTICES.txt in each release.
