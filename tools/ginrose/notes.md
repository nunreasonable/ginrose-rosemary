- DLSS (experimental), in the modes that draw fewer pixels: glass, decals and chat bubbles are no longer cut off or drawn through what is in front of them.
- Game controllers: one press should no longer count twice, and controllers vibrate. The fix for double presses is V3L0C1T13S's, from upstream Rosemary. Only virtual controllers have tested this, so reports from real ones help.
- Closing an audio stream no longer risks a freeze.
- Studio on GNOME: GTK 3 is kept out of the process also where SDL ignored the setting for it, which crashed web windows.
- Memory use is reported the way macOS counts it, a program that waits for another one to exit is told when it does, and a bitmap image answers which color space it has.

DLSS was checked in one game. If something is still cut off or shows through, please open an issue with the name of the game: https://github.com/nunreasonable/ginrose/issues

NVIDIA DLSS belongs to NVIDIA. Ginrose is not affiliated with NVIDIA or endorsed by it.
