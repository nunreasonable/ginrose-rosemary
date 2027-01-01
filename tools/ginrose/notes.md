- Memory no longer climbs by gigabytes in long sessions: each upload to the GPU left about 20 KB behind, and now leaves about 4.
- AMD FSR 3.1 (experimental): upscaling, and a made frame between each two that the game draws. Made to run on any brand of GPU, but only tested on one NVIDIA card.
- Microphone: with PipeWire, parts of a voice could be lost. They are recorded whole now.
- VR screen (experimental, looking for testing feedback): the game on a 3D screen in a headset, through OpenXR. Never tried on a real headset.

FSR and the VR screen are off until turned on, which needs Ginrose 27.2.0.0. If something looks wrong, please open an issue with your GPU and the name of the game: https://github.com/nunreasonable/ginrose/issues

Contains AMD FidelityFX Super Resolution 3.1, copyright Advanced Micro Devices, Inc., under the MIT license (`crates/metal/src/framegen/fsr/LICENSE.txt`). Ginrose is not affiliated with or endorsed by AMD, NVIDIA or Roblox.
