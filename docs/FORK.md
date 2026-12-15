# Fork

This repository tracks [peteonrails/voxtype](https://github.com/peteonrails/voxtype) `dev` and stays rebased on it. It does not absorb hyprwhspr.

## Already upstream

These are on the upstream commit this fork is based on. This fork does not add a second copy.

| Piece | Where |
|---|---|
| Recording pill (Quickshell, GTK4 layer-shell, wgpu) | `src/osd/` |
| Audio ducking and MPRIS pause | `config/default.toml` `[audio] duck_media`, `pause_media` |
| Whisper initial prompt | `[whisper] initial_prompt`, `src/transcribe/whisper.rs` |
| Streaming and batch recovery | `src/transcribe/streaming.rs`, `src/output/streaming.rs` |
| Hyprland paste | `src/output/hyprland.rs` |
| Terminal vs GUI paste | `src/output/active_window.rs` |
| Spoken punctuation, replacements, filler cleanup, post-process pipe | `src/text/`, `[output.post_process]` |
| Meeting mode | `src/meeting/` |

## Planned

### Per-app output rules

Upstream knows whether the focused window is a terminal. It has no match table. Add `[output.rules]`, keyed by Hyprland class and title. Each rule sets the output mode (`type`, `paste`, or `clipboard`) and whether to `auto_submit`. Lookup stays in `src/output/active_window.rs` (`hyprctl activewindow -j`). Unknown windows keep the global `[output]` mode.

### AMD NPU reporting

`voxtype setup npu` only knows the Intel path. `src/setup/npu.rs` treats any `/dev/accel/accel*` node as an NPU, then requires the `intel_vpu` module and an OpenVINO build. If that module is missing, the command says to install `intel-npu-driver`. An AMD XDNA device uses the same `/dev/accel` node through `amdxdna`, so that hint is wrong there.

The command should name an XDNA accelerator, leave the engine on Vulkan, and not recommend the Intel driver. Voxtype does not call an XDNA runtime until that runtime has a Whisper graph. Until then dictation stays on Vulkan.

## Out of scope

- A second OSD, ducking, or prompt field.
- Cloud engines.
- Qwen3-ASR or Orukeet, unless SenseVoice and Paraformer miss a language.
- Running Whisper on the NPU before a graph exists. Short clips stay on Vulkan.
