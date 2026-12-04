<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="dev_production-wordmark-light.png">
    <img alt="dev_production" src="dev_production-wordmark.png" width="480">
  </picture>
</p>

<p align="center">The build of <a href="https://github.com/microlift/rosemary">Rosemary</a> that <a href="https://github.com/nunreasonable/ginrose">Ginrose</a> and Ginrose Studio ship.</p>

> [!NOTE]
> This is a branch of a fork, not Rosemary's own repository. For Rosemary
> itself, its documentation and its releases, see
> [microlift/rosemary](https://github.com/microlift/rosemary). Rosemary's
> README is in this branch too, as [README.md](../README.md).

`dev_production` is upstream `main` plus Ginrose's pull requests that are not
merged yet, and the overlay Ginrose uses to show where a Roblox server is. It
moves forward by merging upstream `main`, and only after the result has been
played in Roblox and used in Roblox Studio.

## What it adds to upstream

- [#165](https://github.com/microlift/rosemary/pull/165): the mouse cursor stays in sync after switching windows.
- [#223](https://github.com/microlift/rosemary/pull/223), [#224](https://github.com/microlift/rosemary/pull/224), [#227](https://github.com/microlift/rosemary/pull/227): video in experiences, with H.264 and AAC decoded through FFmpeg 8.
- [#225](https://github.com/microlift/rosemary/pull/225): drag and drop between an app's own windows.
- [#226](https://github.com/microlift/rosemary/pull/226): an idle app stops polling its run loop every 2 ms.
- [#299](https://github.com/microlift/rosemary/pull/299): dialogs float on tiling compositors such as Hyprland, and stay floating after their owner hides.
- [#307](https://github.com/microlift/rosemary/pull/307): Roblox Studio no longer crashes when its Properties panel is scrolled.
- Less work for each frame in games that run at thousands of frames per second, from [QuadraHQ/rosemary-fork](https://github.com/QuadraHQ/rosemary-fork) by aubree. `ROSEMARY_ULOCK_SPINS` sets how long a waiting thread spins before it sleeps; Ginrose recommends `10000`.
- `ROSEMARY_METAL_RECORD_THREAD`: Metal encoders recorded on a thread of their own. Experimental, and slower in most games.
- `ROSEMARY_OVERLAY_IMAGE` and `ROSEMARY_OVERLAY_POSITION`: a picture drawn over the game, which Ginrose uses for the server-location notice. See [docs/usage.md](../docs/usage.md).

Each Ginrose release is built from a tag of this branch, `ginrose-<version>`.

## Install

The latest build is the [dev-production pre-release](https://github.com/nunreasonable/rosemary/releases/tag/dev-production),
for x86_64 Linux. It replaces the Rosemary of a native Ginrose install; the
Flatpaks run the Rosemary they come with. In the folder you downloaded
`rosemary-ginrose-x86_64` and `SHA256SUMS` to:

```sh
sha256sum -c --ignore-missing SHA256SUMS
ginrose rosemary rosemary-ginrose-x86_64          # Ginrose
ginrose-studio rosemary rosemary-ginrose-x86_64   # Ginrose Studio
```

To go back, run `ginrose setup` and choose Download Ginrose's Rosemary.

## Build

As for upstream: Rust 1.99 or newer, and on Debian-based systems
`build-essential pkg-config libcurl4-openssl-dev zlib1g-dev libsdl3-dev libglu1-mesa libxkbcommon-dev`.

```sh
git clone -b dev_production https://github.com/nunreasonable/rosemary.git
cd rosemary
cargo build --release --bin rosemary
```

The binary is `target/release/rosemary`.

## License

GPL-3.0, as upstream.
