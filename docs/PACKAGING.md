# Packaging & Native Installers

Loki is a CLI + docs distribution: the release binary (`loki` / `loki.exe`) plus `README.md`,
`LICENSE` and this document. No GUI is required for any package. This directory layout and the
release workflow provide the **scaffolding** for native installers on Windows, Linux and macOS:

| Path | Purpose |
|---|---|
| `packaging/windows/build-windows.ps1` | Builds the portable ZIP (+ `.sha256`), smoke-tests it, and optionally drives WiX/NSIS |
| `packaging/windows/loki.wxs` | WiX Toolset v4+ MSI definition (per-machine, PATH, Start menu shortcut, ARP metadata) |
| `packaging/windows/loki.nsi` | NSIS 3.x installer script (per-machine, PATH update/removal, uninstaller, ARP metadata) |
| `packaging/linux/build-linux.sh` | Builds `.tar.gz` (always) plus `.deb` (when `dpkg-deb` exists) and `.rpm` (when `rpmbuild` exists) |
| `packaging/linux/deb-control` | Debian control template rendered by `build-linux.sh` |
| `packaging/linux/loki.spec` | RPM spec file used by `rpmbuild -bb` |
| `packaging/macos/build-macos.sh` | Builds a component `.pkg` (`pkgbuild`) and a `.dmg` (`hdiutil`); signing/notarization hooks via env vars |
| `.github/workflows/release.yml` | CI matrix (Windows, Linux, macOS arm64 + x86_64) that builds the release binary and runs the packaging scripts, uploading artifacts |

> **Verification status is deliberately separated from intent below.** Only the Windows portable
> ZIP and local syntax/static checks have actually been executed here; MSI, NSIS, `.deb`, `.rpm`,
> `.pkg`, `.dmg` and the CI workflow have **not** been built or run yet. See
> [Honest verification status](#honest-verification-status).

## Artifact matrix

| OS | Artifact | Naming | Built by | Tooling required | CI runner | Default install location |
|---|---|---|---|---|---|---|
| Windows | Portable ZIP | `dist/loki-<version>-<triple>.zip` + `.zip.sha256` | `packaging/windows/build-windows.ps1` | PowerShell 5.1+ | `windows-latest` (MSVC triple) | Extract anywhere; run `loki.exe` |
| Windows | MSI (optional) | `dist/loki-<version>-x64.msi` + `.sha256` | `build-windows.ps1` when `wix` is found (pass `-Msi` to request explicitly) → `loki.wxs` | WiX Toolset v4+ (`wix` CLI) | `windows-latest` (best effort) | `C:\Program Files\Loki\` |
| Windows | NSIS installer (optional) | `dist/loki-<version>-x64-setup.exe` + `.sha256` | `build-windows.ps1` when `makensis` is found (pass `-Nsis` to request explicitly) → `loki.nsi` | NSIS 3.x (`makensis`) | `windows-latest` (best effort) | `C:\Program Files\Loki\` (changeable) |
| Linux | Portable tarball | `dist/loki-<version>-linux-<arch>.tar.gz` + `.sha256` | `packaging/linux/build-linux.sh` | bash, tar, sha256sum/shasum | `ubuntu-latest` | Extract anywhere; `loki` on `PATH` if placed in one |
| Linux | `.deb` (optional tool) | `dist/loki_<version>_<arch>.deb` + `.sha256` | `build-linux.sh` | `dpkg-deb` | `ubuntu-latest` (preinstalled) | `/usr/bin/loki` |
| Linux | `.rpm` (optional tool) | `dist/loki-<version>-<release>.<arch>.rpm` + `.sha256` | `build-linux.sh` → `loki.spec` | `rpmbuild` | `ubuntu-latest` (`apt-get install rpm`, best effort) | `/usr/bin/loki` |
| Linux | AppImage (optional) | — | **Not implemented** (deferred) | — | — | — |
| macOS | Component `.pkg` | `dist/loki-<version>-macos-<arch>.pkg` + `.sha256` | `packaging/macos/build-macos.sh` | `pkgbuild`, `pkgutil` (Xcode CLT) | `macos-14` (arm64), `macos-15-intel` (x86_64) | `/usr/local/bin/loki`, docs under `/usr/local/share/doc/loki/` |
| macOS | `.dmg` | `dist/loki-<version>-macos-<arch>.dmg` + `.sha256` | `build-macos.sh` (skip with `--skip-dmg`) | `hdiutil` (macOS) | same | Open the DMG, run the `.pkg` inside |
| macOS | Homebrew formula (optional) | — | **Not implemented** (deferred) | — | — | — |

Notes:

- `<version>` defaults to `[workspace.package] version` in `Cargo.toml` (`0.1.0` today) and a
  leading `v` is stripped from explicit overrides/tags.
- Windows `<triple>` comes from `rustc -vV` (`x86_64-pc-windows-gnu` on the local GNU toolchain,
  `x86_64-pc-windows-msvc` on the GitHub `windows-latest` runner). Override with `-TargetTriple`
  or `LOKI_TARGET_TRIPLE`.
- Linux/macOS `<arch>`: `amd64`/`arm64` for Linux, `arm64`/`x86_64` for macOS.
- Every built artifact gets a `sha256sum`-compatible `<artifact>.sha256` file next to it
  (`<hex>  <filename>`, LF line ending, UTF-8 without BOM).
- The optional Windows installer definitions target **64-bit x64 Windows only**; the ZIP works
  for any Windows target triple that produces a `loki.exe`.
- No GUI, MSI UI, winget manifest, Inno Setup script, AppImage or Homebrew formula is included.

## Prerequisites

Common:

- Rust 1.89+ and Cargo (`cargo build --release -p loki-cli --locked`). Workspace MSRV and
  metadata live in `Cargo.toml` (`[workspace.package]`: version `0.1.0`, `rust-version = "1.89"`
  because x86_64 AVX-512 target features/intrinsics were stabilized in Rust 1.89, license
  `Apache-2.0`, repository `https://github.com/loki-infer/loki`). Packaging/CI uses stable Rust;
  an MSRV check with Rust 1.89 is recommended when changing dependencies or SIMD code.
- Git Bash is **not** required on Windows for `build-windows.ps1` (the CI workflow uses
  `shell: bash` for its small version-resolution step, which GitHub's `windows-latest` image
  provides).

Windows:

- Windows PowerShell 5.1+ or PowerShell 7+ (the script was run with Windows PowerShell 5.1).
- Portable ZIP: no extra tools.
- MSI: WiX Toolset **v4 or newer** — the `wix` CLI (install with `dotnet tool install -g wix`;
  it lands in `%USERPROFILE%\.dotnet\tools\wix.exe`, which `build-windows.ps1` also checks).
  WiX v3 `candle`/`light` uses the older v3 schema and cannot compile `loki.wxs` as-is.
- NSIS: NSIS 3.x (`makensis`; e.g. `choco install nsis -y` or nsis.sourceforge.io). The script
  compiles the optional third-party **EnVar** plugin if it is present in
  `${NSISDIR}\Plugins\x86-unicode\EnVar.dll` (not bundled with stock NSIS) and otherwise falls back
  to the built-in `nsExec` + Windows PowerShell for machine `PATH` updates.

Linux:

- bash, coreutils (`install`, `sha256sum`), `tar`, `awk`, `sed`, `find`.
- `.deb`: `dpkg-deb` (package `dpkg` on Debian/Ubuntu; `dpkg-dev` also provides `dpkg-deb`).
- `.rpm`: `rpmbuild` (package `rpm-build` on Fedora/RHEL; package `rpm` on Debian/Ubuntu).
- AppImage: not implemented (see below).

macOS:

- A macOS host (the script refuses to run elsewhere) with Xcode Command Line Tools
  (`xcode-select --install`), which provide `pkgbuild`, `pkgutil`, `hdiutil`, `codesign`, `shasum`
  and `xcrun` (for notarization). `productbuild` is not required for the component `.pkg`.

## Building locally

Run all commands from the repository root. Outputs go to `dist/` (git-ignored). Windows staging
lives under `target/package-staging/windows/` (also git-ignored via `/target`).

### Windows

```powershell
# Portable ZIP + SHA256 with smoke test (uses target\release\loki.exe, builds it if missing)
powershell -NoProfile -ExecutionPolicy Bypass -File packaging\windows\build-windows.ps1

# Explicit binary, MSI + NSIS when tools are installed
powershell -NoProfile -ExecutionPolicy Bypass -File packaging\windows\build-windows.ps1 `
  -BinaryPath target\release\loki.exe -Msi -Nsis

# Fail instead of skipping when a requested packager is missing (useful for release CI)
powershell -NoProfile -ExecutionPolicy Bypass -File packaging\windows\build-windows.ps1 -Msi -Nsis -Strict
```

Parameters:

| Parameter | Meaning |
|---|---|
| `-Version <ver>` | Artifact version label; defaults to `$env:LOKI_BUILD_VERSION` (leading `v` stripped), then `Cargo.toml` |
| `-BinaryPath <path>` | Existing release `loki.exe`; defaults to `target\release\loki.exe`, built via `cargo build --release -p loki-cli` if missing |
| `-OutputDir <dir>` | Artifact directory (default `<repo>\dist`) |
| `-TargetTriple <triple>` | ZIP name triple (default `$env:LOKI_TARGET_TRIPLE`, then `rustc -vV` host, then `PROCESSOR_ARCHITECTURE`) |
| `-Msi` | Explicitly request the WiX MSI (`loki-<version>-x64.msi`, built with the `wix` CLI, WiX v4+). The MSI is built whenever `wix` is found, with or without this switch; when WiX is unavailable the clear skip line becomes a warning (and an error with `-Strict`) |
| `-Nsis` | Explicitly request the NSIS installer (`loki-<version>-x64-setup.exe`, built with `makensis`). Built whenever `makensis` is found; when NSIS is unavailable the clear skip line becomes a warning (and an error with `-Strict`) |
| `-Strict` | Turn missing MSI/NSIS packagers into errors (useful in release CI when the tools are expected) |
| `-Build` | Force `cargo build --release -p loki-cli` even if `target\release\loki.exe` exists |

What the script does, in order:

1. Parses `[workspace.package]` from `Cargo.toml` for version, license and repository URL.
2. Resolves the binary and the target triple (`rustc -vV` host).
3. Stages `loki.exe`, `README.md`, `LICENSE` and `docs\PACKAGING.md` under
   `target\package-staging\windows\loki-<version>-<triple>\`.
4. Writes `dist\loki-<version>-<triple>.zip` with **forward-slash** entry names under a single
   top-level folder `loki-<version>-<triple>/` (built explicitly with `ZipArchive`, independent of
   `Compress-Archive` separator quirks).
5. Verifies the archive by listing entries (expected set present, no backslashes), extracting it
   to a temp directory, and running the extracted `loki.exe --version` and `loki.exe --help`
   (checks exit code, version string, `Usage:` line). The temp directory is removed afterwards.
6. Writes and re-verifies `loki-<version>-<triple>.zip.sha256`.
7. MSI: when the `wix` CLI (WiX v4+) is found, runs
   `wix build -arch x64 -d Version=<v> -d StagingDir=<stage> -d ProjectUrl=<url> -d Manufacturer="Loki Contributors" -o dist\loki-<v>-x64.msi packaging\windows\loki.wxs`,
   requires a numeric `Major.Minor[.Build]` version, checks the output exists and writes its
   `.sha256`. When `wix` is absent, prints `[skip] MSI skipped: ...` (a `WARNING:` when `-Msi`
   was passed; an error with `-Strict`).
8. NSIS: when `makensis` (NSIS 3.x) is found, runs
   `makensis /V2 /DVERSION=<v> /DVERSION4=<x.x.x.x> /DSTAGING_DIR=<stage> /DOUTFILE=<exe path> /DPROJECT_URL=<url> /DMANUFACTURER="Loki Contributors" /DESTIMATED_SIZE_KB=<kb> packaging\windows\loki.nsi`,
   checks the output exists and writes its `.sha256`. When `makensis` is absent, prints
   `[skip] NSIS installer skipped: ...` (a `WARNING:` when `-Nsis` was passed; an error with
   `-Strict`).
9. Any real build, tool or verification failure exits with code 1.

### Linux

```bash
# Uses target/release/loki (builds it with cargo if missing); always makes .tar.gz,
# plus .deb when dpkg-deb exists and .rpm when rpmbuild exists
bash packaging/linux/build-linux.sh

# Explicit arch/binary/output and strict optional artifacts
bash packaging/linux/build-linux.sh --arch amd64 --binary target/release/loki --out-dir dist --strict
```

Arguments / environment:

| Argument | Environment | Meaning |
|---|---|---|
| `--version <ver>` | `LOKI_BUILD_VERSION` | Artifact version (leading `v` stripped; default from `Cargo.toml`) |
| `--arch <amd64\|arm64>` | — | Package architecture (default detected from `uname -m`) |
| `--binary <path>` | `CARGO` | Prebuilt `loki` binary; default `target/release/loki`, built with cargo if missing |
| `--out-dir <dir>` | — | Output directory (default `<repo>/dist`) |
| `--release <n>` | `LOKI_RPM_RELEASE` | RPM release number (default `1`) |
| `--maintainer <text>` | `LOKI_MAINTAINER` | `Maintainer:` field for the `.deb` (default `Loki Contributors <loki-infer@users.noreply.github.com>`, a placeholder — replace with the real maintainer contact before publishing) |
| `--strict` | — | Fail instead of skipping `.deb`/`.rpm` when the tool is unavailable |
| `-h`, `--help` | — | Usage |

Behavior:

- Stages the payload under `$WORK/stage` (`usr/bin/loki`, `usr/share/doc/loki/{README.md,LICENSE,PACKAGING.md}`).
- Smoke-runs the staged binary (`--version`) only when target arch matches a Linux host; otherwise
  prints `[skip] smoke test`.
- **tar.gz** (`loki-<version>-linux-<arch>.tar.gz`): top-level folder
  `loki-<version>-linux-<arch>/` with `loki`, `README.md`, `LICENSE`, `docs/PACKAGING.md`.
  Verified with `tar -tzf`.
- **deb**: builds `loki_<version>_<arch>.deb` in a temporary root with `DEBIAN/control` rendered
  from `packaging/linux/deb-control` (`@VERSION@`, `@ARCH@`, `@INSTALLED_SIZE@` in KiB,
  `@MAINTAINER@`) and a generated `/usr/share/doc/loki/copyright`; uses
  `dpkg-deb --root-owner-group --build` when supported (falling back to `dpkg-deb --build`), then
  checks it with `dpkg-deb --info` and `dpkg-deb --contents`. No maintainer scripts are needed
  (no daemon, no conffiles, no ldconfig trigger).
- **rpm**: runs `rpmbuild -bb --quiet --define "_topdir <work>/rpm" --define "loki_version <v>"
  --define "loki_release <r>" --define "loki_staging_dir <stage>" --target <x86_64|aarch64>
  packaging/linux/loki.spec` and copies the resulting `loki-*.rpm` to `dist/`. `loki.spec`
  installs from the staged root, disables the debuginfo subpackage and RPM post-install binary
  rewriting (the binary is already built and stripped by Cargo), and leaves RPM's automatic ELF
  dependency generation enabled.
- **AppImage** is not built; the script prints a note.
- Checksums: `sha256sum` (or `shasum -a 256`) output in `<artifact>.sha256`.

### macOS

```bash
# Builds .pkg + .dmg for the host architecture (arm64 or x86_64); unsigned with a warning
bash packaging/macos/build-macos.sh

# PKG only, explicit arch
bash packaging/macos/build-macos.sh --arch arm64 --skip-dmg
```

Arguments / environment:

| Argument | Environment | Meaning |
|---|---|---|
| `--version <ver>` | `LOKI_BUILD_VERSION` | Artifact version (leading `v` stripped; default from `Cargo.toml`) |
| `--arch <arm64\|x86_64>` | — | Target architecture (default detected from `uname -m`) |
| `--binary <path>` | `CARGO` | Prebuilt `loki` binary; default `target/release/loki`, built with cargo if missing |
| `--out-dir <dir>` | — | Output directory (default `<repo>/dist`) |
| `--skip-dmg` | — | Build only the `.pkg` |
| `-h`, `--help` | — | Usage |

Signing / notarization environment variables (all optional):

| Variable | Used for |
|---|---|
| `MACOS_APP_SIGN_IDENTITY` | `codesign` identity (`Developer ID Application: ...`) for the `loki` binary (`--options runtime --timestamp`) and the `.dmg`. If unset, the binary receives an ad-hoc signature (`codesign --force --sign -`). |
| `MACOS_SIGN_IDENTITY` | `pkgbuild --sign` identity (`Developer ID Installer: ...`) for the `.pkg`. If unset, the `.pkg` is unsigned. |
| `MACOS_NOTARY_PROFILE` | `notarytool` keychain profile (preferred over passing credentials on the command line). |
| `APPLE_ID`, `APPLE_TEAM_ID`, `APPLE_APP_PASSWORD` | Alternative `notarytool` credentials; all three must be set (`APPLE_APP_PASSWORD` is an app-specific password). Partial settings abort with an error. |

Behavior:

- Refuses to run on non-macOS hosts.
- Smoke-runs the binary (`--version`) when the target arch equals the host arch.
- Stages `/usr/local/bin/loki` and `/usr/local/share/doc/loki/{README.md,LICENSE,PACKAGING.md}`,
  signs (or ad-hoc signs) the binary, and builds the component package with
  `pkgbuild --root <stage> --identifier org.loki-infer.loki --version <v> --install-location / --ownership recommended [--sign <identity>]`
  into `dist/loki-<version>-macos-<arch>.pkg`. `pkgutil --check-signature` is run when signed;
  `pkgutil --payload-files` is printed when the OS supports it.
- If notarization is configured (and the `.pkg` is signed), submits the `.pkg` with
  `xcrun notarytool submit --wait`, then `xcrun stapler staple` and `xcrun stapler validate`.
- Unless `--skip-dmg`: creates `dist/loki-<version>-macos-<arch>.dmg` with
  `hdiutil create -volname "Loki <version>" -srcfolder <dmg-root> -ov -format UDZO` containing the
  `.pkg`, `README.md` and `LICENSE`; verifies it with `hdiutil verify`; signs it when
  `MACOS_APP_SIGN_IDENTITY` is set; notarizes + staples it when notarization is configured; writes
  the `.sha256`.
- Notarizing the `.dmg` requires `MACOS_APP_SIGN_IDENTITY` in addition to `MACOS_SIGN_IDENTITY`
  (the script enforces this; pass `--skip-dmg` if you only sign with a Developer ID Installer
  identity).
- `shasum -a 256` output is written to `<artifact>.sha256`.

## CI workflow (`.github/workflows/release.yml`)

- **Triggers:** `push` of tags matching `v*`, and `workflow_dispatch` with an optional `version`
  input (defaults to the tag name without `v`, then to `[workspace.package] version` in
  `Cargo.toml`).
- **Permissions:** `permissions: contents: read` only. No secrets are referenced or hardcoded.
  The workflow uploads build artifacts; it does **not** create a GitHub Release, publish to a
  package registry, or push images.
- **Concurrency:** one run per ref (`release-packaging-${{ github.ref }}`), not cancel-in-progress.
- **Jobs:**
  - `windows` (`windows-latest`, x64): `actions/checkout@v4` → resolve version →
    `dtolnay/rust-toolchain@stable` → `cargo build --release --locked -p loki-cli` → best-effort
    (`continue-on-error: true`) `dotnet tool install --global wix` + `choco install nsis -y` →
    `packaging/windows/build-windows.ps1 -Version <v> -Msi -Nsis` (with `.dotnet\tools` and NSIS
    directories prepended to `PATH` for that step) → `actions/upload-artifact@v4`
    (`loki-windows-<v>`, `dist/*`, `if-no-files-found: error`). If WiX or NSIS could not be
    installed, the script prints a clear skip line and the ZIP is still uploaded. For a
    non-numeric version label (for example `0.2.0-rc1`), the workflow passes only `-Version` and
    builds the portable ZIP, because MSI/NSIS require numeric dotted versions.
  - `linux` (`ubuntu-latest`, x86_64): checkout → resolve version → rust-toolchain →
    best-effort `sudo apt-get update && sudo apt-get install -y --no-install-recommends rpm`
    (`dpkg-deb` is preinstalled) → `cargo build --release --locked -p loki-cli` →
    `bash packaging/linux/build-linux.sh --version <v> --binary target/release/loki --out-dir dist`
    → upload artifact `loki-linux-x86_64-<v>`.
  - `macos` (`fail-fast: false`; matrix `macos-14` = arm64, `macos-15-intel` = x86_64; `macos-13`
    is the legacy Intel label if needed): checkout → resolve version → rust-toolchain →
    `cargo build --release --locked -p loki-cli` → `bash packaging/macos/build-macos.sh --version <v> --binary target/release/loki --out-dir dist`
    → upload artifact `loki-macos-<arch>-<v>`. The step passes repository **variables**
    `MACOS_APP_SIGN_IDENTITY`, `MACOS_SIGN_IDENTITY` and `MACOS_NOTARY_PROFILE` through as env
    vars; when unset (the default) the artifacts are unsigned and the script prints a warning.
    Importing certificates/notarization credentials into the runner keychain is not scaffolded.

Manual run example: `gh workflow run release.yml -f version=0.1.0` (or Actions → "Release
packaging" → Run workflow). Download artifacts from the run summary.

## Install locations, PATH behavior and uninstall

### Windows

| Artifact | Files | PATH | Uninstall |
|---|---|---|---|
| Portable ZIP | Extract to any folder: `loki.exe`, `README.md`, `LICENSE`, `docs\PACKAGING.md` | Not modified; add the folder to `PATH` yourself if you want `loki` on `PATH` | Delete the extracted folder |
| MSI (`loki.wxs`) | `C:\Program Files\Loki\{loki.exe, README.md, LICENSE, docs\PACKAGING.md}`; Start menu shortcut `Loki` | `Environment` element appends `[INSTALLFOLDER]` (`Part="last"`, `Action="set"`, `System="yes"`, `Permanent="no"`) to the **machine** `PATH`; Windows Installer removes the entry on uninstall | Settings → Apps → Loki, or `msiexec /x dist\loki-0.1.0-x64.msi` (or `/x {ProductCode}`) |
| NSIS (`loki.nsi`) | Same layout plus `uninstall.exe`; Start menu shortcut `Loki` | Machine `PATH` (HKLM): `EnVar::AddValue` when the EnVar plugin was present at compile time, otherwise PowerShell `[Environment]::SetEnvironmentVariable('Path', ..., 'Machine')` via `nsExec`; change broadcast with `WM_SETTINGCHANGE`. Removed on uninstall (both paths) | Settings → Apps → Loki, or run `"C:\Program Files\Loki\uninstall.exe"` (silent: `/S`) |

Windows notes:

- The MSI is per-machine (`Scope="perMachine"`), has a major-upgrade rule keyed on
  `UpgradeCode` `7D6A1C39-DB93-499A-96DC-981FFBCAF2B6` (newer version replaces older; downgrades
  rejected with a message), embeds its CAB (`MediaTemplate EmbedCab="yes"`), sets ARP properties
  (`ARPCOMMENTS`, `ARPHELPLINK`, `ARPURLINFOABOUT`, `ARPURLUPDATEINFO`, `ARPNOMODIFY`) and has no
  custom UI. Install/uninstall examples: `msiexec /i loki-0.1.0-x64.msi /qn`, `msiexec /x loki-0.1.0-x64.msi /qn`.
- Both installers write Add/Remove Programs metadata under
  `HKLM\Software\Microsoft\Windows\CurrentVersion\Uninstall\Loki`; the NSIS installer also stores
  `InstallDir` under `HKLM\Software\Loki` and creates `%ProgramData%\Microsoft\Windows\Start Menu\Programs\Loki\Loki.lnk`.
- New `PATH` entries are visible to newly started shells/processes; already-open terminals keep
  their old environment until restarted.
- The NSIS PowerShell fallback rewrites the machine `PATH` through .NET, which may convert the
  value's registry type from `REG_EXPAND_SZ` to `REG_SZ` with variables already expanded; it
  avoids the 1024-character `ReadRegStr`/`WriteRegExpandStr` limit and never drops existing entries.
  The EnVar path preserves the registry type. Neither path has been executed in this environment.

### Linux

| Artifact | Files | PATH | Uninstall |
|---|---|---|---|
| tar.gz | `loki-<version>-linux-<arch>/{loki, README.md, LICENSE, docs/PACKAGING.md}` | Not modified; move `loki` into a directory on `PATH` if desired | Remove the extracted directory |
| `.deb` | `/usr/bin/loki`, `/usr/share/doc/loki/{README.md, LICENSE, PACKAGING.md, copyright}` | `/usr/bin` is on `PATH` | `sudo apt remove loki` (or `sudo dpkg -r loki`) |
| `.rpm` | `/usr/bin/loki`, `/usr/share/doc/loki/{README.md, LICENSE, PACKAGING.md}` (`%{_docdir}` on the build distro) | `/usr/bin` is on `PATH` | `sudo dnf remove loki` / `sudo rpm -e loki` |

Linux notes:

- `deb-control` declares `Architecture: @ARCH@` (`amd64`/`arm64`), `Section: misc`,
  `Installed-Size` in KiB, `Depends: libc6, libgcc-s1`, `Recommends: libvulkan1, ca-certificates`,
  `Homepage`, and a multi-line description.
- The binary dynamically links the glibc/libgcc of the machine that built it; building on an older
  runner/distro lowers the required symbol versions. There is no `dpkg-shlibdeps`-computed version
  constraint in `Depends`, so very old glibc systems may refuse or fail to load the binary — build
  on the oldest distro you intend to support if that matters.
- `loki.spec` installs the prebuilt binary and docs from the staging root; no `Source0` tarball,
  no build step, no debuginfo package. The changelog entry is a fixed `0.1.0-1` entry; update it
  when cutting versioned releases.

### macOS

| Artifact | Files | PATH | Uninstall |
|---|---|---|---|
| `.pkg` / `.dmg` | `/usr/local/bin/loki`, `/usr/local/share/doc/loki/{README.md, LICENSE, PACKAGING.md}`; receipt identifier `org.loki-infer.loki` | `/usr/local/bin` is part of the default `PATH` on macOS (Intel and Apple Silicon) | `sudo rm -f /usr/local/bin/loki && sudo rm -rf /usr/local/share/doc/loki && sudo pkgutil --forget org.loki-infer.loki` |

macOS notes:

- Packages are **per-architecture** (`arm64` or `x86_64`); no universal binary is produced.
- On Apple Silicon, packages built by `macos-14` contain an `arm64` binary. GPU inference uses
  wgpu's Metal backend; the AVX2/FMA CPU kernels are x86_64-only, so an `arm64` build uses the
  engine's portable scalar CPU fallback (an Apple Silicon NEON/optimized CPU path is a separate
  engine roadmap item, not part of packaging).
- The binary is ad-hoc signed when no `MACOS_APP_SIGN_IDENTITY` is provided (this is enough to run
  locally on Apple Silicon). Distributed packages need Developer ID signing + notarization to pass
  Gatekeeper without warnings.
- The `.dmg` is a plain disk image containing the `.pkg`, `README.md` and `LICENSE` (no
  Applications symlink or drag-install app bundle, since Loki is a CLI).

## Signing, notarization and checksums

The scripts produce SHA256 checksums only. Stronger signing is deliberately left to the release
pipeline so no certificates, keys or passwords live in the repository. None of the signing flows
below have been executed here.

### Windows (Authenticode)

1. Obtain an Authenticode code-signing certificate (OV/EV) and expose it to the build via a secure
   store/secret (never commit `.pfx`/`.p12` files or passwords).
2. Sign the binary before packaging (so the MSI/NSIS payload is signed) and sign the final
   installer too:

   ```powershell
   signtool sign /fd sha256 /tr http://timestamp.digicert.com /td sha256 /f cert.pfx /p <password> target\release\loki.exe
   signtool sign /fd sha256 /tr http://timestamp.digicert.com /td sha256 /f cert.pfx /p <password> dist\loki-0.1.0-x64.msi
   signtool sign /fd sha256 /tr http://timestamp.digicert.com /td sha256 /f cert.pfx /p <password> dist\loki-0.1.0-x64-setup.exe
   signtool verify /pa /v dist\loki-0.1.0-x64-setup.exe
   ```

   (Use your CA's timestamp URL; `/td sha256` matches `/fd sha256`.) For NSIS, `!finalize` and
   `!uninstfinalize` can sign the installer and generated uninstaller during `makensis`; for WiX,
   signing the built `.msi` with `signtool` is sufficient for this non-Burn package.
3. Optional: submit the signed artifacts to Microsoft SmartScreen reputation / Defender scanning.
4. Optional (deferred): winget manifest (`wingetcreate update ...`) pointing at the signed
   installer URL and its SHA256.

### macOS (Developer ID + notarytool)

1. In the Apple Developer portal, create a **Developer ID Application** certificate (for `loki`
   and the `.dmg`) and a **Developer ID Installer** certificate (for the `.pkg`), and import them
   into the build keychain.
2. Store notarization credentials once:

   ```bash
   xcrun notarytool store-credentials "loki-notary" \
     --apple-id "you@example.com" --team-id "TEAMID1234" --password "<app-specific-password>"
   ```

   (Or pass `APPLE_ID`, `APPLE_TEAM_ID`, `APPLE_APP_PASSWORD` to the script; the app-specific
   password is created at appleid.apple.com and `MACOS_NOTARY_PROFILE` is preferred because it
   keeps credentials off the command line.)
3. Run the script with identities and profile:

   ```bash
   MACOS_APP_SIGN_IDENTITY="Developer ID Application: Example Corp (TEAMID1234)" \
   MACOS_SIGN_IDENTITY="Developer ID Installer: Example Corp (TEAMID1234)" \
   MACOS_NOTARY_PROFILE="loki-notary" \
   bash packaging/macos/build-macos.sh
   ```

   The script signs the binary with hardened runtime + timestamp, builds and signs the `.pkg`,
   notarizes + staples the `.pkg`, builds the `.dmg`, signs it, and notarizes + staples the `.dmg`.
   Without the identities it builds unsigned/ad-hoc artifacts and prints a warning; partial
   notarization settings or notarization without signing abort with an error.
4. Verify manually if needed: `spctl --assess --type install -vv dist/loki-0.1.0-macos-arm64.pkg`,
   `xcrun stapler validate dist/loki-0.1.0-macos-arm64.dmg`, `codesign -dv --verbose=4 /usr/local/bin/loki`.

### Linux (GPG, debsign, rpm-sign)

Produced today: `<artifact>.sha256` files (integrity, not authenticity). For signed releases:

- Detached GPG signatures for all artifacts:

  ```bash
  gpg --armor --detach-sign --output loki_0.1.0_amd64.deb.asc loki_0.1.0_amd64.deb
  gpg --verify loki_0.1.0_amd64.deb.asc loki_0.1.0_amd64.deb
  ```

- `.deb`: add an embedded signature with `debsigs`/`debsign` (e.g. `debsign -k <keyid> loki_0.1.0_amd64.deb`
  from `devscripts`) if the target apt setup verifies embedded signatures.
- `.rpm`: sign with `rpmsign --addsign --define "_gpg_name <keyid>" loki-0.1.0-1.x86_64.rpm`
  (or the legacy `rpm --addsign`), then verify with `rpm --checksig -v`.
- APT/YUM repositories (not created here): sign repository metadata (`InRelease` via
  `gpg --clearsign`/reprepro/apt-ftparchive, `repomd.xml.asc` via `gpg --detach-sign` for DNF).
- Signing keys/passphrases belong in CI secrets or an HSM, never in the repository.

### Checksums

- Every artifact directory contains `<name>.sha256` with `<lowercase hex>  <file name>\n`.
- Verify on Linux/macOS: `(cd dist && sha256sum -c loki-0.1.0-x86_64-pc-windows-gnu.zip.sha256)`.
- Verify on Windows: `(Get-FileHash dist\loki-0.1.0-x86_64-pc-windows-gnu.zip -Algorithm SHA256).Hash`
  and compare with `dist\loki-0.1.0-x86_64-pc-windows-gnu.zip.sha256`.

## Cross-platform build notes

- **Build natively per target.** Loki depends on platform linkers and graphics/runtime libraries
  (`wgpu` → DX12/Vulkan/Metal, `loki-io` → Windows file APIs). Cross-compiling all targets from
  one OS is not supported by these scripts; use native hosts or the CI matrix. CI builds with
  `--locked` so `Cargo.lock` is honored.
- **Runtime GPU backends:** Windows uses Vulkan or DX12 through wgpu; Linux uses Vulkan (the
  `loki` binary can run CPU-only without it; `libvulkan1` is a `.deb` Recommends); macOS uses
  Metal. `--device auto` falls back to CPU when GPU initialization fails.
- **CPU portability:** the AVX2+FMA kernels are x86_64-only. Other hosts (non-AVX2 x86_64,
  aarch64 Linux, Apple Silicon) use the existing portable scalar fallback. An optimized Apple
  Silicon / NEON CPU path is an engine roadmap item tracked in `docs/ROADMAP_MODELS.md`; packaging
  only ships whatever binary Cargo builds for the runner.
- **`loki-io` portability:** Windows keeps the unbuffered `FILE_FLAG_NO_BUFFERING` path; Unix and
  macOS use the std positional I/O fallback already implemented in `loki-io`. No packaging change
  is needed for either.
- **Binary payload:** `[profile.release]` sets `lto = "thin"`, `codegen-units = 1`,
  `strip = "debuginfo"` and `panic = "abort"`; the release `loki` binary is ~18 MB on Windows
  GNU x86_64. Docs shipped in packages: `README.md`, `LICENSE`, `docs/PACKAGING.md`.
- **Version metadata:** one source of truth (`[workspace.package] version`). ZIP/tarball labels
  accept general version labels, while MSI (`ProductVersion`) and NSIS (`VIProductVersion`) require
  numeric dotted versions; the Windows script raises a clear error when an MSI/NSIS build is
  requested with a non-numeric label.

## Honest verification status

Last updated: 2026-12-20, Windows 11 x86_64, Rust 1.100.1 `x86_64-pc-windows-gnu`, branch
`feat/installers` from master `4f34a51`.

**What was actually built and verified here**

- **Windows portable ZIP — built and smoke-tested.** `packaging/windows/build-windows.ps1` was run
  under Windows PowerShell 5.1 (`powershell.exe -NoProfile -ExecutionPolicy Bypass -File ...`)
  using the existing master-built release binary `E:\loki\target\release\loki.exe` (master `4f34a51`;
  this branch changes no Rust code, and the worktree has no separately built release binary).
  The script auto-detected the host triple `x86_64-pc-windows-gnu` from `rustc -vV` and produced
  `dist/loki-0.1.0-x86_64-pc-windows-gnu.zip` (~6.6 MB) with four entries under
  `loki-0.1.0-x86_64-pc-windows-gnu/`: `loki.exe`, `README.md`, `LICENSE`, `docs/PACKAGING.md`.
  Its `.sha256` file was compared against `Get-FileHash`/`sha256sum -c`; the archive was
  independently listed (`tar -tf`), extracted to a temp directory, and the extracted `loki.exe`
  was run with `--version` (`loki 0.1.0`) and `--help` (exit 0, `Usage:` present). Because this
  document is bundled in the ZIP, the ZIP's hash changes whenever this file is edited — the
  authoritative checksum is always the generated `dist/...zip.sha256`.
- **Missing-packager paths.** With WiX and NSIS absent, a plain run printed clear
  `[skip] MSI skipped: ...` / `[skip] NSIS installer skipped: ...` lines; passing `-Msi -Nsis`
  printed `WARNING: MSI skipped ...` / `WARNING: NSIS installer skipped ...` and still exited 0
  with the ZIP built; `-Msi -Strict` exited with code 1 and a clear `ERROR:` line, as designed.
- **`build-windows.ps1` syntax.** Parsed with
  `[System.Management.Automation.Language.Parser]::ParseFile(...)`: 0 errors.
- **`loki.wxs`.** Well-formed XML (parsed with .NET `XmlDocument`), reviewed against the WiX
  v4/v5/v6 `wix.xsd` element/attribute definitions (`Package`, `MajorUpgrade`, `MediaTemplate`,
  `StandardDirectory`, `Environment`, `Shortcut`, `RemoveFolder`, `RegistryValue`, `File`,
  `Feature`, `Property`, `SummaryInformation`). **Not compiled**, because WiX is not installed
  here.
- **`loki.nsi`.** Statically reviewed only. **Not compiled**, because `makensis` is not installed
  here; neither the EnVar branch nor the PowerShell fallback has been executed.
- **Linux `build-linux.sh`.** `bash -n` passes. As a partial mechanics check the script was also
  dry-run under Git Bash (Windows/MSYS) against the Windows binary with a temp output directory:
  it produced `loki-0.1.0-linux-amd64.tar.gz` + `.sha256` (tar listing correct), skipped the
  smoke test (non-Linux host), and printed the expected `dpkg-deb not found` / `rpmbuild not
  found` skip lines. That dry run is **not** a Linux build: the tarball contained the Windows
  binary and was discarded. `deb-control` and `loki.spec` have **not** been validated by
  `dpkg-deb`/`rpmbuild`; **no `.deb` or `.rpm` has been built or installed**.
- **macOS `build-macos.sh`.** `bash -n` passes; running it on Windows/Git Bash exits 1 with the
  intended "must run on macOS (Darwin)" message. **Not executed on macOS**; `pkgbuild`, `hdiutil`,
  `codesign`, `notarytool`/`stapler` flows are untested, and **no `.pkg` or `.dmg` has been built**.
- **CI workflow.** `.github/workflows/release.yml` parses with PyYAML (`yaml.safe_load`); it has
  **not been run on GitHub Actions**, so runner labels (`macos-15-intel`), best-effort tool
  installs (`dotnet tool install --global wix`, `choco install nsis`, `apt-get install rpm`) and
  artifact uploads are unverified in CI.
- **Rust workspace.** No Rust source, Cargo manifest or test files were changed.
  `cargo check --workspace` exited 0 and `cargo fmt --all -- --check` exited 0 on this branch
  (run with the local Rust GNU toolchain plus the WinLibs MinGW `bin` directory on `PATH` so
  `-sys` build scripts can find `gcc.exe`). The existing test suite is unaffected by packaging
  files (full `cargo test` was not re-run because no Rust code changed).

**What is NOT built or tested here (summary)**

| Item | Status |
|---|---|
| Windows MSI (`loki.wxs`) | Not compiled, not installed/tested (no WiX) |
| Windows NSIS installer (`loki.nsi`) | Not compiled, not installed/tested (no `makensis`) |
| Linux `.deb` | Not built, not installed/tested (no `dpkg-deb`, no Linux host) |
| Linux `.rpm` | Not built, not installed/tested (no `rpmbuild`, no Linux host) |
| Linux `.tar.gz` on a real Linux host | Not produced/run on Linux (Git Bash mechanics dry-run only) |
| macOS `.pkg` / `.dmg` | Not built, not installed/tested (no macOS host) |
| Code signing / notarization (all OSes) | Hooks/docs only; never executed |
| GitHub Actions workflow | Syntax-checked only; never run |
| winget, Homebrew, AppImage, Inno Setup | Not implemented |

## Limitations and follow-ups

- Build MSI/NSIS on a Windows machine with WiX v4+ / NSIS 3.x (or run the CI workflow) and test
  install, PATH update, upgrade and uninstall — including the NSIS EnVar and PowerShell PATH paths.
- Run the Linux and macOS jobs on real runners (or locally on those OSes) and test install/
  uninstall of `.deb`, `.rpm`, `.pkg`, `.dmg`; validate `deb-control` with `lintian` and
  `loki.spec` with `rpmlint`; consider building Linux binaries on the oldest supported distro for
  broader glibc compatibility.
- Add real signing infrastructure: Authenticode/signtool in the Windows job, Apple Developer ID
  certificate import + notarytool credentials (secrets) in the macOS job, GPG keys for Linux
  packages/repos. Wire those only through CI secrets; never commit keys.
- Deferred optional formats: winget manifest, Homebrew formula, AppImage (an AppDir with
  `AppRun`/`loki.desktop` built via `appimagetool` could reuse the staged binary), Inno Setup
  (`loki.iss`), universal macOS binaries, MSI UI.
- Pin GitHub Actions to commit SHAs and add release publishing (`gh release create` with
  `contents: write`, or a separate release job) once signing is in place.
- `Maintainer:` in `deb-control` and the RPM changelog use the placeholder
  `Loki Contributors <loki-infer@users.noreply.github.com>`; replace with real maintainer contact
  details before public distribution.
