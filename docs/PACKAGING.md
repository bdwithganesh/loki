# Packaging & Native Installers

Loki is a CLI + docs distribution: the release binary (`loki` / `loki.exe`) plus `README.md`,
`LICENSE` and this document. No GUI is required for any package. The release workflow builds
portable archives and native installers for Windows, Linux and macOS, with the Loki icon shipped
in the executable, package metadata, menus and desktop entries:

| Path | Purpose |
|---|---|
| `assets/icon.svg` | Master Loki app icon (vector; also the chat page favicon) |
| `assets/icons/loki-<size>.png` | Rendered 16, 24, 32, 48, 64, 128, 256, 512 and 1024 px icons |
| `assets/loki.ico`, `assets/loki.icns`, `assets/loki.rc` | Windows and macOS packed icons and the resource script embedded into `loki.exe` |
| `scripts/make_icons.py` | Rebuilds the 128 px render (from 512), `loki.ico` and `loki.icns` from the PNG sizes |
| `packaging/windows/build-windows.ps1` | Builds the portable ZIP (+ `.sha256`), smoke-tests it, and drives WiX/NSIS |
| `packaging/windows/loki.wxs` | WiX Toolset v4/v5 MSI definition (per-machine, PATH, Start menu shortcut with icon, ARP icon/metadata) |
| `packaging/windows/loki.nsi` | NSIS 3.x installer script (per-machine, PATH update/removal, icons, uninstaller, ARP metadata) |
| `packaging/linux/build-linux.sh` | Builds `.tar.gz` (always) plus `.deb` (when `dpkg-deb` exists), `.rpm` (when `rpmbuild` exists) and `.AppImage` (when `appimagetool` exists) |
| `packaging/linux/loki.desktop` | Linux desktop entry installed by the `.deb`, `.rpm` and AppImage |
| `packaging/linux/deb-control` | Debian control template rendered by `build-linux.sh` |
| `packaging/linux/loki.spec` | RPM spec file used by `rpmbuild -bb` |
| `packaging/macos/build-macos.sh` | Builds a portable `.tar.gz`, component `.pkg` (`pkgbuild`) and `.dmg` (`hdiutil`) with `Loki.icns`; signing/notarization hooks via env vars |
| `.github/workflows/release.yml` | Builds, tests and publishes the files of a release, including every native installer |

The files of a release come from the workflow described in [Releases](#releases), which tests each of
them. The workflow builds Windows ZIP/MSI/NSIS, Linux tar.gz/deb/rpm/AppImage and macOS
tar.gz/pkg/dmg installers.

## Artifact matrix

| OS | Artifact | Naming | Built by | Tooling required | CI runner | Default install location |
|---|---|---|---|---|---|---|
| Windows | Portable ZIP | `dist/loki-<version>-<triple>.zip` + `.zip.sha256` | `packaging/windows/build-windows.ps1` | PowerShell 5.1+ | `windows-latest` (MSVC triple) | Extract anywhere; run `loki.exe` |
| Windows | MSI | `dist/loki-<version>-x64.msi` + `.sha256` | `build-windows.ps1` (auto when `wix` is found; `-Msi` requests it) + `loki.wxs` | WiX Toolset v4/v5 (`wix` CLI; CI pins v5) | `windows-latest` | `C:\Program Files\Loki\` |
| Windows | NSIS installer | `dist/loki-<version>-x64-setup.exe` + `.sha256` | `build-windows.ps1` (auto when `makensis` is found; `-Nsis` requests it) + `loki.nsi` | NSIS 3.x (`makensis`) | `windows-latest` | `C:\Program Files\Loki\` (changeable) |
| Linux | Portable tarball | `dist/loki-<version>-linux-<arch>.tar.gz` + `.sha256` | `packaging/linux/build-linux.sh` | bash, tar, sha256sum/shasum | `ubuntu-22.04` / `ubuntu-22.04-arm` | Extract anywhere; `loki` on `PATH` if placed in one |
| Linux | `.deb` | `dist/loki_<version>_<arch>.deb` + `.sha256` | `build-linux.sh` | `dpkg-deb` | `ubuntu-22.04` / `ubuntu-22.04-arm` (preinstalled) | `/usr/bin/loki`, icons/desktop in `/usr/share/` |
| Linux | `.rpm` | `dist/loki-<version>-<release>.<rpm_arch>.rpm` + `.sha256` | `build-linux.sh` + `loki.spec` | `rpmbuild` | `ubuntu-22.04` / `ubuntu-22.04-arm` (`apt-get install rpm`) | `/usr/bin/loki`, icons/desktop in `/usr/share/` |
| Linux | AppImage | `dist/loki-<version>-linux-<arch>.AppImage` + `.sha256` | `build-linux.sh` | `appimagetool` (`APPIMAGETOOL` or PATH; CI downloads the continuous AppImage) | `ubuntu-22.04` / `ubuntu-22.04-arm` | Run the AppImage; it contains `AppRun`, `loki.desktop`, icons, docs and `usr/bin/loki` |
| macOS | Portable tarball | `dist/loki-<version>-macos-<arch>.tar.gz` + `.sha256` | `packaging/macos/build-macos.sh` | tar, shasum | `macos-latest` (arm64), `macos-15-intel` (x86_64) | Extract anywhere; `Loki.icns` beside the binary |
| macOS | Component `.pkg` | `dist/loki-<version>-macos-<arch>.pkg` + `.sha256` | `packaging/macos/build-macos.sh` | `pkgbuild`, `pkgutil` (Xcode CLT) | same | `/usr/local/bin/loki`, docs under `/usr/local/share/doc/loki/`, icon `/usr/local/share/loki/loki.icns` |
| macOS | `.dmg` | `dist/loki-<version>-macos-<arch>.dmg` + `.sha256` | `build-macos.sh` (skip with `--skip-dmg`) | `hdiutil` (macOS); optional `SetFile` for the volume icon | same | Open the DMG, run the `.pkg` inside; `Loki.icns` and `.VolumeIcon.icns` included |
| macOS | Homebrew formula (optional) | — | **Not implemented** (deferred) | — | — | — |

Notes:

- `<version>` defaults to `[workspace.package] version` in `Cargo.toml` (`0.1.0` today) and a
  leading `v` is stripped from explicit overrides/tags.
- Windows `<triple>` comes from `rustc -vV` (`x86_64-pc-windows-gnu` on the local GNU toolchain,
  `x86_64-pc-windows-msvc` on the GitHub `windows-latest` runner). Override with `-TargetTriple`
  or `LOKI_TARGET_TRIPLE`. The MSI/NSIS installers target 64-bit x64 Windows; the portable ZIP
  follows whichever 64-bit Windows target triple built `loki.exe`.
- Linux/macOS `<arch>`: `amd64`/`arm64` for Linux, `arm64`/`x86_64` for macOS; RPM filenames use
  `x86_64`/`aarch64`.
- Icons: `assets/loki.ico` is embedded into `loki.exe` by `crates/loki-cli/build.rs` when
  `windres` (GNU) or `rc.exe` (MSVC) is available, and is installed with the Windows packages;
  Linux packages install `loki.svg` plus PNG icons 16–512 px under
  `/usr/share/icons/hicolor/` and `/usr/share/applications/loki.desktop`; macOS packages and
  DMGs include `Loki.icns`. The same master icon is the chat page favicon.
- Every built artifact gets a `sha256sum`-compatible `<artifact>.sha256` file next to it
  (`<hex>  <filename>`, LF line ending, UTF-8 without BOM). Release CI uploads the artifacts and
  computes a combined `SHA256SUMS` at publish time.
- No GUI, MSI UI, winget manifest, Homebrew formula or Inno Setup script is included.

## Prerequisites

Common:

- Rust 1.89+ and Cargo (`cargo build --release -p loki-cli --locked`). Workspace MSRV and
  metadata live in `Cargo.toml` (`[workspace.package]`: version `0.1.0`, `rust-version = "1.89"`
  because x86_64 AVX-512 target features/intrinsics were stabilized in Rust 1.89, license
  `MIT`, repository `https://github.com/bdwithganesh/loki`). Packaging/CI uses stable Rust;
  an MSRV check with Rust 1.89 is recommended when changing dependencies or SIMD code.
- Git Bash is **not** required on Windows for `build-windows.ps1` (the CI workflow uses
  `shell: bash` for its small version-resolution step, which GitHub's `windows-latest` image
  provides).

Windows:

- Windows PowerShell 5.1+ or PowerShell 7+ (the script was run with Windows PowerShell 5.1).
- Portable ZIP: no extra tools.
- MSI: WiX Toolset **v4 or v5** (the `wix` CLI; install with
  `dotnet tool install --global wix --version "5.*"`). Pin v5: WiX v7 prints an interactive
  Open Source Maintenance Fee EULA that fails unattended builds. It lands in
  `%USERPROFILE%\.dotnet\tools\wix.exe`, which `build-windows.ps1` also checks.
  WiX v3 `candle`/`light` uses the older v3 schema and cannot compile `loki.wxs` as-is.
- NSIS: NSIS 3.x (`makensis`; e.g. `choco install nsis -y` or nsis.sourceforge.io). The script
  compiles the optional third-party **EnVar** plugin if it is present in
  `${NSISDIR}\Plugins\x86-unicode\EnVar.dll` (not bundled with stock NSIS) and otherwise falls back
  to the built-in `nsExec` + Windows PowerShell for machine `PATH` updates.

Linux:

- bash, coreutils (`install`, `sha256sum`), `tar`, `awk`, `sed`, `find`.
- `.deb`: `dpkg-deb` (package `dpkg` on Debian/Ubuntu; `dpkg-dev` also provides `dpkg-deb`).
- `.rpm`: `rpmbuild` (package `rpm-build` on Fedora/RHEL; package `rpm` on Debian/Ubuntu).
- AppImage: `appimagetool` (`APPIMAGETOOL` env variable or on `PATH`). The release workflow
  downloads `appimagetool-<arch>.AppImage` from the AppImage continuous release; the script runs
  it with `APPIMAGE_EXTRACT_AND_RUN=1`, so FUSE is not needed to build an AppImage.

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
| `-Msi` | Explicitly request the WiX MSI (`loki-<version>-x64.msi`, built with the `wix` CLI, WiX v4/v5). The MSI is built whenever `wix` is found, with or without this switch; when WiX is unavailable the clear skip line becomes a warning (and an error with `-Strict`) |
| `-Nsis` | Explicitly request the NSIS installer (`loki-<version>-x64-setup.exe`, built with `makensis`). Built whenever `makensis` is found; when NSIS is unavailable the clear skip line becomes a warning (and an error with `-Strict`) |
| `-Strict` | Turn missing MSI/NSIS packagers into errors (useful in release CI when the tools are expected) |
| `-Build` | Force `cargo build --release -p loki-cli` even if `target\release\loki.exe` exists |

What the script does, in order:

1. Parses `[workspace.package]` from `Cargo.toml` for version, license and repository URL.
2. Resolves the binary and the target triple (`rustc -vV` host).
3. Stages `loki.exe`, `loki.ico`, `README.md`, `LICENSE` and `docs\PACKAGING.md` under
   `target\package-staging\windows\loki-<version>-<triple>\`.
4. Writes `dist\loki-<version>-<triple>.zip` with **forward-slash** entry names under a single
   top-level folder `loki-<version>-<triple>/` (built explicitly with `ZipArchive`, independent of
   `Compress-Archive` separator quirks).
5. Verifies the archive by listing entries (expected set present, no backslashes), extracting it
   to a temp directory, and running the extracted `loki.exe --version` and `loki.exe --help`
   (checks exit code, version string, `Usage:` line). The temp directory is removed afterwards.
6. Writes and re-verifies `loki-<version>-<triple>.zip.sha256`.
7. MSI: when the `wix` CLI (WiX v4/v5) is found, runs
   `wix build -arch x64 -d Version=<v> -d StagingDir=<stage> -d ProjectUrl=<url> -d Manufacturer="Loki Contributors" -o dist\loki-<v>-x64.msi packaging\windows\loki.wxs`,
   requires a numeric `Major.Minor[.Build]` version, checks the output exists and writes its
   `.sha256`. The MSI embeds the icon (`Icon`/`ARPPRODUCTICON`), installs `loki.ico`, and gives the
   Start menu shortcut the Loki icon. When `wix` is absent, prints `[skip] MSI skipped: ...` (a `WARNING:` when `-Msi`
   was passed; an error with `-Strict`).
8. NSIS: when `makensis` (NSIS 3.x) is found, runs
   `makensis /V2 /DVERSION=<v> /DVERSION4=<x.x.x.x> /DSTAGING_DIR=<stage> /DOUTFILE=<exe path> /DPROJECT_URL=<url> /DMANUFACTURER="Loki Contributors" /DESTIMATED_SIZE_KB=<kb> packaging\windows\loki.nsi`,
   checks the output exists and writes its `.sha256`. The installer/uninstaller use `loki.ico`
   (`MUI_ICON`/`MUI_UNICON`), install `loki.ico` and give the Start menu shortcut and ARP
   `DisplayIcon` the Loki icon. When `makensis` is absent, prints
   `[skip] NSIS installer skipped: ...` (a `WARNING:` when `-Nsis` was passed; an error with
   `-Strict`).
9. Any real build, tool or verification failure exits with code 1.

### Linux

```bash
# Uses target/release/loki (builds it with cargo if missing); always makes .tar.gz,
# plus .deb when dpkg-deb exists, .rpm when rpmbuild exists and .AppImage when
# appimagetool exists
bash packaging/linux/build-linux.sh

# Explicit arch/binary/output and fail if any packager is missing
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
| `--strict` | — | Fail instead of skipping `.deb`/`.rpm`/`.AppImage` when the tool is unavailable |
| — | `APPIMAGETOOL` | Path to `appimagetool` (default: found on `PATH`) |
| `-h`, `--help` | — | Usage |

Behavior:

- Stages the payload under `$WORK/stage` (`usr/bin/loki`,
  `usr/share/doc/loki/{README.md,LICENSE,PACKAGING.md}`,
  `usr/share/applications/loki.desktop`,
  `usr/share/icons/hicolor/scalable/apps/loki.svg` and
  `usr/share/icons/hicolor/{16x16..512x512}/apps/loki.png`). The same icons/desktop entry are
  installed in the `.deb`, `.rpm` and AppDir roots.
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
  installs from the staged root (including the desktop entry and hicolor icons), disables the
  debuginfo subpackage and RPM post-install binary rewriting (the binary is already built and
  stripped by Cargo), and leaves RPM's automatic ELF dependency generation enabled.
- **AppImage**: when `appimagetool` is found (or `APPIMAGETOOL` is set) the script builds
  `Loki.AppDir` with `usr/bin/loki`, docs, `loki.desktop`, `loki.png`, `.DirIcon`, the full
  hicolor icon tree and an `AppRun` script that runs `usr/bin/loki`. It invokes
  `APPIMAGE_EXTRACT_AND_RUN=1 ARCH=<x86_64|aarch64> appimagetool --no-appstream <AppDir> <out>`
  (retrying without `--no-appstream` for older tools), checks the output, smoke-runs
  `--version` via `APPIMAGE_EXTRACT_AND_RUN=1` on a matching host, and writes
  `loki-<version>-linux-<arch>.AppImage.sha256`. Without the tool it prints a clear
  `[skip]` (or fails with `--strict`).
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
- Stages `/usr/local/bin/loki`, `/usr/local/share/doc/loki/{README.md,LICENSE,PACKAGING.md}`
  and `/usr/local/share/loki/loki.icns`, signs (or ad-hoc signs) the binary, and builds the
  component package with
  `pkgbuild --root <stage> --identifier org.loki-infer.loki --version <v> --install-location / --ownership recommended [--sign <identity>]`
  into `dist/loki-<version>-macos-<arch>.pkg`. `pkgutil --check-signature` is run when signed;
  `pkgutil --payload-files` is printed when the OS supports it.
- Writes the portable `dist/loki-<version>-macos-<arch>.tar.gz` containing the binary,
  `README.md`, `LICENSE`, `docs/PACKAGING.md` and `Loki.icns`.
- If notarization is configured (and the `.pkg` is signed), submits the `.pkg` with
  `xcrun notarytool submit --wait`, then `xcrun stapler staple` and `xcrun stapler validate`.
- Unless `--skip-dmg`: creates `dist/loki-<version>-macos-<arch>.dmg` with
  `hdiutil create -volname "Loki <version>" -srcfolder <dmg-root> -ov -format UDZO` containing the
  `.pkg`, `README.md`, `LICENSE`, `Loki.icns` and `.VolumeIcon.icns` (with the custom-icon bit set
  when `SetFile` is available); verifies it with `hdiutil verify`; signs it when
  `MACOS_APP_SIGN_IDENTITY` is set; notarizes + staples it when notarization is configured; writes
  the `.sha256`.
- Notarizing the `.dmg` requires `MACOS_APP_SIGN_IDENTITY` in addition to `MACOS_SIGN_IDENTITY`
  (the script enforces this; pass `--skip-dmg` if you only sign with a Developer ID Installer
  identity).
- `shasum -a 256` output is written to `<artifact>.sha256`.

## Releases

Nothing runs on GitHub by itself. After a tag `vX.Y.Z` that equals the version in `Cargo.toml` was
pushed, `gh workflow run release.yml --ref vX.Y.Z` starts `.github/workflows/release.yml`. For
each platform it builds the portable archive and native installers below, validates the Windows
MSI/NSIS install-and-uninstall cycle and the Linux deb/AppImage contents/install, unpacks the
portable archive, lets the packaged binary answer a question with SmolLM2-135M, and (for a tag)
publishes them with the matching part of `CHANGELOG.md` and one combined `SHA256SUMS`:

| Files | Built on |
|---|---|
| `loki-<version>-x86_64-pc-windows-msvc.zip`, `loki-<version>-x64.msi`, `loki-<version>-x64-setup.exe` | Windows Server, static C runtime |
| `loki-<version>-linux-amd64.tar.gz`, `loki_<version>_amd64.deb`, `loki-<version>-1.x86_64.rpm`, `loki-<version>-linux-amd64.AppImage` | Ubuntu 22.04, needs glibc 2.35 or newer |
| `loki-<version>-linux-arm64.tar.gz`, `loki_<version>_arm64.deb`, `loki-<version>-1.aarch64.rpm`, `loki-<version>-linux-arm64.AppImage` | Ubuntu 22.04 ARM |
| `loki-<version>-macos-arm64.tar.gz`, `.pkg`, `.dmg` | macOS on Apple silicon |
| `loki-<version>-macos-x86_64.tar.gz`, `.pkg`, `.dmg` | macOS on Intel |

`gh workflow run release.yml --ref BRANCH` does the same without publishing (the installer tools
and artifacts are uploaded as workflow artifacts). Nothing is signed yet: Windows and macOS warn
about a program from the internet that they do not know.

## Install locations, PATH behavior and uninstall

### Windows

| Artifact | Files | PATH | Uninstall |
|---|---|---|---|
| Portable ZIP | Extract to any folder: `loki.exe`, `loki.ico`, `README.md`, `LICENSE`, `docs\PACKAGING.md` | Not modified; add the folder to `PATH` yourself if you want `loki` on `PATH` | Delete the extracted folder |
| MSI (`loki.wxs`) | `C:\Program Files\Loki\{loki.exe, loki.ico, docs\{README.md, LICENSE, PACKAGING.md}}`; `loki.ico` is the package/ARP icon; Start menu shortcut `Loki` with the Loki icon | `Environment` element appends `[INSTALLFOLDER]` (`Part="last"`, `Action="set"`, `System="yes"`, `Permanent="no"`) to the **machine** `PATH`; Windows Installer removes the entry on uninstall | Settings → Apps → Loki, or `msiexec /x dist\loki-0.1.0-x64.msi` (or `/x {ProductCode}`) |
| NSIS (`loki.nsi`) | `C:\Program Files\Loki\{loki.exe, loki.ico, README.md, LICENSE, docs\PACKAGING.md, uninstall.exe}`; installer/uninstaller icons from `loki.ico`; Start menu shortcut `Loki` with the Loki icon | Machine `PATH` (HKLM): `EnVar::AddValue` when the EnVar plugin was present at compile time, otherwise PowerShell `[Environment]::SetEnvironmentVariable('Path', ..., 'Machine')` via `nsExec`; change broadcast with `WM_SETTINGCHANGE`. Removed on uninstall (both paths) | Settings → Apps → Loki, or run `"C:\Program Files\Loki\uninstall.exe"` (silent: `/S`) |

Windows notes:

- The MSI is per-machine (`Scope="perMachine"`), has a major-upgrade rule keyed on
  `UpgradeCode` `7D6A1C39-DB93-499A-96DC-981FFBCAF2B6` (newer version replaces older; downgrades
  rejected with a message), embeds its CAB (`MediaTemplate EmbedCab="yes"`), sets ARP properties
  (`ARPCOMMENTS`, `ARPHELPLINK`, `ARPURLINFOABOUT`, `ARPURLUPDATEINFO`, `ARPNOMODIFY`) and has no
  custom UI. Install/uninstall examples: `msiexec /i loki-0.1.0-x64.msi /qn`, `msiexec /x loki-0.1.0-x64.msi /qn`.
- Both installers write Add/Remove Programs metadata under
  `HKLM\Software\Microsoft\Windows\CurrentVersion\Uninstall\Loki`; the NSIS installer also stores
  `InstallDir` under `HKLM\Software\Loki` and creates `%ProgramData%\Microsoft\Windows\Start Menu\Programs\Loki\Loki.lnk`.
  The executable itself also carries `loki.ico` as its Win32 resource (`crates/loki-cli/build.rs`
  invokes `windres`/`rc.exe` via `assets/loki.rc`).
- New `PATH` entries are visible to newly started shells/processes; already-open terminals keep
  their old environment until restarted.
- The NSIS PowerShell fallback rewrites the machine `PATH` through .NET, which may convert the
  value's registry type from `REG_EXPAND_SZ` to `REG_SZ` with variables already expanded; it
  avoids the 1024-character `ReadRegStr`/`WriteRegExpandStr` limit and never drops existing entries.
  The EnVar path preserves the registry type.

### Linux

| Artifact | Files | PATH | Uninstall |
|---|---|---|---|
| tar.gz | `loki-<version>-linux-<arch>/{loki, README.md, LICENSE, docs/PACKAGING.md}` | Not modified; move `loki` into a directory on `PATH` if desired | Remove the extracted directory |
| `.deb` | `/usr/bin/loki`, `/usr/share/doc/loki/{README.md, LICENSE, PACKAGING.md, copyright}`, `/usr/share/applications/loki.desktop`, `/usr/share/icons/hicolor/{scalable/apps/loki.svg,{16..512}x{16..512}/apps/loki.png}` | `/usr/bin` is on `PATH` | `sudo apt remove loki` (or `sudo dpkg -r loki`) |
| `.rpm` | `/usr/bin/loki`, `/usr/share/doc/loki/{README.md, LICENSE, PACKAGING.md}` (`%{_docdir}` on the build distro), `/usr/share/applications/loki.desktop`, `/usr/share/icons/hicolor/...` | `/usr/bin` is on `PATH` | `sudo dnf remove loki` / `sudo rpm -e loki` |
| AppImage | Self-contained SquashFS image: `AppRun`, `usr/bin/loki`, `loki.desktop`, `loki.png`, `.DirIcon`, hicolor icons, docs | Not modified; run the AppImage directly (`chmod +x` if needed) | Delete the `.AppImage` file |

Linux notes:

- `deb-control` declares `Architecture: @ARCH@` (`amd64`/`arm64`), `Section: misc`,
  `Installed-Size` in KiB, `Depends: libc6, libgcc-s1`, `Recommends: libvulkan1, ca-certificates`,
  `Homepage`, and a multi-line description.
- The binary dynamically links the glibc/libgcc of the machine that built it; building on an older
  runner/distro lowers the required symbol versions. There is no `dpkg-shlibdeps`-computed version
  constraint in `Depends`, so very old glibc systems may refuse or fail to load the binary — build
  on the oldest distro you intend to support if that matters.
- `loki.spec` installs the prebuilt binary, docs, desktop entry and hicolor icons from the
  staging root; no `Source0` tarball, no build step, no debuginfo package. The changelog entry is
  a fixed `0.1.0-1` entry; update it when cutting versioned releases.
- The desktop entry runs `loki serve --open` in a terminal; `loki.desktop` and the icon tree are
  also inside the AppDir used by `appimagetool`.

### macOS

| Artifact | Files | PATH | Uninstall |
|---|---|---|---|
| tar.gz | `loki-<version>-macos-<arch>/{loki, README.md, LICENSE, docs/PACKAGING.md, Loki.icns}` | Not modified; move `loki` into a directory on `PATH` if desired | Remove the extracted directory |
| `.pkg` / `.dmg` | `/usr/local/bin/loki`, `/usr/local/share/doc/loki/{README.md, LICENSE, PACKAGING.md}`, `/usr/local/share/loki/loki.icns`; DMG also contains the `.pkg`, `README.md`, `LICENSE`, `Loki.icns`; receipt identifier `org.loki-infer.loki` | `/usr/local/bin` is part of the default `PATH` on macOS (Intel and Apple Silicon) | `sudo rm -f /usr/local/bin/loki && sudo rm -rf /usr/local/share/doc/loki /usr/local/share/loki && sudo pkgutil --forget org.loki-infer.loki` |

macOS notes:

- Packages are **per-architecture** (`arm64` or `x86_64`); no universal binary is produced.
- On Apple Silicon, packages built by `macos-14` contain an `arm64` binary. GPU inference uses
  wgpu's Metal backend; the AVX2/FMA CPU kernels are x86_64-only, so an `arm64` build uses the
  engine's portable scalar CPU fallback (an Apple Silicon NEON/optimized CPU path is a separate
  engine roadmap item, not part of packaging).
- The binary is ad-hoc signed when no `MACOS_APP_SIGN_IDENTITY` is provided (this is enough to run
  locally on Apple Silicon). Distributed packages need Developer ID signing + notarization to pass
  Gatekeeper without warnings.
- The `.dmg` is a plain disk image containing the `.pkg`, `README.md`, `LICENSE` and `Loki.icns`
  (plus `.VolumeIcon.icns` for the volume icon; no Applications symlink or drag-install app
  bundle, since Loki is a CLI).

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
  aarch64 Linux, Apple Silicon) use NEON kernels or the portable scalar fallback. Packaging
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

Last updated: 2026-12-26, Windows 11 x86_64, Rust 1.100.1 `x86_64-pc-windows-gnu` (local) and
GitHub Actions run [`51924822735`](https://github.com/bdwithganesh/loki/actions/runs/51924822735)
(`workflow_dispatch` on `master` `906a79b`, branch run so `publish` was skipped).

**What was actually built and verified**

- **Rust workspace and icon embedding.** `scripts/check.sh` passed every step (format, page JS
  syntax, release workspace test build, crates, engine lib and every engine integration suite,
  including the new Muse-Glimmer int8 tests and the favicon change). `cargo build --release
  --locked -p loki-cli` built the release binary with `crates/loki-cli/build.rs`: `windres`
  embedded `assets/loki.ico` and `[System.Drawing.Icon]::ExtractAssociatedIcon(loki.exe)` returned
  a 32x32 icon; the CI MSVC artifact also reports a 32x32 icon.
- **Windows installers (local).** `packaging/windows/build-windows.ps1 -Msi -Nsis -Strict
  -TargetTriple x86_64-pc-windows-gnu` ran under Windows PowerShell 5.1 with WiX Toolset **5.0.2**
  and NSIS **3.13** and produced the portable ZIP (`loki.exe`, `loki.ico`, `README.md`,
  `LICENSE`, `docs/PACKAGING.md`), `loki-0.1.0-x64.msi` and `loki-0.1.0-x64-setup.exe`, each with
  its `.sha256`. The ZIP passed its listing/extraction/`--version`/`--help` smoke test. An MSI
  administrative extract (`msiexec /a`) exited 0 and showed `PFiles64\Loki\{loki.exe, loki.ico,
  docs\{LICENSE, PACKAGING.md, README.md}}`; `7z l` on the NSIS installer showed the same files
  plus `uninstall.exe`.
- **Windows installers (CI, ephemeral `windows-latest` runner).** WiX 5 (`dotnet tool install
  --global wix --version "5.*"`) and NSIS (`choco install nsis`) built the same three artifacts
  with the MSVC static-CRT binary. The workflow then installed the MSI silently, ran
  `C:\Program Files\Loki\loki.exe --version`, uninstalled it, installed the NSIS setup
  silently, ran `loki.exe --version`, ran `uninstall.exe /S` ? all succeeded. The downloaded MSVC
  ZIP was re-checked locally (`loki 0.1.0`, embedded icon present).
- **Linux packages (CI, `ubuntu-22.04` and `ubuntu-22.04-arm`).** `build-linux.sh --strict` built
  the portable `.tar.gz`, `.deb`, `.rpm` (with `rpmbuild` from the `rpm` package) and `.AppImage`
  (with the `appimagetool` continuous release, `APPIMAGE_EXTRACT_AND_RUN=1`) for both `amd64` and
  `arm64`. The workflow installed the `.deb` with `dpkg -i`, ran `loki --version`,
  `desktop-file-validate /usr/share/applications/loki.desktop`, checked the 256 px PNG and
  scalable SVG icons, checked the RPM file list for the desktop entry and 256 px icon, ran the
  AppImage with `--version`, and ran the packaged binary smoke tests (doctor + SmolLM2 France
  answer on cpu/auto + bench). The downloaded artifacts were also inspected locally (deb and
  AppImage are valid archives; all six files per architecture are present).
- **macOS packages (CI, `macos-latest` arm64 and `macos-15-intel`).** `build-macos.sh` produced
  the portable `.tar.gz` (with `Loki.icns`), component `.pkg` and `.dmg` on both architectures,
  and the extracted packaged binary passed the same doctor/SmolLM2/bench smoke tests. The `.pkg`
  and `.dmg` install flows themselves were not executed on a macOS runner (only built and checked
  by the script's `pkgutil`/`hdiutil verify` steps), and signing/notarization hooks were not
  exercised.
- **Icon assets.** `assets/icon.svg`, rendered PNGs 16?1024 px, `assets/loki.ico` (7 sizes, 32-bit
  DIB entries), `assets/loki.icns` (11 PNG chunks) and `assets/loki.rc` are checked in;
  `scripts/make_icons.py` rebuilds the 128 px PNG from the 512 render, the ICO and the ICNS. PNG
  dimensions/alpha and ICO/ICNS directories were verified with Python.
- **Script syntax and stubbed flow.** `bash -n` passes for `packaging/linux/build-linux.sh` and
  `packaging/macos/build-macos.sh`; `loki.wxs` parses as XML; the release workflow parses as YAML.
  Before the CI run, the Linux script flow was exercised under Git Bash with stub `dpkg-deb`,
  `rpmbuild` and `appimagetool` helpers (staging, checksum and tar checks only; those stub outputs
  were discarded and are superseded by the real CI artifacts above).

**Not verified / still open**

| Item | Status |
|---|---|
| Windows MSI / NSIS install, PATH update, upgrade and uninstall | Built and install/uninstall exercised in CI; upgrade and the EnVar-plugin PATH branch were not separately exercised (stock runner uses the PowerShell fallback) |
| Linux `.deb` install + contents + desktop validation | Built and verified in CI on x64 and arm64 |
| Linux `.rpm` | Built in CI; file list validated with `rpm -qpl`; not installed into an RPM-based distro |
| Linux AppImage | Built and `--version`-smoke-tested in CI on x64 and arm64 |
| macOS `.tar.gz` / `.pkg` / `.dmg` | Built in CI on arm64 and x64; extracted tar binary smoke-tested; `.pkg` install and `.dmg` mount/install not exercised |
| Code signing / notarization (all OSes) | Hooks/docs only; never executed (no certificates/secrets configured) |
| winget manifest, Homebrew formula, Inno Setup, MSI UI, universal macOS binary | Not implemented |

## Limitations and follow-ups

- Exercise the macOS `.pkg`/`.dmg` install/uninstall path (`sudo installer -pkg ... -target /`,
  `hdiutil attach`, `pkgutil --forget`) and an RPM install on Fedora/RHEL/AlmaLinux in CI; validate
  `deb-control` with `lintian` and `loki.spec` with `rpmlint`; test a real upgrade (older MSI or
  NSIS version to newer) and the NSIS EnVar plugin path.
- Add real signing infrastructure: Authenticode/signtool in the Windows job, Apple Developer ID
  certificate import + notarytool credentials (secrets) in the macOS job, GPG keys for Linux
  packages/repos. Wire those only through CI secrets; never commit keys.
- Deferred optional formats: winget manifest, Homebrew formula, Inno Setup (`loki.iss`), MSI UI,
  universal macOS binaries.
- Pin GitHub Actions to commit SHAs (WiX is already pinned to v5 because v7 requires an
  interactive OSMF EULA).
- `Maintainer:` in `deb-control` and the RPM changelog use the placeholder
  `Loki Contributors <loki-infer@users.noreply.github.com>`; replace with real maintainer contact
  details before public distribution.
