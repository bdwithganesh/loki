#!/usr/bin/env bash
# Builds Loki's macOS packaging artifacts on a macOS host.
#
#   * loki-<version>-macos-<arch>.tar.gz portable tarball (binary, docs, Loki.icns)
#   * loki-<version>-macos-<arch>.pkg   component package (pkgbuild) installing
#                                        /usr/local/bin/loki, docs and Loki.icns
#   * loki-<version>-macos-<arch>.dmg   disk image (hdiutil) containing the .pkg, README.md,
#                                        LICENSE and the icon (skipped with --skip-dmg)
#
# Signing / notarization hooks (all optional; without them the artifacts are unsigned):
#   MACOS_APP_SIGN_IDENTITY   "Developer ID Application: ..." used to codesign the loki binary
#                             (hardened runtime + timestamp) and the .dmg. When unset, the binary
#                             gets an ad-hoc signature.
#   MACOS_SIGN_IDENTITY       "Developer ID Installer: ..." used to sign the .pkg via pkgbuild.
#   MACOS_NOTARY_PROFILE      notarytool keychain profile (xcrun notarytool store-credentials).
#     - or -
#   APPLE_ID, APPLE_TEAM_ID, APPLE_APP_PASSWORD
#                             Apple ID, team ID and an app-specific password for notarytool.
#
# NOTE: this script has not been executed on macOS in the scaffolding environment (no macOS
# host, pkgbuild, productbuild or hdiutil available); see docs/PACKAGING.md for verification
# status.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

VERSION="${LOKI_BUILD_VERSION:-}"
ARCH=""
BINARY=""
OUT_DIR="${REPO_ROOT}/dist"
SKIP_DMG=0

usage() {
  cat <<'EOF'
Usage: packaging/macos/build-macos.sh [options]

Options:
  --version <ver>        Artifact version (default: $LOKI_BUILD_VERSION, leading "v"
                         stripped, else [workspace.package] version in Cargo.toml)
  --arch <arm64|x86_64>  Package architecture (default: detected from uname -m)
  --binary <path>        Prebuilt release binary (default: target/release/loki; built
                         with cargo when missing)
  --out-dir <dir>        Output directory (default: <repo>/dist)
  --skip-dmg             Build only the .pkg, not the .dmg
  -h, --help             Show this help

Signing/notarization environment variables:
  MACOS_APP_SIGN_IDENTITY  Developer ID Application identity (binary + DMG signing)
  MACOS_SIGN_IDENTITY      Developer ID Installer identity (PKG signing)
  MACOS_NOTARY_PROFILE     notarytool keychain profile
  APPLE_ID, APPLE_TEAM_ID, APPLE_APP_PASSWORD
                           notarytool Apple ID credentials (app-specific password)

Environment: LOKI_BUILD_VERSION, CARGO.
EOF
}

die() {
  echo "error: $*" >&2
  exit 1
}

need_value() {
  if [ "$2" -lt 2 ]; then
    die "option $1 requires a value"
  fi
}

while [ $# -gt 0 ]; do
  case "$1" in
    --version)  need_value "$1" "$#"; VERSION="$2"; shift 2 ;;
    --arch)     need_value "$1" "$#"; ARCH="$2"; shift 2 ;;
    --binary)   need_value "$1" "$#"; BINARY="$2"; shift 2 ;;
    --out-dir)  need_value "$1" "$#"; OUT_DIR="$2"; shift 2 ;;
    --skip-dmg) SKIP_DMG=1; shift ;;
    -h|--help)  usage; exit 0 ;;
    *)          echo "error: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

HOST_OS="$(uname -s)"
HOST_ARCH="$(uname -m)"
if [ "${HOST_OS}" != "Darwin" ]; then
  die "this script must run on macOS (Darwin); detected ${HOST_OS}. Build .pkg/.dmg on a macOS host or CI runner (for example GitHub Actions macos-14 / macos-15-intel)."
fi

for tool in pkgbuild shasum; do
  command -v "${tool}" >/dev/null 2>&1 || die "required macOS tool '${tool}' not found (install Xcode Command Line Tools: xcode-select --install)"
done

read_cargo_version() {
  awk '
    /^\[workspace\.package\]/ { in_section = 1; next }
    /^\[/ { in_section = 0 }
    in_section && /^version[[:space:]]*=/ {
      sub(/^[^"]*"/, "")
      sub(/".*$/, "")
      print
      exit
    }
  ' "${REPO_ROOT}/Cargo.toml"
}

VERSION="${VERSION#v}"
if [ -z "${VERSION}" ]; then
  VERSION="$(read_cargo_version)"
fi
if [ -z "${VERSION}" ]; then
  die "could not determine version from Cargo.toml; pass --version"
fi
case "${VERSION}" in
  [!0-9A-Za-z]*|*[!0-9A-Za-z.+_~-]*) die "invalid version '${VERSION}' (allowed: letters, digits, '.', '+', '_', '~', '-')" ;;
esac

if [ -z "${ARCH}" ]; then
  case "${HOST_ARCH}" in
    arm64|x86_64) ARCH="${HOST_ARCH}" ;;
    *) die "unsupported machine '${HOST_ARCH}'; pass --arch arm64 or --arch x86_64" ;;
  esac
fi
case "${ARCH}" in
  arm64|x86_64) ;;
  *) die "--arch must be arm64 or x86_64 (got '${ARCH}')" ;;
esac

for required in README.md LICENSE docs/PACKAGING.md assets/loki.icns; do
  [ -f "${REPO_ROOT}/${required}" ] || die "required file missing: ${REPO_ROOT}/${required}"
done

if [ -z "${BINARY}" ]; then
  BINARY="${REPO_ROOT}/target/release/loki"
  if [ ! -f "${BINARY}" ]; then
    CARGO_BIN="${CARGO:-}"
    if [ -z "${CARGO_BIN}" ]; then
      CARGO_BIN="$(command -v cargo || true)"
    fi
    if [ -z "${CARGO_BIN}" ] && [ -x "${HOME}/.cargo/bin/cargo" ]; then
      CARGO_BIN="${HOME}/.cargo/bin/cargo"
    fi
    if [ -z "${CARGO_BIN}" ]; then
      die "release binary '${BINARY}' not found and cargo was not found; build with 'cargo build --release -p loki-cli' or pass --binary"
    fi
    ( cd "${REPO_ROOT}" && "${CARGO_BIN}" build --release -p loki-cli )
  fi
fi
[ -f "${BINARY}" ] || die "binary not found: ${BINARY} (build with 'cargo build --release -p loki-cli' or pass --binary)"
BINARY="$(cd "$(dirname "${BINARY}")" && pwd)/$(basename "${BINARY}")"

if [ "${ARCH}" = "${HOST_ARCH}" ]; then
  VERSION_OUTPUT="$("${BINARY}" --version)"
  case "${VERSION_OUTPUT}" in
    *"${VERSION}"*) echo "smoke: ${VERSION_OUTPUT}" ;;
    *) die "binary printed '${VERSION_OUTPUT}', expected it to contain '${VERSION}'" ;;
  esac
else
  echo "[skip] smoke test: target arch ${ARCH} does not match host arch ${HOST_ARCH}"
fi

# ---------------------------------------------------------------------------
# Signing and notarization configuration
# ---------------------------------------------------------------------------
APP_SIGN_IDENTITY="${MACOS_APP_SIGN_IDENTITY:-}"
PKG_SIGN_IDENTITY="${MACOS_SIGN_IDENTITY:-}"
NOTARY_PROFILE="${MACOS_NOTARY_PROFILE:-}"
APPLE_ID_VALUE="${APPLE_ID:-}"
APPLE_TEAM_ID_VALUE="${APPLE_TEAM_ID:-}"
APPLE_APP_PASSWORD_VALUE="${APPLE_APP_PASSWORD:-}"

NOTARIZE=0
if [ -n "${NOTARY_PROFILE}" ]; then
  NOTARIZE=1
  if [ -n "${APPLE_ID_VALUE}" ] || [ -n "${APPLE_TEAM_ID_VALUE}" ] || [ -n "${APPLE_APP_PASSWORD_VALUE}" ]; then
    echo "[info] both MACOS_NOTARY_PROFILE and APPLE_ID/APPLE_TEAM_ID/APPLE_APP_PASSWORD are set; using MACOS_NOTARY_PROFILE"
  fi
elif [ -n "${APPLE_ID_VALUE}" ] || [ -n "${APPLE_TEAM_ID_VALUE}" ] || [ -n "${APPLE_APP_PASSWORD_VALUE}" ]; then
  if [ -z "${APPLE_ID_VALUE}" ] || [ -z "${APPLE_TEAM_ID_VALUE}" ] || [ -z "${APPLE_APP_PASSWORD_VALUE}" ]; then
    die "incomplete Apple notarization settings: set all of APPLE_ID, APPLE_TEAM_ID and APPLE_APP_PASSWORD (an app-specific password), or set MACOS_NOTARY_PROFILE instead"
  fi
  NOTARIZE=1
fi
if [ "${NOTARIZE}" -eq 1 ]; then
  [ -n "${PKG_SIGN_IDENTITY}" ] || die "notarization is configured but MACOS_SIGN_IDENTITY (Developer ID Installer) is unset; notarization requires a signed .pkg"
  if [ "${SKIP_DMG}" -eq 0 ] && [ -z "${APP_SIGN_IDENTITY}" ]; then
    die "notarizing the .dmg requires MACOS_APP_SIGN_IDENTITY (Developer ID Application) in addition to MACOS_SIGN_IDENTITY (Developer ID Installer); set both or pass --skip-dmg"
  fi
  command -v xcrun >/dev/null 2>&1 || die "xcrun is required for notarization (install Xcode Command Line Tools)"
fi
if [ -z "${PKG_SIGN_IDENTITY}" ] || [ -z "${APP_SIGN_IDENTITY}" ]; then
  echo "[warn] signing identities are not fully configured (MACOS_SIGN_IDENTITY='${PKG_SIGN_IDENTITY}', MACOS_APP_SIGN_IDENTITY='${APP_SIGN_IDENTITY}'); artifacts will be unsigned or ad-hoc signed and not notarized"
fi

notarize_and_staple() {
  local target="$1"
  local base
  base="$(basename "${target}")"
  echo "[notarize] submitting ${base} with notarytool (--wait)"
  if [ -n "${NOTARY_PROFILE}" ]; then
    xcrun notarytool submit "${target}" --keychain-profile "${NOTARY_PROFILE}" --wait
  else
    xcrun notarytool submit "${target}" \
      --apple-id "${APPLE_ID_VALUE}" \
      --team-id "${APPLE_TEAM_ID_VALUE}" \
      --password "${APPLE_APP_PASSWORD_VALUE}" \
      --wait
  fi
  echo "[notarize] stapling ${base}"
  xcrun stapler staple "${target}"
  xcrun stapler validate "${target}"
  echo "[notarize] ${base} notarized and stapled"
}

mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/loki-pkg.XXXXXX")"
cleanup() {
  rm -rf "${WORK}"
}
trap cleanup EXIT

write_checksum() {
  local file="$1" dir base
  dir="$(dirname "${file}")"
  base="$(basename "${file}")"
  ( cd "${dir}" && shasum -a 256 "${base}" > "${base}.sha256" )
}

ARTIFACTS=()

# ---------------------------------------------------------------------------
# Staging: /usr/local/bin/loki, docs and the icon under /usr/local/share/loki
# ---------------------------------------------------------------------------
STAGE="${WORK}/pkgroot"
install -d "${STAGE}/usr/local/bin" "${STAGE}/usr/local/share/doc/loki" "${STAGE}/usr/local/share/loki"
install -m 0755 "${BINARY}" "${STAGE}/usr/local/bin/loki"
install -m 0644 "${REPO_ROOT}/README.md" "${STAGE}/usr/local/share/doc/loki/README.md"
install -m 0644 "${REPO_ROOT}/LICENSE" "${STAGE}/usr/local/share/doc/loki/LICENSE"
install -m 0644 "${REPO_ROOT}/docs/PACKAGING.md" "${STAGE}/usr/local/share/doc/loki/PACKAGING.md"
install -m 0644 "${REPO_ROOT}/assets/loki.icns" "${STAGE}/usr/local/share/loki/loki.icns"
STAGED_BINARY="${STAGE}/usr/local/bin/loki"

if [ -n "${APP_SIGN_IDENTITY}" ]; then
  command -v codesign >/dev/null 2>&1 || die "MACOS_APP_SIGN_IDENTITY is set but codesign was not found (install Xcode Command Line Tools)"
  echo "[sign] codesign loki with '${APP_SIGN_IDENTITY}' (hardened runtime, timestamp)"
  codesign --force --options runtime --timestamp --sign "${APP_SIGN_IDENTITY}" "${STAGED_BINARY}"
  codesign --verify --strict "${STAGED_BINARY}"
elif command -v codesign >/dev/null 2>&1; then
  echo "[sign] MACOS_APP_SIGN_IDENTITY not set; applying an ad-hoc signature to loki (runs locally, not trusted for distribution)"
  codesign --force --sign - "${STAGED_BINARY}"
  codesign --verify --strict "${STAGED_BINARY}"
else
  echo "[warn] codesign not found; loki binary left unsigned"
fi

# ---------------------------------------------------------------------------
# 0. Portable tarball: loki-<version>-macos-<arch>.tar.gz
# ---------------------------------------------------------------------------
TAR_TOP="loki-${VERSION}-macos-${ARCH}"
TAR_DIR="${WORK}/tar"
install -d "${TAR_DIR}/${TAR_TOP}/docs"
install -m 0755 "${BINARY}" "${TAR_DIR}/${TAR_TOP}/loki"
install -m 0644 "${REPO_ROOT}/README.md" "${TAR_DIR}/${TAR_TOP}/README.md"
install -m 0644 "${REPO_ROOT}/LICENSE" "${TAR_DIR}/${TAR_TOP}/LICENSE"
install -m 0644 "${REPO_ROOT}/docs/PACKAGING.md" "${TAR_DIR}/${TAR_TOP}/docs/PACKAGING.md"
install -m 0644 "${REPO_ROOT}/assets/loki.icns" "${TAR_DIR}/${TAR_TOP}/Loki.icns"
TAR_NAME="${TAR_TOP}.tar.gz"
TAR_PATH="${OUT_DIR}/${TAR_NAME}"
rm -f "${TAR_PATH}"
COPYFILE_DISABLE=1 tar -C "${TAR_DIR}" -czf "${TAR_PATH}" "${TAR_TOP}"
tar -tzf "${TAR_PATH}" >/dev/null
write_checksum "${TAR_PATH}"
ARTIFACTS+=("${TAR_PATH}")
echo "[tar.gz] ${TAR_NAME}"

# ---------------------------------------------------------------------------
# 1. Component package (.pkg) via pkgbuild
# ---------------------------------------------------------------------------
PKG_NAME="loki-${VERSION}-macos-${ARCH}.pkg"
PKG_PATH="${OUT_DIR}/${PKG_NAME}"
rm -f "${PKG_PATH}"
PKGBUILD_ARGS=(
  --root "${STAGE}"
  --identifier "org.loki-infer.loki"
  --version "${VERSION}"
  --install-location "/"
  --ownership recommended
)
if [ -n "${PKG_SIGN_IDENTITY}" ]; then
  echo "[pkg] pkgbuild (signed with '${PKG_SIGN_IDENTITY}')"
  PKGBUILD_ARGS+=(--sign "${PKG_SIGN_IDENTITY}")
else
  echo "[pkg] pkgbuild (unsigned; set MACOS_SIGN_IDENTITY to sign)"
fi
pkgbuild "${PKGBUILD_ARGS[@]}" "${PKG_PATH}"
[ -s "${PKG_PATH}" ] || die "pkgbuild did not produce a non-empty package at ${PKG_PATH}"
echo "[pkg] payload files:"
pkgutil --payload-files "${PKG_PATH}" 2>/dev/null | sed 's/^/  /' || echo "  (payload listing not available for this package format)"
if [ -n "${PKG_SIGN_IDENTITY}" ]; then
  pkgutil --check-signature "${PKG_PATH}"
fi
if [ "${NOTARIZE}" -eq 1 ]; then
  notarize_and_staple "${PKG_PATH}"
fi
write_checksum "${PKG_PATH}"
ARTIFACTS+=("${PKG_PATH}")
echo "[pkg] ${PKG_NAME}"

# ---------------------------------------------------------------------------
# 2. Disk image (.dmg) via hdiutil
# ---------------------------------------------------------------------------
if [ "${SKIP_DMG}" -eq 1 ]; then
  echo "[skip] DMG disabled with --skip-dmg"
else
  command -v hdiutil >/dev/null 2>&1 || die "hdiutil not found; required to build the .dmg (or pass --skip-dmg)"
  DMG_NAME="loki-${VERSION}-macos-${ARCH}.dmg"
  DMG_PATH="${OUT_DIR}/${DMG_NAME}"
  DMG_ROOT="${WORK}/dmg"
  install -d "${DMG_ROOT}"
  cp "${PKG_PATH}" "${DMG_ROOT}/${PKG_NAME}"
  cp "${REPO_ROOT}/README.md" "${DMG_ROOT}/README.md"
  cp "${REPO_ROOT}/LICENSE" "${DMG_ROOT}/LICENSE"
  cp "${REPO_ROOT}/assets/loki.icns" "${DMG_ROOT}/Loki.icns"
  cp "${REPO_ROOT}/assets/loki.icns" "${DMG_ROOT}/.VolumeIcon.icns"
  if command -v SetFile >/dev/null 2>&1; then
    SetFile -c icnC "${DMG_ROOT}/.VolumeIcon.icns" || true
    SetFile -a C "${DMG_ROOT}" || true
  fi
  rm -f "${DMG_PATH}"
  echo "[dmg] hdiutil create ${DMG_NAME}"
  hdiutil create -volname "Loki ${VERSION}" -srcfolder "${DMG_ROOT}" -ov -format UDZO "${DMG_PATH}"
  [ -s "${DMG_PATH}" ] || die "hdiutil did not produce ${DMG_PATH}"
  hdiutil verify "${DMG_PATH}" >/dev/null
  if [ -n "${APP_SIGN_IDENTITY}" ]; then
    echo "[sign] codesign DMG with '${APP_SIGN_IDENTITY}'"
    codesign --force --timestamp --sign "${APP_SIGN_IDENTITY}" "${DMG_PATH}"
    codesign --verify --strict "${DMG_PATH}"
  else
    echo "[warn] MACOS_APP_SIGN_IDENTITY not set; DMG is unsigned"
  fi
  if [ "${NOTARIZE}" -eq 1 ]; then
    notarize_and_staple "${DMG_PATH}"
  fi
  write_checksum "${DMG_PATH}"
  ARTIFACTS+=("${DMG_PATH}")
  echo "[dmg] ${DMG_NAME}"
fi

echo "Loki ${VERSION} (macOS ${ARCH}) artifacts in ${OUT_DIR}:"
for artifact in "${ARTIFACTS[@]}"; do
  size="$(wc -c < "${artifact}" | tr -d '[:space:]')"
  hash="$(awk '{print $1}' "${artifact}.sha256")"
  echo "  $(basename "${artifact}")  (${size} bytes, sha256 ${hash})"
done
if [ -z "${PKG_SIGN_IDENTITY}" ] || [ -z "${APP_SIGN_IDENTITY}" ] || [ "${NOTARIZE}" -eq 0 ]; then
  echo "NOTE: one or more artifacts are unsigned and/or not notarized; see docs/PACKAGING.md for signing and notarization."
fi
