#!/usr/bin/env bash
# Builds Loki's Linux packaging artifacts.
#
#   * loki-<version>-linux-<arch>.tar.gz          (always)
#   * loki_<version>_<arch>.deb                   (requires dpkg-deb; built from
#                                                  packaging/linux/deb-control)
#   * loki-<version>-<release>.<arch>.rpm         (requires rpmbuild; built from
#                                                  packaging/linux/loki.spec)
#   * loki-<version>-linux-<arch>.AppImage        (requires appimagetool)
#
# The .deb, .rpm and AppImage carry the icons (assets/icon.svg + assets/icons/
# loki-<size>.png), the desktop entry (packaging/linux/loki.desktop) and docs.
# Every artifact gets a sha256sum-compatible "<name>.sha256" file in the output directory.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

VERSION="${LOKI_BUILD_VERSION:-}"
ARCH=""
BINARY=""
OUT_DIR="${REPO_ROOT}/dist"
RELEASE="${LOKI_RPM_RELEASE:-1}"
MAINTAINER="${LOKI_MAINTAINER:-Loki Contributors <loki-infer@users.noreply.github.com>}"
STRICT=0

usage() {
  cat <<'EOF'
Usage: packaging/linux/build-linux.sh [options]

Options:
  --version <ver>       Artifact version (default: $LOKI_BUILD_VERSION, leading "v"
                        stripped, else [workspace.package] version in Cargo.toml)
  --arch <amd64|arm64>  Package architecture (default: detected from uname -m)
  --binary <path>       Prebuilt release binary (default: target/release/loki; built
                        with cargo when missing)
  --out-dir <dir>       Output directory (default: <repo>/dist)
  --release <n>         RPM release number (default: $LOKI_RPM_RELEASE or 1)
  --maintainer <text>   Maintainer field for the .deb (default: $LOKI_MAINTAINER or
                        "Loki Contributors <loki-infer@users.noreply.github.com>")
  --strict              Fail instead of skipping optional artifacts when dpkg-deb,
                        rpmbuild or appimagetool is unavailable
  -h, --help            Show this help

Environment: LOKI_BUILD_VERSION, LOKI_MAINTAINER, LOKI_RPM_RELEASE, CARGO,
APPIMAGETOOL (path to appimagetool; default: found on PATH).
EOF
}

die() {
  echo "error: $*" >&2
  exit 1
}

need_value() {
  # $1 = option name, $2 = remaining argument count
  if [ "$2" -lt 2 ]; then
    die "option $1 requires a value"
  fi
}

skip_optional() {
  if [ "${STRICT}" -eq 1 ]; then
    die "$1 (--strict)"
  fi
  echo "[skip] $1"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --version)    need_value "$1" "$#"; VERSION="$2"; shift 2 ;;
    --arch)       need_value "$1" "$#"; ARCH="$2"; shift 2 ;;
    --binary)     need_value "$1" "$#"; BINARY="$2"; shift 2 ;;
    --out-dir)    need_value "$1" "$#"; OUT_DIR="$2"; shift 2 ;;
    --release)    need_value "$1" "$#"; RELEASE="$2"; shift 2 ;;
    --maintainer) need_value "$1" "$#"; MAINTAINER="$2"; shift 2 ;;
    --strict)     STRICT=1; shift ;;
    -h|--help)    usage; exit 0 ;;
    *)            echo "error: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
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
case "${RELEASE}" in
  ''|*[!0-9A-Za-z.]*) die "invalid RPM release '${RELEASE}'" ;;
esac

if [ -z "${ARCH}" ]; then
  case "$(uname -m)" in
    x86_64|amd64) ARCH="amd64" ;;
    aarch64|arm64) ARCH="arm64" ;;
    *) die "unsupported machine '$(uname -m)'; pass --arch amd64 or --arch arm64" ;;
  esac
fi
case "${ARCH}" in
  amd64) RPM_TARGET="x86_64" ;;
  arm64) RPM_TARGET="aarch64" ;;
  *) die "--arch must be amd64 or arm64 (got '${ARCH}')" ;;
esac

for required in README.md LICENSE docs/PACKAGING.md packaging/linux/deb-control packaging/linux/loki.spec packaging/linux/loki.desktop assets/icon.svg assets/icons/loki-16.png assets/icons/loki-24.png assets/icons/loki-32.png assets/icons/loki-48.png assets/icons/loki-64.png assets/icons/loki-128.png assets/icons/loki-256.png assets/icons/loki-512.png; do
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

mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/loki-pkg.XXXXXX")"
cleanup() {
  rm -rf "${WORK}"
}
trap cleanup EXIT

if command -v sha256sum >/dev/null 2>&1; then
  HASHER="sha256sum"
elif command -v shasum >/dev/null 2>&1; then
  HASHER="shasum -a 256"
else
  die "neither sha256sum nor shasum is available to compute checksums"
fi

write_checksum() {
  local file="$1" dir base
  dir="$(dirname "${file}")"
  base="$(basename "${file}")"
  # shellcheck disable=SC2086
  ( cd "${dir}" && ${HASHER} "${base}" > "${base}.sha256" )
}

# Installs icons and the desktop entry under `root` (the /usr tree of a package
# or AppDir).
install_icons_and_desktop() {
  local root="$1" size
  install -d "${root}/usr/share/applications" "${root}/usr/share/icons/hicolor/scalable/apps"
  install -m 0644 "${REPO_ROOT}/packaging/linux/loki.desktop" "${root}/usr/share/applications/loki.desktop"
  install -m 0644 "${REPO_ROOT}/assets/icon.svg" "${root}/usr/share/icons/hicolor/scalable/apps/loki.svg"
  for size in 16 24 32 48 64 128 256 512; do
    install -d "${root}/usr/share/icons/hicolor/${size}x${size}/apps"
    install -m 0644 "${REPO_ROOT}/assets/icons/loki-${size}.png" \
      "${root}/usr/share/icons/hicolor/${size}x${size}/apps/loki.png"
  done
}

ARTIFACTS=()

# ---------------------------------------------------------------------------
# Staging root shared by the .deb and .rpm payloads
# ---------------------------------------------------------------------------
STAGE="${WORK}/stage"
install -d "${STAGE}/usr/bin" "${STAGE}/usr/share/doc/loki"
install -m 0755 "${BINARY}" "${STAGE}/usr/bin/loki"
install -m 0644 "${REPO_ROOT}/README.md" "${STAGE}/usr/share/doc/loki/README.md"
install -m 0644 "${REPO_ROOT}/LICENSE" "${STAGE}/usr/share/doc/loki/LICENSE"
install -m 0644 "${REPO_ROOT}/docs/PACKAGING.md" "${STAGE}/usr/share/doc/loki/PACKAGING.md"
install_icons_and_desktop "${STAGE}"

# Native smoke test: only when the target arch matches the Linux host running this script.
HOST_OS="$(uname -s)"
HOST_ARCH="$(uname -m)"
ARCH_MATCHES=0
if [ "${HOST_OS}" = "Linux" ]; then
  case "${ARCH}:${HOST_ARCH}" in
    amd64:x86_64|arm64:aarch64|arm64:arm64) ARCH_MATCHES=1 ;;
  esac
fi
if [ "${ARCH_MATCHES}" -eq 1 ]; then
  VERSION_OUTPUT="$("${STAGE}/usr/bin/loki" --version)"
  case "${VERSION_OUTPUT}" in
    *"${VERSION}"*) echo "smoke: ${VERSION_OUTPUT}" ;;
    *) die "staged binary printed '${VERSION_OUTPUT}', expected it to contain '${VERSION}'" ;;
  esac
else
  echo "[skip] smoke test: target ${ARCH} does not match host ${HOST_OS}/${HOST_ARCH}"
fi

# ---------------------------------------------------------------------------
# 1. Portable tar.gz: loki-<version>-linux-<arch>/{loki,README.md,LICENSE,docs/PACKAGING.md}
# ---------------------------------------------------------------------------
TAR_TOP="loki-${VERSION}-linux-${ARCH}"
TAR_DIR="${WORK}/tar"
install -d "${TAR_DIR}/${TAR_TOP}/docs"
install -m 0755 "${BINARY}" "${TAR_DIR}/${TAR_TOP}/loki"
install -m 0644 "${REPO_ROOT}/README.md" "${TAR_DIR}/${TAR_TOP}/README.md"
install -m 0644 "${REPO_ROOT}/LICENSE" "${TAR_DIR}/${TAR_TOP}/LICENSE"
install -m 0644 "${REPO_ROOT}/docs/PACKAGING.md" "${TAR_DIR}/${TAR_TOP}/docs/PACKAGING.md"

TAR_NAME="${TAR_TOP}.tar.gz"
TAR_PATH="${OUT_DIR}/${TAR_NAME}"
tar -C "${TAR_DIR}" -czf "${TAR_PATH}" "${TAR_TOP}"
tar -tzf "${TAR_PATH}" >/dev/null
write_checksum "${TAR_PATH}"
ARTIFACTS+=("${TAR_PATH}")
echo "[tar.gz] ${TAR_NAME}"

# ---------------------------------------------------------------------------
# 2. Debian package (.deb) via dpkg-deb
# ---------------------------------------------------------------------------
write_debian_copyright() {
  local dest="$1"
  cat > "${dest}" <<'EOF'
Format: https://www.debian.org/doc/packaging-manuals/copyright-format/1.0/
Upstream-Name: Loki
Upstream-Contact: Loki Contributors
Source: https://github.com/bdwithganesh/loki

Files: *
Copyright: Loki Contributors
License: MIT
 The upstream LICENSE file (MIT) is bundled in /usr/share/doc/loki/LICENSE.
EOF
}

DEB_NAME="loki_${VERSION}_${ARCH}.deb"
if command -v dpkg-deb >/dev/null 2>&1; then
  DEB_ROOT="${WORK}/deb"
  install -d "${DEB_ROOT}/DEBIAN" "${DEB_ROOT}/usr/bin" "${DEB_ROOT}/usr/share/doc/loki"
  install -m 0755 "${BINARY}" "${DEB_ROOT}/usr/bin/loki"
  install -m 0644 "${REPO_ROOT}/README.md" "${DEB_ROOT}/usr/share/doc/loki/README.md"
  install -m 0644 "${REPO_ROOT}/LICENSE" "${DEB_ROOT}/usr/share/doc/loki/LICENSE"
  install -m 0644 "${REPO_ROOT}/docs/PACKAGING.md" "${DEB_ROOT}/usr/share/doc/loki/PACKAGING.md"
  install_icons_and_desktop "${DEB_ROOT}"
  write_debian_copyright "${DEB_ROOT}/usr/share/doc/loki/copyright"
  chmod 0644 "${DEB_ROOT}/usr/share/doc/loki/copyright"

  INSTALLED_SIZE="$(du -sk "${DEB_ROOT}/usr" | cut -f1)"
  ESCAPED_MAINTAINER="${MAINTAINER//&/\\&}"
  ESCAPED_MAINTAINER="${ESCAPED_MAINTAINER//|/\\|}"
  sed \
    -e "s/@VERSION@/${VERSION}/g" \
    -e "s/@ARCH@/${ARCH}/g" \
    -e "s/@INSTALLED_SIZE@/${INSTALLED_SIZE}/g" \
    -e "s|@MAINTAINER@|${ESCAPED_MAINTAINER}|g" \
    "${SCRIPT_DIR}/deb-control" > "${DEB_ROOT}/DEBIAN/control"
  chmod 0644 "${DEB_ROOT}/DEBIAN/control"
  find "${DEB_ROOT}" -type d -exec chmod 0755 {} +

  DEB_PATH="${OUT_DIR}/${DEB_NAME}"
  if dpkg-deb --help 2>&1 | grep -q -- '--root-owner-group'; then
    dpkg-deb --root-owner-group --build "${DEB_ROOT}" "${DEB_PATH}"
  else
    dpkg-deb --build "${DEB_ROOT}" "${DEB_PATH}"
  fi
  dpkg-deb --info "${DEB_PATH}" >/dev/null
  dpkg-deb --contents "${DEB_PATH}" >/dev/null
  write_checksum "${DEB_PATH}"
  ARTIFACTS+=("${DEB_PATH}")
  echo "[deb] ${DEB_NAME}"
else
  skip_optional "dpkg-deb not found; .deb not built (install dpkg/dpkg-dev)"
fi

# ---------------------------------------------------------------------------
# 3. RPM package (.rpm) via rpmbuild + packaging/linux/loki.spec
# ---------------------------------------------------------------------------
if command -v rpmbuild >/dev/null 2>&1; then
  RPM_TOP="${WORK}/rpm"
  install -d "${RPM_TOP}/BUILD" "${RPM_TOP}/BUILDROOT" "${RPM_TOP}/RPMS" "${RPM_TOP}/SOURCES" "${RPM_TOP}/SPECS" "${RPM_TOP}/SRPMS"
  rpmbuild -bb --quiet \
    --define "_topdir ${RPM_TOP}" \
    --define "loki_version ${VERSION}" \
    --define "loki_release ${RELEASE}" \
    --define "loki_staging_dir ${STAGE}" \
    --target "${RPM_TARGET}" \
    "${SCRIPT_DIR}/loki.spec"
  RPM_FILE="$(find "${RPM_TOP}/RPMS" -type f -name 'loki-*.rpm' | sort | head -n 1)"
  [ -n "${RPM_FILE}" ] || die "rpmbuild finished without producing an .rpm under ${RPM_TOP}/RPMS"
  cp "${RPM_FILE}" "${OUT_DIR}/"
  RPM_OUT="${OUT_DIR}/$(basename "${RPM_FILE}")"
  write_checksum "${RPM_OUT}"
  ARTIFACTS+=("${RPM_OUT}")
  echo "[rpm] $(basename "${RPM_OUT}")"
else
  skip_optional "rpmbuild not found; .rpm not built (install rpm-build on Fedora/RHEL or rpm on Debian/Ubuntu)"
fi

# ---------------------------------------------------------------------------
# 4. AppImage via appimagetool
# ---------------------------------------------------------------------------
if [ -n "${APPIMAGETOOL:-}" ] || command -v appimagetool >/dev/null 2>&1; then
  APPIMAGETOOL="${APPIMAGETOOL:-$(command -v appimagetool)}"
  command -v "${APPIMAGETOOL}" >/dev/null 2>&1 || die "APPIMAGETOOL is not executable: ${APPIMAGETOOL}"
  APPIMAGE_NAME="loki-${VERSION}-linux-${ARCH}.AppImage"
  APPIMAGETOOL_OUT="${OUT_DIR}/${APPIMAGE_NAME}"
  APPDIR="${WORK}/Loki.AppDir"
  install -d "${APPDIR}/usr/bin" "${APPDIR}/usr/share/doc/loki"
  install -m 0755 "${BINARY}" "${APPDIR}/usr/bin/loki"
  install -m 0644 "${REPO_ROOT}/README.md" "${APPDIR}/usr/share/doc/loki/README.md"
  install -m 0644 "${REPO_ROOT}/LICENSE" "${APPDIR}/usr/share/doc/loki/LICENSE"
  install -m 0644 "${REPO_ROOT}/docs/PACKAGING.md" "${APPDIR}/usr/share/doc/loki/PACKAGING.md"
  install_icons_and_desktop "${APPDIR}"
  install -m 0644 "${REPO_ROOT}/packaging/linux/loki.desktop" "${APPDIR}/loki.desktop"
  install -m 0644 "${REPO_ROOT}/assets/icons/loki-256.png" "${APPDIR}/loki.png"
  install -m 0644 "${REPO_ROOT}/assets/icons/loki-256.png" "${APPDIR}/.DirIcon"
  cat > "${APPDIR}/AppRun" <<'EOF'
#!/bin/sh
HERE="$(dirname "$(readlink -f "$0")")"
export PATH="$HERE/usr/bin:$PATH"
exec "$HERE/usr/bin/loki" "$@"
EOF
  chmod 0755 "${APPDIR}/AppRun"
  APPIMAGE_ARCH="x86_64"
  if [ "${ARCH}" = "arm64" ]; then APPIMAGE_ARCH="aarch64"; fi
  rm -f "${APPIMAGETOOL_OUT}"
  if ! APPIMAGE_EXTRACT_AND_RUN=1 ARCH="${APPIMAGE_ARCH}" "${APPIMAGETOOL}" \
      --no-appstream "${APPDIR}" "${APPIMAGETOOL_OUT}"; then
    rm -f "${APPIMAGETOOL_OUT}"
    APPIMAGE_EXTRACT_AND_RUN=1 ARCH="${APPIMAGE_ARCH}" "${APPIMAGETOOL}" \
      "${APPDIR}" "${APPIMAGETOOL_OUT}"
  fi
  [ -s "${APPIMAGETOOL_OUT}" ] || die "appimagetool did not produce ${APPIMAGETOOL_OUT}"
  chmod 0755 "${APPIMAGETOOL_OUT}"
  if [ "${ARCH_MATCHES}" -eq 1 ]; then
    APPIMAGE_VERSION="$(cd "${WORK}" && APPIMAGE_EXTRACT_AND_RUN=1 "${APPIMAGETOOL_OUT}" --version)"
    case "${APPIMAGE_VERSION}" in
      *"${VERSION}"*) echo "smoke: AppImage ${APPIMAGE_VERSION}" ;;
      *) die "AppImage printed '${APPIMAGE_VERSION}', expected it to contain '${VERSION}'" ;;
    esac
  fi
  write_checksum "${APPIMAGETOOL_OUT}"
  ARTIFACTS+=("${APPIMAGETOOL_OUT}")
  echo "[appimage] ${APPIMAGE_NAME}"
else
  skip_optional "appimagetool not found; .AppImage not built (install appimagetool or set APPIMAGETOOL)"
fi

echo "Loki ${VERSION} (${ARCH}) artifacts in ${OUT_DIR}:"
for artifact in "${ARTIFACTS[@]}"; do
  size="$(wc -c < "${artifact}" | tr -d '[:space:]')"
  hash="$(awk '{print $1}' "${artifact}.sha256")"
  echo "  $(basename "${artifact}")  (${size} bytes, sha256 ${hash})"
done
