# Loki RPM spec file (RPM 4.14+).
#
# Built by packaging/linux/build-linux.sh, which stages the prebuilt release binary and
# documentation under a staging root and passes the loki_* macros below:
#
#   rpmbuild -bb \
#     --define "_topdir <work>/rpm" \
#     --define "loki_version 0.1.0" \
#     --define "loki_release 1" \
#     --define "loki_staging_dir <work>/stage" \
#     packaging/linux/loki.spec
#
# Staging layout expected by %install:
#   <loki_staging_dir>/usr/bin/loki
#   <loki_staging_dir>/usr/share/doc/loki/{README.md,LICENSE,PACKAGING.md}
#   <loki_staging_dir>/usr/share/applications/loki.desktop
#   <loki_staging_dir>/usr/share/icons/hicolor/{scalable/apps/loki.svg,<size>x<size>/apps/loki.png}
#
# The binary is prebuilt by Cargo (release, stripped), so no build requirements or
# debuginfo subpackage are needed and RPM's post-install binary rewriting is disabled.

%global debug_package %{nil}
%global __os_install_post %{nil}

%{!?loki_version: %global loki_version 0.1.0}
%{!?loki_release: %global loki_release 1}
%{!?loki_staging_dir: %global loki_staging_dir %{_topdir}/staging}

Name:           loki
Version:        %{loki_version}
Release:        %{loki_release}%{?dist}
Summary:        Pure-Rust GGUF LLM inference engine, server and CLI
License:        MIT
URL:            https://github.com/bdwithganesh/loki

%description
Loki is a pure-Rust GGUF large language model inference engine with an
OpenAI/Anthropic/llama.cpp-compatible HTTP server and a command-line
interface (loki). It runs on the CPU, using AVX2+FMA kernels on x86_64 with
a portable scalar fallback, and on the GPU through wgpu (Vulkan).

%prep
# Nothing to unpack: the release binary and documentation are staged by
# packaging/linux/build-linux.sh before rpmbuild is invoked.

%build
# The binary is built ahead of time with: cargo build --release -p loki-cli

%install
rm -rf %{buildroot}
install -d %{buildroot}%{_bindir}
install -d %{buildroot}%{_docdir}/loki
install -m 0755 %{loki_staging_dir}/usr/bin/loki %{buildroot}%{_bindir}/loki
install -m 0644 %{loki_staging_dir}/usr/share/doc/loki/README.md %{buildroot}%{_docdir}/loki/README.md
install -m 0644 %{loki_staging_dir}/usr/share/doc/loki/LICENSE %{buildroot}%{_docdir}/loki/LICENSE
install -m 0644 %{loki_staging_dir}/usr/share/doc/loki/PACKAGING.md %{buildroot}%{_docdir}/loki/PACKAGING.md
install -d %{buildroot}%{_datadir}/applications %{buildroot}%{_datadir}/icons/hicolor/scalable/apps
install -m 0644 %{loki_staging_dir}/usr/share/applications/loki.desktop %{buildroot}%{_datadir}/applications/loki.desktop
install -m 0644 %{loki_staging_dir}/usr/share/icons/hicolor/scalable/apps/loki.svg %{buildroot}%{_datadir}/icons/hicolor/scalable/apps/loki.svg
for size in 16 24 32 48 64 128 256 512; do
  install -d %{buildroot}%{_datadir}/icons/hicolor/${size}x${size}/apps
  install -m 0644 %{loki_staging_dir}/usr/share/icons/hicolor/${size}x${size}/apps/loki.png %{buildroot}%{_datadir}/icons/hicolor/${size}x${size}/apps/loki.png
done

%files
%{_bindir}/loki
%dir %{_docdir}/loki
%{_docdir}/loki/README.md
%{_docdir}/loki/LICENSE
%{_docdir}/loki/PACKAGING.md
%{_datadir}/applications/loki.desktop
%{_datadir}/icons/hicolor/scalable/apps/loki.svg
%{_datadir}/icons/hicolor/16x16/apps/loki.png
%{_datadir}/icons/hicolor/24x24/apps/loki.png
%{_datadir}/icons/hicolor/32x32/apps/loki.png
%{_datadir}/icons/hicolor/48x48/apps/loki.png
%{_datadir}/icons/hicolor/64x64/apps/loki.png
%{_datadir}/icons/hicolor/128x128/apps/loki.png
%{_datadir}/icons/hicolor/256x256/apps/loki.png
%{_datadir}/icons/hicolor/512x512/apps/loki.png

%changelog
* Wed Dec 30 2026 Loki Contributors <loki-infer@users.noreply.github.com> - 0.1.1-1
- Faster Muse-Glimmer 1.5 30B, native installers.

* Sun Dec 20 2026 Loki Contributors <loki-infer@users.noreply.github.com> - 0.1.0-1
- Initial packaging scaffolding (portable binary, documentation).
