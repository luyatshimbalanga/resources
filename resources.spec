%bcond_with check
%global app_id org.gnome.Resources

Name:           resources
Version:        51.0
Release:        2.copr2%{?dist}
Summary:        Monitor system resources and processes
License:        GPL-3.0-or-later
URL:            https://gitlab.gnome.org/GNOME/Incubator/resources
Source0:        https://github.com/luyatshimbalanga/resources/archive/refs/tags/%{version}.tar.gz#/%{name}-%{version}.tar.gz

ExclusiveArch:  %{rust_arches}
ExcludeArch:    %{ix86}
BuildRequires:  appstream
BuildRequires:  cargo-rpm-macros
BuildRequires:  cargo
BuildRequires:  desktop-file-utils
BuildRequires:  gettext
BuildRequires:  git-core
BuildRequires:  itstool
BuildRequires:  meson
BuildRequires:  pkgconfig(gio-2.0) >= 2.66
BuildRequires:  pkgconfig(glib-2.0) >= 2.66
BuildRequires:  pkgconfig(gtk4) >= 4.12
BuildRequires:  pkgconfig(libadwaita-1) >= 1.8
BuildRequires:  pkgconfig(libsoup-3.0)
BuildRequires:  rust >= 1.93

Requires:       dmidecode
Requires:       hicolor-icon-theme
Requires:       polkit

%description
Resources is a system monitor written in Rust using GTK 4 and libadwaita.
It displays CPU, memory, GPU, network, storage, and battery usage and
lets users inspect and manage running applications and processes.

%prep
%autosetup -n %{name}-%{version} -p1
# Resolve dependencies against the Fedora registry.
rm -f Cargo.lock
sed -i "/cargo_env.append('CARGO_HOME',/d" src/meson.build
sed -i 's/^strip = true$/strip = false/' Cargo.toml lib/process_data/Cargo.toml
%cargo_prep

%generate_buildrequires
%cargo_generate_buildrequires -t
(
    cd lib/process_data
    %cargo_generate_buildrequires -t
)

%build
export CARGO_HOME="$PWD/.cargo"
export CARGO_NET_OFFLINE=true
export RUSTFLAGS="%{build_rustflags}"
%meson -Dprofile=release
%meson_build

%install
%meson_install
%find_lang %{name} --with-gnome

%check
%if %{with check}
export CARGO_HOME="$PWD/.cargo"
export CARGO_NET_OFFLINE=true
export RUSTFLAGS="%{build_rustflags}"
%meson_test
%endif
appstreamcli validate --no-net %{buildroot}%{_metainfodir}/%{app_id}.metainfo.xml
desktop-file-validate %{buildroot}%{_datadir}/applications/%{app_id}.desktop

%files -f %{name}.lang
%license LICENSE
%doc README.md
%{_bindir}/%{name}
%{_libexecdir}/%{name}/
%{_datadir}/%{name}/
%{_datadir}/applications/%{app_id}.desktop
%{_datadir}/glib-2.0/schemas/%{app_id}.gschema.xml
%{_datadir}/icons/hicolor/scalable/apps/%{app_id}.svg
%{_datadir}/icons/hicolor/symbolic/apps/%{app_id}-symbolic.svg
%{_datadir}/polkit-1/actions/%{app_id}.policy
%{_metainfodir}/%{app_id}.metainfo.xml

%changelog
* Sat Dec 26 2026 COPR packaging - 51.0-2.copr2
- Resolve development dependencies for offline Cargo builds

* Sat Dec 26 2026 COPR packaging - 51.0-2.copr1
- Use mirrored releases and RPM-packaged Rust crates for offline builds
