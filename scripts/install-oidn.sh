#!/usr/bin/env bash
# Installs Intel Open Image Denoise into ~/.fframes/oidn. Path tracing in fframes::three_d uses
# it to remove grain. It is free software under the Apache License 2.0.
set -euo pipefail

version=2.5.1
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) name=arm64.macos sum=98e0aca8e7ab69e9f4f0191582a500fd8b0d9085d68662f18ab6469e934a6efd ;;
  Darwin-x86_64) name=x86_64.macos sum=a4341639005a33ce0d944bd7c771ce34de1465be7eb3189b7c3b5b0064429832 ;;
  Linux-x86_64) name=x86_64.linux sum=743c3e2aff8c220d5d70fe6cb970fb3d36f2702d2693c61d1d148e404cf37cd6 ;;
  *) echo "There is no build of Open Image Denoise for this computer." >&2; exit 1 ;;
esac

target="$HOME/.fframes/oidn"
if [ -e "$target" ]; then
  echo "$target exists already. Remove it to install again." >&2
  exit 1
fi
work=$(mktemp -d)
trap 'rm -rf "${work:?}"' EXIT
archive="oidn-$version.$name"
curl -fL --progress-bar -o "$work/oidn.tar.gz" \
  "https://github.com/RenderKit/oidn/releases/download/v$version/$archive.tar.gz"
if command -v sha256sum >/dev/null; then
  found=$(sha256sum "$work/oidn.tar.gz")
else
  found=$(shasum -a 256 "$work/oidn.tar.gz")
fi
if [ "${found%% *}" != "$sum" ]; then
  echo "The download is damaged or was changed, nothing was installed." >&2
  exit 1
fi
tar -xzf "$work/oidn.tar.gz" -C "$work"
mkdir -p "$(dirname "$target")"
mv "$work/$archive" "$target"
echo "Installed Open Image Denoise $version in $target"
