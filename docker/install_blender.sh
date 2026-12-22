#!/bin/bash
# Install Blender 5.0.1 (the exact build the MoMoBench verifier was developed against) into /opt/blender.
set -euo pipefail
version=5.0.1
filename="blender-${version}-linux-x64.tar.xz"
checksum=8019580ee1b7262e505f4196a00237ccf743c88d205b38d34201510676e60b09
curl --fail --location --retry 3 "https://download.blender.org/release/Blender5.0/${filename}" -o "/tmp/${filename}" || \
    curl --fail --location --retry 3 "https://mirrors.ocf.berkeley.edu/blender/release/Blender5.0/${filename}" -o "/tmp/${filename}"
cd /tmp
printf '%s  %s\n' "$checksum" "$filename" | sha256sum --check -
mkdir -p /opt/blender
tar -xJf "$filename" --strip-components=1 -C /opt/blender
rm "/tmp/${filename}"
/opt/blender/blender --background --factory-startup --python-exit-code 2 \
    --python-expr 'import bpy; assert bpy.app.version == (5, 0, 1), bpy.app.version_string; print(bpy.app.version_string)'
