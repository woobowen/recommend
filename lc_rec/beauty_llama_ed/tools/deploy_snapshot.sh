#!/usr/bin/env bash
set -euo pipefail
tools_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
rev="$(git rev-parse "$1^{commit}")"
tmp=/mnt/c/Users/lenovo/AppData/Local/Temp
root=/data/bwwu/lc-rec/beauty-llama-ed-20261203
host=new-server
ssh=/mnt/c/Windows/System32/OpenSSH/ssh.exe
scp=/mnt/c/Windows/System32/OpenSSH/scp.exe
pkg="$tmp/letter-beauty-ed-$rev.tgz"
if [[ ! -f "$pkg" ]]; then python3 "$tools_dir/export_snapshot.py" "$rev" "$pkg"; fi
"$ssh" -o BatchMode=yes "$host" "umask 077; mkdir -p $root/releases $root/transport; test ! -e $root/releases/$rev"
"$scp" -o BatchMode=yes "$(wslpath -w "$pkg")" "$host:$root/transport/$rev.tgz"
"$ssh" -o BatchMode=yes "$host" "umask 077; mkdir $root/releases/$rev && tar -xzf $root/transport/$rev.tgz -C $root/releases/$rev && cd $root/releases/$rev && sha256sum -c --quiet SOURCE.sha256 && chmod -R a-w . && sha256sum SOURCE.sha256"
