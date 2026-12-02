#!/bin/sh
# Opens the menu that reproduces the paper's results. Run ./StringArt-Linux.sh in a terminal,
# or double-click it and choose "Run in Terminal". Options are passed on (try --help).
cd "$(dirname "$0")" || exit 1
fail() { printf '\n%s\n' "$1"; [ -t 0 ] || sleep 30; exit 1; }
[ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] || \
  fail "The ready-made programs are for 64-bit Linux on Intel/AMD. On this system, build them first with:
  sh build/build_linux.sh      (needs g++ 13 or newer), then run ./StringArt-Linux.sh again."
grep -q avx2 /proc/cpuinfo 2>/dev/null || \
  fail "This CPU lacks AVX2 (needed by the ready-made programs). Build your own with: sh build/build_linux.sh"
[ -x linux/stringart ] || chmod +x linux/* 2>/dev/null
if [ -t 0 ]; then exec ./linux/stringart "$@"; fi
for t in x-terminal-emulator gnome-terminal konsole xfce4-terminal kitty alacritty xterm; do
  if command -v "$t" >/dev/null 2>&1; then exec "$t" -e "$PWD/linux/stringart"; fi
done
exec ./linux/stringart "$@"
