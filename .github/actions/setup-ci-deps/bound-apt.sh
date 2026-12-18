#!/usr/bin/env bash
# Runners list third-party Ubuntu mirrors ahead of archive.ubuntu.com:
# GitHub-hosted runners in /etc/apt/apt-mirrors.txt, and Blacksmith runners in
# /etc/apt/blacksmith-ubuntu-mirrors.txt. azure.archive.ubuntu.com
# periodically serves at tens of kB/s without erroring, so apt never fails
# over, and mirrors.edge.kernel.org stalls and lags the archive. Once apt has
# read a lagging mirror's InRelease, failing over to an up-to-date mirror
# fails every index with a hash mismatch.
#
# Before any apt-get, rank archive.ubuntu.com first and Azure last, and bound
# idle HTTP fetches so a hung connection fails over instead of sitting until
# the job timeout. Do not SIGTERM apt-get: interrupting dpkg mid-unpack leaves
# the package database unusable.
set -euo pipefail

sudo tee /etc/apt/apt.conf.d/99ci-acquire > /dev/null << 'CONF'
Acquire::Retries "5";
Acquire::http::Timeout "20";
Acquire::https::Timeout "20";
Acquire::ForceIPv4 "true";
DPkg::Lock::Timeout "60";
Dpkg::Use-Pty "0";
CONF

echo "Wrote /etc/apt/apt.conf.d/99ci-acquire"

# Both lists use apt's mirror+file format: a URL, then tab-separated
# key:value pairs, where a lower priority is tried first.
for mirrors in /etc/apt/apt-mirrors.txt /etc/apt/blacksmith-ubuntu-mirrors.txt; do
    [[ -f "$mirrors" ]] || continue
    ranked="$(awk '
        /:\/\/archive\.ubuntu\.com\// { rank = "priority:1"; found = 1 }
        /azure\.archive\.ubuntu\.com/ { rank = "priority:9" }
        rank != "" && !sub(/priority:[0-9]+/, rank) { $0 = $0 "\t" rank }
        { print; rank = "" }
        END { if (!found) print "https://archive.ubuntu.com/ubuntu/\tpriority:1" }
    ' "$mirrors")"
    printf '%s\n' "$ranked" | sudo tee "$mirrors" > /dev/null
    echo "Current apt mirrors in $mirrors:"
    cat "$mirrors"
done
