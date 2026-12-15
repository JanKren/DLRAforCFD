#!/bin/bash
# Rebuild a program of the paper's runs from the sources of this branch.
#
#   builds/rebuild.sh <build> <empty directory>     e.g. builds/rebuild.sh c376698 ../b_c376698
#
# Copies PSI-BOIL/Src/DLRA and experiments/cavity3d, applies builds/<build>.diff
# in reverse when the build has one (builds/builds.tsv), and runs make with the
# commit of the build. The sources here are those of the memory build
# (c376698-dirty, committed as 4fd954f); the other builds differ from them
# by their diff.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$here")
build=${1:?build, e.g. c376698}
out=${2:?empty output directory}
line=$(awk -F'\t' -v b="$build" 'NR > 1 && $1 == b' "$here/builds.tsv")
[ -n "$line" ] || { echo "unknown build: $build (see builds/builds.tsv)" >&2; exit 1; }
IFS=$'\t' read -r b programs built sources diff <<< "$line"
mkdir -p "$out"
[ -z "$(ls -A "$out")" ] || { echo "$out is not empty" >&2; exit 1; }
out=$(cd "$out" && pwd)
mkdir -p "$out/PSI-BOIL/Src" "$out/experiments"
cp -r "$root/PSI-BOIL/Src/DLRA" "$out/PSI-BOIL/Src/"
mkdir -p "$out/experiments/cavity3d"
(cd "$root/experiments/cavity3d" && cp Makefile *.cpp *.h "$out/experiments/cavity3d/")
[ "$diff" = - ] || (cd "$out" && patch -R -p1 --quiet < "$root/$diff")
commit=${b%-dirty}
dirty=; [ "$b" = "$commit" ] || dirty=-dirty
(cd "$out/experiments/cavity3d" && make -B BLAS=openblas FFT=fftw COMMIT="$commit" DIRTY="$dirty" $programs)
echo "built $programs of $b in $out/experiments/cavity3d"
