#!/bin/bash
# Tests a plug-in, and whether its models are good enough to test it. All cuts
# that it finds on NAME/models have to be right, and with each of the mistakes
# in NAME/wrong one has to be wrong.
#
#     plugins/check.sh NAME BUILD
#
# BUILD is a directory in which cmake has set up a build with the unit tests.
set -eu
name=$1
build=$(cd "$2" && pwd)
cd "$(dirname "$0")/.."

build() {
  cmake --build "$build" > "$build/plugin.log" 2>&1 ||
    { tail -n 30 "$build/plugin.log"; exit 1; }
}

passes() {
  (cd "$build" && bin/unit_tests -w NoTests -s plugin-models) \
    > "$build/plugin.log" 2>&1
}

build
passes || { tail -n 30 "$build/plugin.log"; exit 1; }
grep -q "plugins/$name/models/" "$build/plugin.log" ||
  { echo "Nothing is tested: no models, or the list has another name"; exit 1; }
echo "right: $name"

missed=0
for mistake in "plugins/$name/wrong/"*.patch; do
  # Never leave a mistake behind, not in the build either
  trap 'git apply -R "$mistake" && build' EXIT
  git apply "$mistake"
  build
  if passes; then
    echo "MISSED: $mistake"
    missed=1
  else
    echo "found: $mistake"
  fi
  git apply -R "$mistake"
  trap - EXIT
done
build
exit $missed
