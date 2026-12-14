# Sourced by the case scripts, which run in build/examples/linelast with its inputs.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
MAIN=${SCALEUPROM_MAIN:-../../bin/main}
UTILS=${SCALEUPROM_UTILS:-../../../utils/python}
# every ROM point is solved and compared with the FOM RUNS times, for the timings
RUNS=${RUNS:-5}

# run <input> <option>...: main with the options as forced input
run() {
    local input=$1
    shift
    local IFS=:
    "$MAIN" -i "$input" -f "$*"
}

# sample <prefix> <input> <option>...: sample generation into <prefix>_sample_*
sample() {
    local prefix=$1 input=$2
    shift 2
    run "$input" main/mode=sample_generation main/use_rom=false sample_generation/file_path/prefix="$prefix" "$@" \
        > "${prefix}_sample.log"
}

# point <log prefix> <input> <option>...: build the ROM, then solve and compare it RUNS times
point() {
    local out=$1 input=$2
    shift 2
    [ -f "$out.$RUNS.log" ] && return
    mkdir -p "$(dirname "$out")"
    run "$input" main/mode=build_rom main/use_rom=true "$@" > "$out.build_rom.log"
    for k in $(seq "$RUNS"); do
        run "$input" main/use_rom=true "$@" > "$out.$k.log"
    done
}
