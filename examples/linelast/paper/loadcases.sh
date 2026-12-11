#!/bin/bash
# Case 2 under 14 design load cases on the 6 x 30 tower, with the Case 2 basis (case2.sh) at three sizes.
# Each case's FOM is solved once and the ROM compared with it.
source "$(dirname "${BASH_SOURCE[0]}")/common.bash"

INPUT=linelast.opt_frame_loadcase.yml
OUT=results/loadcases
# characteristic actions in N/m2 on a bent every 6 m, all other loads off
CASES=(
    "G density=78.5 q_dead=4000.0 q_roof_dead=2000.0"
    "W_EN_0 density=0.0 q_wind=800.0 wind_model=1"
    "W_ASCE_0 density=0.0 q_wind=1460.0 wind_model=2"
    "W_EN_90 density=0.0 q_wind=800.0 wind_model=1 wind_dir=90"
    "S_uniform density=0.0 s_k=1500.0 snow_case=1"
    "E_EN density=0.0 lat_coeff=0.1 lat_weight=4900.0"
    "E_k2 density=0.0 lat_coeff=0.1 lat_weight=4900.0 lat_k=2.0"
    "N_EN density=0.0 lat_coeff=0.002519763153394848 lat_weight=9900.0 lat_k=0.0"
    "N_ASCE density=0.0 lat_coeff=0.002 lat_weight=9600.0 lat_k=0.0"
    "Q_full density=0.0 q_imposed=3000.0 pattern_bay=2 pattern_level=14"
    "Q_chk_a density=0.0 q_imposed=3000.0 floor_pattern=1 pattern_bay=2 pattern_level=14"
    "Q_alt_odd density=0.0 q_imposed=3000.0 floor_pattern=4 pattern_bay=2 pattern_level=14"
    "Q_pair density=0.0 q_imposed=3000.0 floor_pattern=5 pattern_bay=2 pattern_level=14"
    "Q_single density=0.0 q_imposed=3000.0 floor_pattern=6 pattern_bay=2 pattern_level=14"
)
BASES=("36 28 28" "40 32 32" "48 40 40")

mkdir -p $OUT
for loads in "${CASES[@]}"; do
    set -- $loads
    name=$1
    shift
    options="single_run/linelast_frame_loadcase/trib=6.0"
    for p in "$@"; do
        options="$options single_run/linelast_frame_loadcase/$p"
    done

    fom=$OUT/fom_$name
    [ -f $fom.h5 ] || run $INPUT main/use_rom=false save_solution/enabled=true \
        save_solution/file_path/directory=$OUT save_solution/file_path/prefix=fom_$name $options > $fom.log

    for b in "${BASES[@]}"; do
        set -- $b
        RUNS=1 point $OUT/${name}_j$1b$2c$3 $INPUT $options model_reduction/compare_solution/load_solution=true \
            model_reduction/compare_solution/fom_solution_file=$fom.h5 \
            basis/tags/0/number_of_basis=$1 basis/tags/1/number_of_basis=$2 basis/tags/2/number_of_basis=$3
    done
done
