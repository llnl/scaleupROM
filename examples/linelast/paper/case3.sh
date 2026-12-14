#!/bin/bash
# Case 3, the 3D octet truss: one cell basis from coupled 2 x 2 x 2 assemblies, the same assemblies under gravity and
# a point load, and two cantilever strips cut from the beams. Swept over the basis size on the cube and the two beams,
# and over the cube size.
source "$(dirname "${BASH_SOURCE[0]}")/common.bash"

TRAIN=linelast.octet_truss_comp_train.yml
GRAV=linelast.octet_truss_grav_train.yml
FOM=linelast.octet_truss_fom.yml
SNAPSHOT=linelast_oct_cwtrain_sample_octet_truss_snapshot
BASIS="basis/prefix=linelast_oct_cwtrain3d_v6 model_reduction/save_operator/prefix=linelast_oct_cw_v6.rom_elem"

[ -f config/linelast.octet_truss_strip8.h5 ] ||
    python3 $UTILS/linelast_cwtrain.py octet_strip beam1 8 config/linelast.octet_truss_strip8.h5
[ -f config/linelast.octet_truss_strip8x4.h5 ] ||
    python3 $UTILS/linelast_cwtrain.py octet_strip beam4 8 config/linelast.octet_truss_strip8x4.h5
for n in 1 2 3 5 6; do
    [ -f config/linelast.octet_cube_$n.h5 ] || python3 $UTILS/linelast_cwtrain.py octet_cube $n
done

# family <prefix> <input> <config> <vertex gap> <samples> <option>...
family() {
    local prefix=$1 input=$2 config=$3 gap=$4 samples=$5
    shift 5
    [ -f ${prefix}_sample_octet_truss_unitcell_snapshot.000000 ] && return
    sample $prefix $input mesh/component-wise/global_config=config/linelast.$config.h5 \
        mesh/component-wise/vertex_gap_threshold=$gap sample_generation/random_sample_generator/number_of_samples=$samples "$@"
}
# point load in [-f, f] and gravity up to g
loads() {  # f g
    echo sample_generation/parameters/0/minimum=-$1 sample_generation/parameters/0/maximum=$1 \
        sample_generation/parameters/1/maximum=$2
}
for i in 0 1 2 3 4 5; do
    family case3_train$i $TRAIN octet_truss_train$i 3e-8 200
    family case3_grav$i $GRAV octet_truss_train$i 3e-8 30 $(loads 1.25 3000)
done
family case3_strip $GRAV octet_truss_strip8 3e-7 100 $(loads 0.01 2e-3)
family case3_strip4 $GRAV octet_truss_strip8x4 3e-7 50 $(loads 0.01 2e-3)

# Snapshots 0-5 the assemblies, 6-11 under gravity, 12 the thin strip scaled by 2500 and 13 the thick strip scaled
# to the same median column norm, so that the strips' bending modes lead the SVD.
if [ ! -f linelast_oct_cwtrain3d_v6_octet_truss_unitcell.000000 ]; then
    for i in 0 1 2 3 4 5; do
        cp case3_train${i}_sample_octet_truss_unitcell_snapshot.000000 $SNAPSHOT$i.000000
        cp case3_grav${i}_sample_octet_truss_unitcell_snapshot.000000 $SNAPSHOT$((i + 6)).000000
    done
    python3 - $SNAPSHOT <<'EOF'
import shutil
import sys
import h5py
import numpy as np

def median_norm(path):
    with h5py.File(path, 'r') as f:
        shape = int(f['snapshot_matrix_num_rows'][0]), int(f['snapshot_matrix_num_cols'][0])
        return np.median(np.linalg.norm(np.array(f['snapshot_matrix']).reshape(shape), axis=0))

thin, thick = ('case3_%s_sample_octet_truss_unitcell_snapshot.000000' % s for s in ('strip', 'strip4'))
for k, raw, scale in ((12, thin, 2500.0), (13, thick, 2500.0 * median_norm(thin) / median_norm(thick))):
    snapshot = '%s%d.000000' % (sys.argv[1], k)
    shutil.copy(raw, snapshot)
    with h5py.File(snapshot, 'r+') as f:
        f['snapshot_matrix'][...] = scale * f['snapshot_matrix'][...]
EOF
    run $GRAV main/mode=train_rom $BASIS basis/tags/0/snapshot_format/maximum=13 \
        basis/tags/0/snapshot_format/format=$SNAPSHOT%01d > case3_train_rom.log
fi

target() {  # out problem config vertex-gap basis
    point $1 $FOM parameterized_problem/name=$2 mesh/component-wise/global_config=config/linelast.$3.h5 \
        mesh/component-wise/vertex_gap_threshold=$4 $BASIS basis/tags/0/number_of_basis=$5
}
for n in 25 50 75 100 125 150 175 200 250 300 400; do
    target results/case3_cube/$n linelast_octet_cube octet_truss_cube 8e-8 $n
done
for b in beam1 beam4; do
    for n in 25 50 75 100 125 150 175 200 250 300 400 500; do
        target results/case3_$b/$n linelast_octet octet_truss_$b 3e-7 $n
    done
done
for n in 1 2 3 5 6; do
    target results/case3_size/$n linelast_octet_cube octet_cube_$n 8e-8 75
done
