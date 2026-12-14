#!/bin/bash
# Case 1, the 2D lattice: a displacement-trained basis on single components, swept over the joint basis size on the
# 32 x 32 lattice and over the lattice size.
source "$(dirname "${BASH_SOURCE[0]}")/common.bash"

TRAIN=linelast.comp_train_benddisp.yml
NROD=6

for n in 4 8 12 16 20 24 28 32; do
    if [ ! -f config/linelast.lattice_${n}x${n}.h5 ]; then
        python3 $UTILS/linelast_comp.py lattice_cantilever $n $n
        mv linelast.lattice.h5 config/linelast.lattice_${n}x${n}.h5
    fi
done
python3 $UTILS/linelast_cwtrain.py cwtrain_mesh meshes

# The end field on every side of the joint, and on the short ends of the rods only.
component() {  # name rotation index
    local snapshot=linelast_cwtrain_benddisp_sample_$1_snapshot$3.000000
    [ -f $snapshot ] && return
    sample case1_$1_$2 $TRAIN mesh/type=submesh mesh/filename=meshes/$1_$2.mesh
    mv case1_$1_$2_sample_comp0_snapshot.000000 $snapshot
}
for i in 0 1 2 3; do component joint2D $i $i; done
component rod2D_H 0 0
component rod2D_H 2 1
component rod2D_V 1 0
component rod2D_V 3 1
[ -f linelast_cwtrain_benddisp_joint2D.000000 ] || run $TRAIN main/mode=train_rom > case1_train_rom.log

lattice() {  # out n joint-basis
    point $1 $TRAIN mesh/component-wise/global_config=config/linelast.lattice_$2x$2.h5 \
        parameterized_problem/name=linelast_disp_lattice single_run/linelast_disp_lattice/rdisp_f=1.0 \
        basis/tags/0/number_of_basis=$3 basis/tags/1/number_of_basis=$NROD basis/tags/2/number_of_basis=$NROD
}
for nj in 8 10 12 16 20 24 32 40 50 64 80 96 112 128; do
    lattice results/case1_basis/$nj 32 $nj
done
for n in 4 8 12 16 20 24 28 32; do
    lattice results/case1_size/$n $n 10
done
