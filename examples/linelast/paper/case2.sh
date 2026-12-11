#!/bin/bash
# Case 2, the 2D frame tower at refinement 2: a basis trained on coupled bays and on single components under wind and
# self-weight, swept over the basis size on the 6 x 30 tower and over the tower height.
# A FOM solve of the 6 x 30 tower takes about 47 GB of memory.
source "$(dirname "${BASH_SOURCE[0]}")/common.bash"

TRAIN=linelast.opt_comp_train.yml
REF=2
MATERIAL="single_run/linelast_cwtrain/lambda=3846153846.0 single_run/linelast_cwtrain/mu=769230769.0"
BASIS="basis/prefix=linelast_cwtrain_r2 model_reduction/save_operator/prefix=linelast_cw_r2.rom_elem"

if [ ! -f config/linelast.comp_train2x2.h5 ]; then
    python3 $UTILS/linelast_cwtrain.py cwtrain_optROM
    python3 $UTILS/linelast_cwtrain.py cwtrain_opt2x2
    mv linelast.comp_train?.h5 linelast.comp_train2x2.h5 config/
fi
for ny in 5 10 15 20 25 30; do
    if [ ! -f config/linelast.optfom_tower_ny${ny}_base.h5 ]; then
        python3 $UTILS/linelast_cwtrain.py opt_tower 6 $ny
        mv linelast.optfom_tower_ny${ny}_*.h5 config/
    fi
done
python3 $UTILS/linelast_cwtrain.py cwtrain_mesh meshes

snapshot() {  # component index
    echo linelast_cwtrain_r2_sample_$1_snapshot$2.000000
}

# Random boundary conditions on the 1 x 1 bays (snapshots 0-3) and the 2 x 2 bays (snapshot 5).
bays() {  # config index
    [ -f $(snapshot optcol $2) ] && return
    sample case2_$1 $TRAIN mesh/uniform_refinement=$REF mesh/component-wise/global_config=config/linelast.$1.h5 \
        sample_generation/random_sample_generator/number_of_samples=100 $MATERIAL
    for c in optjoint optbeam optcol; do
        mv case2_$1_sample_${c}_snapshot.000000 $(snapshot $c $2)
    done
}
for i in 0 1 2 3; do bays comp_train$i $i; done
bays comp_train2x2 5

# Wind and self-weight on each component alone (snapshot 4).
frameload() {  # component rotation
    [ -f $(snapshot $1 4) ] && return
    sample case2_$1_frameload linelast.opt_comp_train_bodyforce.yml mesh/uniform_refinement=$REF \
        mesh/filename=meshes/$1_$2.mesh
    mv case2_$1_frameload_sample_comp0_snapshot.000000 $(snapshot $1 4)
}
frameload optjoint 0
frameload optbeam 0
frameload optcol 1

if [ ! -f linelast_cwtrain_r2_optjoint.000000 ]; then
    tags=""
    i=0
    for c in optjoint optbeam optcol; do
        tags="$tags basis/tags/$i/snapshot_format/maximum=5"
        tags="$tags basis/tags/$i/snapshot_format/format=linelast_cwtrain_r2_sample_${c}_snapshot%01d"
        i=$((i + 1))
    done
    run $TRAIN main/mode=train_rom mesh/uniform_refinement=$REF $BASIS $tags $MATERIAL > case2_train_rom.log
fi

tower() {  # out ny joint beam column
    point $1 $TRAIN mesh/uniform_refinement=$REF mesh/component-wise/global_config=config/linelast.optfom_tower_ny$2_base.h5 \
        $BASIS parameterized_problem/name=linelast_frame_wind single_run/linelast_frame_wind/qwind_f=500.0 \
        single_run/linelast_frame_wind/g=9.81 \
        basis/tags/0/number_of_basis=$3 basis/tags/1/number_of_basis=$4 basis/tags/2/number_of_basis=$5
}
# the joint, beam and column bases in the ratio 9 : 7 : 7
for k in 2 3 4 5 6 7 8 9 10 12 14 16 20 24; do
    tower results/case2_basis/$((9 * k)) 30 $((9 * k)) $((7 * k)) $((7 * k))
done
for ny in 5 10 15 20 25 30; do
    tower results/case2_size/$ny $ny 45 35 35
done
