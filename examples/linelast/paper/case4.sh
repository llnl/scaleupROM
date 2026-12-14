#!/bin/bash
# Case 4, the hyperelastic octet truss cube: a displacement basis and EQP weights trained on the 2 x 2 x 2 cube, swept
# over the basis size on the 6 x 6 x 6 cube and over the cube size. Each cube's FOM is solved RUNS times for its
# timing and saved once, and the ROM compared with the saved solution.
source "$(dirname "${BASH_SOURCE[0]}")/common.bash"

INPUT=nlelast.octet_truss.yml
FOM=results/case4_fom
# number_of_basis counts the 4 fixed columns of the displacement basis
FIXED=4

for n in 1 2 3 4 5 6; do
    [ -f config/linelast.octet_cube_$n.h5 ] || python3 $UTILS/linelast_cwtrain.py octet_cube $n
done
[ -f nlelast_octet_sample.port.h5 ] || sample nlelast_octet $INPUT
[ -f nlelast_octet_disp_octet_truss_unitcell.000000 ] || python3 paper/displacement_basis.py nlelast_octet_disp nlelast_octet

fom() {  # n
    local out=$FOM/$1
    [ -f $out.$RUNS.log ] && return
    mkdir -p $FOM
    for k in $(seq $RUNS); do
        run $INPUT main/use_rom=false mesh/component-wise/global_config=config/linelast.octet_cube_$1.h5 \
            save_solution/enabled=true save_solution/file_path/directory=$FOM save_solution/file_path/prefix=$1 \
            > $out.$k.log
    done
}

rom() {  # out n number-of-basis
    local operator=results/case4_eqp/R$3.rom_elem
    local basis="basis/prefix=nlelast_octet_disp basis/number_of_basis=$3 model_reduction/save_operator/prefix=$operator"
    [ -f $operator.eqp.h5 ] || run $INPUT main/mode=train_eqp $basis > $operator.train_eqp.log
    fom $2
    point $1 $INPUT mesh/component-wise/global_config=config/linelast.octet_cube_$2.h5 $basis \
        model_reduction/compare_solution/load_solution=true model_reduction/compare_solution/fom_solution_file=$FOM/$2.h5
}
mkdir -p results/case4_eqp
for r in 1 2 3 4 5 6 8 12 16 24; do
    rom results/case4_basis/$r 6 $((FIXED + r))
done
for n in 1 2 3 4 5 6; do
    rom results/case4_size/$n $n $((FIXED + 6))
done
