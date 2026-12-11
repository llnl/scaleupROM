# Copyright 2023 Lawrence Livermore National Security, LLC. See the top-level LICENSE file for details.
#
# SPDX-License-Identifier: MIT

import numpy as np
import h5py
import os
import shutil
import matplotlib.pyplot as plt

from linelast_comp_base import *

def shift_mesh_battrs(num_attr, path):
    # Read original file
    f = open(path, "r")
    all_lines = [x for x in f]
    f.close()
    f = open(path, "r")
    bdr_start = next(x for x, val in enumerate(f)
                                if val == "boundary\n")
    bdr_len = int(f.readline(bdr_start+1))
    bdr_txt = [f.readline(bdr_start+2 + i) for i in range(bdr_len)]
    battrs = [int(txt.split(' ')[0]) for txt in bdr_txt]
    first_lines = all_lines[0:bdr_start+2]
    last_lines = all_lines[bdr_start+2+bdr_len:]
    f.close()
    prefix = path.split('.')[0]
    for i in range(num_attr):
        filename = prefix + "_"+ str(i) + ".mesh"
        shift_battrs = [(b + i ) if (b + i) == num_attr else (b + i )%num_attr for b in battrs]
        shift_battrs_txt = [' '.join([str(shift_battrs[i]), *txt.split(' ')[1:]]) for i, txt in enumerate(bdr_txt)]
        f = open(filename, "w")
        new_txt = ''.join([''.join(first_lines), ''.join(shift_battrs_txt), ''.join(last_lines)])
        f.write(new_txt)
        f.close()

def create_training_meshes(prefix):
    for comp in ["joint2D", "rod2D_H", "rod2D_V", "optjoint", "optbeam", "optcol"]:
        shift_mesh_battrs(4, os.path.join(prefix, comp + ".mesh"))

battr_map = np.array(
[
    [1, 2 ,3, 4],
    [4, 1, 2 ,3],
    [3, 4, 1, 2],
    [2, 3, 4, 1]
])

def PermuteBdrData(bdr_data0, j):
    bdr_data = bdr_data0.copy()
    for i in range(bdr_data.shape[0]):
        battr = bdr_data[i, 0]
        if battr < 5:
            bdr_data[i, 0] = battr_map[j, battr-1]
    return bdr_data

def CWTrain1x1():
    w = 1.0
    l = 4.0
    n_mesh, mesh_type, mesh_configs, if_data, bdr_data0, comp_configs = cw_generate_1x1(w,l)

    # list of component names J H V
    comp_list = ["joint2D", "rod2D_H", "rod2D_V"]

    for i in range(4): # Loop over all the variants
        bdr_data = PermuteBdrData(bdr_data0, i)
        filename = "linelast.comp_train" + str(i) + ".h5"
        with h5py.File(filename, 'w') as f:
            # c++ currently cannot read datasets of string.
            # change to multiple attributes, only as a temporary implementation.
            Configure2DLatticeComponent(f, comp_list, comp_configs, n_mesh, mesh_type, mesh_configs, if_data, bdr_data)
    return

def CWTrain2x2():
    nx = 2
    ny = 2
    l = 4.0
    w = 1.0

    n_mesh, mesh_type, mesh_configs, if_data, bdr_data0, comp_configs = cw_generate_mxn(nx, ny, w,l)

    # list of component names J H V
    comp_list = ["joint2D", "rod2D_H", "rod2D_V"]

    for i in range(4): # Loop over all the variants
        bdr_data = PermuteBdrData(bdr_data0, i)
        filename = "linelast.comp_train" + str(i) + ".h5"
        with h5py.File(filename, 'w') as f:
            # c++ currently cannot read datasets of string.
            # change to multiple attributes, only as a temporary implementation.
            Configure2DLatticeComponent(f, comp_list, comp_configs, n_mesh, mesh_type, mesh_configs, if_data, bdr_data)
    return


def CWTrainOptROM():
    wh = 0.2
    wv = 0.2
    lh = 6.0
    lv = 4.0

    n_mesh, mesh_type, mesh_configs, if_data, bdr_data0, comp_configs = cw_generate_nu_1x1(wh,wv,lh,lv)

    # list of component names J H V
    comp_list = ["optjoint", "optbeam", "optcol"]

    for i in range(4): # Loop over all the variants
        bdr_data = PermuteBdrData(bdr_data0, i)
        filename = "linelast.comp_train" + str(i) + ".h5"
        with h5py.File(filename, 'w') as f:
            # c++ currently cannot read datasets of string.
            # change to multiple attributes, only as a temporary implementation.
            Configure2DLatticeComponent(f, comp_list, comp_configs, n_mesh, mesh_type, mesh_configs, if_data, bdr_data)
    return

def CWTrainOpt2x2():
    # 2 x 2 bays, so that one joint is fully interior
    wh = 0.2
    wv = 0.2
    lh = 6.0
    lv = 4.0

    n_mesh, mesh_type, mesh_configs, if_data, bdr_data, comp_configs = cw_generate_nu_mxn(2, 2, wh,wv,lh,lv)

    # list of component names J H V
    comp_list = ["optjoint", "optbeam", "optcol"]

    filename = "linelast.comp_train2x2.h5"
    with h5py.File(filename, 'w') as f:
        Configure2DLatticeComponent(f, comp_list, comp_configs, n_mesh, mesh_type, mesh_configs, if_data, bdr_data)
    return

def CWTrainOptFOM():
    nx = 3
    ny = 3

    wh = 0.2
    wv = 0.2
    lh = 6.0
    lv = 4.0

    n_mesh, mesh_type, mesh_configs, if_data, bdr_data, comp_configs = cw_generate_nu_mxn(nx, ny, wh,wv,lh,lv)

    # list of component names J H V
    comp_list = ["optjoint", "optbeam", "optcol"]

    filename = "linelast.optfom.h5"
    with h5py.File(filename, 'w') as f:
        # c++ currently cannot read datasets of string.
        # change to multiple attributes, only as a temporary implementation.
        Configure2DLatticeComponent(f, comp_list, comp_configs, n_mesh, mesh_type, mesh_configs, if_data, bdr_data)
    return

def OptTower(nx, ny):
    wh = 0.2
    wv = 0.2
    lh = 6.0
    lv = 4.0

    n_mesh, mesh_type, mesh_configs, if_data, bdr_data0, comp_configs = cw_generate_nu_mxn(nx, ny, wh,wv,lh,lv)

    # list of component names J H V
    comp_list = ["optjoint", "optbeam", "optcol"]

    # cw_generate_nu_mxn labels the boundary by side: 1 bottom, 2 east, 3 top, 4 west, 5 free.
    # linelast_frame_loadcase needs it by building envelope instead:
    # 1 west facade, 2 east facade, 3 roof, 4 clamped joints at the ground, 5 free, 7 floor top
    bdr_data = bdr_data0.copy()
    for k in range(bdr_data.shape[0]):
        battr, mesh, face = bdr_data[k]
        if battr == 1:
            bdr_data[k, 0] = 4 if mesh_type[mesh] == 0 else 5
        elif battr == 4:
            bdr_data[k, 0] = 1
        elif battr == 5 and mesh_type[mesh] == 1 and face == 3:
            bdr_data[k, 0] = 7

    # linelast_frame_wind only has 1 west facade, 4 clamp and 5 free
    bdr_data_wind = bdr_data.copy()
    bdr_data_wind[(bdr_data[:, 0] != 1) & (bdr_data[:, 0] != 4), 0] = 5

    for suffix, bdr in [("lc", bdr_data), ("base", bdr_data_wind)]:
        filename = "linelast.optfom_tower_ny" + str(ny) + "_" + suffix + ".h5"
        with h5py.File(filename, 'w') as f:
            # c++ currently cannot read datasets of string.
            # change to multiple attributes, only as a temporary implementation.
            Configure2DLatticeComponent(f, comp_list, comp_configs, n_mesh, mesh_type, mesh_configs, if_data, bdr)
    return

def OctetCube(n):
    # n x n x n octet truss cells, clamped at the bottom with a prescribed displacement at the top
    n_mesh = n * n * n
    mesh_type = [0] * n_mesh

    # cell size and reference ports (+x, +y, +z) are copied from the 4x4x4 cube
    port_names = ["port2", "port3", "port6"]
    with h5py.File("config/linelast.octet_truss_cube.h5", 'r') as f:
        comp_name = f["components"].attrs["0"]
        cell = f["ports/port2/comp2_configuration"][0]
        port_attrs = [dict(f["ports"][p].attrs) for p in port_names]
        port_configs = [f["ports"][p]["comp2_configuration"][:] for p in port_names]

    mesh_configs = np.zeros([n_mesh, 6])
    # interface data
    # mesh1 / mesh2 / battr1 / battr2 / port_idx
    if_data = []
    # boundary attributes
    # global_battr / mesh_idx / comp_battr
    bdr_data = []
    for k in range(n):
        for j in range(n):
            for i in range(n):
                m = (k * n + j) * n + i
                mesh_configs[m, :3] = [i * cell, j * cell, k * cell]

                if i < n - 1:
                    if_data += [[m, m + 1, 2, 4, 0]]
                if j < n - 1:
                    if_data += [[m, m + n, 3, 1, 1]]
                if k < n - 1:
                    if_data += [[m, m + n * n, 6, 5, 2]]

                for b in range(1, 8):
                    if b == 5 and k == 0:
                        bdr_data += [[1, m, b]] # clamped
                    elif b == 6 and k == n - 1:
                        bdr_data += [[2, m, b]] # prescribed displacement
                    else:
                        bdr_data += [[5, m, b]] # homogenous neumann
    if_data = np.array(if_data, dtype=int).reshape(-1, 5)
    bdr_data = np.array(bdr_data)

    filename = "config/linelast.octet_cube_" + str(n) + ".h5"
    with h5py.File(filename, 'w') as f:
        grp = f.create_group("components")
        grp.attrs["number_of_components"] = 1
        grp.attrs["0"] = comp_name
        grp.create_dataset("meshes", (n_mesh,), data=mesh_type)
        grp.create_dataset("configuration", mesh_configs.shape, data=mesh_configs)

        grp = f.create_group("ports")
        grp.attrs["number_of_references"] = len(port_names)
        for p in range(len(port_names)):
            grp.attrs[str(p)] = port_names[p]
            port = grp.create_group(port_names[p])
            for key in port_attrs[p]:
                port.attrs[key] = port_attrs[p][key]
            port.create_dataset("comp2_configuration", (6,), data=port_configs[p])
        grp.create_dataset("interface", if_data.shape, data=if_data)

        f.create_dataset("boundary", bdr_data.shape, data=bdr_data)
    return

def OctetStrip(beam, ncol, filename):
    # the first ncol cells along an octet truss beam, clamped at x = 0 and loaded (attribute 3) at the cut
    shutil.copy("config/linelast.octet_truss_" + beam + ".h5", filename)
    with h5py.File(filename, 'r+') as f:
        cell = f["ports/port2/comp2_configuration"][0]
        mesh_configs = f["components/configuration"][:]
        col = np.rint(mesh_configs[:, 0] / cell).astype(int)
        keep = np.flatnonzero(col < ncol)
        new_idx = -np.ones(len(col), dtype=int)
        new_idx[keep] = np.arange(len(keep))

        if_data = f["ports/interface"][:]
        if_data = if_data[(new_idx[if_data[:, 0]] >= 0) & (new_idx[if_data[:, 1]] >= 0)]
        if_data[:, :2] = new_idx[if_data[:, :2]]

        bdr_data = f["boundary"][:]
        bdr_data = bdr_data[new_idx[bdr_data[:, 1]] >= 0]
        bdr_data[(col[bdr_data[:, 1]] == ncol - 1) & (bdr_data[:, 2] == 2), 0] = 3
        bdr_data[:, 1] = new_idx[bdr_data[:, 1]]

        for name, data in [("components/configuration", mesh_configs[keep]),
                           ("components/meshes", f["components/meshes"][:][keep]),
                           ("ports/interface", if_data), ("boundary", bdr_data)]:
            del f[name]
            f.create_dataset(name, data=data)
    return

def get_file_data(filename):
    with h5py.File(filename, 'r') as f:
        fom_t = f['fom_solve'][0]
        rom_t = f['rom_solve'][0]
        speedup = fom_t / rom_t
        relerr = f['rel_error'][0]
        return fom_t, rom_t, relerr, speedup

def get_results(samples, prefix):
    res=[]

    for name in samples:
        filename = os.path.join(prefix, 'comparison' + str(name) + '.h5')
        res.append(get_file_data(filename))

    return np.array(res)

def create_scaling_plot(samples, res, scale_prefix, plt_name = "plot.png"):
    fig, axs = plt.subplots(1,2, figsize=(15,5))

    axs[0].plot(samples, res[:,0], label='FOM solve time')
    axs[0].plot(samples, res[:,1], label='ROM solve time')
    axs[0].plot(samples, res[:,2], label='Relative error')
    axs[0].set_xlabel(scale_prefix)
    axs[0].set_yscale('log')
    axs[0].legend()


    axs[1].plot(samples, res[:,3], label='Speedup factor', )
    axs[1].set_xlabel(scale_prefix)
    axs[1].legend()

    fig.suptitle(scale_prefix+'-scaling', fontsize = 24)
    plt.tight_layout()
    plt.savefig(plt_name)

def basis_scaling_plot(prefix, plot_path):
    scale_prefix = '$n_{basis}$'
    #samples = (2, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128) //regular
    samples = (1, 2, 3, 4, 6, 7, 9, 12, 15, 20, 25, 32, 41, 53, 68, 87, 111, 142, 183, 234, 300, 384) #//complicated
    res = get_results(samples, prefix)
    create_scaling_plot(samples, res, scale_prefix, plot_path)

if __name__ == "__main__":
    import sys
    if len(sys.argv) == 1:
        print("Please specify a component to generate")
    else:
        name = sys.argv[1]
        if name == "cwtrain_1x1":
            CWTrain1x1()
        elif name == "cwtrain_2x2":
            CWTrain2x2()
        elif name == "cwtrain_optROM":
            CWTrainOptROM()
        elif name == "cwtrain_optFOM":
            CWTrainOptFOM()
        elif name == "opt_tower":
            nx = int(sys.argv[2])
            ny = int(sys.argv[3])
            OptTower(nx, ny)
        elif name == "cwtrain_opt2x2":
            CWTrainOpt2x2()
        elif name == "octet_cube":
            n = int(sys.argv[2])
            OctetCube(n)
        elif name == "octet_strip":
            beam = sys.argv[2]
            ncol = int(sys.argv[3])
            OctetStrip(beam, ncol, sys.argv[4])
        elif name == "bscale":
            prefix = sys.argv[2]
            plot_path = sys.argv[3]
            basis_scaling_plot(prefix, plot_path)
        elif name == "cwtrain_mesh":
            prefix = sys.argv[2]
            create_training_meshes(prefix)
        else:
            print("Option not found")
