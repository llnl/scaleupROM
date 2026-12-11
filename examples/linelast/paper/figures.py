#!/usr/bin/env python3
"""The paper's result figures, from the logs in results/ that the case scripts write.

The error is the relative L2 error of the ROM against the FOM, the speedup the mean FOM-solve time over the mean
ROM-solve time (the reduced solve and the lift-up). Also prints the basis size and speedup at 1% error.
Run from build/examples/linelast:
    python3 paper/figures.py <out dir>
"""
import glob
import os
import re
import sys

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

METRICS = {'error': r'Variable 0 relative error: (\S+)',
           'vm_error': r'von Mises relative error: (\S+)',
           'vm_peak_error': r'von Mises peak relative error: (\S+)',
           'fom': r'FOM-solve time: (\S+) seconds',
           'rom': r'ROM-solve time: (\S+) seconds'}


def read_runs(prefix):
    """The mean of each metric over the runs <prefix>.<k>.log."""
    values = {}
    for log in glob.glob(prefix + '.[0-9]*.log'):
        text = open(log).read()
        for key, pattern in METRICS.items():
            m = re.search(pattern, text)
            if m:
                values.setdefault(key, []).append(float(m.group(1)))
    return {key: np.mean(v) for key, v in values.items()}


def ndof(config, basis):
    """FOM DOFs of a configuration: the DOFs of each instance's component, from the component's basis."""
    with h5py.File(config, 'r') as f:
        names = [f['components'].attrs[str(i)] for i in range(f['components'].attrs['number_of_components'])]
        meshes = np.asarray(f['components/meshes'], dtype=int)
    dofs = [h5py.File('%s_%s.000000' % (basis, name), 'r')['spatial_basis_num_rows'][0] for name in names]
    return np.sum(np.array(dofs)[meshes])


def sweep(name, x_of=int, fom_of=None):
    """x, error [%] and speedup of the points of results/<name>, by their swept value p. fom_of(p) is the FOM time
    when the runs loaded the FOM solution."""
    rows = []
    for log in glob.glob('results/%s/*.1.log' % name):
        p = int(os.path.basename(log).split('.')[0])
        m = read_runs(log[:-len('.1.log')])
        fom = m['fom'] if fom_of is None else fom_of(p)
        rows.append((x_of(p), 100 * m['error'], fom / m['rom']))
    return np.array(sorted(rows)).T


def case_figure(out, name, basis, size, basis_label):
    """Error and speedup against the basis size (top) and the FOM size (bottom); basis and size map labels to
    sweeps."""
    fig, axes = plt.subplots(2, 2, figsize=(7, 5), layout='constrained')
    for row, sweeps, label in ((axes[0], basis, basis_label), (axes[1], size, 'FOM DOFs')):
        for key, (x, e, s) in sweeps.items():
            row[0].loglog(x, e, 'o-', label=key)
            row[1].semilogx(x, s, 'o-')
        row[0].axhline(1.0, color='k', ls='--', lw=0.8)
        row[0].set_ylabel('Error [%]')
        row[1].set_ylabel('Speedup')
        for ax in row:
            ax.set_xlabel(label)
    axes[0, 0].legend()
    fig.savefig(os.path.join(out, name + '.png'), dpi=300)
    for key, (x, e, s) in basis.items():
        r = crossing(x, e)
        print('%s, %s: 1%% error at %.1f, %.1fx' % (name, key, r, np.interp(r, x, s)))


def crossing(x, e):
    """Where the error first drops to 1%, interpolated."""
    if not np.any(e <= 1.0):
        return x[np.argmin(e)]
    k = np.argmax(e <= 1.0)
    return x[0] if k == 0 else np.interp(1.0, [e[k], e[k - 1]], [x[k], x[k - 1]])


def spectra(out):
    """The variance the R-th mode of each component's basis captures."""
    fig, ax = plt.subplots(figsize=(7, 3.5), layout='constrained')
    for basis in ['linelast_cwtrain_benddisp_' + c for c in ('joint2D', 'rod2D_H', 'rod2D_V')] + \
                 ['linelast_cwtrain_r2_' + c for c in ('optjoint', 'optbeam', 'optcol')] + \
                 ['linelast_oct_cwtrain3d_v6_octet_truss_unitcell']:
        s = np.array(h5py.File(basis + '.000000', 'r')['singular_value'])
        ax.loglog(np.arange(1, s.size + 1), s ** 2 / np.sum(s ** 2), label=basis)
    ax.set_xlabel('R')
    ax.set_ylabel('Captured variance')
    ax.legend(fontsize=7)
    fig.savefig(os.path.join(out, 'results_spectra.png'), dpi=300)


def loadcases(out):
    """The error at three basis sizes, and the von Mises errors at the largest."""
    cases = ['G', 'W_EN_0', 'W_ASCE_0', 'W_EN_90', 'S_uniform', 'E_EN', 'E_k2', 'N_EN', 'N_ASCE',
             'Q_full', 'Q_chk_a', 'Q_alt_odd', 'Q_pair', 'Q_single']
    bases = ['j36b28c28', 'j40b32c32', 'j48b40c40']
    k = np.arange(len(cases))
    fig, (ae, av) = plt.subplots(2, 1, figsize=(7, 5), sharex=True, layout='constrained')
    for j, basis in enumerate(bases):
        e = [100 * read_runs('results/loadcases/%s_%s' % (c, basis))['error'] for c in cases]
        ae.bar(k + (j - 1) * 0.27, e, 0.27, label=basis)
    largest = [read_runs('results/loadcases/%s_%s' % (c, bases[-1])) for c in cases]
    av.bar(k - 0.2, [100 * m['vm_error'] for m in largest], 0.4, label='Mean (RMS)')
    av.bar(k + 0.2, [100 * m['vm_peak_error'] for m in largest], 0.4, label='Peak')
    ae.set_yscale('log')
    ae.set_ylabel('Error [%]')
    av.set_yscale('log')
    av.set_ylabel('Von Mises error [%], ' + bases[-1])
    av.set_xticks(k, cases, rotation=90)
    ae.legend()
    av.legend()
    fig.savefig(os.path.join(out, 'results_loadcases.png'), dpi=300)


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    cube = lambda basis: lambda n: ndof('config/linelast.octet_cube_%d.h5' % n, basis)

    case1 = {'Lattice': sweep('case1_basis')}
    case_figure(out, 'results_case1', case1, {'Lattice': sweep('case1_size', lambda n: ndof(
        'config/linelast.lattice_%dx%d.h5' % (n, n), 'linelast_cwtrain_benddisp'))}, 'R joint')
    case2 = {'Tower': sweep('case2_basis')}
    case_figure(out, 'results_case2', case2, {'Tower': sweep('case2_size', lambda ny: ndof(
        'config/linelast.optfom_tower_ny%d_base.h5' % ny, 'linelast_cwtrain_r2'))}, 'R joint')
    case3 = {key.capitalize(): sweep('case3_' + key) for key in ('cube', 'beam1', 'beam4')}
    case_figure(out, 'results_case3', case3, {'Cube': sweep('case3_size', cube('linelast_oct_cwtrain3d_v6'))}, 'R')
    # against the saved FOM solutions, timed by the FOM runs
    fom = lambda n: read_runs('results/case4_fom/%d' % n)['fom']
    case_figure(out, 'results_case4', {'Hyperelastic cube': sweep('case4_basis', fom_of=lambda r: fom(6))},
                {'Hyperelastic cube': sweep('case4_size', cube('nlelast_octet_disp'), fom)}, 'R')

    fig, (ae, asp) = plt.subplots(1, 2, figsize=(7, 3), layout='constrained')
    for key, (x, e, s) in {**case1, **case2, **case3}.items():
        ae.loglog(x, e, 'o-', label=key)
        asp.loglog(x, s, 'o-')
    ae.axhline(1.0, color='k', ls='--', lw=0.8)
    ae.set(xlabel='R', ylabel='Error [%]')
    asp.set(xlabel='R', ylabel='Speedup')
    ae.legend()
    fig.savefig(os.path.join(out, 'results_basis.png'), dpi=300)

    spectra(out)
    loadcases(out)


if __name__ == '__main__':
    main()
