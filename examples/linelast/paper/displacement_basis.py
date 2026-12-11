#!/usr/bin/env python3
"""A displacement basis for the hyperelastic octet cell, in libROM's basis format so that basis/prefix loads it.

The nlelast snapshots are positions: each cell's column is X + T + u, with X the reference cell, T the shift to where
the cell sits and u its displacement. The basis keeps four fixed columns, X and constant shifts in x, y and z, and adds
the POD of u projected off them, so number_of_basis = 4 + R gives R displacement modes.

    python3 displacement_basis.py <out prefix> <sample prefix> [<sample prefix> ...]
"""
import sys

import h5py
import numpy as np

COMPONENT = 'octet_truss_unitcell'
DIM = 3


def load_snapshots(sample_prefix):
    with h5py.File('%s_sample_%s_snapshot.000000' % (sample_prefix, COMPONENT), 'r') as f:
        shape = int(f['snapshot_matrix_num_rows'][0]), int(f['snapshot_matrix_num_cols'][0])
        return np.array(f['snapshot_matrix']).reshape(shape)


def count_cells(S):
    """The undeformed cells come first, each the first one shifted by a constant per component."""
    n = S.shape[0] // DIM
    for k in range(1, S.shape[1]):
        if np.ptp((S[:, k] - S[:, 0]).reshape(DIM, n), axis=1).max() > 1e-8:
            return k
    return S.shape[1]


def displacements(S):
    ncell = count_cells(S)
    cell = np.tile(np.arange(ncell), S.shape[1] // ncell)
    return S - S[:, cell]


def fixed_columns(X):
    """X and the constant shifts in x, y, z (dofs ordered by component), orthonormalized."""
    n = X.size // DIM
    shifts = np.zeros((X.size, DIM))
    for i in range(DIM):
        shifts[i * n:(i + 1) * n, i] = 1.0
    Q, _ = np.linalg.qr(np.column_stack([X, shifts]))
    return Q


def main():
    out, *samples = sys.argv[1:]
    runs = [load_snapshots(p) for p in samples]
    X = runs[0][:, 0]
    F = fixed_columns(X)
    U = np.column_stack([displacements(S) for S in runs])
    U -= F @ (F.T @ U)
    W, s, _ = np.linalg.svd(U, full_matrices=False)
    keep = s > 1e-10 * s[0]
    # orthonormalize again: the trailing modes carry round-off in the fixed directions
    Q, R = np.linalg.qr(np.column_stack([F, W[:, keep]]))
    basis = Q * np.sign(np.diag(R))
    singular_values = np.concatenate([np.full(F.shape[1], np.inf), s[keep]])

    rows, cols = basis.shape
    with h5py.File('%s_%s.000000' % (out, COMPONENT), 'w') as f:
        f['spatial_basis'] = basis.ravel()
        f['spatial_basis_num_rows'] = np.array([rows], dtype=np.int32)
        f['spatial_basis_num_cols'] = np.array([cols], dtype=np.int32)
        f['singular_value'] = singular_values
        f['singular_value_size'] = np.array([cols], dtype=np.int32)
    print('%s: 4 fixed and %d displacement modes from %d snapshots' % (out, keep.sum(), U.shape[1]))


if __name__ == '__main__':
    main()
