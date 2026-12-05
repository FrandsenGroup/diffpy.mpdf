#!/usr/bin/env python
"""Regression tests for bugs fixed in diffpy.mpdf 1.1.0."""

import os
import unittest
import numpy as np
import diffpy.mpdf
from diffpy.mpdf import MagSpecies, MagStructure, MPDFcalculator
from diffpy.mpdf.magutils import (calculatemPDF, gauss, estimate_effective_xi,
                                  generate_damping_matrix)
from diffpy.mpdf.mpdftransformer import window_Lorch
try:  # diffpy.structure >= 3.5
    from diffpy.structure import load_structure as loadStructure
except ImportError:
    from diffpy.structure import loadStructure

_trapz = getattr(np, "trapezoid", None) or np.trapz

HERE = os.path.dirname(os.path.abspath(__file__))


def mno_struc():
    return loadStructure(os.path.join(HERE, 'MnO_cubic.cif'))


class MagStructureFixes(unittest.TestCase):

    def test_makeSpecies_passes_arguments_by_name(self):
        ms = MagStructure(struc=mno_struc(), rmaxAtoms=15.0)
        ms.makeSpecies('Mn', strucIdxs=[0, 1, 2, 3],
                       basisvecs=np.array([[1, -1, 0]]),
                       kvecs=np.array([[0.5, 0.5, 0.5]]), S=2.5,
                       ffparamkey='Mn2')
        sp = ms.species['Mn']
        self.assertEqual(sp.S, 2.5)
        self.assertEqual(sp.ffparamkey, 'Mn2')
        self.assertEqual(sp.rmaxAtoms, 15.0)
        self.assertEqual(list(sp.calcIdxs), [0])
        np.testing.assert_array_equal(sp.kvecs, [[0.5, 0.5, 0.5]])
        np.testing.assert_array_equal(sp.basisvecs, [[1, -1, 0]])
        ms.makeAll()
        self.assertGreater(len(ms.atoms), 10)

    def test_latVecs_argument_is_stored(self):
        lat = np.eye(3) * 5.0
        sp = MagSpecies(useDiffpyStruc=False, latVecs=lat)
        np.testing.assert_array_equal(sp.latVecs, lat)
        self.assertEqual(np.size(sp.ff), 0)

    def test_makeGfactors_uses_species_g(self):
        sp = MagSpecies(struc=mno_struc(), strucIdxs=[0], rmaxAtoms=8.0,
                        g=2.1, S=2.5)
        ms = MagStructure(rmaxAtoms=8.0)
        ms.loadSpecies(sp)
        ms.makeAll()
        np.testing.assert_allclose(ms.gfactors, 2.1)

    def test_getCoordsFromSpecies_skips_mismatched_spins(self):
        sp = MagSpecies(struc=mno_struc(), strucIdxs=[0], rmaxAtoms=8.0)
        sp.makeAtoms()
        sp.spins = np.zeros((1, 3))  # does not match the atoms
        ms = MagStructure()
        ms.species[sp.label] = sp
        ms.getCoordsFromSpecies()
        self.assertEqual(len(ms.atoms), 0)

    def test_calcMagneticAtomRatio_without_structure(self):
        ms = MagStructure()
        ms.calcMagneticAtomRatio()  # used to raise AttributeError
        self.assertEqual(ms.magneticAtomRatio, 0)


class CalculatorFixes(unittest.TestCase):

    def setUp(self):
        sp = MagSpecies(struc=mno_struc(), strucIdxs=[0, 1, 2, 3],
                        basisvecs=np.array([[1, -1, 0]]),
                        kvecs=np.array([[0.5, 0.5, 0.5]]), S=2.5,
                        rmaxAtoms=20.0)
        self.ms = MagStructure(rmaxAtoms=20.0)
        self.ms.loadSpecies(sp)
        self.ms.makeAll()

    def test_full_correlation_method_leaves_spins_unchanged(self):
        spins = self.ms.spins.copy()
        self.ms.corrLength = 3.0
        MPDFcalculator(self.ms, rmax=10.0).calc(correlationMethod='full')
        np.testing.assert_array_equal(self.ms.spins, spins)

    def test_calc_without_structure_raises(self):
        with self.assertRaises(ValueError):
            MPDFcalculator().calc()

    def test_zero_peak_width(self):
        self.ms.Uiso = 0.0
        r, fr = MPDFcalculator(self.ms, rmax=10.0).calc()
        self.assertTrue(np.all(np.isfinite(fr)))

    def test_wide_gaussian_is_not_truncated(self):
        # A single pair broadened with sigma = 1.5 A: the delta-function term
        # (A_ij/r) must keep its full weight, which needs a kernel wider than
        # the old fixed +-3 A (= 2 sigma, which lost ~5%). Spins are chosen
        # with 2 Sx^2 = Sy^2 so that B_ij = 0 and only the delta term remains.
        xyz = np.array([[0., 0, 0], [10., 0, 0]])
        s = np.array([1.0, np.sqrt(2.0), 0.0]) / np.sqrt(3.0)
        sxyz = np.array([s, s])
        r, fr = calculatemPDF(xyz, sxyz, calcIdxs=[0], rmin=0, rmax=20,
                              rstep=0.01, psigma=1.5, extendedrmin=0,
                              extendedrmax=0)
        r0, fr0 = calculatemPDF(xyz, sxyz, calcIdxs=[0], rmin=0, rmax=20,
                                rstep=0.01, psigma=0.05, extendedrmin=0,
                                extendedrmax=0)
        # compare the integral of r*f(r) (delta part) over the peak region
        m = (r > 1) & (r < 19)
        self.assertAlmostEqual(_trapz((r * fr)[m], r[m]) /
                               _trapz((r0 * fr0)[m], r0[m]), 1.0,
                               delta=0.005)


class MiscFixes(unittest.TestCase):

    def test_lorch_window_at_zero(self):
        q = np.linspace(0, 10, 101)
        w = window_Lorch(q, 10.0)
        self.assertEqual(w[0], 1.0)
        self.assertTrue(np.all(np.isfinite(w)))
        self.assertAlmostEqual(w[-1], 0.0, places=12)

    def test_3d_gaussian_is_normalized(self):
        dr = 0.1
        x = np.arange(-3, 3 + dr / 2, dr)
        grid = np.moveaxis(np.meshgrid(x, x, x, indexing='ij'), 0, -1)
        self.assertAlmostEqual(gauss(grid, s=0.5).sum() * dr ** 3, 1.0,
                               places=4)

    def test_effective_xi_reproducible_with_seed(self):
        dm = generate_damping_matrix(np.array([1., 0, 0]), np.array([0, 1., 0]),
                                     np.array([0, 0, 1.]), 5.0, 5.0, 10.0)
        self.assertEqual(estimate_effective_xi(dm, seed=3),
                         estimate_effective_xi(dm, seed=3))


if __name__ == '__main__':
    unittest.main()
