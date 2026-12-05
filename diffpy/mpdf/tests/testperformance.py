#!/usr/bin/env python
"""Tests of the faster code paths and caches of diffpy.mpdf 1.1.0.

The optimized calculations must give the same results as straightforward
reference implementations, and the caches must never return stale results.
"""

import os
import unittest
import numpy as np
from diffpy.mpdf import MagSpecies, MagStructure, MPDFcalculator
from diffpy.mpdf.magutils import (calculatemPDF, calculateDr, terminate_mpdf,
                                  cosTransformDirectIntegration,
                                  sinTransformDirectIntegration, jCalc,
                                  getFFparams, ups, GAMMA, r_0)
try:  # diffpy.structure >= 3.5
    from diffpy.structure import load_structure as loadStructure
except ImportError:
    from diffpy.structure import loadStructure

HERE = os.path.dirname(os.path.abspath(__file__))
_trapz = getattr(np, 'trapezoid', None) or np.trapz


def reference_pair_sums(xyz, sxyz, g, calcIdxs, r):
    """Unbinned pair sums, one pair at a time (the textbook formula)."""
    rstep = r[1] - r[0]
    edges = np.concatenate([r - rstep / 2, [r[-1] + rstep / 2]])
    s1 = np.zeros(len(r))
    s2 = np.zeros(len(r))
    for i in calcIdxs:
        for j in range(len(xyz)):
            if j == i:
                continue
            d = xyz[j] - xyz[i]
            dist = np.linalg.norm(d)
            x = d / dist
            a = sxyz[i] @ sxyz[j] - (sxyz[i] @ x) * (sxyz[j] @ x)
            b = 2 * (sxyz[i] @ x) * (sxyz[j] @ x) - a
            k = np.searchsorted(edges, dist, side='right') - 1
            if 0 <= k < len(r):
                s1[k] += g[i] * g[j] * a
                s2[k] += g[i] * g[j] * b / dist ** 3
    return s1, s2


class PairSumTest(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(1)
        self.xyz = rng.uniform(-8, 8, size=(150, 3))
        self.sxyz = rng.normal(size=(150, 3))
        self.g = rng.uniform(1.9, 2.1, size=150)

    def test_matches_reference_without_broadening(self):
        calcIdxs = [0, 7, 33]
        r, fr = calculatemPDF(self.xyz, self.sxyz, self.g, calcIdxs,
                              rstep=0.05, rmax=10.0, psigma=0, qmax=-1,
                              K1=1.0, extendedrmax=0.0)
        s1, s2 = reference_pair_sums(self.xyz, self.sxyz, self.g, calcIdxs, r)
        s1 = s1 / 0.05
        s1[0] = 0
        ss2 = np.cumsum(s2)
        rr = r.copy()
        rr[0] = 1e-4 * 0.05
        ref = (s1 / rr + rr * (ss2[-1] - ss2))
        ref /= len(calcIdxs) * 1.0 / (GAMMA * r_0 / 2.0) ** 2
        np.testing.assert_allclose(fr[1:], ref[1:], rtol=1e-10, atol=1e-12)

    def test_cache_sees_moved_atoms_and_new_spins(self):
        kw = dict(calcIdxs=[0, 1], rstep=0.05, rmax=10.0, qmax=-1)
        xyz = self.xyz.copy()
        f1 = calculatemPDF(xyz, self.sxyz, self.g, **kw)[1]
        xyz[5] += 0.3  # in-place change of the same array object
        f2 = calculatemPDF(xyz, self.sxyz, self.g, **kw)[1]
        f2ref = calculatemPDF(xyz.copy(), self.sxyz, self.g, **kw)[1]
        self.assertFalse(np.allclose(f1, f2))
        np.testing.assert_array_equal(f2, f2ref)
        f3 = calculatemPDF(xyz, 2 * self.sxyz, self.g, **kw)[1]
        np.testing.assert_allclose(f3, 4 * f2, rtol=1e-12, atol=1e-14)

    def test_coincident_atoms_give_finite_result(self):
        xyz = np.vstack([self.xyz, self.xyz[3]])
        sxyz = np.vstack([self.sxyz, self.sxyz[3]])
        r, fr = calculatemPDF(xyz, sxyz, calcIdxs=[3], rstep=0.05, rmax=10.0)
        self.assertTrue(np.all(np.isfinite(fr)))

    def test_deferred_termination(self):
        kw = dict(calcIdxs=[0, 2], rstep=0.02, rmax=12.0, qmin=0.4, qmax=18.0)
        r, f = calculatemPDF(self.xyz, self.sxyz, self.g, **kw)
        r0, f0 = calculatemPDF(self.xyz, self.sxyz, self.g, terminate=False,
                               **kw)
        r1, f1 = terminate_mpdf(r0, f0, 0.4, 18.0)
        np.testing.assert_array_equal(r, r1)
        np.testing.assert_allclose(f1, f, rtol=0, atol=1e-13 * np.abs(f).max())


class FullMethodTest(unittest.TestCase):

    def test_full_equals_average_of_terminated_origins(self):
        struc = loadStructure(os.path.join(HERE, 'MnO_cubic.cif'))
        sp = MagSpecies(struc=struc, strucIdxs=[0, 1, 2, 3],
                        basisvecs=np.array([[1, 0.3, 0.7]]),
                        kvecs=np.array([[0.5, 0.5, 0.5]]), rmaxAtoms=20.0)
        ms = MagStructure(rmaxAtoms=20.0)
        ms.loadSpecies(sp)
        ms.makeAll()
        ms.calcIdxs = [0, 5, 9]
        ms.corrLength = 4.0
        mc = MPDFcalculator(ms, rmin=0, rmax=10.0, qmin=0.5, qmax=20.0)
        r, f = mc.calc(correlationMethod='full')
        ref = 0
        for i in ms.calcIdxs:
            rc, fi = calculatemPDF(ms.atoms, ms.generateScaledSpins(i),
                                   ms.gfactors, [i], mc.rstep, 0, 10.0,
                                   np.sqrt(2 * ms.Uiso), 0.5, 20.0,
                                   K1=ms.K1, corrLength=4.0)
            ref = ref + fi / len(ms.calcIdxs)
        n = len(r)
        np.testing.assert_allclose(f, ref[:n], rtol=0,
                                   atol=1e-12 * np.abs(ref).max())


class TransformTest(unittest.TestCase):

    def test_direct_integration_matches_definition(self):
        q = np.sort(np.random.default_rng(2).uniform(0.2, 15, 700))
        fq = np.exp(-0.1 * q) * np.sin(1.3 * q)
        r, fc = cosTransformDirectIntegration(q, fq, 0.0, 20.0, 0.05)
        r, fs = sinTransformDirectIntegration(q, fq, 0.0, 20.0, 0.05)
        qr = np.outer(r, q)
        ref_c = np.sqrt(2 / np.pi) * _trapz(fq * np.cos(qr), q, axis=1)
        ref_s = np.sqrt(2 / np.pi) * _trapz(fq * np.sin(qr), q, axis=1)
        np.testing.assert_allclose(fc, ref_c, rtol=0, atol=1e-12)
        np.testing.assert_allclose(fs, ref_s, rtol=0, atol=1e-12)


class CalculateDrCacheTest(unittest.TestCase):

    def test_new_form_factor_is_used(self):
        r = np.arange(0, 15.0001, 0.01)
        fr = np.sin(3 * r) * np.exp(-r / 4)
        q = np.arange(0, 25, 0.01)
        ffMn = jCalc(q, getFFparams('Mn2'))
        ffFe = jCalc(q, getFFparams('Fe3'))
        dMn = calculateDr(r, fr, q, ffMn, qmax=20.0)
        dFe = calculateDr(r, fr, q, ffFe, qmax=20.0)
        dMn2 = calculateDr(r, fr, q, ffMn, qmax=20.0)
        self.assertFalse(np.allclose(dMn, dFe))
        np.testing.assert_array_equal(dMn, dMn2)
        # paraScale and K2 scale only the cached paramagnetic term
        d0 = calculateDr(r, fr, q, ffMn, paraScale=0.0, qmax=20.0)
        d2 = calculateDr(r, fr, q, ffMn, paraScale=2.0, qmax=20.0)
        np.testing.assert_allclose(d2 - d0, 2 * (dMn - d0), atol=1e-13)


class UpsilonTest(unittest.TestCase):

    def test_matches_definition(self):
        x = np.arange(-1, 1.01, 0.5)
        grid = np.moveaxis(np.meshgrid(x, x, x, indexing='ij'), 0, -1)
        u = ups(grid)
        for idx in np.ndindex(grid.shape[:3]):
            p = grid[idx]
            n = np.linalg.norm(p)
            ref = np.zeros(3) if n < 1e-6 else p / n ** 4
            np.testing.assert_array_equal(u[idx], ref)


if __name__ == '__main__':
    unittest.main()
