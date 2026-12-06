#!/usr/bin/env python
"""Tests of the r grid on which MPDFcalculator returns the mPDF."""

import os
import unittest
import numpy as np
from diffpy.mpdf import MagSpecies, MagStructure, MPDFcalculator
try:  # diffpy.structure >= 3.5
    from diffpy.structure import load_structure as loadStructure
except ImportError:
    from diffpy.structure import loadStructure

HERE = os.path.dirname(os.path.abspath(__file__))


def mno(rmaxAtoms=55.0):
    struc = loadStructure(os.path.join(HERE, 'MnO_cubic.cif'))
    sp = MagSpecies(struc=struc, strucIdxs=[0, 1, 2, 3],
                    basisvecs=np.array([[1, -1, 0]]),
                    kvecs=np.array([[0.5, 0.5, 0.5]]), S=2.5,
                    ffparamkey='Mn2', rmaxAtoms=rmaxAtoms)
    ms = MagStructure(rmaxAtoms=rmaxAtoms)
    ms.loadSpecies(sp)
    ms.makeAll()
    return ms


class GridTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.ms = mno()

    def test_output_grid_is_exact(self):
        # these combinations used to return grids off by one point or
        # shifted by a fraction of rstep
        for rstep, rmin, rmax, qmax in [(0.03, 0, 20, -1), (0.015, 35, 45, -1),
                                        (0.045, 1.5, 20, 20), (0.07, 0, 20, -1),
                                        (0.011, 30, 45, -1), (0.01, 2.3, 17.7, 20)]:
            mc = MPDFcalculator(self.ms, rmin=rmin, rmax=rmax, rstep=rstep,
                                qmax=qmax)
            r, fr, dr = mc.calc(both=True)
            n = int(np.floor((rmax - rmin) / rstep + 1e-6))
            want = rmin + rstep * np.arange(n + 1)
            np.testing.assert_allclose(r, want, rtol=0, atol=1e-9)
            np.testing.assert_allclose(mc.rgrid(), want, rtol=0, atol=1e-9)
            self.assertEqual(len(fr), len(r))
            self.assertEqual(len(dr), len(r))

    def test_window_is_slice_of_full_calculation(self):
        kw = dict(qmin=0.5, qmax=25.0, rstep=0.01)
        r0, f0, d0 = MPDFcalculator(self.ms, rmin=0, rmax=45, **kw).calc(both=True)
        r, f, d = MPDFcalculator(self.ms, rmin=35, rmax=45, **kw).calc(both=True)
        m = r0 > 35 - 1e-9
        np.testing.assert_allclose(f, f0[m], rtol=0, atol=1e-10 * abs(f0).max())
        np.testing.assert_allclose(d, d0[m], rtol=0, atol=1e-10 * abs(d0).max())

    def test_calc_on_user_grid(self):
        mc = MPDFcalculator(self.ms, rmin=0, rmax=20, rstep=0.01, qmax=20)
        r0, f0 = mc.calc()
        # a commensurate grid is taken exactly
        rd = np.arange(150, 2001, 5) * 0.01  # ends at rmax, like r0
        r, f = mc.calc(r=rd)
        np.testing.assert_array_equal(r, rd)
        np.testing.assert_allclose(f, f0[150:2001:5], rtol=0, atol=1e-12)
        # an arbitrary grid is interpolated
        rd2 = np.linspace(1.503, 20.0, 777)
        r2, f2 = mc.calc(r=rd2)
        np.testing.assert_allclose(f2, np.interp(rd2, r0, f0), rtol=0,
                                   atol=1e-12)

    def test_both_returns_named_result(self):
        res = MPDFcalculator(self.ms, rmax=10).calc(both=True)
        r, fr, dr = res
        self.assertIs(res.r, r)
        self.assertIs(res.normalized, fr)
        self.assertIs(res.unnormalized, dr)


if __name__ == '__main__':
    unittest.main()
