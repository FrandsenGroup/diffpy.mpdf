#!/usr/bin/env python
"""Tests of normalization and convention fixes in diffpy.mpdf 1.1.0."""

import os
import unittest
import numpy as np
from diffpy.mpdf import MagSpecies, MagStructure, MPDFcalculator, MPDFtransformer
from diffpy.mpdf.magutils import (calculateMagScatt, calculate_ordered_moment,
                                  calculate_ordered_scale, jCalc, getFFparams,
                                  sinTransformDirectIntegration)
try:  # diffpy.structure >= 3.5
    from diffpy.structure import load_structure as loadStructure
except ImportError:
    from diffpy.structure import loadStructure

HERE = os.path.dirname(os.path.abspath(__file__))


def mno(rmaxAtoms=45.0):
    struc = loadStructure(os.path.join(HERE, 'MnO_cubic.cif'))
    sp = MagSpecies(struc=struc, strucIdxs=[0, 1, 2, 3],
                    basisvecs=np.array([[1, -1, 0]]) * 2.5 / np.sqrt(2),
                    kvecs=np.array([[0.5, 0.5, 0.5]]), S=2.5,
                    ffparamkey='Mn2', rmaxAtoms=rmaxAtoms)
    ms = MagStructure(rmaxAtoms=rmaxAtoms)
    ms.loadSpecies(sp)
    ms.makeAll()
    return ms


class UisoConvention(unittest.TestCase):

    def test_pair_width_is_sqrt_2Uiso(self):
        # B_ij = 0 spins (2 Sx^2 = Sy^2), so only the Gaussian delta term
        s = np.array([1.0, np.sqrt(2.0), 0.0]) / np.sqrt(3.0)
        ms = MagStructure(Uiso=0.008)
        ms.atoms = np.array([[0., 0, 0], [5., 0, 0]])
        ms.spins = np.array([s, s])
        r, fr = MPDFcalculator(ms, rmin=3, rmax=7, rstep=0.001).calc()
        w = fr * r  # (A/r) delta(r - 5) -> A * Gaussian
        mu = np.sum(w * r) / np.sum(w)
        sigma = np.sqrt(np.sum(w * (r - mu) ** 2) / np.sum(w))
        self.assertAlmostEqual(sigma, np.sqrt(2 * 0.008), delta=0.002)

    def test_default_width_unchanged(self):
        # the default Uiso was halved together with the convention change,
        # so the default peak width (sigma = 0.1 A) is the same as before
        self.assertEqual(MagStructure().Uiso, 0.005)


class MagScattNormalization(unittest.TestCase):

    def test_round_trip(self):
        ms = mno()
        r, f = MPDFcalculator(ms, rmin=0, rmax=40, rstep=0.01).calc()
        q, sq = calculateMagScatt(r, f, qmin=0.0, qmax=20.0, qstep=0.01)
        m = q > 0.3
        rb, fb = sinTransformDirectIntegration(q[m], q[m] * (sq[m] - 1),
                                               0, 40, 0.01)
        fb *= np.sqrt(2 / np.pi)  # (2/pi) int F sin
        sel = (r > 3) & (r < 20)
        ratio = np.dot(fb[sel], f[sel]) / np.dot(f[sel], f[sel])
        self.assertAlmostEqual(ratio, 1.0, delta=0.02)

    def test_qmin_point_not_zeroed(self):
        ms = mno(25.0)
        r, f = MPDFcalculator(ms, rmin=0, rmax=20, rstep=0.01).calc()
        q, sq = calculateMagScatt(r, f, qmin=0.5, qmax=5.0, qstep=0.01)
        self.assertAlmostEqual(q[0], 0.5)
        self.assertNotEqual(sq[0], 0.0)


class TransformerPolynomial(unittest.TestCase):

    def setUp(self):
        self.q = np.arange(0.5, 10.0, 0.01)
        self.ff = jCalc(self.q, getFFparams('Mn2'))
        self.iq = self.ff ** 2 * (1 + 0.3 * np.sin(2.2 * self.q) / self.q
                                  + 0.02 * self.q)

    def run_rpoly(self, rpoly):
        mt = MPDFtransformer(self.q, self.iq, self.ff, qmin=0.5, qmax=10.0,
                             rpoly=rpoly, ff2scale=1.0)
        mt.getmPDF()
        return mt

    def test_weights(self):
        for nr in [1.0, 1.25, 2.0, 2.9]:
            mt = self.run_rpoly(nr * np.pi / 10.0)
            w_high = nr - np.floor(nr)
            np.testing.assert_allclose(
                mt.bkg, (1 - w_high) * mt.bkga + w_high * mt.bkgb,
                rtol=1e-12, atol=1e-12)
            # an integer degree must give a nonzero correction
            self.assertGreater(np.abs(mt.bkg).max(), 0.0)

    def test_rpoly_zero_switches_off(self):
        self.assertEqual(np.abs(self.run_rpoly(0.0).bkg).max(), 0.0)


class OrderedMoment(unittest.TestCase):

    def setUp(self):
        self.ms = mno(25.0)
        self.mc = MPDFcalculator(self.ms, rmax=20.0)
        self.mc.ordScale = 0.4

    def test_uncertainty_matches_numerical_derivatives(self):
        for xi in [0.0, 8.0]:
            self.ms.corrLength = xi
            dS, dN, dX = 0.01, 0.02, 0.5
            m, dm = calculate_ordered_moment(self.mc, 1.3, True, [dS, dN, dX])
            h = 1e-6

            def mom(o, n, x):
                self.mc.ordScale, self.ms.corrLength = o, x
                val = calculate_ordered_moment(self.mc, n)
                self.mc.ordScale, self.ms.corrLength = 0.4, xi
                return val
            g1 = (mom(0.4 + h, 1.3, xi) - m) / h
            g2 = (mom(0.4, 1.3 + h, xi) - m) / h
            g3 = (mom(0.4, 1.3, xi + h) - m) / h if xi else 0.0
            expect = np.sqrt((g1 * dS) ** 2 + (g2 * dN) ** 2 + (g3 * dX) ** 2)
            self.assertAlmostEqual(dm / expect, 1.0, places=4)

    def test_moment_and_scale_are_inverses(self):
        m = calculate_ordered_moment(self.mc, 1.3)
        self.assertAlmostEqual(calculate_ordered_scale(self.ms, m, 1.3), 0.4,
                               places=10)
        # a fully ordered S = 5/2 spin with g = 2 and unit ordScale... gives
        # g*S*sqrt(ordScale*<b>^2/(nucScale*ns)); check the S = 2.5 factor
        self.assertAlmostEqual(np.linalg.norm(self.ms.spins[0]), 2.5)


if __name__ == '__main__':
    unittest.main()
