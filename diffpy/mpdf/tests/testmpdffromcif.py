#!/usr/bin/env python
##############################################################################
#
# diffpy.mpdf         by Frandsen Group
#                     Benjamin A. Frandsen benfrandsen@byu.edu
#                     (c) 2022 Benjamin Allen Frandsen
#                      All rights reserved
#
# File coded by:    Benjamin Frandsen
#
# See AUTHORS.txt for a list of people who contributed.
# See LICENSE.txt for license information.
#
##############################################################################

"""Unit tests for mPDF calculations of a structure loaded from a CIF.

The unnormalized mPDF must satisfy, in Q space,
    I_m(Q) = K1 F_m(Q)^2 [S(Q) - 1] + K2 F_m(Q)^2,
i.e. the sine transform of d(r) equals K1 F_m^2 times that of f(r) (ordered
part) plus Q K2 F_m^2 (paramagnetic self-scattering part). This replaces an
old snapshot value that no longer matched any version of the code.
"""

import os
import unittest
import numpy as np
import diffpy.mpdf
try:  # diffpy.structure >= 3.5
    from diffpy.structure import load_structure as loadStructure
except ImportError:
    from diffpy.structure import loadStructure
from diffpy.mpdf.magutils import sinTransformDirectIntegration

HERE = os.path.dirname(os.path.abspath(__file__))


def _mno_structure(rmaxAtoms=50.0):
    struc = loadStructure(os.path.join(HERE, 'MnO_cubic.cif'))
    msp = diffpy.mpdf.MagSpecies(struc=struc, rmaxAtoms=rmaxAtoms)
    msp.strucIdxs = [0, 1, 2, 3]
    msp.basisvecs = np.array([[1, -1, 0]])
    msp.kvecs = np.array([[0.5, 0.5, 0.5]])
    msp.ffparamkey = 'Mn2'
    msp.S = 2.5
    mstr = diffpy.mpdf.MagStructure(rmaxAtoms=rmaxAtoms)
    mstr.loadSpecies(msp)
    mstr.makeAll()
    return mstr


def _sine(r, y, q):
    """Plain sine transform  int y(r) sin(Qr) dr  on the grid q."""
    rr, fq = sinTransformDirectIntegration(r, y, q[0], q[-1], q[1] - q[0])
    return fq[:len(q)] / np.sqrt(2.0 / np.pi)


class mPDFfromCIFtest(unittest.TestCase):

    def setUp(self):
        self.mstr = _mno_structure()
        self.q = np.arange(0.5, 8.0, 0.01)
        self.ff = np.interp(self.q, self.mstr.ffqgrid, self.mstr.ff)

    def test_ordered_part_of_unnormalized_mpdf(self):
        mc = diffpy.mpdf.MPDFcalculator(magstruc=self.mstr, rmin=0.0,
                                        rmax=40.0, rstep=0.01, paraScale=0.0)
        r, fr, dr = mc.calc(both=True)
        taper = np.exp(-(r / 20.0) ** 2)  # suppress the cutoff at rmax
        Ff = _sine(r, fr * taper, self.q)
        Fd = _sine(r, dr * taper, self.q)
        big = np.abs(Ff) > 0.3 * np.abs(Ff).max()
        ratio = Fd[big] / (Ff[big] * self.ff[big] ** 2)
        self.assertAlmostEqual(np.median(ratio) / self.mstr.K1, 1.0, delta=0.01)

    def test_paramagnetic_part_of_unnormalized_mpdf(self):
        mc = diffpy.mpdf.MPDFcalculator(magstruc=self.mstr, rmin=0.0,
                                        rmax=40.0, rstep=0.01, paraScale=1.0,
                                        ordScale=0.0)
        r, dr = mc.calc(normalized=False)
        Fp = _sine(r, dr, self.q)
        ratio = Fp / (self.q * self.ff ** 2 * self.mstr.K2)
        self.assertAlmostEqual(np.median(ratio), 1.0, delta=0.01)
        self.assertLess(np.std(ratio), 0.02)


if __name__ == '__main__':
    unittest.main()

# End of file
