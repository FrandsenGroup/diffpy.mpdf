#!/usr/bin/env python
"""Tests of the guards against silent mistakes (diffpy.mpdf 1.1.0)."""

import copy
import os
import pickle
import unittest
import warnings
import numpy as np
from diffpy.mpdf import (MagSpecies, MagStructure, MPDFcalculator,
                         MPDFtransformer, NewAttributeWarning)
from diffpy.mpdf.magutils import jCalc, getFFparams
try:  # diffpy.structure >= 3.5
    from diffpy.structure import load_structure as loadStructure
except ImportError:
    from diffpy.structure import loadStructure

HERE = os.path.dirname(os.path.abspath(__file__))


def mno_species(**kw):
    struc = loadStructure(os.path.join(HERE, 'MnO_cubic.cif'))
    args = dict(struc=struc, strucIdxs=[0, 1, 2, 3],
                kvecs=np.array([[0.5, 0.5, 0.5]]), rmaxAtoms=10.0)
    args.update(kw)
    return MagSpecies(**args)


class AttributeGuardTest(unittest.TestCase):

    def test_typo_warns_with_suggestion(self):
        ms = MagStructure()
        with self.assertWarnsRegex(NewAttributeWarning, "'calcIdxs'"):
            ms.calcList = [0]
        mc = MPDFcalculator(ms)
        with self.assertWarnsRegex(NewAttributeWarning, "'ordScale'"):
            mc.ordscale = 2.0
        with self.assertWarnsRegex(NewAttributeWarning, "'corrLength'"):
            ms.corrlength = 5.0

    def test_existing_attributes_do_not_warn(self):
        ms = MagStructure()
        sp = MagSpecies()
        mc = MPDFcalculator(ms)
        mt = MPDFtransformer()
        with warnings.catch_warnings():
            warnings.simplefilter('error', NewAttributeWarning)
            ms.calcIdxs = [0]
            ms.corrLength = 3.0
            ms.Uiso = 0.004
            sp.basisvecs = np.array([[0, 0, 1]])
            sp.ffparamkey = 'Mn2'
            mc.ordScale = 0.5
            mc.paraScale = 0.0
            mt.ff2scale = 1.7
            mt.rpoly = 0.5

    def test_copy_and_pickle(self):
        ms = MagStructure()
        ms.calcIdxs = [0]
        ms2 = copy.deepcopy(ms)
        ms3 = pickle.loads(pickle.dumps(ms))
        self.assertEqual(ms2.calcIdxs, [0])
        self.assertEqual(ms3.calcIdxs, [0])
        with self.assertWarns(NewAttributeWarning):
            ms3.calcList = [1]


class SpinLengthTest(unittest.TestCase):

    def test_warns_when_S_given_and_length_differs(self):
        sp = mno_species(S=2.5, basisvecs=np.array([[1, -1, 0]]))
        sp.makeAtoms()
        with self.assertWarnsRegex(UserWarning, 'mean length 1.41'):
            sp.makeSpins()

    def test_no_warning_without_S_or_when_consistent(self):
        with warnings.catch_warnings():
            warnings.simplefilter('error', UserWarning)
            sp = mno_species(basisvecs=np.array([[1, -1, 0]]))
            sp.makeAtoms()
            sp.makeSpins()
            sp = mno_species(S=2.5, basisvecs=np.array([[0, 0, 2.5]]))
            sp.makeAtoms()
            sp.makeSpins()

    def test_normalize_basisvecs(self):
        sp = mno_species(S=2.5, basisvecs=np.array([[1, -1, 0]]),
                         normalize_basisvecs=True)
        sp.makeAtoms()
        sp.makeSpins()
        np.testing.assert_allclose(np.linalg.norm(sp.spins, axis=1), 2.5)


class TransformerScaleTest(unittest.TestCase):

    def setUp(self):
        self.q = np.arange(0.5, 10.0, 0.01)
        self.ff = jCalc(self.q, getFFparams('Mn2'))
        self.iq = 1.7 * self.ff ** 2 * (1 + 0.3 * np.sin(2.2 * self.q) / self.q)

    def test_default_fits_every_call(self):
        mt = MPDFtransformer(self.q, self.iq, self.ff, qmax=10.0, rpoly=0.9)
        self.assertIsNone(mt.ff2scale)
        mt.getmPDF()
        first = mt.ff2scale
        self.assertAlmostEqual(first, 1.7, delta=0.15)
        # new data: the scale is fitted again, not reused from the first call
        mt.iq = 2.0 * mt.iq
        mt.getmPDF()
        self.assertAlmostEqual(mt.ff2scale / first, 2.0, places=6)

    def test_fixed_value_is_used(self):
        mt = MPDFtransformer(self.q, self.iq, self.ff, qmax=10.0, ff2scale=1.0)
        mt.getmPDF()
        self.assertEqual(mt.ff2scale, 1.0)

    def test_zero_is_deprecated(self):
        mt = MPDFtransformer(self.q, self.iq, self.ff, qmax=10.0, ff2scale=0.0)
        with self.assertWarns(DeprecationWarning):
            mt.getmPDF()
        ref = MPDFtransformer(self.q, self.iq, self.ff, qmax=10.0)
        ref.getmPDF()
        self.assertEqual(mt.ff2scale, ref.ff2scale)

    def test_bad_type_raises(self):
        mt = MPDFtransformer(self.q, self.iq, self.ff)
        with self.assertRaises(ValueError):
            mt.getmPDF(type='norm')


class CalculatorOptionsTest(unittest.TestCase):

    def test_unknown_option_warns(self):
        ms = MagStructure()
        ms.atoms = np.array([[0., 0, 0], [3., 0, 0]])
        ms.spins = np.array([[0., 0, 1], [0., 0, -1]])
        mc = MPDFcalculator(ms, rmax=5.0)
        with self.assertWarnsRegex(UserWarning, 'correlationMethod'):
            mc.calc(correlationMethod='Simple')

    def test_repr_shows_parameters(self):
        self.assertIn('qmax=25', repr(MPDFcalculator(qmax=25)))


if __name__ == '__main__':
    unittest.main()
