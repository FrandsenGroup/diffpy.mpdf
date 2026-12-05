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

"""class to perform mPDF calculations"""

import copy
import warnings
from collections import namedtuple
import numpy as np
from diffpy.mpdf._guard import AttributeGuard
import matplotlib.pyplot as plt
from diffpy.mpdf.magutils import calculatemPDF, calculateDr, terminate_mpdf

# Result of MPDFcalculator.calc(both=True). It unpacks like the plain tuple
# returned before:  r, fr, dr = mc.calc(both=True)
MPDFResult = namedtuple('MPDFResult', ['r', 'normalized', 'unnormalized'])


def _on_grid(rcalc, y, rout, rstep):
    """Return y (given on rcalc = rstep*k, k = 0, 1, ...) at the points rout.

    Points commensurate with rstep are taken exactly; any other grid is
    linearly interpolated.
    """
    k = rout / rstep
    ki = np.round(k).astype(int)
    if (np.all(np.abs(k - ki) < 1e-6) and ki.min() >= 0
            and ki.max() < len(y)):
        return y[ki]
    return np.interp(rout, rcalc, y)

class MPDFcalculator(AttributeGuard):
    """Create an MPDFcalculator object to help calculate mPDF functions.

    This class is loosely modelled after the PDFcalculator class in diffpy.
    At minimum, it requires a magnetic structure with atoms and spins, and
    it calculates the mPDF from that. Various other options can be specified
    for the calculated mPDF.

    Args:
        magstruc (MagStructure object): provides information about the
            magnetic structure. Must have arrays of atoms and spins.
        extendedrmin (float): extension of the r-grid on which the mPDF is
            calculated to properly account for contribution of pairs just
            before the boundary. 4 A by default.
        extendedrmax (float): extension of the r-grid on which the mPDF is
            calculated to properly account for contribution of pairs just
            outside the boundary. 4 A by default.
        qdamp (float): usual PDF qdamp parameter. Turned off if set to zero.
        qmin (float): minimum experimentally accessible q-value (to be used
            for simulating termination ripples). If <0, no termination effects
            are included.
        qmax (float): maximum experimentally accessible q-value (to be used
            for simulating termination ripples). If <0, no termination effects
            are included.
        rmin (float): minimum value of r for which mPDF should be calculated.
        rmax (float): maximum value of r for which mPDF should be calculated.
        rstep (float): step size for r-grid of calculated mPDF.
        ordScale (float): overall scale factor for the mPDF function f(r).
        paraScale (float): scale factor for the paramagnetic part of the
            unnormalized mPDF d(r). It has no effect on the normalized mPDF
            f(r), so it must be fixed (not refined) in fits to f(r) or G(r).
        rmintr (float): minimum value of r for the Fourier transform of the
            magnetic form factor required for unnormalized mPDF.
        rmaxtr (float): maximum value of r for the Fourier transform of the
            magnetic form factor required for unnormalized mPDF.
        drtr (float): step size for r-grid used for calculating Fourier
            transform of magnetic form mactor.
        label (string): Optional descriptive string for the MPDFcalculator.
        qwindow (numpy array): Q-space window function applied to the data
            prior to Fourier transformation. Not used by default.
        qgrid (numpy array): Q-space grid on which the window function is
            defined.
        """
    def __init__(self, magstruc=None, extendedrmax=4.0,
                 extendedrmin=4.0, qdamp=0.0, qmin=0.0,
                 qmax=-1.0, rmin=0.0, rmax=20.0, rstep=0.01,
                 ordScale=1.0, paraScale=1.0, rmintr=-5.0,
                 rmaxtr=5.0, label='', qwindow=None, qgrid=None):
        if magstruc is None:
            self.magstruc = []
        else:
            self.magstruc = magstruc
            if magstruc.rmaxAtoms < rmax:
                warnings.warn('MagStructure.rmaxAtoms ({0}) is smaller than rmax '
                              '({1}); the structure may not be big enough for '
                              'the calculation range.'.format(magstruc.rmaxAtoms,
                                                              rmax),
                              UserWarning, stacklevel=2)
        self.extendedrmin = extendedrmin
        self.extendedrmax = extendedrmax
        self.qdamp = qdamp
        self.qmin = qmin
        self.qmax = qmax
        self.rmin = rmin
        self.rmax = rmax
        self.rstep = rstep
        self.ordScale = ordScale
        self.paraScale = paraScale
        self.rmintr = rmintr
        self.rmaxtr = rmaxtr
        self.label = label
        if qwindow is None:
            self.qwindow = np.array([0])
        else:
            self.qwindow = qwindow
        if qgrid is None:
            self.qgrid = np.array([0])
        else:
            self.qgrid = qgrid
        self._guard_on = True

    def __repr__(self):
        info = ('MPDFcalculator(rmin={0}, rmax={1}, rstep={2}, qmin={3}, '
                'qmax={4}, qdamp={5}, ordScale={6}, paraScale={7})'.format(
                    self.rmin, self.rmax, self.rstep, self.qmin, self.qmax,
                    self.qdamp, self.ordScale, self.paraScale))
        if self.label == '':
            return info
        else:
            return self.label + ': ' + info

    def calc(self, normalized=True, both=False, correlationMethod='simple',
             linearTermMethod='exact', r=None):
        """Calculate the magnetic PDF.

        The result is given on the grid rgrid() = rmin + k*rstep, k = 0..n,
        ending at the last point <= rmax, or on the grid r if one is given.

        Args:
            normalized (boolean): indicates whether or not the normalized mPDF
                should be returned.
            both (boolean): indicates whether or not both normalized and
                unnormalized mPDF quantities should be returned.
            correlationMethod (string): determines how the calculation should
                be done if the correlation length is finite. Options are:
                'simple'; exponential envelope is applied to the mPDF
                'full'; actual spin magnitudes are adjusted according to the
                        correlation length; more accurate (especially for very
                        short correlation lengths) but slower (especially if
                        rmax is beyond ~30 A)
                'auto'; full method is chosen if xi <= 5 A, simple otherwise
                Note that any other option will be converted to 'simple'
            linearTermMethod (string): determines how the calculation will
                handle the linear term present for magnetic structures with a net
                magnetization. Options are:
                'exact'; slope will be calculated from the values of
                    MagStructure.rho0 and MagStructure.netMag, damping set by
                    MagStructure.corrLength.
                'autoslope': slope will be determined by least-squares
                    minimization of the calculated mPDF, thereby ensuring that
                    the mPDF oscillates around zero, as it is supposed to.
                    Damping set by MagStructure.corrLength.
                'fullauto': slope and damping set by least-squares minimization.
                    This should only be used in the case of an anisotropic
                    correlation length.
                Note that any other option will be converted to 'exact'.
            r (numpy array): optional r grid (e.g. the r values of the data)
                on which to return the mPDF. The calculation is done on a grid
                of spacing rstep and taken exactly at points that are
                multiples of rstep; other points are linearly interpolated, so
                rstep should be fine compared with the peak widths.
        Returns: numpy array giving the r grid of the calculation, as well as
            one or both of the mPDF quantities. With both=True this is an
            MPDFResult namedtuple (r, normalized, unnormalized).
        """
        if not hasattr(self.magstruc, 'atoms'):
            raise ValueError('MPDFcalculator.magstruc must be set to a '
                             'MagStructure before calling calc().')
        # MagStructure.Uiso is the isotropic displacement parameter of each
        # magnetic ion, as in the atomic PDF; a pair of independently
        # vibrating ions has a distance spread sigma^2 = 2 Uiso.
        peakWidth = np.sqrt(2.0 * self.magstruc.Uiso)
        if correlationMethod not in ['simple', 'full', 'auto']:
            warnings.warn('Unknown correlationMethod {0!r}; using '
                          "'simple'.".format(correlationMethod), UserWarning,
                          stacklevel=2)
            correlationMethod = 'simple'  # convert non-standard inputs to simple
        if linearTermMethod not in ['exact', 'autoslope', 'fullauto']:
            warnings.warn('Unknown linearTermMethod {0!r}; using '
                          "'exact'.".format(linearTermMethod), UserWarning,
                          stacklevel=2)
            linearTermMethod = 'exact'  # convert non-standard inputs to exact
        if r is None:
            rout = self.rgrid()
        else:
            rout = np.asarray(r, dtype=float)
        rmincalc = rout.min()
        rmaxcalc = rout.max()
        dampingMat = self.magstruc.dampingMat
        xi = self.magstruc.corrLength
        if correlationMethod == 'auto':  # convert to full or simple
            if xi <= 5.0:
                correlationMethod = 'full'
            else:
                correlationMethod = 'simple'

        if type(dampingMat) == np.ndarray and correlationMethod != 'full':
            warnings.warn("correlationMethod should be 'full' when the damping "
                          "matrix is used instead of a scalar correlation "
                          "length.", UserWarning, stacklevel=2)
        if type(dampingMat) != np.ndarray and linearTermMethod == 'fullauto':
            warnings.warn("linearTermMethod='fullauto' should only be used with "
                          "an anisotropic correlation length (damping "
                          "matrix).", UserWarning, stacklevel=2)
        if (xi==0) and (type(dampingMat) != np.ndarray):
            calcIdxs = self.magstruc.calcIdxs
            rcalc, frcalc = calculatemPDF(self.magstruc.atoms, self.magstruc.spins,
                                          self.magstruc.gfactors, calcIdxs,
                                          self.rstep, rmincalc, rmaxcalc,
                                          peakWidth, self.qmin, self.qmax,
                                          self.qdamp, self.extendedrmin,
                                          self.extendedrmax, self.ordScale,
                                          self.magstruc.K1, self.magstruc.rho0,
                                          self.magstruc.netMag, xi,
                                          linearTermMethod, False, self.qwindow,
                                          self.qgrid)
        elif correlationMethod == 'full':  # change magnitudes of the spins
            for i, currentIdx in enumerate(self.magstruc.calcIdxs):
                scaledSpins = self.magstruc.generateScaledSpins(currentIdx)
                rcalc, frtemp = calculatemPDF(self.magstruc.atoms, scaledSpins,
                                              self.magstruc.gfactors, [currentIdx],
                                              self.rstep, rmincalc, rmaxcalc,
                                              peakWidth, self.qmin, self.qmax,
                                              self.qdamp, self.extendedrmin,
                                              self.extendedrmax, self.ordScale,
                                              self.magstruc.K1, self.magstruc.rho0,
                                              self.magstruc.netMag, xi,
                                              linearTermMethod, False, self.qwindow,
                                              self.qgrid, terminate=False)
                if i==0:
                    frcalc = 1.0*frtemp
                else:
                    frcalc += frtemp
            frcalc /= len(self.magstruc.calcIdxs)
            # the termination is linear: apply it once, to the average
            rcalc, frcalc = terminate_mpdf(rcalc, frcalc, self.qmin, self.qmax,
                                           self.qwindow, self.qgrid)
        else:  # simple method: apply exponential envelope
            calcIdxs = self.magstruc.calcIdxs
            rcalc, frcalc = calculatemPDF(self.magstruc.atoms, self.magstruc.spins,
                                          self.magstruc.gfactors, calcIdxs,
                                          self.rstep, rmincalc, rmaxcalc,
                                          peakWidth, self.qmin, self.qmax,
                                          self.qdamp, self.extendedrmin,
                                          self.extendedrmax, self.ordScale,
                                          self.magstruc.K1, self.magstruc.rho0,
                                          self.magstruc.netMag, xi,
                                          linearTermMethod, True, self.qwindow,
                                          self.qgrid)
        # put the calculation on the output grid
        fout = _on_grid(rcalc, frcalc, rout, self.rstep)
        if normalized and not both:
            return rout, fout
        Drcalc = calculateDr(rcalc, frcalc, self.magstruc.ffqgrid,
                             self.magstruc.ff, self.paraScale, self.rmintr,
                             self.rmaxtr, self.rstep, self.qmin, self.qmax,
                             self.magstruc.K1, self.magstruc.K2,
                             self.qwindow, self.qgrid)
        Dout = _on_grid(rcalc, Drcalc, rout, self.rstep)
        if not both:
            return rout, Dout
        return MPDFResult(rout, fout, Dout)

    def plot(self, normalized=True, both=False, scaled=True,
             correlationMethod='simple', linearTermMethod='exact'):
        """Plot the magnetic PDF.

        Args:
            normalized (boolean): indicates whether or not the normalized mPDF
                should be plotted.
            both (boolean): indicates whether or not both normalized and
                unnormalized mPDF quantities should be plotted.
            correlationMethod (string): determines how the calculation should
                be done if the correlation length is finite. Options are:
                'simple'; exponential envelope is applied to the mPDF
                'full'; actual spin magnitudes are adjusted according to the
                        correlation length; more accurate (especially for very
                        short correlation lengths) but slower (especially if
                        rmax is beyond ~30 A)
                'auto'; full method is chosen if xi <= 5 A, simple otherwise
                Note that any other option will be converted to 'simple'
            linearTermMethod (string): determines how the calculation will
                handle the linear term present for magnetic structures with a net
                magnetization. Options are:
                'exact'; slope will be calculated from the values of
                    MagStructure.rho0 and MagStructure.netMag, damping set by
                    MagStructure.corrLength.
                'autoslope': slope will be determined by least-squares
                    minimization of the calculated mPDF, thereby ensuring that
                    the mPDF oscillates around zero, as it is supposed to.
                    Damping set by MagStructure.corrLength.
                'fullauto': slope and damping set by least-squares minimization.
                    This should only be used in the case of an anisotropic
                    correlation length.
                Note that any other option will be converted to 'exact'.
        """
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.set_xlabel(r'r ($\mathdefault{\AA}$)')
        ax.set_xlim(xmin=self.rmin, xmax=self.rmax)
        if normalized and not both:
            rcalc, frcalc = self.calc(normalized, both, correlationMethod, linearTermMethod)
            ax.plot(rcalc, frcalc) 
            ax.set_ylabel(r'f ($\mathdefault{\AA^{-2}}$)')
        elif not normalized and not both:
            rcalc, Drcalc = self.calc(normalized, both, correlationMethod, linearTermMethod)
            ax.plot(rcalc, Drcalc)
            ax.set_ylabel(r'd ($\mathdefault{\AA^{-2}}$)')
        else:
            rcalc, frcalc, Drcalc = self.calc(normalized, both, correlationMethod, linearTermMethod)
            if scaled:
                frscl = np.max(np.abs(frcalc))
                drscl = np.max(np.abs(Drcalc[rcalc>1.5]))
                scl = frscl / drscl
            else:
                scl = 1.0
            ax.plot(rcalc, frcalc, 'b-', label='f(r)')
            ax.plot(rcalc, scl * Drcalc, 'r-', label='d(r)')
            ax.set_ylabel(r'f, d ($\mathdefault{\AA^{-2}}$)')
            plt.legend(loc='best')
        plt.show()

    def runChecks(self):
        """Run some quick checks to help with troubleshooting.
        """
        print('Running checks on MPDFcalculator...\n')

        flagCount = 0
        flag = False

        ### check if number of spins and atoms do not match
        if self.magstruc.atoms.shape[0] != self.magstruc.spins.shape[0]:
            flag = True
        if flag:
            flagCount += 1
            print('Number of atoms and spins do not match; try calling')
            print('makeAtoms() and makeSpins() again on your MagStructure.\n')
        flag = False

        ### check for nan values in spin array
        if np.any(np.isnan(self.magstruc.spins)):
            flag = True
        if flag:
            flagCount += 1
            print('Spin array contains nan values ("not a number").\n')
        flag = False

        ### check if rmax is too big for rmaxAtoms in structure
        for key in self.magstruc.species:
            if self.magstruc.species[key].rmaxAtoms < self.rmax:
                flag = True
        if flag:
            flagCount += 1
            print('Warning: the atoms in your MagStructure may not fill a')
            print('volume large enough for the desired rmax for the mPDF')
            print('calculation. Adjust rmax and/or rmaxAtoms in the')
            print('MagSpecies or MagStructure objects.\n')
        flag = False

        ### check for unphysical parameters like negative scale factors
        if np.min((self.paraScale, self.ordScale)) < 0:
            flag = True
        if flag:
            flagCount += 1
            print('Warning: you have a negative scale factor.')
            print(('Paramagnetic scale = ', self.paraScale))
            print(('Ordered scale = ', self.ordScale))
        flag = False

        if flagCount == 0:
            print('All checks passed. No obvious problems found.\n')

    def rgrid(self):
        """Return the r grid of the mPDF calculator: rmin + k*rstep for
        k = 0..n, where rmin + n*rstep is the last point <= rmax."""
        n = int(np.floor((self.rmax - self.rmin) / self.rstep + 1e-6))
        return self.rmin + self.rstep * np.arange(n + 1)

    def copy(self):
        """Return a deep copy of the MPDFcalculator object."""
        return copy.deepcopy(self)

