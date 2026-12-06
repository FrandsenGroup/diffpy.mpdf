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


"""Definition of __version__, __date__, __gitsha__, __timestamp__.

The version comes from the installed package metadata (pyproject.toml).
__date__, __gitsha__ and __timestamp__ are kept for backward compatibility
and are empty unless the package metadata provides them.
"""

try:
    from importlib.metadata import version as _version, PackageNotFoundError
except ImportError:  # Python < 3.8
    from importlib_metadata import version as _version, PackageNotFoundError

try:
    __version__ = _version('diffpy.mpdf')
except PackageNotFoundError:
    __version__ = '0+unknown'

__date__ = ''
__gitsha__ = ''
__timestamp__ = 0

# End of file
