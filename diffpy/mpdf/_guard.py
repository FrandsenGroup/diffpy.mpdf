#!/usr/bin/env python
##############################################################################
#
# diffpy.mpdf         by Frandsen Group
#                     Benjamin A. Frandsen benfrandsen@byu.edu
#                     (c) 2022 Benjamin Allen Frandsen
#                      All rights reserved
#
# See AUTHORS.txt for a list of people who contributed.
# See LICENSE.txt for license information.
#
##############################################################################

"""Warn when a misspelled attribute is assigned to a diffpy.mpdf object.

Assigning to an attribute that does not exist, e.g. ``mstruc.calcList = [0]``
instead of ``mstruc.calcIdxs = [0]``, silently creates a new attribute that
the calculation never reads. The classes of diffpy.mpdf therefore warn when
a new public attribute is created after construction. To attach your own
attributes on purpose, silence the warning with

    import warnings
    from diffpy.mpdf import NewAttributeWarning
    warnings.simplefilter('ignore', NewAttributeWarning)
"""

import difflib
import warnings

__all__ = ['NewAttributeWarning']


class NewAttributeWarning(UserWarning):
    """A new attribute was created on a diffpy.mpdf object (likely a typo)."""


class AttributeGuard:
    """Mixin: warn when a new public attribute is created after __init__.

    Subclasses call ``self._guard_on = True`` at the end of ``__init__``.
    """

    _guard_on = False

    def __setattr__(self, name, value):
        if (self._guard_on and not name.startswith('_')
                and not hasattr(self, name)):
            known = [a for a in dir(self) if not a.startswith('_')]
            lower = {a.lower(): a for a in known}
            if name.lower() in lower:
                close = [lower[name.lower()]]
            else:
                close = difflib.get_close_matches(name, known, n=1, cutoff=0.6)
            msg = ('{0} has no attribute {1!r}; a new attribute was created, '
                   'but diffpy.mpdf does not use it.'
                   .format(type(self).__name__, name))
            if close:
                msg += ' Did you mean {0!r}?'.format(close[0])
            warnings.warn(msg, NewAttributeWarning, stacklevel=2)
        object.__setattr__(self, name, value)
