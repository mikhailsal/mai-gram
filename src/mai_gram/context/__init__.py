"""Context that the model manages itself.

The port of FreeHand's method (https://github.com/microsoft/FreeHand, MIT): the
conversation lives in a ``transcript.json`` the model can edit with ``bash``, and the
edited version is what the next request sends.
"""
