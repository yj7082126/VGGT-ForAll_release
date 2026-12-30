# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""VGGT-Omega inference package."""

__version__ = "0.0.1"

__all__ = ["VGGTOmega", "__version__"]


def __getattr__(name):
    if name == "VGGTOmega":
        from .models import VGGTOmega

        return VGGTOmega
    raise AttributeError(name)
