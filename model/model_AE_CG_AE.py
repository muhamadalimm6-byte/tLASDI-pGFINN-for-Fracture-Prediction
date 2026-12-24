"""Compatibility for checkpoints saved before the two model modules were split."""

from . import model_AE_CG_AE_EX2 as ex2
from . import model_AE_CG_AE_EX3 as ex3
from .model_AE_CG_AE_EX2 import (
    AutoEncoder,
    AutoEncoderConfig,
    DEFAULT_AE_CONFIG,
    DamageEncoder,
    FiLMModulator,
    GeometryEncoder,
    freeze_geometry_and_film,
)


class GeometryDecoder(ex2.GeometryDecoder):
    def forward(self, z_g):
        if hasattr(self, "channels_geom"):
            return ex3.GeometryDecoder.forward(self, z_g)
        return super().forward(z_g)


class ConditionedDamageDecoder(ex2.ConditionedDamageDecoder):
    def forward(self, z_d, z_g):
        if hasattr(self, "channels_d"):
            return ex3.ConditionedDamageDecoder.forward(self, z_d, z_g)
        return super().forward(z_d, z_g)
