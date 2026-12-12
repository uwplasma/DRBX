"""Traceable state and options for the six-field owner operator."""
from ..options import WALL_LAW_NAMES
from dataclasses import dataclass
from typing import NamedTuple
import jax


@dataclass(frozen=True)
class Switches:
    em: str = 'off'
    flutter: str = 'off'
    wall: str = 'manufactured'

    def require_implemented(self):
        if self.em not in ('off','on') or self.flutter not in ('off','on') or self.wall not in ('manufactured', *WALL_LAW_NAMES):
            raise NotImplementedError('Need em/flutter=off/on and wall=manufactured/conducting_wall/floating_wall')
        if self.flutter=='on' and self.em!='on':
            raise ValueError('flutter=on requires em=on')


@dataclass(frozen=True)
class Plan:
    ctx: object
    params: object
    q: dict
    chi: object
    mass_ratio: object
    nu: object
    beta_hat: object
    opts: object
    qparams: tuple
    wall_ops: object
    afc: object
    endpoint: object
    electron_afc: object
    runtime_options: object = None
    shared_edges: object = None


jax.tree_util.register_dataclass(Plan, data_fields=[
    'ctx', 'params', 'q', 'chi', 'mass_ratio',
    'nu', 'beta_hat', 'wall_ops', 'afc','endpoint','electron_afc','shared_edges'],
    meta_fields=['opts', 'qparams', 'runtime_options'])


class WallData(NamedTuple):
    polarization_source: object = None
    closure: object = None
    ampere_source: object = None
