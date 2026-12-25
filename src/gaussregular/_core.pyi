from __future__ import annotations

from typing import Any

import numpy.typing as npt

__version__: str

class GaussianRegridder:
    def __init__(
        self,
        pl: npt.ArrayLike,
        *,
        nlon: int | None = None,
        method: str = "linear",
        missval: float = ...,
        np: int | None = None,
        xfirst: float = 0.0,
        xlast: float = 360.0,
    ) -> None: ...
    @property
    def nlat(self) -> int: ...
    @property
    def nlon(self) -> int: ...
    @property
    def total_points(self) -> int: ...
    @property
    def method(self) -> str: ...
    @property
    def missval(self) -> float: ...
    @property
    def is_global(self) -> bool: ...
    def convert(
        self,
        values: npt.ArrayLike,
        precision: str = "auto",
        missval: float | None = None,
        method: str | None = None,
    ) -> npt.NDArray[Any]: ...
    def __call__(
        self,
        values: npt.ArrayLike,
        precision: str = "auto",
        missval: float | None = None,
        method: str | None = None,
    ) -> npt.NDArray[Any]: ...
    def __repr__(self) -> str: ...

def reduced_row(pl: int, xfirst: float, xlast: float) -> tuple[int, int, int]: ...
def is_global(np: int, pl: npt.ArrayLike, xfirst: float, xlast: float) -> bool: ...
def infer_nlon(pl: npt.ArrayLike, np: int, xfirst: float, xlast: float) -> int: ...
def regularize_values(
    values: npt.ArrayLike,
    pl: npt.ArrayLike,
    missval: float,
    nearest: bool,
    nlon: int,
    fast: bool | None = None,
    output_double: bool | None = None,
) -> npt.NDArray[Any]: ...
def regularize_values_batch(
    values: npt.ArrayLike,
    pl: npt.ArrayLike,
    missval: float,
    nearest: bool,
    nlon: int,
    fast: bool | None = None,
    output_double: bool | None = None,
) -> npt.NDArray[Any]: ...
