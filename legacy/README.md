# Legacy C and Fortran Reference Sources

This `legacy/` directory archives the original v0.1.3 C extension, Fortran reference kernel, and legacy build scripts superseded by the Pure-Rust double-precision workspace (`rust/gaussregular-core` and `rust/gaussregular-py`):

- `_core.c`: Original Python/NumPy C extension (`gaussregular._core`).
- `gauss2regular.f90`: Reference Fortran implementation.
- `meson.build`, `meson_options.txt`, `setup.py`: Legacy C/Meson/setuptools build configuration.
