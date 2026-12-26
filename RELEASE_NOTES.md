# numlua 0.32.0

NumPy-shaped arrays for LuaJIT, backed by luatorch. 0.32.0 collects the
Unreleased work since 0.31.0: NumPy 2.x testing and generator helpers,
axis-table support across reductions, mixed-dtype promotion in every
combining and linear-algebra helper, poly1d interoperability, and gzip text
I/O.

## Reductions and axis tables

- Axis-table support for `sum`/`prod`/`mean`/`ptp`/`nanmin`/`nanmax`, for
  `nansum`/`nanprod`/`nanmean`/`median`/`nanmedian`, for
  `max`/`min`/`any`/`all`/`count_nonzero`, for `minmax`/`var`/`std`/
  `nanvar`/`nanstd`, and for `quantile`/`percentile`/`nanquantile`/
  `nanpercentile` plus `average`.
- `average` `keepdims`, iqr table axes, N-D and axis-aware `trim_zeros`, N-D
  axis shuffle/permutation, `meshgrid` dtype promotion, `show_runtime` and
  `show_config` modes, and a bool dtype alias.

## Dtype promotion

- Mixed-dtype promotion in `append`/`concatenate`/`stack`/`block` and the
  stacking wrappers, in `dot`/`inner`/`outer`/`cross`/`kron`, in
  `matmul`/`tensordot`/`einsum`/`vdot`/`multi_dot`, and in
  `vecdot`/`matvec`/`vecmat`/`solve` plus `trapezoid`/`trapz`.
- Non-floating and mixed dtype promotion across the linalg decomposition and
  solve helpers.

## poly1d interoperability

- `poly1d` accepted as array-like across the facade modules, in comparisons,
  ufuncs, the `.npy`/`.npz` writers and `savetxt`; reverse scalar arithmetic,
  coefficient assignment and `polyval` composition.
- Polynomial-module fits gain `full=true` least-squares diagnostics; legacy
  `polyfit` `full` returns `rcond`, supports `cov="unscaled"` and 2-D `y`, and
  legacy polynomial helpers accept `poly1d` operands.

## Testing, generators and IO

- New `numlua.testing` assertion helpers: `assert_almost_equal`,
  `assert_array_less`, `assert_string_equal`, `assert_raises_regex`,
  `assert_approx_equal`, plus ULP assertion helpers.
- `random.default_rng` independent `Generator` with the remaining distribution
  wrappers; `lib.NpzFile` wrapper and version metadata aliases.
- `lib.DataSource` local path helpers; `lib.Arrayterator` buffered iteration
  and callable `flatiter` (`base`/`index`/`reset`/`copy`).
- `.gz` text I/O for `loadtxt`/`genfromtxt`/`fromregex`/`savetxt` when zlib is
  available, top-level `memmap` alias, eager `lib.format.open_memmap`,
  `frombuffer`/`fromiter`/`fromstring` `like` options, and linewidth/formatter
  fallback aliases.

## Tests

- 1826 tests, passing with system zlib and with `NUMLUA_DISABLE_ZLIB=1`.

# numlua 0.31.0

NumPy-shaped arrays for LuaJIT, backed by luatorch. 0.31.0 collects the
Unreleased work since 0.30.0: the full NumPy polynomial series family,
polynomial helpers, numerical windows and financial functions, NumPy 2.x
aliases, more compatibility helpers, and a legacy `poly1d` object.

## Polynomials

- New `numlua.polynomial` submodules for Chebyshev, Legendre, Hermite,
  probabilists' Hermite (`hermite_e`), Laguerre, and the ascending
  power-basis series: evaluation (including N-D, 2-D/3-D, and grid forms),
  multiplication/division/power, derivative/integral, line, trim, roots,
  `fromroots`, companion matrices, basis conversions, weighted least-squares
  fits, weights, Gauss quadrature, and Vandermonde helpers;
- multidim `polyval`, `polyvalfromroots`, and `s_`/`index_exp` aliases;
- legacy `poly1d` object with evaluation, arithmetic, and calculus.

## Windows and financial helpers

- Window functions: kaiser/hanning/hamming/blackman/bartlett,
  boxcar/triang/cosine/blackmanharris/barthann,
  parzen/nuttall/bohman/flattop/exponential, and
  gaussian/general_gaussian/general_cosine/general_hamming plus
  `euler_gamma`;
- financial helpers `fv`/`pv`/`pmt`/`nper`/`npv`,
  `ipmt`/`ppmt`/`irr`/`mirr`/`rate`, and corrected `npv` discounting;
- Chebyshev window `chebwin`.

## NumPy 2.x aliases and ufuncs

- `permuted`/linalg aliases, `positive`/`absolute`, inverse-hyperbolic
  aliases, `conjugate`/`fabs`/`true_divide`, `real_if_close`/`asfarray`,
  `kron`, `r_`/`c_`, top-level `vdot`, and `asanyarray`;
- `floor_divide`/`float_power`, real roots, table `clip` bounds, and
  `fmax`/`fmin`;
- `count = -1` in `frombuffer`/`fromiter`/`unpackbits`;
- elementwise comparison ufuncs, integer tables in bitwise operations, and
  `gcd`/`lcm` extended to all integer dtypes, tables, and broadcasting;
- `atleast_nd`, numeric constants `pi`/`e`/`inf`/`nan`, and
  `asarray_chkfinite`/`require`;
- `expand_dims`, `sort`/`argsort` `kind`, extended `finfo` fields, and
  `sorted=false` for `unique` and `unique_*`;
- table dtype inference in promotion helpers and `round` decimals;
- additional quantile interpolation methods and `fft` helpers;
- `squeeze` axis validation and axis tables in `squeeze`/`unsqueeze`.

## Compatibility helpers

- `genfromtxt` options `usemask`/`loose`/`case_sensitive`/`defaultfmt`/
  `excludelist`, and NumPy compatibility options in
  `load`/`loadz`/`fromfile`/`loadtxt`/`genfromtxt`;
- `numlua.lib.stride_tricks.as_strided` and aliases;
- `minmax`/`iterable`/`little_endian`, top-level `matvec`/`vecmat`
  aliases, and array-like `matvec`/`vecmat`;
- `top_k`, `typecodes`/`sctypeDict`, scalar/category dtype aliases;
- error-state/buffer compatibility helpers and `pow`/`True_`/`False_`
  aliases;
- `asfortranarray`/`isfortran`, busday calendar functions, `busdaycalendar`,
  `errstate` callback wrapper, `sort_complex`, and `einsum_path`;
- `lib.array_utils` normalization/`byte_bounds` and memory-sharing helpers;
- `lib.format` NPY magic/header/metadata inspection, descriptor conversion,
  and header/array-writing helpers;
- `random` `get_state`/`set_state`, `format.read_array`/`isfileobj`, and
  `lib.npyio`;
- `NumpyVersion`, `set_string_function`, and introspection utilities.

## Tests

- 1686 tests, passing with system zlib and with `NUMLUA_DISABLE_ZLIB=1`.

# numlua 0.30.0

NumPy-shaped arrays for LuaJIT, backed by luatorch.

## Highlights

- **Array-like inputs everywhere.** Shape, indexing, ufunc, reduction,
  manipulation, I/O, and linear-algebra helpers now accept array-like inputs
  instead of only plain Lua tables: `broadcast_to`, `broadcast`,
  `broadcast_arrays`, `atleast_*`, `reshape`, `ravel`, `squeeze`, `transpose`,
  `swapaxes`, `moveaxis`, `flip`/`fliplr`/`flipud`/`roll`/`rot90`, `rollaxis`,
  `tile`/`repeat`/`resize`/`diag`/`diagflat`,
  `tril`/`triu`/`diagonal`/`trace`/`compress`,
  `diff`/`cumsum`/`cumprod`/`sort`/`argsort`,
  `ediff1d`/`gradient`/`average`/`trapz`/`unwrap`,
  `sum`/`mean`/`prod`/`max`/`min`, `var`/`std`/`ptp`/`argmax`/`argmin`,
  the nan reductions, `nanvar`/`nanstd`/`nancumsum`/`nancumprod`/`nanmedian`,
  `nanquantile`/`nanpercentile`/`iqr`/`cov`/`corrcoef`,
  `median`/`quantile`/`percentile`/`any`/`all`, nonzero/search helpers,
  histogram/partition helpers, and unique helpers;
- numeric tables are accepted across the ufunc surface: unary and binary
  ufuncs, comparison helpers, logical ufuncs and `where`,
  `clip`/`nan_to_num`/`select`, and the concatenate/stack helpers;
- array-like inputs are also accepted by the mutation, split, apply, index,
  string, copy/shape, enumerate/bits/extract, unstack/window/nditer/msort/take,
  in-place/along-axis, and dtype/byte/math helpers;
- **Linear algebra.** Array-like inputs are accepted by `dot`/`matmul`/`inner`/
  `outer`/`vdot`, `norm`/`det`/`inv`/`solve`/`matrix_power`,
  `pinv`/`lstsq`/`matrix_rank`/`cond`/`multi_dot`,
  `norm`/`slogdet`/`lu_solve`/`tensorinv`,
  `tensorsolve`/`eigh`/`eigvalsh`/`cholesky`/`lu`, and the factor
  helpers;
- I/O writers accept array-like inputs: `save`/`tofile`/`savez`/`savetxt`;
- `roll` accepts multiple shifts and axes, and `flip` reverses every axis when
  `axis` is omitted;
- **`pad`.** `reflect_type = "odd"`, per-axis mode tables, and callable modes;
- **Indexing.** Boolean masks in `delete`, Lua tables and scalar indices in
  `take`, array-like indices in `take_along_axis`/`put_along_axis`,
  `numlua.slice` objects for `delete` and `insert`, the append position in
  `insert` slices, and negative destinations in `rollaxis`;
- `return_indices` for `setxor1d`, and `wrap`/`clip` modes for
  `ravel_multi_index`;
- array-like `rtol`/`atol` in `isclose`/`allclose`;
- **Binary buffers.** `frombuffer` and `tobytes` cover byte-sized, 16/32-bit
  integer and floating dtypes, with C/F order selection; `frombuffer` defaults
  to `float64`, accepts dtype spellings, and decodes big-endian
  integer/float spellings;
- **`block`/`piecewise`** accept array-like inputs.

- `fromstring` supports binary mode via `frombuffer`;
- array-like prototypes/destinations in `*_like` and `copyto`;
- array-like inputs in `digitize`/`nextafter`/`spacing`/`i0`;
- array-like inputs in `vecdot`/`choose`/`tensordot`/`einsum`/`cross`;
- `fmod`/`fix` and real-only `real`/`imag`/`conj`;
- `around`/`rint`/`isreal`/`iscomplex`/`angle`;
- `amax`/`amin`/`product`/`cumproduct`/`round_` aliases;
- `ndim`/`size`/`itemsize`/`nbytes` and `sometrue`/`alltrue`;
- `where(condition)`, `ix_`, `finfo`/`iinfo`, and `min_scalar_type`;
- cumulative aliases, `rank`/`alen`, and `asscalar`;


## Tests

- 1319 tests, passing with system zlib and with `NUMLUA_DISABLE_ZLIB=1`.

# numlua 0.29.0

NumPy-shaped arrays for LuaJIT, backed by luatorch.

## Highlights

- cyclic `interp` periods, stable `sort`/`argsort`, `recfromcsv` and text
  encoding options;
- N-D `lexsort` axes, negative `kth`, sparse `indices`, N-D `fill_diagonal`,
  `assume_unique`/`return_indices` set helpers;
- `pad(..., mode="empty")`, `take`/`choose` wrap/clip modes, and multiple
  insertion positions in `insert`;
- 942 tests passing with system zlib and with `NUMLUA_DISABLE_ZLIB=1`.

# numlua 0.28.0

NumPy-shaped arrays for LuaJIT, backed by luatorch.

## Highlights

- NumPy 2.0 array/set conveniences: `unique_values`, `unique_counts`,
  `unique_inverse`, `unique_all`, `concat`, and `equal_nan` support in
  `unique` and its wrappers.
- Construction and layout: `empty`, `ndmin`/`copy`/`order` options for
  `array`/`asarray`, `linspace` `endpoint`/`retstep`, rectangular and offset
  `eye`, `vecdot`, `unstack`, N-D `sliding_window_view`, broadcast iterators,
  and `nditer` order/multi-index/reset options.
- Linear algebra: axis-table norms, `matrix_norm` `keepdims` and axis pairs,
  matrix semantics for two-axis `linalg.norm`, `tensorsolve` axis
  permutations, and negative `tensorinv` indices.
- Formatting: `nanstr`/`infstr` and `floatmode`, 2-D threshold summaries,
  nested line wrapping, recursive N-D summaries, `array_repr` dtype suffixes,
  and `unique`/`pad_left`/`pad_right` in the standalone float formatters.
- I/O compatibility: `allow_pickle`/`fix_imports`/`max_header_size` options for
  `.npy` and `.npz`, `mmap_mode` rejection, text `encoding`, `genfromtxt`
  `skiprows`/`autostrip`, header-derived names with sanitization, and the
  `ndfromtxt`/`recfromtxt` aliases.
- Random sampling: `triangular`, `hypergeometric`, `zipf`, `wald`, `vonmises`,
  `power`, `noncentral_chisquare`, `noncentral_f`, `random_integers`,
  `tomaxint`, `bytes`, `multivariate_hypergeometric`, and the
  `random`/`ranf`/`sample` aliases.
- Dtypes and bit operations: `astype`/`copyto` casting modes,
  `count_nonzero` `keepdims`, `bitwise_count`, the
  `bitwise_invert`/`bitwise_left_shift`/`bitwise_right_shift` aliases, and
  `isdtype`.
- `histogram`/`histogram_bin_edges` and `histogram2d`/`histogramdd` accept
  string bin estimators.
- All new features are documented in `README.md` and `docs/api.md`; no runtime
  dependency was added.

## Compatibility notes

- `linalg.norm` with a two-axis table now computes a matrix norm.
  `linalg.vector_norm` keeps the previous flattening behavior for axis tables.
- `genfromtxt` with `names = true` now consumes the first non-comment row as
  the header instead of generating `f0`, `f1`, ... labels. Header labels are
  sanitized with `deletechars`/`replace_space`.

## Requirements

LuaJIT 2.1 and a built luatorch checkout, tested against luatorch 0.40.x.
zlib remains optional: stored archives, ZIP64 reading and writing, raw binary
and text I/O, and all non-compression features work without it.

## Verification

- 877 tests passed with system zlib
- 877 tests passed with `NUMLUA_DISABLE_ZLIB=1`
- `examples/basic.lua` runs
- LuaRocks lint passes and the builtin install smoke-tests from
  `numlua-0.28.0-1.rockspec`

Tag and GitHub release: `v0.28.0`.
