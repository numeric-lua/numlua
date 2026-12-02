# numlua 0.27.0

NumPy-shaped arrays for LuaJIT, backed by luatorch.

## Highlights

- Linear algebra now works on matrix stacks: `inv`, `det`, `slogdet`,
  `cholesky`, `eigh`/`eigvalsh`, `svd`/`svdvals`, `matrix_power`, `lu`,
  `solve`, `qr`, `lu_solve`, `cond`, `matrix_rank`, `pinv`, `lstsq`, and
  `matrix_norm` all preserve leading batch dimensions.
- New `numlua.linalg` entries: `vdot`, `multi_dot`, `matrix_rank`, `slogdet`,
  `lu`, `lu_solve`, `svdvals`, `vector_norm`, `cholesky`, `eigh`/`eigvalsh`,
  `matrix_power`, `cond`, `tensorinv`, and `tensorsolve`.
- `numlua.einsum` adds one- and two-operand letter-subscript contractions.
- `.npz` writers emit ZIP64 automatically when an archive would overflow the
  classic format, `numlua.load` auto-detects `.npz`/ZIP paths and returns a
  member table, and `savez` accepts a per-member NPY header version.
- Text I/O keeps configured comment markers inside quoted fields,
  `genfromtxt` accepts `invalid_raise = false`, and `loadtxt`/`genfromtxt`
  handle per-column formats, converters, and boolean spellings.
- Statistics and simulation: `polyfit`/`polyval`, `cov`/`corrcoef` with
  `fweights`/`aweights`/`rcond`, `histogram`/`histogram_bin_edges`,
  `histogram2d`/`histogramdd`, quantile interpolation methods, `nanquantile`,
  `nanpercentile`, `nanmedian`, `nanargmin`/`nanargmax`, `iqr`, and
  `average` with weights.
- Set operations: `intersect1d`, `union1d`, `setdiff1d`, `setxor1d`, `isin`,
  and `in1d`.
- Indexing and shape helpers: negative indices in `take`/`take_along_axis`,
  `put_along_axis`, `ravel_multi_index`/`unravel_index`, the
  `indices`/`diag_indices`/`tril_indices`/`triu_indices` family and its
  `_from` variants, `searchsorted(sorter=)`, the `split`/`array_split` family,
  `vstack`/`hstack`/`dstack`/`column_stack`, `block`, `rollaxis`, `msort`,
  `insert`, `delete`, `choose`, `extract`, `trim_zeros`, `piecewise`,
  `broadcast_shapes`, and second-order `gradient` edges.
- Construction and iteration: `fromiter`, `fromfunction`, `frompyfunc`,
  `vectorize`, `mgrid`/`ogrid`, `ndindex`, `ndenumerate`, and `fromregex`.
- Formatting and dtypes: `array2string`/`array_str`/`array_repr`,
  `base_repr`/`binary_repr`, `iinfo`/`finfo`, `issubdtype`/`issubclass_`,
  the dtype-name helpers (`typename`, `obj2sctype`, `sctype2char`,
  `common_type`, `mintypecode`), the type predicates
  (`isrealobj`/`iscomplexobj`/`isscalar`/`isfortran`), and
  `printoptions`/`format_float_positional`/`format_float_scientific`.
- Mutation helpers: `copy`, `copyto`, `ascontiguousarray`, `place`,
  `putmask`, and `fill_diagonal`.
- The random namespace grew the remaining NumPy samplers: `normal`,
  `binomial`, `choice`, `shuffle`, `permutation`, `standard_normal`,
  `random_sample`, `exponential`, `poisson`, `geometric`, `gamma`,
  `standard_gamma`, `beta`, `chisquare`, `standard_exponential`, `logistic`,
  `laplace`, `rayleigh`, `dirichlet`, `multinomial`, `negative_binomial`,
  `logseries`, `standard_cauchy`, `standard_t`, `f`, `weibull`, `lognormal`,
  `gumbel`, `pareto`, and `multivariate_normal`.
- All new features are documented in `README.md` and `docs/api.md`; no runtime
  dependency was added.

## Requirements

LuaJIT 2.1 and a built luatorch checkout, tested against luatorch 0.35.x.
zlib remains optional: stored archives, ZIP64 reading and writing, raw binary
and text I/O, and all non-compression features work without it.

## Verification

- 746 tests passed with system zlib
- 746 tests passed with `NUMLUA_DISABLE_ZLIB=1`
- `examples/basic.lua` runs
- LuaRocks builtin install smoke-tested from `numlua-0.27.0-1.rockspec`

Tag and GitHub release: `v0.27.0`.
