# numlua

NumPy-shaped arrays for LuaJIT, implemented as a **thin facade over
`luatorch` tensors**.

`numlua` gives LuaJIT the parts of NumPy that are useful around a tensor
engine: array construction, shape manipulation, elementwise ufuncs, reductions,
predicates and selection, small linear algebra operations, dtype conversion,
NumPy `.npy` and raw binary file I/O, and simple whitespace/CSV text I/O. It does not implement
a tensor engine of its own.
Array-producing functions return `luatorch` tensors, and luatorch/ATen performs
the actual computation.

> **Status: 0.32.0 MVP.** The public API is small but usable: construction,
> shape/layout helpers, elementwise ufuncs, reductions, predicates, linalg,
> `.npy`/`.npz`/raw binary and text, and CSV I/O.  It is packaged on LuaRocks
> and tested against luatorch 0.40.x.

## Why a facade?

The numeric-lua stack has one tensor/autograd engine: luatorch. `numlua` is a
convenience and interoperability layer, not a second implementation of tensors,
dtypes, broadcasting, or autograd. That keeps memory management, kernels, and
correctness in one place.

Use `numlua` when you want NumPy-shaped names:

```lua
local numlua = require("numlua")

local a = numlua.arange(1, 7):reshape(2, 3)
print(a:format())
-- tensor([[1, 2, 3],
--         [4, 5, 6]])

print(numlua.sum(a, 1):format())   -- column sums
print(numlua.mean(a):item())       -- one number
print(numlua.argmax(a):item())     -- 1-based flat index
print(numlua.argmin(a):item())     -- 1-based flat index of the minimum

local values = numlua.array({ 1, 4, 9 })
print(numlua.sqrt(values):format())                -- {1, 2, 3}
print(numlua.add(numlua.multiply(values, 2), 1):format()) -- {3, 9, 19}
```

`numlua.fromiter(iterator, dtype[, count])` builds a 1-D tensor from a Lua
iterator, stopping at `nil` or after `count` values. `numlua.mgrid`/`numlua.ogrid`
take `{start, stop[, step]}` slices and return dense or broadcastable coordinate
grids; `numlua.ndindex` returns a C-order coordinate iterator and
`numlua.ndenumerate` additionally yields each value.

Use the returned tensors directly with the luatorch API for anything not
covered here:

```lua
local torch = require("torch")
local b = torch.ones(3, 2)
print(numlua.matmul(numlua.astype(a, "float32"), b):format())
```

Small linear algebra is available through the same facade:

```lua
local la = numlua.linalg
print(la.det(numlua.eye(2)):item())         -- 1
local q, r = la.qr(numlua.array({ { 1, 2 }, { 3, 4 } }))
print(la.norm(q:matmul(r)):item())
```

Predicates, clipping, and conditional selection are available too:

```lua
local values = numlua.array({ -2, -0.5, 0, 0.5, 2 })
print(numlua.clip(values, -1, 1):format())
print(numlua.where(values:gt(0), values, 0):format())
print(numlua.select({ values:lt(0), values:gt(0) }, { -1, 1 }, 0):format())
print(numlua.count_nonzero(values):item(), numlua.any(values:gt(0)):item())
```

`numlua.isrealobj`, `numlua.iscomplexobj`, `numlua.isscalar`, and
`numlua.isfortran` provide simple type/order predicates. Core construction
supports real dtypes plus explicit `complex64`/`complex128` conversion from
real inputs; `fft` and `linalg.eig`/`eigvals` return luatorch complex tensors.

`numlua.piecewise(x, condlist, funclist[, ...])` evaluates a callback or
constant per condition and folds the results with `select`; a trailing
funclist entry supplies the default, and extra arguments are forwarded to every
callback.

Closeness predicates follow NumPy's defaults and semantics for infinities and
NaN; `rtol`/`atol` may be numbers, tables, or tensors and broadcast with the
operands; `array_equal` requires matching shapes while `array_equiv` broadcasts:

```lua
print(numlua.isclose(values, values + 1e-7):all():item())  -- true
print(numlua.allclose(values, values, 0, 0))               -- true
print(numlua.array_equal(numlua.array({ 1 }), numlua.array({ 1, 1 })))
-- false
print(numlua.array_equiv(1, numlua.array({ 1, 1 })))       -- true
```

Flat selection writes use the same 1-based indices; `numlua.put` mutates and
returns the input tensor:

```lua
local edited = numlua.arange(6)
numlua.put(edited, { 1, 6 }, { 10, 60 })  -- {10, 1, 2, 3, 4, 60}
numlua.put(edited, { 9 }, -1, "wrap")     -- wraps index 9 to index 3
print(edited:format())
```

Array splitting follows `np.split`: `numlua.split` requires an even integer
division, `numlua.array_split` distributes the remainder, and boundary tables
use 1-based positions. `numlua.hsplit`, `vsplit`, and `dsplit` are the
column/row/depth conveniences:

```lua
local rows = numlua.split(numlua.arange(6):reshape(3, 2), 3, 1)
print(rows[1]:format(), rows[2]:format(), rows[3]:format())
local left, right = table.unpack(numlua.hsplit(rows[1]:reshape(1, 2), 2))
```

`numlua.vstack`, `numlua.hstack`, `numlua.dstack`, and `numlua.column_stack`
wrap `concatenate` with NumPy's rank promotion; `numlua.row_stack` aliases
`vstack`, and `numlua.block` assembles nested rows of 2-D tiles. `numlua.append` flattens when no axis is given and always returns a
new tensor.

`numlua.take` uses the same 1-based indices and accepts numbers, Lua tables,
or scalar (0-D)/N-D integer index tensors. Negative indices count from the end,
so `-1` selects the last element. A trailing `mode` of `"wrap"` or `"clip"` handles out-of-range
indices like `np.take`; the default is `"raise"`. The index shape replaces the
selected axis; a 0-D index removes it, matching `np.take`:

```lua
local grid = numlua.array({ { 10, 20, 30 }, { 40, 50, 60 } })
print(numlua.take(grid, numlua.array(2, { dtype = "int64" })):item())
-- 20 (flat scalar index)
print(numlua.take(grid,
  numlua.array({ { 3, 1 }, { 1, 2 } }, { dtype = "int64" }), 2):format())
-- (2, 2, 2) tensor selected along the last axis
```

Padding follows `np.pad` for constant, edge, empty, linear ramp, maximum,
mean, median, minimum, reflect, symmetric, and periodic wrap modes; reflect and
symmetric accept `reflect_type = "odd"`. `mode` may also be a table with one
mode per axis, or a Lua callable applied to each 1-D slice. The optional fill
argument is mode-specific: `constant_values` for constant, `end_values` for
linear ramp, and `stat_length` for the statistic modes. Each accepts a number,
a before/after pair, or one entry per axis:

```lua
local v = numlua.array({ 1, 2, 3 })
print(numlua.pad(v, { 1, 2 }, "constant", { 9, 8 }):format())
-- tensor([9., 1., 2., 3., 8., 8.])
print(numlua.pad(v, 2, "wrap"):format())
-- tensor([2., 3., 1., 2., 3., 1., 2.])
print(numlua.pad(numlua.array({ 1, 2, 3, 4, 5 }), { 2, 3 },
  "linear_ramp", { 5, -4 }):format())
-- tensor([5., 3., 1., 2., 3., 4., 5., 2., -1., -4.])
```

Per-slice selection follows `np.take_along_axis`; index tensors or integer
Lua tables are accepted. Combining it with `argsort` sorts along one axis
without a separate sort function:

```lua
local matrix = numlua.array({ { 10, 30, 20 }, { 60, 40, 50 } })
print(numlua.take_along_axis(matrix, numlua.argsort(matrix, 2), 2):format())
-- tensor([[10, 20, 30],
--         [40, 50, 60]])
```

`numlua.apply_along_axis` runs a Lua callback over 1-D slices along one axis,
following `np.apply_along_axis`. A scalar callback removes the axis; a 1-D
callback result appends its length after the remaining dimensions, and extra
arguments are forwarded:

```lua
local rows = numlua.array({ { 1, 2, 3 }, { 4, 5, 6 } })
print(numlua.apply_along_axis(function(row)
  return numlua.flip(row, 1)
end, 2, rows):format())
-- tensor([[3., 2., 1.],
--         [6., 5., 4.]])
print(numlua.apply_along_axis(function(row)
  return numlua.sum(row)
end, 1, rows):format())
-- tensor([5., 7., 9.])
```

`numlua.vectorize(func[, otypes[, excluded]])` returns a wrapper that
broadcasts its arguments and applies `func` to each scalar tuple; `otypes` may
be a dtype string or a table for multiple outputs, and `excluded` lists 1-based
arguments passed through unchanged. `numlua.frompyfunc(func, nin, nout)` wraps
a fixed-arity callback, while `numlua.fromfunction(func, shape[, dtype])`
evaluates a callback over 0-based coordinate tensors.
`numlua.lexsort(keys[, axis])` returns stable indices for multi-key sorts,
defaulting to the last axis. `numlua.random` provides `seed`, `rand`, `randn`,
`uniform`, `randint`,
`normal`, `binomial`, `choice`, `shuffle`, `permutation`, `standard_normal`,
`random_sample`, `exponential`, `poisson`, `geometric`, `gamma`,
`standard_gamma`, `beta`, `chisquare`, `standard_exponential`, `logistic`,
`laplace`, `rayleigh`, `dirichlet`, `multinomial`, `pareto`, `weibull`,
`lognormal`, `gumbel`, `standard_cauchy`, `standard_t`, `f`,
`negative_binomial`, `logseries`, `multivariate_normal`, `triangular`,
`hypergeometric`, `zipf`, `wald`, `vonmises`, `power`,
`noncentral_chisquare`, `noncentral_f`, `random_integers`, `tomaxint`,
`random`/`ranf`/`sample` aliases, `bytes`, and `multivariate_hypergeometric`
with NumPy-like shape arguments.

`numlua.apply_over_axes` applies a reduction callback over a list of axes and
restores each reduced axis as size 1, following `np.apply_over_axes` (with
1-based axes). A callback that keeps the rank is used unchanged, so
same-shape transforms such as `cumsum` also work:

```lua
local cube = numlua.arange(24):reshape(2, 3, 4)
print(numlua.apply_over_axes(numlua.sum, cube, { 1, 2 }):format())
-- tensor([[[60, 66, 72, 78]]])   (shape 1, 1, 4)
print(numlua.apply_over_axes(numlua.sum, cube, { -1 }):format())
-- tensor([[[6],
--           [22],
--           [38]],
--         [[54],
--           [70],
--           [86]]])              (shape 2, 3, 1)
-- numlua.apply_over_axes(numlua.cumsum, cube, { 3 }) keeps shape 2, 3, 4
```

Extra callback arguments are forwarded, and a callback result must either keep
the input rank or drop exactly one axis. Scalar, boolean, and Lua-table results
are materialized like `apply_along_axis` results.

Sorting and coordinate helpers follow the same 1-based convention:

```lua
local a = numlua.array({ { 3, 1, 2 }, { 3, 2, 1 } })
print(numlua.sort(a):format())              -- rows sorted ascending
local values, counts = numlua.unique(a, { return_counts = true })
print(values:format(), counts:format())     -- {1, 2, 3}, {2, 2, 2}
local rows, columns = numlua.nonzero(a:eq(1))
print(rows:format(), columns:format())      -- {1, 2}, {2, 3}
print(numlua.argwhere(a:eq(1)):format())    -- {{1, 2}, {2, 3}}
```

`numlua.unique` also accepts `{ axis = ... }` to deduplicate slices along one
1-based axis, returning the same optional index/inverse/count arrays as the
flat form. `equal_nan = true` collapses NaNs (flat) or NaN-containing rows
(axis). `numlua.unique_values`, `numlua.unique_counts`,
`numlua.unique_inverse`, and `numlua.unique_all` accept an optional trailing
`equal_nan` flag; `numlua.concat` aliases `concatenate`.
`numlua.vecdot` reduces vector products, `numlua.unstack` returns axis slices,
`numlua.sliding_window_view` builds N-D windows over trailing or explicit
axes, `numlua.broadcast` reports common-shape metadata plus an iterator;
`broadcast_to`/`broadcast_arrays`/`broadcast` accept array-like inputs.
`numlua.nditer` iterates in C/F order with optional multi-index and reset.
`numlua.intersect1d`, `numlua.union1d`, `numlua.setdiff1d`, and
`numlua.setxor1d` return sorted 1-D set results; the three binary helpers
accept `assume_unique = true` to skip deduplication and `return_indices = true`
for 1-based source positions; `setxor1d` returns indices into the concatenated
inputs;
`numlua.isin` keeps the input shape and `numlua.in1d` returns a flat membership
mask.

## Requirements

- LuaJIT 2.1 (the primary and tested target).
- A luatorch checkout with its native shim built
  (`build/libluatorch.so`). `numlua` loads luatorch through `require("torch")`.
- No external Lua rocks. The library and test harness use only the Lua standard
  library, LuaJIT FFI, and luatorch.

In the organization workspace this repository sits next to `luatorch`, so
`../luatorch/lua` is the sibling checkout. `scripts/test.sh` searches
`../luatorch`, the old staging layout, and the main checkout's sibling
`luatorch` when run from a linked worktree automatically. Set `LUATORCH_ROOT`
if your checkout is elsewhere. Set `LUATORCH_LIB` if luatorch cannot find its
shared library.

## Install and `LUA_PATH`

Install from LuaRocks (the native luatorch shim still has to be built
separately with its own `scripts/build.sh`):

```sh
luarocks --lua-version=5.1 install numlua
```

Run from a checkout with luatorch on `LUA_PATH`:

```sh
LUA_PATH="../luatorch/lua/?.lua;../luatorch/lua/?/init.lua;./?.lua;./?/init.lua;;" \
  luajit tests/run.lua
```

For your own scripts, keep the same two luatorch entries and add this
repository's entries:

```sh
export LUA_PATH="../luatorch/lua/?.lua;../luatorch/lua/?/init.lua;./?.lua;./?/init.lua;;"
luajit examples/basic.lua
```

`require("numlua")` works from the repository root because the module lives at
`numlua/init.lua`. The LuaRocks package installs the same tree and declares
`luatorch >= 0.8` as a dependency.

## Conventions (read this before porting NumPy code)

- **Axes and indices are 1-based.** `axis=1` is NumPy's `axis=0`, and the first
  `argmax`/`argmin` result is `1`, not `0`. This is the numeric-lua convention.
- **Ufuncs accept tables.** `sqrt`, `exp`, `log`, `abs`, `sin`, and the other
  unary helpers convert numeric Lua tables before delegating to ATen;
  `add`/`subtract`/`multiply`/`divide`/`power` accept tables on either side.
  `isclose`/`allclose`/`array_equal`/`array_equiv`/`isin` also accept tables.
  The logical ufuncs, `where`, `clip`, `nan_to_num`, and `select` convert
  numeric tables as well. `concatenate`/`stack`/`vstack`/`hstack`/`dstack`
  accept numeric tables as list elements. `append`/`pad`/`delete`/`insert`/
  `put` accept array-like inputs as well. `split`/`array_split`/`hsplit`/
  `vsplit`/`dsplit` also accept tables. `apply_along_axis`/`apply_over_axes`/
  `histogram_bin_edges`/`trim_zeros`/`column_stack` accept array-like inputs.
  `diag_indices_from`/`tril_indices_from`/`triu_indices_from` and
  `array2string`/`array_repr` also accept numeric tables. `copy`/
  `ascontiguousarray`/`shape`/`unsqueeze`/`matrix_transpose` accept them too.
  `ndenumerate`/`isfortran`/`packbits`/`unpackbits`/`extract` as well.
  `unstack`/`sliding_window_view`/`nditer`/`msort`/`take` accept tables too.
  `putmask`/`place`/`fill_diagonal`/`take_along_axis`/`put_along_axis` also
  accept array-like inputs. `astype`/`dtype`/`tobytes`/`sinc`/`isnan` accept
  tables as well.
- **Functions return luatorch tensors.** Reductions never return bare Lua
  numbers. All-axis reductions return a 0-dimensional tensor; call `:item()`
  when you want a number.
  `sum`/`mean`/`prod`/`max`/`min`/`var`/`std`/`ptp`/`argmax`/`argmin` and the
  corresponding `nan*` reductions (including `nanvar`/`nanstd`/`nancumsum`/
  `nancumprod`/`nanmedian`/`nanquantile`/`nanpercentile`) and `iqr`/`cov`/
  `corrcoef`/`median`/`quantile`/`percentile`/`any`/`all` accept numeric tables
  or numbers as input. `nonzero`/`argwhere`/`flatnonzero`/`count_nonzero`,
  `searchsorted`, `bincount`, `histogram`, `histogram2d`, `partition`, and
  `argpartition` also accept tables. `unique` and its `unique_*` variants
  accept tables as well.
- **`max`/`min` return values only.** Luatorch's dimensional `max` also returns
  indices; `numlua` discards them. Use `numlua.argmax`/`numlua.argmin` for
  indices.
- **Default dtypes follow luatorch.** `array({1, 2, 3})` is `float32` because
  Lua numbers do not distinguish integers. Pass `{dtype = "int64"}` for
  integers. `zeros`, `ones`, `eye`, and `linspace` default to `float32`.
  `arange` infers `int64` for integer bounds and `float32` otherwise.
  `mean` promotes integer/bool input to `float64` (ATen would otherwise reject
  it); `var`/`std` do the same and default to `ddof = 0`, as in NumPy. Floating
  input keeps its dtype.
- **Elementwise dtype promotion is ATen's.** The ufuncs accept tensor or Lua
  number operands and delegate shape broadcasting and dtype promotion to
  luatorch/ATen. This is not NumPy's promotion table: for example, `int64` plus
  `float32` produces `float32`, and integer/integer division produces
  `float32`. See [docs/api.md](docs/api.md#dtype-behavior).
- **Broadcasting is luatorch's.** `matmul` and the elementwise operations use
  ATen broadcasting. `numlua` does not add another broadcast layer.
- **`.npy` bytes are NumPy-compatible.** The Lua-facing axes stay 1-based; the
  file format does not change.

See [docs/api.md](docs/api.md) for the full surface and limits.

## API at a glance

| Group | Functions |
| --- | --- |
| Constructors | `array`, `asarray`, `zeros`, `ones`, `empty`, `full`, `eye`, `identity`, `tri`, `vander`, `arange`, `linspace`, `logspace`, `geomspace`, `fromiter`, `frombuffer`, `tobytes`, `meshgrid`, `mgrid`, `ogrid`, `ndindex`, `ndenumerate`, `zeros_like`, `ones_like`, `empty_like`, `full_like` |
| Shape | `shape`, `copy`, `ascontiguousarray`, `reshape`, `transpose`, `swapaxes`, `moveaxis`, `ravel`, `squeeze`, `unsqueeze`, `atleast_1d`, `atleast_2d`, `atleast_3d`, `resize`, `diag`, `diagflat`, `diagonal`, `trace`, `tril`, `triu` |
| Combine | `concatenate`, `stack`, `vstack`, `hstack`, `dstack`, `column_stack`, `row_stack`, `block`, `append`, `split`, `array_split`, `hsplit`, `vsplit`, `dsplit` |
| Layout | `broadcast_to`, `broadcast_arrays`, `broadcast_shapes`, `tile`, `repeat_`, `flip`, `fliplr`, `flipud`, `rot90`, `roll`, `rollaxis`, `pad`, `diff`, `ediff1d`, `gradient`, `unwrap`, `cumsum`, `cumprod`, `argsort`, `sort`, `msort`, `unique`, `unique_values`, `unique_counts`, `unique_inverse`, `unique_all`, `concat`, `vecdot`, `unstack`, `sliding_window_view`, `broadcast`, `nditer`, `nonzero`, `argwhere`, `take`, `take_along_axis`, `put`, `put_along_axis`, `delete`, `insert`, `trim_zeros`, `partition`, `argpartition`, `indices`, `diag_indices`, `tril_indices`, `triu_indices`, `diag_indices_from`, `tril_indices_from`, `triu_indices_from`, `mask_indices`, `ravel_multi_index`, `unravel_index` |
| Iteration | `apply_along_axis`, `apply_over_axes`, `vectorize` |
| Elementwise | `add`, `subtract`, `multiply`, `divide`, `negative`, `abs`, `sqrt`, `exp`, `log`, `log1p`, `sin`, `cos`, `tanh`, `maximum`, `minimum`, `power`, `square`, `sign`, `floor`, `ceil`, `trunc`, `round`, `reciprocal`, `isinf`, `isfinite`, `logical_and`, `logical_or`, `logical_xor`, `logical_not`, `isposinf`, `isneginf`, `hypot`, `remainder`, `mod`, `deg2rad`, `radians`, `rad2deg`, `degrees`, `sinc`, `heaviside`, `expm1`, `logaddexp`, `logaddexp2`, `cbrt`, `copysign`, `ldexp`, `tan`, `asin`, `arcsin`, `acos`, `arccos`, `atan`, `arctan`, `atan2`, `arctan2`, `sinh`, `cosh`, `exp2`, `log2`, `log10`, `asinh`, `acosh`, `atanh`, `modf`, `frexp`, `fmin`, `fmax`, `signbit`, `divmod`, `gcd`, `lcm` |
| Reductions | `sum`, `prod`, `mean`, `average`, `var`, `std`, `max`, `min`, `ptp`, `argmax`, `argmin`, `nanargmin`, `nanargmax`, `nansum`, `nanprod`, `nanmean`, `nanmin`, `nanmax`, `nanvar`, `nanstd`, `nancumsum`, `nancumprod`, `nan_to_num`, `nanmedian`, `nanquantile`, `nanpercentile`, `iqr`, `cov`, `corrcoef` |
| Numerical | `trapezoid`, `trapz`, `interp`, `digitize`, `searchsorted`, `binary_repr`, `base_repr`, `array2string`, `array_str`, `array_repr`, `set_printoptions`, `get_printoptions`, `printoptions`, `format_float_positional`, `format_float_scientific`, `convolve`, `correlate`, `i0`, `nextafter`, `spacing`, `bitwise_and`, `bitwise_or`, `bitwise_xor`, `invert`, `bitwise_not`, `bitwise_invert`, `left_shift`, `right_shift`, `bitwise_left_shift`, `bitwise_right_shift`, `bitwise_count`, `fromregex`, `fromfunction`, `frompyfunc`, `lexsort`, `polyval`, `polyfit`, `histogram`, `histogram_bin_edges`, `histogram2d`, `histogramdd`, `packbits`, `unpackbits`, `fromstring`, `poly`, `polyadd`, `polysub`, `polymul`, `polydiv`, `polyder`, `polyint` |
| Predicates/selection | `where`, `isrealobj`, `iscomplexobj`, `isscalar`, `isfortran`, `select`, `choose`, `extract`, `piecewise`, `clip`, `compress`, `isin`, `in1d`, `isnan`, `isclose`, `allclose`, `array_equal`, `array_equiv`, `any`, `all`, `count_nonzero` |
| Sets | `intersect1d`, `union1d`, `setdiff1d`, `setxor1d` |
| Mutation | `copyto`, `putmask`, `place`, `fill_diagonal` |
| Linear algebra | `dot`, `tensordot`, `inner`, `outer`, `cross`, `matmul`, `einsum`, `kron`, `linalg.tensorinv`, `linalg.tensorsolve`, `linalg.lu`, `linalg.lu_solve`, `linalg.svdvals`, `linalg.vector_norm`, `linalg.cholesky`, `linalg.eig`, `linalg.eigvals`, `linalg.eigh`, `linalg.eigvalsh`, `linalg.matrix_power`, `linalg.cond`, `linalg.vdot`, `linalg.multi_dot`, `linalg.matrix_rank`, `linalg.slogdet`, `linalg.pinv`, `linalg.lstsq`, `linalg.matrix_norm`, `linalg.matmul`, `linalg.matvec`, `linalg.vecmat`, `matrix_transpose`, `permute_dims` |
| FFT | `fft.fft`, `fft.ifft`, `fft.rfft`, `fft.irfft`, `fft.fft2`, `fft.ifft2`, `fft.rfft2`, `fft.irfft2`, `fft.fftn`, `fft.ifftn`, `fft.rfftn`, `fft.irfftn`, `fft.hfft`, `fft.ihfft`, `fft.fftshift`, `fft.ifftshift`, `fft.fftfreq`, `fft.rfftfreq` |
| Random | `numlua.random.seed`, `numlua.random.rand`, `numlua.random.randn`, `numlua.random.uniform`, `numlua.random.randint`, `numlua.random.normal`, `numlua.random.binomial`, `numlua.random.choice`, `numlua.random.shuffle`, `numlua.random.permutation`, `numlua.random.standard_normal`, `numlua.random.random_sample`, `numlua.random.exponential`, `numlua.random.poisson`, `numlua.random.geometric`, `numlua.random.gamma`, `numlua.random.standard_gamma`, `numlua.random.beta`, `numlua.random.chisquare`, `numlua.random.standard_exponential`, `numlua.random.logistic`, `numlua.random.laplace`, `numlua.random.rayleigh`, `numlua.random.dirichlet`, `numlua.random.multinomial`, `numlua.random.pareto`, `numlua.random.weibull`, `numlua.random.lognormal`, `numlua.random.gumbel`, `numlua.random.standard_cauchy`, `numlua.random.standard_t`, `numlua.random.f`, `numlua.random.negative_binomial`, `numlua.random.logseries`, `numlua.random.multivariate_normal`, `numlua.random.triangular`, `numlua.random.hypergeometric`, `numlua.random.zipf`, `numlua.random.wald`, `numlua.random.vonmises`, `numlua.random.power`, `numlua.random.noncentral_chisquare`, `numlua.random.noncentral_f`, `numlua.random.random_integers`, `numlua.random.tomaxint`, `numlua.random.random`, `numlua.random.ranf`, `numlua.random.sample`, `numlua.random.bytes`, `numlua.random.multivariate_hypergeometric` |
| Dtype | `dtype`, `astype`, `promote_types`, `result_type`, `can_cast`, `issubdtype`, `issubclass_`, `issctype`, `issubsctype`, `typename`, `obj2sctype`, `sctype2char`, `maximum_sctype`, `common_type`, `mintypecode`, `find_common_type`, `iinfo`, `finfo`, `isdtype` |
| NumPy I/O | `save`, `load`, `fromfile`, `tofile`, `savez`, `savez_compressed`, `loadz` |
| Text/CSV I/O | `loadtxt`, `savetxt`, `genfromtxt` |

`numlua.array`/`numlua.asarray` accept `ndmin`, `copy`, and `order` options;
`asarray` defaults to `copy = false`. `numlua.eye` accepts rectangular
`n, m` shapes and a `k` diagonal offset; `identity` delegates to it.
`numlua.linspace` supports `endpoint` and `retstep`. `numlua.empty` allocates uninitialized
storage, while `zeros`/`ones`/`full` initialize it. `numlua.zeros_like`,
`numlua.ones_like`, `numlua.empty_like`, and `numlua.full_like` inherit the
prototype's shape and dtype by default and accept
`{ dtype = ..., shape = ..., order = ... }` overrides. `empty_like` leaves
storage uninitialized; `full_like` takes a numeric fill value.

`numlua.meshgrid(x1, x2, ...[, opts])` returns a table of coordinate grids and
accepts NumPy's `indexing = "xy"`/`"ij"`, `sparse`, and `copy` options. It
materializes independent storage by default, and each grid keeps its input
dtype.

The constructor family also includes `numlua.identity(n)`, `numlua.tri(N[, M[,
k]])`, and `numlua.vander(x[, N[, increasing]])`, plus the logarithmic
spacings `numlua.logspace(start, stop[, num[, base[, opts]]])` and
`numlua.geomspace(start, stop[, num[, opts]])`. `logspace` defaults to base 10
and `geomspace` keeps a common negative sign, as in NumPy; both accept
`{ endpoint = ..., dtype = ... }` as their trailing options table.

`numlua.var` and `numlua.std` default to population variance (`ddof = 0`), as
NumPy does, and accept any finite `ddof`. Their `nanvar`/`nanstd` counterparts
and the other `nan*` reductions ignore NaNs, returning NaN for slices with no
valid values; `nansum` treats NaN as zero and `numlua.nanprod` treats NaN as
one. `numlua.prod` delegates the product reduction to ATen, and `numlua.ptp`
returns `max - min` over the same axis (bool input becomes `int64`).
`numlua.average` computes an optional weighted mean along one axis and can
return the sum of weights; `numlua.nanargmin`/`numlua.nanargmax` ignore NaNs
and reject all-NaN slices, while `numlua.nanmedian`,
`numlua.nanquantile`, and `numlua.nanpercentile` return NaN for all-NaN
slices; they also accept the trailing interpolation methods supported by
`quantile`. `numlua.iqr` is the q75 - q25 range. `numlua.quantile` and
`numlua.percentile` accept a trailing interpolation method (`"linear"`,
`"lower"`, `"higher"`, `"midpoint"`, or `"nearest"`). `numlua.cov` computes
sample covariance matrices and
`numlua.corrcoef` normalizes them to correlations.
`numlua.trapezoid` (with `numlua.trapz` as its historical alias) integrates
along one axis with uniform `dx` or coordinate arrays; the default axis is the
last one. `numlua.interp` performs linear interpolation over a strictly
increasing 1-D grid, keeps the shape of its coordinate input, and accepts an
optional `period` for cyclic interpolation. `numlua.unwrap`
removes phase jumps along a 1-based axis with a configurable period and
discontinuity threshold. `numlua.polyval` evaluates descending-degree
coefficients and `numlua.polyfit` performs an SVD least-squares fit with
optional `rcond`, `full`, observation weights, and coefficient covariance.
`numlua.poly` builds descending coefficients from roots, and
`numlua.polyadd`/`polysub`/`polymul`/`polydiv` add descending-coefficient
arithmetic; `numlua.polyder`/`polyint` differentiate or integrate polynomials.
`numlua.histogram`/`numlua.histogram_bin_edges` provide counts, explicit or
integer bin edges, `auto`/`fd`/`sturges`/`scott`/`rice`/`sqrt` estimators,
weights, and density normalization; `numlua.histogram2d`
adds the two-sample form with per-axis edges and string estimators;
`numlua.histogramdd` generalizes that to an arbitrary number of sample
dimensions. `numlua.bitwise_and`/`bitwise_or`/`bitwise_xor`, `numlua.invert`
(`bitwise_not`/`bitwise_invert`), `numlua.bitwise_count`, and
`numlua.left_shift`/`right_shift` (`bitwise_left_shift`/
`bitwise_right_shift`) apply integer bitwise operations with broadcast
support. `numlua.packbits` and
`numlua.unpackbits` convert binary data to/from `uint8` bytes with big- or
little-endian bit order; an optional trailing `axis` packs/unpacks along one
dimension instead of flattening. `numlua.binary_repr` formats an integer in
binary, optionally with a fixed width/two's-complement field, and
`numlua.base_repr` formats an integer in bases 2..36. `numlua.array2string`
(and its `array_str` alias) formats tensors without the `tensor(...)` prefix;
`numlua.array_repr` wraps that output in `array(...)`; `dtype = true` appends
`dtype=...`, `"auto"` does so for non-`float32` tensors, and `false` suppresses
it.
`numlua.set_printoptions`/`numlua.get_printoptions` manage the global defaults
used by those formatters; `numlua.printoptions` applies temporary settings and
restores them. Formatting supports `threshold`/`edgeitems` (including 2-D and N-D
summaries), row and flat `max_line_width`, a `sign` prefix, custom
formatter functions/tables,
custom `nanstr`/`infstr`, and `floatmode` (`fixed`/`unique`/`maxprec`).
`numlua.format_float_positional` and `numlua.format_float_scientific` provide standalone
float formatting. `numlua.fromregex` extracts values from text using Lua
patterns, including a table of matching dtypes for multiple captures.
`numlua.searchsorted`
accepts an optional 1-based `sorter` permutation as a fourth argument.

The elementwise surface also includes `numlua.isinf`, `numlua.isfinite`,
`numlua.sign`, `numlua.floor`, `numlua.ceil`, `numlua.trunc`, `numlua.round`,
`numlua.reciprocal`, `numlua.log1p`, and the logical ufuncs
`numlua.logical_and`, `numlua.logical_or`, `numlua.logical_xor`, and
`numlua.logical_not`. The newer additions are `numlua.isposinf`,
`numlua.isneginf`, `numlua.hypot`, `numlua.remainder`, and its `numlua.mod`
alias. Angle helpers are `numlua.deg2rad`/`numlua.radians` and
`numlua.rad2deg`/`numlua.degrees`; `numlua.expm1`, `numlua.logaddexp`,
`numlua.logaddexp2`, `numlua.cbrt`, `numlua.copysign`, and `numlua.ldexp`
cover additional transcendental operations. `numlua.tan`, `numlua.asin`/
`arcsin`, `numlua.acos`/`arccos`, `numlua.atan`/`arctan`, `numlua.atan2`/
`arctan2`, `numlua.sinh`, and `numlua.cosh` extend the trigonometric and
hyperbolic set. `numlua.exp2`/`numlua.log2`/`numlua.log10`,
`numlua.asinh`/`numlua.acosh`/`numlua.atanh`, and `numlua.modf`/`numlua.frexp`
add base-2/10, inverse-hyperbolic, and decomposition helpers.
`numlua.fmin`/`numlua.fmax` ignore NaNs, `numlua.signbit` reports the sign bit,
`numlua.divmod` returns quotient/remainder, and `numlua.gcd`/`numlua.lcm`
provide small-integer arithmetic helpers. `numlua.convolve`/`numlua.correlate`
cover 1-D modes, `numlua.i0` evaluates the modified Bessel function, and
`numlua.nextafter`/`numlua.spacing` expose adjacent-double helpers. `numlua.sinc` and
`numlua.heaviside` cover
the corresponding special ufuncs.
`numlua.nan_to_num` replaces NaN/infinity values, while `numlua.nancumsum` and
`numlua.nancumprod` skip NaNs in cumulative reductions.

`numlua.dot` now follows NumPy's shape rules for vectors, matrices, and batched
inputs. `numlua.tensordot` contracts trailing/leading axes by count or explicit
pair tables, and `numlua.einsum` supports one/two-operand letter subscripts. `numlua.inner` sums over the last axis of both operands, `numlua.outer`
flattens both operands before forming the product, and `numlua.cross` computes
3-vector cross products over a 1-based axis (ATen batch broadcasting).
`numlua.linalg.vdot` flattens both operands before the inner product,
`numlua.linalg.multi_dot` chains matrices (including aligned batches), `numlua.linalg.matrix_rank`
counts significant singular values, and `numlua.linalg.slogdet` returns the
determinant sign and log-absolute value. `numlua.linalg.kron` supports 1-D and
2-D Kronecker products. `numlua.linalg.cholesky`, `numlua.linalg.eigh`, and
`numlua.linalg.eigvalsh` expose factorization/eigenvalue helpers, while
`numlua.linalg.matrix_power` and `numlua.linalg.cond` add powers and condition
numbers. Most square-matrix helpers accept leading batch dimensions: `inv`,
`det`, `slogdet`, `cholesky`, `eigh`/`eigvalsh`, `svd`/`svdvals`, `lu`,
`lu_solve`, `solve`, `qr`, `cond`, `matrix_rank`, `matrix_power`, `pinv`,
`lstsq`, and `matrix_norm` are batched; `matrix_norm` also accepts `keepdims`
and an axis pair. `numlua.issubdtype`/`numlua.issubclass_` classify dtype names
and groups such as `"integer"`, `"floating"`, `"number"`, and `"generic"`.
`numlua.typename`, `numlua.obj2sctype`, `numlua.sctype2char`, and
`numlua.common_type` expose the facade's dtype-character helpers.
`numlua.astype` accepts `order`, `casting`, and `copy` options.
`numlua.issctype`/`issubsctype`, `numlua.maximum_sctype`, `numlua.mintypecode`,
and `numlua.find_common_type` add dtype introspection/promotion helpers;
`numlua.iinfo`/`numlua.finfo` expose integer/floating limits.

`numlua.linalg.tensorinv` and `numlua.linalg.tensorsolve` reshape tensor
systems into matrix operations; `tensorsolve` accepts an axes permutation and
`tensorinv` accepts negative `ind`. `numlua.linalg.matmul`, `numlua.linalg.matvec`, and
`numlua.linalg.vecmat` provide explicit matrix/vector products, and `numlua.matrix_transpose`/
`numlua.permute_dims` expose the NumPy 2.0 transpose aliases. `numlua.linalg.lu` returns `P, L, U`,
`numlua.linalg.lu_solve` solves using
existing factors, `numlua.linalg.svdvals` returns the singular-value vector,
and `numlua.linalg.vector_norm` flattens selected axes. `numlua.linalg.norm`
with a two-axis table applies matrix orders.

`numlua.copy` clones a tensor and `numlua.ascontiguousarray` returns a
contiguous layout. `transpose`, `swapaxes`, `moveaxis`, `atleast_*`,
`broadcast_*`, `squeeze`, `unsqueeze`, and contiguous `reshape`/`ravel` are
views. `reshape`/`ravel`/`squeeze`/`transpose`/`swapaxes`/`moveaxis`/`rollaxis`/
`flip`/`fliplr`/`flipud`/`roll`/`rot90` also accept numeric tables or
numbers. `tile`/`repeat_`/`resize`/`diag`/`diagflat`/`tril`/`triu`/`diagonal`/`trace`/
`compress`/`diff`/`cumsum`/`cumprod`/`sort`/`argsort` accept array-like inputs
as well. `ediff1d`/`gradient`/`average`/`trapz`/`unwrap` also accept tables or
numbers. `resize`, `diag`,
`diagflat`, `tril`, `triu`, `tri`, `vander`, `compress`, `pad`, `tile`,
`repeat_`, `flip`, `fliplr`,
`flipud`, `rot90`, `roll`, `diff`, `ediff1d`, `gradient`, `unwrap`,
`interp`, `cumsum`, `cumprod`, `argsort`, `partition`, `argpartition`,
`indices`, `diag_indices`, `tril_indices`, `triu_indices`, `diag_indices_from`,
`tril_indices_from`, `triu_indices_from`, `ravel_multi_index`, `unravel_index`,
`sort`, `unique`, `nonzero`, `argwhere`, `take`, `take_along_axis`,
`put_along_axis`, `delete`, and `nanmedian`
allocate independent storage (`rot90(t, 0)` returns the input); see
[docs/api.md](docs/api.md#view-and-copy-boundaries) for the full boundary.
`numlua.flip` reverses all axes when `axis` is omitted; `numlua.rot90` rotates
in a 1-based axis plane (with `fliplr`/`flipud` as the axis-specific flips); `numlua.roll` accepts single or multiple shifts/axes and
`numlua.rollaxis` moves one axis to a 1-based or negative destination and
returns a view;
`numlua.msort` is the first-axis sort alias.
`numlua.diagonal` returns a writable view for non-empty
numeric input, while `numlua.trace` sums that diagonal and returns a 0-D tensor
for 2-D input or the batch shape for higher-rank input.
`numlua.gradient` follows NumPy's edge and central interior differences. It
accepts uniform spacing, coordinate arrays, and per-axis spacing, and returns
one tensor per requested axis (a single tensor for a numeric `axis` or for a
1-D input with no `axis`). Pass `{ edge_order = 2 }` as a fourth argument for
second-order one-sided edges.
`numlua.diff` accepts optional `prepend`/`append` values, and
`numlua.ediff1d` flattens its input before differencing and adding optional
begin/end values. `numlua.broadcast_shapes(...)` exposes the same right-aligned
shape arithmetic as `broadcast_arrays` without allocating tensors.

`numlua.copyto` broadcasts and casts a source into a destination tensor,
optionally only where a `where` mask is true and with an explicit casting
mode; `numlua.putmask` writes a
replacement where a boolean/numeric mask is true. `numlua.place` fills masked
flat positions with cyclically repeated values, and `numlua.fill_diagonal`
writes the last-two-axis diagonal of an N-D tensor, optionally wrapping tall
matrices.
`numlua.put_along_axis` writes per-slice values in place (broadcasting singleton
input dimensions and scalar or matching values; indices may be a tensor or
integer table). `numlua.delete` removes
1-based or negative indices, a boolean mask, or a `numlua.slice(start, stop[,
step])` object, flattening when no axis is given.
`numlua.diag_indices_from`, `numlua.tril_indices_from`, and
`numlua.triu_indices_from` derive 1-based coordinate vectors from an input
shape; `numlua.mask_indices(n, mask_func[, k])` calls a mask callback on an
`n x n` ones tensor and returns the selected 1-based coordinates.

`numlua.partition` and `numlua.argpartition` return fully sorted values/indices
that satisfy the `np.partition` kth-position contract; `kth` may be negative or
a table of positions. `numlua.indices` builds
a 1-based coordinate grid and accepts `sparse = true` for one singleton-padded
tensor per axis, while `numlua.diag_indices`,
`numlua.tril_indices`, and `numlua.triu_indices` return 1-based coordinate
vectors for diagonal and triangular positions. `numlua.digitize` returns 1-based insertion/bin positions relative
to a sorted bins tensor; NumPy's equivalent result is 0-based.

`put` is the exception: it writes into its input tensor in place and returns
it. `pad` supports `constant`, `edge`, `linear_ramp`, `maximum`, `mean`,
`median`, `minimum`, `reflect`, `symmetric`, `wrap`, and `empty` modes; `mode`
may instead be a per-axis table or a callable receiving `(vector, before,
after)`. Its fill value may be a number, a
`{before, after}` pair broadcast over every axis, or a table with one entry per
axis (each a number or pair), matching NumPy's `constant_values`, `end_values`,
and `stat_length` forms.

`numlua.isin(element, test_elements[, invert])` returns a boolean membership
mask with the input shape, while `numlua.in1d` is its flattened form.

`numlua.compress(condition, t[, axis])` now supports axis-aligned selection in
addition to flattened selection. A short condition is used as a prefix and a
longer one is an error, matching `np.compress`; numeric conditions are
truth-tested, and axis conditions must be 1-D. `numlua.extract` is the flattened
convenience, and `numlua.trim_zeros` removes leading/trailing zeros from a 1-D
input.

`numlua.choose(indices, choices[, mode])` selects from a non-empty choices list
using a 0-based integer index tensor; `mode` may be `"raise"` (default),
`"wrap"`, or `"clip"`. `numlua.insert(t, positions, values[, axis])` inserts at one or more 1-based
positions or a `numlua.slice` (negative positions count from the end); insert
slices include the append position `size + 1`. Multiple positions require a
matching payload or a scalar broadcast. `insert` flattens
when no axis is given; with an axis, values must be a scalar or match the input
rank and non-axis dimensions.

`numlua` arrays are ordinary luatorch tensors, so luaplotlib can plot them
directly through its tensor adapter. See `examples/plot.lua`.

## Text parsing helpers

`numlua.frombuffer(data, dtype[, count[, offset]])` decodes little-endian
`uint8`/`int8`/`int16`/`int32`/`float32`/`float64`/`bool` buffers into a 1-D
tensor (default `float64`; accepts `|u1`, `<i2`/`>i2`, `<f4`/`>f4`, `<f8`/
`>f8`, etc.).
`numlua.tobytes(t[, order])` encodes those dtypes back to a byte string in C
(default) or Fortran order.
`numlua.fromstring(data, dtype, count, sep[, options])` parses already-loaded
numeric text into a 1-D tensor, or decodes little-endian bytes when `sep` is
omitted/empty. It supports the same numeric/bool spellings as `loadtxt`, stops after `count` values when supplied, and accepts an `encoding`
compatibility option. `genfromtxt` accepts
`invalid_raise = false` to skip malformed rows and `names = true` or a name
table to return named column tensors. With `names = true`, the first
non-comment row is the header; `deletechars`/`replace_space` sanitize its
labels. `numlua.ndfromtxt` and `numlua.recfromtxt` are aliases;
`numlua.recfromcsv` defaults to a comma delimiter and `names = true`.

## `.npz` I/O

`numlua.savez(path_or_file, { arrays = tensor, ... })` writes a stored
(uncompressed) ZIP archive of `.npy` members; `numlua.loadz(path_or_file[,
options])` returns a table keyed by array name. `numlua.load(path)` also auto-detects
ZIP magic and returns the same table for `.npz`/archive paths, while ordinary
`.npy` files keep their existing tensor result. This matches the common
`np.savez` output
and needs no compression library. `numlua.savez_compressed` writes
deflate-compressed members through the optional system zlib, matching
`np.savez_compressed`; without zlib it raises a clear error unless
`{ fallback = "stored" }` is passed, in which case it writes stored entries and
returns `true, "stored"`.

Both writers and the reader accept an open Lua file handle as well as a path.
Caller-owned handles are used at their current position and are never closed;
`loadz` reads to EOF, so seek to the start of a later archive before reading
it.

Both writers accept an options table with `version = 1`, `2`, or `3` (or
`"1.0"`, `"2.0"`, `"3.0"`), selecting the NPY header version for every member.
The default is v1.0, so output without the option stays byte-identical;
`savez_compressed` may combine `version` with `fallback`. `allow_pickle` must
be false and `fix_imports` is accepted as a boolean flag. Unknown options and
invalid versions are rejected before any file is created. `numlua.loadz`
accepts `allow_pickle = false`, rejects `mmap_mode`, and forwards
`max_header_size` to each member reader; `numlua.load` forwards these options
for auto-detected archives.

`numlua.loadz` accepts these ZIP compression methods:

| method | written by | availability |
| --- | --- | --- |
| stored (0) | `np.savez`, `numlua.savez` | always, dependency-free |
| deflate (8) | `np.savez_compressed`, `numlua.savez_compressed` | read/write; requires a system zlib library |

Deflate support is optional. When zlib is present, it is loaded through LuaJIT
FFI (`libz`/`libz.so.1` on Linux, `libz.dylib` on macOS); there is no mandatory
LuaRocks or compression dependency. `savez_compressed` emits raw DEFLATE
streams, so its archives are ordinary ZIP files readable by NumPy and other
tools. If zlib is absent, `savez_compressed` fails before creating a file (or
falls back to stored when requested), and a deflate entry encountered by
`loadz` fails with an error naming the entry and explaining that zlib is
required. Encrypted, multi-disk, and other compression methods are rejected
explicitly. ZIP64 archives are both read and written, including ZIP64 extra
fields, the ZIP64 end-of-central-directory record, and its locator. A declared
deflate output size beyond DEFLATE's 1032:1
expansion bound is rejected before allocating a buffer, so a tiny corrupt
archive cannot request a multi-gigabyte allocation. Stored archives continue to
work without zlib.
Set `NUMLUA_DISABLE_ZLIB=1` to exercise the no-zlib path in tests; the
zlib-unavailable error names that variable when it is the cause.

Writing starts in ZIP32 form and switches to ZIP64 when entry counts, member
sizes, or central-directory offsets exceed the classic fields. Member names are
still limited to 65535 bytes (ZIP64 uses the same 16-bit name-length field).
An archive that would overflow a ZIP64 64-bit field raises a `numlua.savez:` or
`numlua.savez_compressed:` error instead of silently truncating it. An empty
`arrays` table produces a valid
empty archive, and keys already ending in `.npy` are stored without a second
suffix (as in NumPy). Keys that normalize to the same member name (`x` and
`x.npy`, for example) are rejected before any file is created instead of
silently overwriting a member. Unicode and spaced names are preserved. Members
may use any NPY header version the reader supports (v1.0, v2.0, or v3.0),
including archives produced by NumPy.

## `.npy` I/O

`numlua.save(path_or_file, tensor[, options])` writes a NumPy v1.0 `.npy` file
in C order and `numlua.load(path_or_file[, options])` returns a luatorch tensor.
Both accept a path string or an already-open Lua file handle; handles are
read/written at their current position and are never closed by `numlua`.
`save` accepts `allow_pickle = false` and `fix_imports`; `load` accepts
`allow_pickle = false`, rejects `mmap_mode`, and enforces
`max_header_size` (default 10000). `load` accepts NPY v1.0,
v2.0, and v3.0 headers. Pass `{ version = 2 }` or `{ version = 3 }` (or `"2.0"`/`"3.0"`)
as the third argument to write v2.0/v3.0; the default remains v1.0, so existing
output is byte-identical.

Supported dtypes:

| numlua / luatorch | `.npy` descr | bytes per element |
| --- | --- | --- |
| `float16` | `<f2` | 2 |
| `float32` | `<f4` | 4 |
| `float64` | `<f8` | 8 |
| `int8` | `\|i1` | 1 |
| `int16` | `<i2` | 2 |
| `int32` | `<i4` | 4 |
| `int64` | `<i8` | 8 |
| `uint8` | `\|u1` | 1 |
| `bool` | `\|b1` | 1 |

The reader supports 1-D, 2-D, and N-D arrays (and 0-D scalars) and rejects
big-endian files, `fortran_order=True`, unsupported `descr` values, NPY versions
other than 1.0, 2.0, and 3.0, and truncated data with clear Lua errors.
Native-endian `=` descr values (`=f4`, `=i8`, ...) are accepted as aliases for
the `<` spellings
on little-endian hosts, matching NumPy's dtype parser. Non-contiguous tensors
are written in C order. Files are always written little-endian; only
little-endian hosts are supported. luatorch cannot construct `float16` tensors
directly from Lua tables, so create a tensor in another dtype and cast it with
`:to("float16")` before saving.

Example:

```lua
local numlua = require("numlua")

local a = numlua.array({ { 1.5, 2.5 }, { 3.5, 4.5 } })
numlua.save("arrays.npy", a)
local b = numlua.load("arrays.npy")
assert(b:equal(a))

-- Opt in to the wider v2.0/v3.0 header format when the reader supports it.
numlua.save("arrays-v3.npy", a, { version = 3 })
assert(numlua.load("arrays-v3.npy"):equal(a))
assert(numlua.load("arrays-v3.npy", { max_header_size = 1000 }):equal(a))

-- File handles avoid reopening the path; seek before reading a write handle.
local handle = assert(io.open("arrays-handle.npy", "w+b"))
numlua.save(handle, a)
handle:seek("set", 0)
assert(numlua.load(handle):equal(a))
handle:close()
```

Raw arrays use `numlua.tofile(path_or_file, tensor)` and
`numlua.fromfile(path_or_file, options)`. These mirror NumPy's raw
`tofile`/`fromfile` pair: there is no header, so the reader must be told the
dtype. Both accept paths or open Lua handles and leave caller-owned handles
open. With the default `sep = ""` they write/read C-order little-endian bytes;
`fromfile` supports `dtype` (default `"float64"`), `count` (`-1` for all), and a
byte `offset`.

```lua
numlua.tofile("values.bin", numlua.array({ 1, 2, 3 }, { dtype = "int32" }))
local values = numlua.fromfile("values.bin", { dtype = "int32" })
-- {1, 2, 3}
```

A non-empty `sep` selects NumPy-style numeric text mode: `tofile` writes each
C-order value separated by `sep` and ends with a newline, while `fromfile`
parses fields from the remaining text. `tofile` also accepts a printf-style
`format`; `fromfile` accepts float `nan`/`inf` spellings, integer values
truncated toward zero, and `True`/`False` or `1`/`0` for bool. Text mode has no
headers, comments, quoting, or column selection; use `loadtxt`/`savetxt` for
files that need those. It reads a caller-owned handle to EOF even when `count`
is given.

```lua
local ints = numlua.array({ 1, 2, 3 }, { dtype = "int32" })
numlua.tofile("values.txt", ints, { sep = "," })
numlua.fromfile("values.txt", { dtype = "int32", sep = "," }) -- {1, 2, 3}
```

Use `.npy` instead when the file should carry its dtype and shape.

## Text/CSV I/O

`numlua.savetxt(path_or_file, tensor[, options])` writes a 1-D or 2-D tensor as
numeric/bool text. `numlua.loadtxt(path_or_file[, options])` reads it back as a
luatorch tensor. Both accept a path or an already-open Lua file handle; handles
are used at their current position and are never closed by `numlua`. Plain
whitespace is the default separator, and `delimiter = ","` handles simple CSV.
Comment markers default to `"#"` and can be changed, supplied as a table, or
disabled. `encoding` is accepted for NumPy compatibility; Lua reads/writes
bytes directly, so no transcoding is performed.

```lua
local numlua = require("numlua")

local a = numlua.array({ { 1.5, 2.5 }, { 3.5, 4.5 } })
numlua.savetxt("values.csv", a, { delimiter = "," })
local b = numlua.loadtxt("values.csv", {
  delimiter = ",",
  comments = "#",
  dtype = "float32",
})
assert(b:equal(a))
```

`loadtxt` ignores blank lines and comments, requires every data row to have the
same number of fields, and reports malformed rows or invalid numbers with the
line number. A `converters` function (or a table of 1-based physical column
numbers to functions) can transform raw fields before the numeric parser, which
handles sentinels such as `"NA"`. Pass a single-character `quotechar` to treat
quoted fields as atomic: delimiters, whitespace, and comment markers inside the
quotes are kept, and a doubled quote character escapes itself. `genfromtxt`
accepts the same option. `skiprows` skips physical lines (including comments and
blanks),
while `max_rows` limits the number of data rows read after that skip; `max_rows`
does not count blank or comment lines. `usecols` selects 1-based columns (with
`-1` for the last column and a table preserving order), `unpack = true`
transposes a 2-D result, and `ndmin = 2` keeps one-row/one-column input as a
2-D `(1, N)`/`(N, 1)` tensor instead of squeezing it. One-row and one-column
files become 1-D
tensors (NumPy's default squeeze behavior), and an all-comment/empty file loads
as an empty 1-D tensor. The default load dtype is `float32`; pass `dtype` to load
integers, wider floats, or `bool` exactly. Boolean fields accept `True`/`False`
or numeric values (zero is false), and a bool `savetxt` writes `True`/`False`
by default. Text files do not store shape or dtype, so a
1xN or Nx1 matrix cannot be distinguished from a vector after loading.

`numlua.genfromtxt(path_or_file[, options])` extends the same numeric parser
with missing-value handling. `missing_values` accepts a marker string, a marker
list, or a table keyed by 1-based physical column; `filling_values` accepts one
number, a per-column list, or a per-column map. Missing floats default to NaN,
missing integers to zero, and missing bools to false; converters run before
missing-value handling, and
`skip_header`/`skip_footer` replace `loadtxt`'s `skiprows` (or use the
`skiprows` alias alone). `autostrip = true` trims whitespace around parsed
fields. With `names = true`, the first row supplies column names; default
`deletechars` punctuation is removed and spaces become `_` (configurable with
`replace_space`). `ndfromtxt`/`recfromtxt` alias `genfromtxt`. Numeric-only
scope, `usecols`, `unpack`, `ndmin`, and the squeeze rules are unchanged.

`savetxt` writes sufficient digits for `float16`/`float32`/`float64`
round-trips, writes `nan`/`inf` explicitly, and supports a `fmt` format string,
function, or table with one format per column. `header` and `footer` add
comment-prefixed text before and after
the data (`comments` defaults to `"# "`), and `newline` changes the line
ending. It rejects zero-dimensional and higher-than-2-D tensors. Bool tensors
write `True`/`False` by default; a custom `fmt` receives `1`/`0` for bool
values. See
[docs/api.md](docs/api.md#text-and-csv-io) for the full option list.

## Testing

From the repository root:

```sh
LUA_PATH="../luatorch/lua/?.lua;../luatorch/lua/?/init.lua;./?.lua;./?/init.lua;;" \
  luajit tests/run.lua
```

or:

```sh
./scripts/test.sh
make test
```

The suite is dependency-free and covers constructors, shape operations,
elementwise ufuncs, reductions, predicates and conditional selection, linear
algebra, dtype conversion, `.npy` round-trips for all supported dtypes and
1-D/2-D/3-D/empty/0-D shapes, file-handle `.npy` I/O, non-contiguous tensors,
whitespace/CSV text round-trips, `loadtxt` converters, and `genfromtxt`
missing-value forms, `sort`/`unique`/`nonzero`/`argwhere`, generated stored and
deflate `.npy`/`.npz` fixtures, ZIP corruption paths, ZIP32 writer limits,
native-endian `.npy` headers, NPY v2.0 and v3.0 readers and writers, byte-level
writer conformance, `.npz` members and member versions, conditional `select`,
empty and pre-suffixed `.npz` members, layout view/copy semantics,
broadcast/take/take_along_axis/put edge shapes, split/diagonal/triangular
helpers, variance/NaN reductions, product/`ptp` reductions, logarithmic and
Vandermonde/triangular constructors, dot/inner/outer/cross products,
trapezoidal integration, linear interpolation, phase unwrapping, weighted
averages, covariance/correlation, polynomial evaluation/fitting, histograms,
coordinate/flat-index conversion, partition/sorting contracts, index-grid
constructors, second-order gradient edges, negative-index selection,
digitize bins, stacking/append and rollaxis helpers, piecewise selection,
ZIP64 writing, NaN-aware median/arg reductions, put_along_axis/delete/insert,
axis-aware unique, choose/extract/trim_zeros, shape-derived index helpers,
NaN-aware quantiles and IQR, quantile methods, 2-D/N-D histograms, bit packing,
iterator construction, polynomial arithmetic/calculus, set/membership helpers,
text parsing, invalid-row skipping, angle/sinc/heaviside ufuncs, coordinate
grids and iterators, block assembly, extra linalg helpers (vdot/multi_dot/
matrix_rank/slogdet/kron/powers/condition), tensordot, mutation helpers,
binary/base/array formatting, ndenumerate, vectorize, regex extraction,
LU/singular-value helpers, batched linalg, tensor reshaped solves, einsum,
auto-loaded `.npz`,
copy/contiguity helpers, type predicates, nanquantile methods, searchsorted
sorters, additional ufuncs and NaN
helpers, difference edges,
broadcast-shape arithmetic, quoted/bool text fields,
meshgrid, gradients, closeness predicates,
raw binary I/O, text file handles, deflate expansion guardrails, ZIP64 `.npz`
fixtures, release
metadata, and error paths. The pad tests compare
wrap results with an independent index walk and cover every constant-value
form; the selection and I/O tests cover empty/0-D branches, Unicode and
colliding `.npz` names, EOCD comments, invalid members, zero-width text
tensors, sequential handles, and truncation.
It currently contains 1946 tests.
`examples/basic.lua` is runnable with the same `LUA_PATH`.

## Performance notes

`bench/bench.lua` (run with `./scripts/bench.sh`) compares construction,
reductions, broadcasting, layout operations, and `.npy` I/O with direct
luatorch/ATen or raw Lua/FFI baselines. A dated snapshot with machine,
compiler, and method details is in [docs/performance.md](docs/performance.md).
Timing is deliberately not a CI gate; run the benchmark on the target machine
rather than treating the recorded numbers as constants.

## Repository layout

```text
numlua/
  numlua/init.lua     -- public facade
  numlua/ufunc.lua    -- elementwise ufunc facade over luatorch/ATen
  numlua/npy.lua      -- .npy v1-v3 reader/writer (v1.0 default)
  numlua/text.lua     -- whitespace/CSV text reader/writer
  docs/api.md         -- API reference
  examples/basic.lua  -- runnable example
  bench/bench.lua     -- facade-vs-ATen micro-benchmarks
  docs/performance.md -- dated benchmark snapshot and caveats
  tests/run.lua       -- dependency-free test harness
  scripts/test.sh     -- test wrapper with LUA_PATH setup
  scripts/bench.sh    -- benchmark wrapper with LUA_PATH setup
  Makefile            -- make test, make bench
```

## Status and known limits

This is an MVP, not a complete NumPy replacement:

- reductions, including `any`, `all`, and `count_nonzero`, accept one axis at a
  time (no tuple axes); `count_nonzero` supports `keepdims`;
- there is no general dtype-promotion system; `mean`, `var`, `std`, and the
  NaN statistics promote integer/bool input to `float64`, while scalar
  `where`/`select` branches are materialized as 0-D `float32` (or `bool`)
  tensors before ATen broadcasting;
- `var`/`std` and the `nan*` reductions accept one axis at a time; `ddof` must
  be finite, and all-NaN slices return NaN without NumPy's runtime warning.
  `nanmedian`/`nanquantile`/`nanpercentile` materialize per-slice valid values;
  the median follows `median`'s integer-input dtype behavior, q tables stack
  along the first result axis, and `iqr` is `quantile(0.75) - quantile(0.25)`.
  `quantile`/`percentile`/`nanquantile`/`nanpercentile` support
  linear/lower/higher/midpoint/nearest interpolation;
- `put_along_axis` accepts index tensors/tables, broadcasts singleton non-axis
  input dimensions, and requires values to be scalar or match the
  indices/broadcast size; `delete` accepts
  integer indices/tables, boolean masks, or `numlua.slice` objects, not Python
  slice syntax;
  `insert` supports one or more 1-based positions or slices with scalar
  broadcast;
- `choose` uses 0-based integer indices and accepts `raise`/`wrap`/`clip`
  modes; `extract` flattens both operands and
  permits a shorter condition prefix; `trim_zeros` is 1-D only;
- set helpers return sorted 1-D unique results unless `assume_unique = true`;
  `intersect1d`/`setdiff1d`/`setxor1d` can also return 1-based source indices;
  `isin`
  preserves the input
  shape while `in1d` flattens; `fromstring` supports text separators and
  binary decoding (`sep = ""`, the default);
- `searchsorted` sorters are 1-based and must be a permutation of the sorted
  axis; `*_indices_from` derive 1-based coordinates from the input shape;
- `meshgrid` requires 1-D inputs, keeps each input's dtype instead of applying
  NumPy result-type promotion, and `copy = false` returns expanded views;
- `gradient` defaults to edge order 1 and accepts `{ edge_order = 2 }` as its
  fourth argument; second-order edges need at least three elements. Integer/bool
  input promotes to `float64`;
- `dot` follows NumPy's vector/matrix/batched shape rules but delegates the
  multiply to ATen, so mixed integer/floating operands follow ATen's matmul
  dtype checks rather than NumPy's promotion;
- `cross` supports 3-component vectors only (not NumPy's 2-component form),
  requires the same rank for both operands, and broadcasts batch axes through
  ATen;
- `linalg.vdot` flattens both operands; `linalg.multi_dot` chains 2-D matrices
  left-to-right or aligned matrix batches; `linalg.matrix_rank` uses the SVD and an optional absolute
  tolerance; `linalg.slogdet` returns Lua sign/log numbers; `linalg.kron`
  supports 1-D and 2-D operands and follows the right operand's dtype;
  `linalg.cholesky` requires positive-definite input, `eigh`/`eigvalsh` require
  symmetric matrices, `matrix_power` takes integer exponents, and `cond`
  supports p = 2, -2, 1, infinity, or `"fro"`; `linalg.lu` returns `P, L, U`,
  `linalg.lu_solve` solves from those factors, `linalg.tensorinv`/
  `tensorsolve` reshape tensor systems into matrix operations, `linalg.svdvals`
  returns a 1-D vector for a matrix and a `batch .. min` tensor for batches,
  and `linalg.vector_norm` always flattens selected axes. `solve`, `qr`,
  `cond`, `matrix_rank`, and `lu_solve` accept leading batches; `slogdet`
  returns Lua numbers for a single matrix but sign/log tensors for batches.
  `matrix_norm` supports `keepdims` and axis pairs; `norm` accepts an axis
  table and uses matrix semantics for two axes;
- `trapezoid`/`trapz` default to the last axis, accept a 1-D coordinate vector
  or full-shape coordinates, and use ATen's arithmetic promotion (integer
  input becomes `float32`);
- `interp` requires a strictly increasing 1-D grid, returns `float64`, and
  takes `left`/`right`/`period` positionally; `period` must cover the grid
  span. `unwrap` takes `discont`/`axis`/`period` positionally and promotes
  integer input to `float64`;
- `average` accepts no weights, 1-D weights along one axis, or full-shape
  weights; weighted sums that are zero raise an error;
- `diff` prepend/append values must match the input rank and non-axis shape
  (or be numbers, which fill one slice); `ediff1d` always flattens;
- `broadcast_shapes(...)` returns a Lua shape table and does not allocate a
  tensor;
- `mgrid`/`ogrid` accept `{start, stop[, step]}` slice tables rather than
  Python's slice syntax; `ndindex` yields 1-based C-order coordinate tables and
  `ndenumerate` adds values; `block` assembles nested rows of 2-D tiles only;
- `tensordot` contracts an integer number of trailing/leading axes or explicit
  axis pairs; free axes retain their original order. `einsum` supports one or
  two operands with distinct letter labels and an explicit `->`; ellipses and
  repeated labels within an operand are not supported;
- `copy` clones its input and `ascontiguousarray` returns a contiguous layout
  (which may reuse already-contiguous storage);
- `binary_repr` is limited to widths up to 53 bits and `base_repr` supports
  bases 2..36; `copyto`/`putmask` mutate their destination and `putmask`
  requires broadcastable replacement values. `copyto` accepts optional
  `where` and `casting` arguments (default `unsafe` for compatibility), `place`
  cycles values over masked flat positions, and `fill_diagonal` supports N-D
  tensors, scalar values, and optional wrapping;
- `array`/`asarray` and the allocation helpers accept only `order = "C"`,
  `"A"`, or `"K"`; Fortran order is rejected. `eye`/`identity` validate order
  as well, and `linspace` returns a second step value when `retstep = true`.
  `array` clones tensors by default, `asarray` preserves them unless
  `copy`/`dtype` require otherwise.
- `typename`/`obj2sctype`/`sctype2char`/`common_type` cover only the facade's
  dtypes and supported type characters;
- `vectorize` broadcasts tensor/table/scalar arguments, applies a Lua callback
  per element, supports `excluded` arguments, and returns one or more tensors
  via an `otypes` table. `frompyfunc` requires fixed arity; `lexsort` accepts
  N-D keys with a shared shape and sorts along the last axis by default;
- `numlua.random` uses LuaJIT's global `math.random` state; `seed` affects the
  whole process, `rand`/`randn`/`uniform`/`normal` return `float64`, and
  `randint`/`binomial` return `int64` (`randint` uses an exclusive upper
  bound). `poisson` uses an exact loop for rates below 50 and a normal
  approximation above; `geometric` returns trial counts. `shuffle` supports
  1-D tensors only; `permutation` returns 1..n for an integer source;
- `array2string`/`array_str` produce a simple `[...]` representation without
  NumPy's line wrapping/alignment; `set_printoptions` updates process-wide
  defaults, `printoptions` scopes them, and `threshold`/`edgeitems` summarize
  flattened output (with 2-D row/column and recursive N-D summaries).
  `max_line_width` wraps flat and nested rows; `formatter` callbacks/tables customize values,
  `nanstr`/`infstr` rename non-finite values, and `floatmode` selects
  fixed/unique rendering.
  `format_float_positional`/`format_float_scientific` provide standalone float
  strings with `unique` and `pad_left`/`pad_right`. `fromregex` uses
  Lua patterns and extracts one capture (or the whole match) per value, or up
  to four same-dtype columns from a dtype table;
- `complex64`/`complex128` construction is available from real inputs, FFT
  helpers and `linalg.eig`/`eigvals` return complex tensors, and
  `real`/`imag`/`conj`/`angle`/`real_if_close`/`sign`/`nan_to_num`/`isreal`/
  `iscomplex`/`isclose`/`array2string`, complex rounding/sorting/NaN reductions,
  complex-preserving ATen-backed linalg helpers, complex
  `trapezoid`/`gradient`/`interp`/`convolve`/`correlate`/`median`/`nanmedian`/
  `quantile`/`nanquantile`/`percentile`/`nanpercentile`/`nancumsum`/
  `nancumprod`/`unique`/set helpers/`polyval`/`sort_complex`/`partition`/
  `searchsorted`/`cov`/`corrcoef`/`lexsort`/`bincount`/`polyfit`/`polyval`/
  `polyvalfromroots`/basis polynomial evaluators/roots/polynomial arithmetic/
  basis add-sub-trim-mulx/der-int/mul-div-pow/roots-fromroots/companion/
  conversions, and
  `mean`/`average`/`var`/`std` handle complex inputs; complex `.npy`/text I/O and
  complex literals in Lua tables are not supported. The `lib` namespace also exposes
  `tracemalloc_domain`, `add_docstring`/`add_newdoc`, `introspect`,
  complex-branch `scimath`/`emath` helpers, `polynomial.polyutils`, and
  power-basis `polyzero`/`polyone`/`polyx`/`polydomain` constants and
  `polyutils.as_series`/`format_float`; `vecdot`/`vdot` conjugate complex first
  operands and `linalg.sqrtm` is available for real matrices. `isfortran` is always false;
- `cov` defaults to sample covariance (`ddof = 1`) and supports 1-D/2-D inputs,
  `rowvar = false`, optional `y`, `fweights`, and `aweights`; `corrcoef` uses
  unit sample covariance and clips round-off to `[-1, 1]`;
- `polyval`/`polyfit` use descending-degree coefficients; `polyfit` returns
  `float64` and requires fewer degrees than data points. Its optional
  `rcond`/`full`/`w`/`cov` arguments follow NumPy's positional order. `poly`
  builds coefficients from roots; polynomial arithmetic/calculus also uses
  descending coefficients, returns `float64`, and trims exact leading zeros;
- `deg2rad`/`rad2deg` and `sinc` promote non-floating input to `float64`;
  `heaviside` treats NaN as the `x2` branch. `expm1`, `logaddexp`,
  `logaddexp2`, `cbrt`, `copysign`, `ldexp`, `tan`, `asin`/`arcsin`,
  `acos`/`arccos`, `atan`/`arctan`, `atan2`/`arctan2`, `sinh`, `cosh`,
  `exp2`, `log2`, `log10`, `asinh`, `acosh`, `atanh`, `modf`, and `frexp`
  keep floating input dtypes and promote non-floating input to `float32`;
  `ldexp` requires integer exponents; `frexp` returns an `int32` exponent.
  `fmin`/`fmax` preserve integer/bool dtypes, `signbit` returns `bool`,
  `divmod` uses floor semantics, and `gcd`/`lcm` are limited to
  `int8`/`uint8`/`int16`. `convolve`/`correlate` accept only 1-D operands;
  `nextafter`/`spacing` operate on Lua numbers and do not cover every
  subnormal/overflow boundary;
- `histogram` edges are `float64`; string bin estimators (`auto`, `fd`,
  `sturges`, `scott`, `rice`, `sqrt`) are supported, explicit edges must be
  strictly increasing, and `range` cannot be combined with explicit edges.
  `histogram2d` accepts integer/shared/per-axis bins (including string
  estimators) and normalizes density by in-range total weight. `histogramdd`
  accepts a `(N, D)` sample tensor or D 1-D column tensors, with shared or
  per-axis estimators;
- `packbits`/`unpackbits` flatten by default or accept a trailing `axis`,
  use `uint8` output, and default to most-significant-bit-first order;
- bitwise operations support `bool`, `int8`, `uint8`, `int16`, and `int32`
  (not `int64`), wrap results to the operand dtype width, and reject negative
  shift counts;
  `fromiter` requires a dtype and stops early at `nil`; `mask_indices` requires
  an `n x n` mask callback;
- `numlua.ravel_multi_index`/`numlua.unravel_index` use 1-based coordinates
  and flat indices, support `"C"`/`"F"` order, and return `int64` tensors;
  `ravel_multi_index` accepts `raise`/`wrap`/`clip` modes;
- elementwise ufuncs delegate dtype promotion to ATen, not NumPy's promotion
  rules or `numlua.promote_types`; integral input to transcendental functions
  becomes `float32`, and integer division becomes `float32`;
- ufuncs have no `out=`, `where=`, `dtype=`, or `casting=` options. Arithmetic
  ufuncs reject Lua boolean scalars (use a `bool` tensor); the logical ufuncs
  accept booleans, numbers, and tensors;
- fancy indexing is not exposed; use the returned luatorch tensors and `torch`
  for those operations;
- `sort` defaults to the last axis and accepts numlua `descending`/`stable`
  flags; stable sorts preserve original tie order and materialize per-slice
  indices; 0-D input is rejected, as in `argsort`;
- `unique` flattens by default or deduplicates slices with `{ axis = ... }`;
  `unique_values`/`unique_counts`/`unique_inverse`/`unique_all` wrap the same
  options, and `concat` is a thin alias for `concatenate`. `unique` supports
  `equal_nan` but no unsorted mode; first-occurrence/inverse indices are
  1-based. `sliding_window_view` materializes N-D windows; `broadcast` returns
  metadata plus an iterator and accepts tensors, tables, or numbers;
- `nonzero` and `argwhere` use 1-based C-order coordinates and reject 0-D
  input; use `flatnonzero` for flat indices or a 0-D scalar;
- `squeeze` delegates to luatorch; squeezing an axis whose size is not 1 leaves
  that axis unchanged rather than raising NumPy's error;
- `split` boundary tables are 1-based, and integer `split` requires an even
  division; `array_split` gives the remainder to the leading chunks. The
  `hsplit`/`vsplit`/`dsplit` helpers use 1-based column/row/depth axes.
- `fromfile`/`tofile` default to raw binary (`sep = ""`) and carry no shape or
  dtype metadata; a non-empty `sep` selects simple numeric text with an
  optional printf `format`, not the richer `loadtxt`/`savetxt` options. Text
  mode reads a caller-owned handle to EOF. `fromfile` defaults to `float64`;
  pass the matching dtype used by `tofile`. Use `.npy` for self-describing
  files;
- `.npy` reading supports v1.0, v2.0, and v3.0 headers; writing defaults to
  v1.0 and can emit v2.0/v3.0 with the `version` option. Files must be C order
  on little-endian hosts and use the dtypes above; `load` reads the complete
  file into memory before copying it into a tensor. Native-endian `=` descr
  values are accepted only as aliases for the little-endian `<` spellings.
  `save`/`load`, `savez`/`savez_compressed`/`loadz`, `fromfile`/`tofile`, and
  `loadtxt`/`savetxt` accept open Lua file handles and leave them open;
  `loadz` reads from the current position to EOF; `load` auto-detects ZIP
  magic for path inputs only, not for open handles;
- `.npz` writing is stored by default and deflate through `savez_compressed`;
  reading and writing support stored, deflate, and ZIP64 archives. Deflate
  needs a system zlib
  library loaded through FFI, while stored archives remain dependency-free.
  Deflate writing without zlib raises a clear error unless the stored fallback
  is requested. Both writers choose the member NPY header version with
  `{ version = 2 }`/`{ version = 3 }`; the default remains v1.0. Archives switch
  to ZIP64 when the classic entry-count, size, or offset fields overflow;
  member names remain limited to 65535 bytes.
- text I/O is intentionally simple: it does not store shape/dtype metadata or
  write quoted fields, or parse header metadata (`savetxt` header/footer lines
  are comments to `loadtxt`). Bool is supported with `True`/`False`/`0`/`1`
  spellings. `loadtxt`/`genfromtxt` can read quoted fields with
  a single-character `quotechar`, but quoted text is still parsed as a
  numeric/bool value.
  `loadtxt` `usecols` and `converters` use 1-based physical
  columns (NumPy uses 0-based keys), and one-row/one-column input is squeezed to
  1-D unless `ndmin = 2`.
  LF, CRLF, and CR line endings load, unknown option keys are rejected, and
  `int64` text output can round values beyond the exact double range (use
  `.npy` for those). All three text functions accept caller-owned file handles
  at their current position and leave them open;
- `genfromtxt` stays numeric/bool-only: it has no structured dtypes, string
  columns, masked output, `usemask`, `loose`, or a `skiprows` alias.
  `names` returns a Lua table of 1-D column tensors rather than a structured
  array and cannot be combined with `unpack`/`ndmin=2`. Missing/filling/
  converters use 1-based physical columns, default dtype is `float32`, a
  malformed non-missing field is an error unless `invalid_raise = false`, and
  `max_rows` cannot be combined with `skip_footer`;
- LuaRocks packaging is provided by `numlua-0.32.0-1.rockspec`; the native
  luatorch shim must still be built separately.

## License

BSD 3-Clause. See [LICENSE](LICENSE). `numlua` depends on luatorch, which links
against libtorch/PyTorch; neither dependency is redistributed here.
