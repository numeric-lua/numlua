# numlua API

`numlua` is a thin, NumPy-shaped facade over luatorch tensors. Array-producing
functions return luatorch `Tensor`s (`shape` and `dtype` return plain Lua
values, and `save`/`tofile`/`savetxt` return `true`), and the numerical work
is delegated to luatorch/ATen.

Load it with:

```lua
local numlua = require("numlua")
print(numlua.VERSION) -- "0.32.0"
```

## Conventions

- **Axes and indices are 1-based.** `axis=1` is the first axis. Negative axes
  count from the end (`-1` is the last axis), as in luatorch.
- `argmax` and `argmin` results are 1-based. With no axis, the result is a flat
  C-order index into the tensor.
- Reductions return tensors. `numlua.sum(a):item()` extracts a Lua number from
  the 0-D all-axis result.
- `max` and `min` return values only. Use `argmax`/`argmin` for indices.
- `dtype` accepts luatorch dtype names (`"float32"`, `"float64"`, `"int64"`,
  `"bool"`, ...) or luatorch dtype ids (`torch.float32`, ...).
- Options tables are the luatorch option tables; `dtype` is the commonly used
  key.

## Constructors and coercion

### `numlua.array(value[, opts])`

Converts a nested rectangular Lua table, number, or boolean to a luatorch
tensor. An existing tensor is cloned. Numeric tables infer `float32` because Lua
does not distinguish integers from floats; boolean tables infer `bool`.
`opts` accepts `dtype`, plus `ndmin`, `copy`, and `order` (`"C"`, `"A"`, or
`"K"`; Fortran order is rejected). `ndmin` prepends singleton dimensions.

```lua
numlua.array({ { 1, 2 }, { 3, 4 } })                    -- float32, 2x2
numlua.array({ { 1, 2 }, { 3, 4 } }, { dtype = "int64" })
```

### `numlua.asarray(value[, opts])`

Like `array`, but an existing tensor is preserved unless `copy`, `dtype`, or
`order` requires a conversion. `copy` defaults to `false`; `ndmin`/`order`
follow `array`.

### `numlua.fromiter(iterator, dtype[, count[, like]])`

Builds a 1-D tensor by calling a zero-argument Lua `iterator` until it returns
`nil` or `count` values have been collected. `dtype` is required. A short
iterator is accepted and simply returns fewer than `count` values. `like` is
accepted for NumPy compatibility and must be a table or `nil`.

### `numlua.zeros(...)`

`zeros(d1, d2, ...[, opts])` or `zeros(shape_table[, opts])`. Default dtype is
`float32`; `opts.order` accepts `"C"`, `"A"`, or `"K"`.

### `numlua.ones(...)`

Same signatures as `zeros`.

### `numlua.empty(...)`

Same signatures as `zeros`, but leaves the allocated storage uninitialized.

### `numlua.full(shape, fill_value[, opts])`

`shape` is a table or a single dimension. `fill_value` must be numeric or a
1-element complex tensor; complex fills produce `complex128` (or `complex64`
via `opts.dtype`). `full_like` follows the same complex fill handling and
promotes real prototypes when needed.

```lua
numlua.full({ 2, 3 }, 7, { dtype = "int64" })
numlua.full(4, 1.5)
```

### `numlua.eye(n[, m[, opts]])`

Builds an `n` by `m` matrix with ones on the `k`-th diagonal. `m` defaults to
`n`; `opts` accepts `dtype`, `k` (default `0`), and `order` (`C`/`A`/`K`).
Default dtype is `float32`. Complex dtypes (`complex64`/`complex128`) are
supported for `eye` and `identity`, including diagonal offsets.

### `numlua.identity(n[, opts])`

NumPy's square identity alias for `eye`. `n` must be a non-negative integer.

### `numlua.tri(N[, M[, k[, opts]]])`

Builds an `N` by `M` float array with ones on and below the `k`-th diagonal and
zeros above it, following `np.tri`. `M` defaults to `N`, `k` defaults to `0`,
and `opts` accepts `dtype`. Zero dimensions are allowed.

```lua
numlua.tri(3)
-- {{1, 0, 0}, {1, 1, 0}, {1, 1, 1}}
numlua.tri(2, 4, 1, { dtype = "int64" })
-- {{1, 1, 0, 0}, {1, 1, 1, 0}}
```

### `numlua.vander(x[, N[, increasing]])`

Builds the Vandermonde matrix from a 1-D tensor or Lua numeric table. `N`
defaults to `length(x)` and must be a non-negative integer; `increasing` is an
optional boolean. The result keeps the input dtype and is materialized.

```lua
numlua.vander(numlua.array({ 1, 2, 3 }), 4)
-- columns are x^3, x^2, x, 1
```

### `numlua.arange([start,] stop[, step][, opts])`

Stop-exclusive, like NumPy. Integer bounds infer `int64`; non-integer bounds
infer `float32`. Complex scalar tensors are accepted for `start`/`stop`/`step`;
the length uses the real part of `(stop - start) / step` and raises when that
ratio has a nonzero imaginary part (use `linspace` for arbitrary complex
ranges). Complex results default to `complex128` (or `opts.dtype`).

```lua
numlua.arange(5)          -- int64: 0, 1, 2, 3, 4
numlua.arange(2, 10, 2)   -- int64: 2, 4, 6, 8
numlua.arange(0, 1.5, 0.5)
```

### `numlua.linspace(start, stop[, num[, opts]])`

`num` defaults to 50. `opts.endpoint` (default `true`) includes both
endpoints; `opts.retstep = true` returns `values, step`. Default dtype is
`float32`. Complex endpoints may be 1-element complex tensors, producing a
`complex128` result (or `complex64` with `opts.dtype = "complex64"`) with
component-wise interpolation and a complex step tensor when `retstep` is set.
Passing an options table as the third argument is allowed.

```lua
numlua.linspace(0, 1, 5)
numlua.linspace(0, 1, { dtype = "float64" })
```

### `numlua.logspace(start, stop[, num[, base[, opts]]])`

Builds `num` values spaced evenly on a log scale, with `num = 50` and
`base = 10` by default. The result defaults to `float32`; `opts` accepts
`dtype` and `endpoint` (default `true`). Exponents are computed in `float64`
before the requested dtype cast. Complex scalar exponents (1-element complex
tensors) produce a `complex128` result (or `complex64` via `opts.dtype`) with
`base > 0` evaluated as a complex exponential. `num = 0` returns an empty 1-D
tensor.

```lua
numlua.logspace(0, 2, 3)                    -- {1, 10, 100}
numlua.logspace(0, 3, 4, 2)                 -- {1, 2, 4, 8}
numlua.logspace(0, 2, 3, 10, { endpoint = false })
```

### `numlua.geomspace(start, stop[, num[, opts]])`

Builds `num` values spaced evenly in log space, with `num = 50`. Both endpoints
must be finite and non-zero and must share a sign; negative endpoints produce a
negative geometric sequence, as in NumPy. `opts` accepts `dtype` and
`endpoint`. Complex scalar endpoints use principal complex log/exp and produce
`complex128` (or `complex64` via `opts.dtype`).

```lua
numlua.geomspace(1, 1000, 4)  -- {1, 10, 100, 1000}
numlua.geomspace(-1, -100, 3) -- {-1, -10, -100}
```

### `numlua.meshgrid(x1, x2, ...[, opts])`

Builds coordinate grids from 1-D tensors or Lua numeric tables and returns a
table with one tensor per input. With the default `indexing = "xy"` the first
two output axes are swapped; use `indexing = "ij"` to keep input order. The
optional trailing options table accepts:

| option | default | meaning |
| --- | --- | --- |
| `indexing` | `"xy"` | `"xy"` swaps the first two output axes; `"ij"` keeps input order |
| `sparse` | `false` | keep size-1 axes away from each input's own axis |
| `copy` | `true` | allocate independent storage; `false` returns expanded views |

Outputs are promoted to the common dtype of all inputs (via luatorch
promotion) before expansion. A single input returns a one-element table with
that input's shape. At least one 1-D input is required, and
`indexing`/`sparse`/`copy` must have their documented types.

```lua
local x, y = numlua.array({ 1, 2, 3 }), numlua.array({ 10, 20 })
local gx, gy = unpack(numlua.meshgrid(x, y, { indexing = "ij" }))
-- gx: 3x2, gy: 3x2
```

### `numlua.mgrid(...)`, `numlua.ogrid(...)`

Build coordinate grids from `{start, stop[, step]}` slice tables (one per
dimension). `mgrid` returns dense `float64` grids with every dimension's full
length; `ogrid` returns broadcastable views with size 1 on the other axes. A
single table containing all slices is also accepted.

### `numlua.ndindex(...)`

Returns a Lua iterator over 1-based C-order coordinates for the given shape
(either varargs or one dimension table). Each call returns a coordinate table,
or `nil` when exhausted. Non-negative integer dimensions are required.

### `numlua.ndenumerate(t)`

Accepts a tensor, table, or number and returns an iterator yielding
`coordinates, value` for each element in C order;
coordinates use 1-based indices. A 0-D input yields one empty coordinate table
and its scalar value.

### `numlua.zeros_like(t[, opts])`, `numlua.ones_like`, `numlua.empty_like`, `numlua.full_like`

The `*_like` constructors accept a tensor, table, or number and use `t` for
shape and dtype unless `opts` overrides them, matching NumPy's
`np.zeros_like` family. `opts.dtype` is a dtype name or
luatorch dtype id; `opts.shape` is a dimension or a shape table, where `{}`
requests a 0-D result and `0` requests a length-0 vector; `opts.order`
accepts `"C"`, `"A"`, or `"K"`.
`full_like(t, fill_value[, opts])`
requires a numeric fill value. `empty_like` leaves the new storage
uninitialized and allocates it in C order; the other three initialize every
element and do not alias the prototype. 0-D prototypes are supported.

```lua
local a = numlua.array({ { 1, 2 }, { 3, 4 } }, { dtype = "int64" })
numlua.zeros_like(a)                       -- int64 2x2 of zeros
numlua.ones_like(a, { dtype = "float64" }) -- float64 2x2 of ones
numlua.full_like(a, 7, { shape = { 4 } })  -- int64 {7, 7, 7, 7}
```

## Shape

### `numlua.shape(t)`

Returns a plain Lua array of dimensions: `{2, 3}`.

### `numlua.reshape(t, ...)`

Accepts a tensor, table, or number plus variadic dimensions or a shape table.
`-1` infers one dimension.
For a contiguous input this returns a view; a non-contiguous reshape may
materialize a copy, following luatorch/ATen.

```lua
numlua.reshape(t, 2, 3)
numlua.reshape(t, { 3, 2 })
numlua.reshape(t, 2, -1)
```

### `numlua.transpose(t[, axes])`

Accepts a tensor, table, or number. With no `axes`, reverses all dimensions
(NumPy's default). With `axes`, applies a 1-based permutation. This is a view: the result shares storage with the input.

```lua
numlua.transpose(t)              -- reverse axes
numlua.transpose(t, { 2, 1 })    -- 2-D transpose
numlua.transpose(t, { 2, 3, 1 }) -- 3-D permutation
```

Zero- and one-dimensional inputs are returned unchanged when `axes` is omitted.

### `numlua.ravel(t)`

Accepts a tensor, table, or number and returns a C-order contiguous 1-D result
with `numel(t)` elements. It is a view
when the input is already C-contiguous and a materialized copy otherwise.

### `numlua.copy(t)`

Accepts a tensor, table, or number and returns an independent clone.

### `numlua.ascontiguousarray(t)`

Accepts a tensor, table, or number and returns a C-contiguous tensor,
reusing already-contiguous storage or materializing a contiguous copy
otherwise.

### `numlua.squeeze(t[, axis])`

Accepts a tensor, table, or number. With no `axis`, removes all size-1
dimensions. `axis` may be a number or table of 1-based axes; every selected
axis must have size 1, duplicate/out-of-range axes are rejected with a
`numlua.squeeze:` error, and negative axes count from the end.

### `numlua.unsqueeze(t, axis)`

Inserts size-1 dimensions at one or more 1-based axes (`axis` may be a number
or table). Negative axes are accepted; duplicate/out-of-range axes are
rejected with a `numlua.unsqueeze:` error.

### `numlua.swapaxes(t, axis1, axis2)`

Accepts a tensor, table, or number and interchanges two axes. Axes are 1-based
and negative axes count from the end. This is a view; the result shares storage with the input.

```lua
numlua.swapaxes(t, 1, 3)   -- first and last axes
numlua.swapaxes(t, -1, -3) -- the same interchange
```

### `numlua.moveaxis(t, source, destination)`

Accepts a tensor, table, or number and moves one or more axes to new
positions, leaving the order of all other axes unchanged. `source` and `destination` may each be an axis or a table of axes.
Negative axes and negative destination positions count from the end. This is a
view: the result shares storage with the input.

```lua
numlua.moveaxis(t, 1, 3)        -- move axis 1 to position 3
numlua.moveaxis(t, -1, 1)       -- move the last axis to the front
numlua.moveaxis(t, { 1, 2 }, { 3, 1 })
```

### `numlua.atleast_nd(t, ndim[, copy])`

Promotes an array-like input to at least `ndim` dimensions by prepending size-1
axes. `copy = true` returns an independent tensor.

### `numlua.atleast_1d(...)`, `atleast_2d`, `atleast_3d`

Accept one or more tensors, tables, or numbers and return one result per input.
These helpers only add size-1 dimensions, so they are views:

| Input rank | `atleast_1d` | `atleast_2d` | `atleast_3d` |
| --- | --- | --- | --- |
| 0-D | `{1}` | `{1, 1}` | `{1, 1, 1}` |
| 1-D, length `N` | unchanged | `{1, N}` | `{1, N, 1}` |
| 2-D, `M x N` | unchanged | unchanged | `{M, N, 1}` |
| 3-D or higher | unchanged | unchanged | unchanged |

```lua
local a, b = numlua.atleast_2d(scalar, vector)
```

### `numlua.resize(t, shape)`

Accepts a tensor, table, or number plus a shape table or variadic dimensions,
and returns a new tensor with that shape. Existing elements are kept in C order, any new space is zero-filled, and
surplus elements are dropped. This follows `ndarray.resize`'s zero-fill and
truncation rule; unlike `np.resize`, data is not tiled. The result has
independent storage and the input is not modified. Zero-size dimensions are
allowed.

```lua
numlua.resize(numlua.array({ 1, 2, 3 }), { 2, 3 })
-- { { 1, 2, 3 }, { 0, 0, 0 } }
numlua.resize(t, 4) -- a 1-D result with four elements
```

### `numlua.diag(v[, k])`

Accepts a tensor, table, or number. With a 1-D input, constructs a square
matrix with `v` on the `k`-th diagonal
and zeros elsewhere. `k = 0` is the main diagonal, positive values are above
it, and negative values are below it. The result keeps the input dtype and has
shape `{ n + abs(k), n + abs(k) }`.

With a 2-D input, extracts the `k`-th diagonal as a 1-D tensor; other ranks are
rejected. `bool` input is supported on both paths. The result owns independent
storage.

```lua
numlua.diag(numlua.array({ 1, 2, 3 }))
-- {{1, 0, 0}, {0, 2, 0}, {0, 0, 3}}
numlua.diag(numlua.array({ { 1, 2 }, { 3, 4 } }), -1)
-- {3}
```

### `numlua.diagflat(t[, k])`

Accepts a tensor, table, or number, flattens any-rank input in C order, and
constructs the diagonal matrix, matching `np.diagflat`. A scalar produces a `1 x 1` matrix.

```lua
numlua.diagflat(numlua.array({ { 1, 2 }, { 3, 4 } }))
-- a 4 x 4 matrix with 1, 2, 3, 4 on the main diagonal
```

### `numlua.diagonal(t[, offset[, axis1[, axis2]]])`

Extracts the `offset`-th diagonal from the plane spanned by `axis1` and
`axis2`, appending the diagonal as the last dimension after any batch
dimensions. Axes are 1-based, default to `1` and `2`, may be negative, and must
be different; the input must be at least 2-D. The offset follows `diag`:
positive is above the main diagonal and negative is below it. Non-empty numeric
diagonals alias the input, matching NumPy's view (NumPy marks the view
read-only; luatorch does not). `bool` input is supported by casting through
`uint8`, so bool diagonals are materialized. An out-of-range offset returns an
empty last dimension.

```lua
local cube = numlua.arange(24):reshape(2, 3, 4)
numlua.diagonal(cube, 0, 1, 3) -- shape {3, 2}: {{0, 13}, {4, 17}, {8, 21}}
```

### `numlua.trace(t[, offset[, axis1[, axis2]]])`

Sums the diagonal selected by `diagonal` and returns a tensor. A 2-D input
produces a 0-D tensor; higher-rank input keeps the batch dimensions, so the
above 3-D example returns shape `{3}`. The dtype follows the delegated sum, so
`bool` and narrow integer diagonals use luatorch/ATen's reduction dtype rather
than NumPy's default integer promotion.

```lua
numlua.trace(numlua.array({ { 1, 2 }, { 3, 4 } })) -- 0-D tensor containing 5
```

### `numlua.tril(t[, k])`, `numlua.triu(t[, k])`

Return a copy with the elements above (`tril`) or below (`triu`) the `k`-th
diagonal zeroed. For N-D input the operation applies to the last two
dimensions, and the result has the input shape and dtype. `k = 0` includes the
main diagonal, positive values select a diagonal above it, and negative values
select one below it.

```lua
local m = numlua.array({ { 1, 2 }, { 3, 4 } })
numlua.tril(m)      -- {{1, 0}, {3, 4}}
numlua.triu(m)      -- {{1, 2}, {0, 4}}
numlua.tril(m, 1)   -- {{1, 2}, {3, 4}} (nothing below the superdiagonal is zeroed)
```

## Combining

### `numlua.concatenate(tensors[, axis])`

Concatenates a non-empty table of tensors or numeric tables along `axis`
(default `1`), promoting operand dtypes with `numlua.result_type`.

### `numlua.stack(tensors[, axis])`

Stacks a non-empty table of same-shaped tensors or numeric tables along a new
`axis` (default `1`), promoting operand dtypes with `numlua.result_type`.

### `numlua.vstack`, `numlua.hstack`, `numlua.dstack`, `numlua.column_stack`, `numlua.row_stack`

NumPy-style stacking wrappers over `concatenate` that accept tensors or
numeric tables as list elements. `numlua.vstack` promotes to at least
2-D and concatenates on axis 1; `numlua.hstack` concatenates 1-D inputs on
axis 1 and rank >= 2 inputs on axis 2; `numlua.dstack` promotes to at least 3-D
and concatenates on axis 3; `numlua.column_stack` turns 1-D inputs into columns
and concatenates on axis 2. `numlua.row_stack` is an alias of `numlua.vstack`.
Mixed operand dtypes are promoted through the underlying `concatenate` call.

### `numlua.block(rows)`

Accepts numeric table inputs.

Assembles nested blocks of N-D tensors or numeric tables (rank >= 2). Nesting
depth selects trailing axes: a flat table concatenates on the last axis, and
each additional nesting level concatenates one axis earlier. All leaves must
have the same rank and matching shapes outside the concatenated axis; 2-D row
width mismatches report `every row must have the same total width`.

### `numlua.bmat(obj)`, `numlua.asmatrix(data[, dtype])`, `numlua.mat`

`bmat` assembles nested block tables or numeric/tensor blocks using `block`
semantics after coercing leaves with `atleast_2d`; a numeric matrix table is
accepted directly. `asmatrix`/`mat` coerce array-like input to a 2-D tensor
(0-D becomes `(1, 1)`, 1-D becomes a row `(1, N)`) and reject input above 2-D.
`dtype` may be a dtype name/id or options table.

### `numlua.append(t, values[, axis])`

Accepts a tensor, table, or number as the input and returns a new tensor with
`values` appended. With no axis both operands are flattened first; with an axis
values are concatenated along that axis. Input and values dtypes are promoted
with `numlua.result_type` (integer/boolean-only Lua tables infer `int64`/`bool`,
other numeric tables promote from their tensor dtype).

### `numlua.split(t, sections[, axis])`
### `numlua.array_split(t, sections[, axis])`

Split a tensor, table, or number along `axis` (default `1`) and return the
resulting table of tensors. An integer `sections` divides the axis: `split` requires an even
division and raises a `numlua.split:` error otherwise, while `array_split`
distributes the remainder over the leading chunks, exactly like NumPy.

A table of `sections` contains split boundaries. Boundaries are **1-based**:
with `axis = 1`, `{ 2, 4 }` returns elements `1..1`, `2..3`, and `4..end`.
Negative boundaries count from the end (`-1` splits before the last element),
and out-of-range or non-monotonic boundaries are clamped or produce empty
chunks instead of errors, following NumPy. An empty boundary table returns the
whole input as one chunk. The chunks are views into the original tensor.

```lua
local v = numlua.array({ 1, 2, 3, 4, 5 })
local a, b, c = table.unpack(numlua.split(v, { 2, 4 }))
-- a = {1}, b = {2, 3}, c = {4, 5}
local first, second, third = table.unpack(numlua.array_split(v, 3))
-- shapes 2, 2, 1
```

### `numlua.hsplit(t, sections)`, `vsplit`, `dsplit`

Convenience splitters with NumPy's axis choices translated to 1-based axes:

| function | input rank | axis |
| --- | --- | --- |
| `hsplit` | 1-D | `1` |
| `hsplit` | 2-D or higher | `2` (columns) |
| `vsplit` | 2-D or higher | `1` (rows) |
| `dsplit` | 3-D or higher | `3` (depth) |

`vsplit` and `dsplit` reject input below their required rank with a
`numlua.vsplit:`/`numlua.dsplit:` error. All three use `split`'s even-division
rule for an integer section count and its boundary-table rule otherwise.

## Reductions

### `numlua.sum(t[, axis[, keepdims]])`

`sum` reduces over `axis`, which may be `nil`, a number, or a non-empty table of
unique 1-based/negative axes; table reductions preserve or squeeze all selected
axes according to `keepdims`.

`sum`, `mean`, `prod`, `max`, `min`, `var`, `std`, `ptp`, `argmax`, `argmin`,
and their `nan*` counterparts (including `nanvar`/`nanstd`/`nancumsum`/
`nancumprod`/`nanmedian`/`nanquantile`/`nanpercentile`) plus `iqr`/`cov`/
`corrcoef` plus `median`/`quantile`/`percentile`/`any`/`all` accept a tensor,
table, or number. `nonzero`/`argwhere`/`flatnonzero`/`count_nonzero` and
`searchsorted`, `bincount`, `histogram`, `histogram2d`, `partition`, and
`argpartition` accept tables as input. `unique` and its `unique_*` variants
also accept tables. All-axis reductions return a 0-D tensor.

### `numlua.mean(t[, axis[, keepdims]])`

All-axis reductions return a 0-D tensor. With `axis`, the reduced axis is
removed unless `keepdims` is true. `keepdims` must be a boolean when provided.

`mean` returns `float32` for `float32` input and `float64` for `float64` input;
complex input preserves `complex64`/`complex128`. Because ATen refuses to infer
a dtype for integer/bool `mean`, numlua promotes non-floating real input to
`float64` first. `axis` may also be a non-empty table of unique axes; the
reduction divides the summed axes by the product of their sizes.

### `numlua.average(t[, axis[, weights[, returned[, keepdims]]]])`

Accepts a tensor, table, or number. Weighted mean along a 1-based axis,
following `np.average`. Without weights it matches `mean`. Weights may be 1-D
and match the selected axis, or have the input's full shape; when `axis` is
omitted or is a non-empty table of unique axes, weights must match the full
input shape. A zero sum of weights raises a `numlua.average:` error. With
`returned = true`, the call also returns the sum-of-weights tensor. When
`keepdims` is true, reduced axes are retained with size 1 for all axis modes
including table axes and weighted averages. Complex inputs preserve their
complex dtype through unweighted and real-weight averages.

### `numlua.cov(m[, y[, rowvar[, ddof[, fweights[, aweights]]]]])`, `numlua.corrcoef`

`cov` returns the sample covariance matrix with `ddof = 1` by default,
following `np.cov`. Inputs may be 1-D or 2-D; `rowvar` defaults to `true`
(rows are variables), and `rowvar = false` treats columns as variables.
Optional `y` observations are stacked as additional variables. `fweights`
must be non-negative integer frequencies and `aweights` non-negative analytic
weights, both matching the observation count. A one-variable input returns a
0-D tensor, and integer input promotes to `float64`.

Complex inputs use Hermitian products (`centered @ centered^H`) and preserve
complex covariance/correlation dtypes; weighted covariance casts weights to the
complex dtype for multiplication. `corrcoef(m[, y[, rowvar]])` normalizes `cov`
by the per-variable standard deviations and clips round-off to `[-1, 1]`
(clamping real and imaginary components independently for complex results).

### `numlua.prod(t[, axis[, keepdims]])`

Multiplies elements over the selected axis, with the same `axis`/`keepdims`
rules as `sum` (including non-empty axis tables). An empty reduction returns
the multiplicative identity `1`. The dtype follows ATen's product reduction;
bool input produces `int64`.

### `numlua.var(t[, axis[, keepdims[, ddof]]])`, `numlua.std`

Return the variance or standard deviation as a tensor, including a 0-D tensor
for an all-axis reduction. `ddof` defaults to `0` (population variance), unlike
luatorch's unbiased default; any finite number is accepted, and denominators
`N - ddof` are computed from the reduced axis or the product of selected table
axes. `axis` may be `nil`, a number, or a non-empty table of unique axes.
Integer and bool input promotes to `float64`, while floating input keeps its
dtype. Complex input (`complex64`/`complex128`) computes the mean squared
magnitude of deviations and returns the corresponding real dtype. `keepdims`
follows the other reductions. `std` is the square root of `var`.

### `numlua.nansum`, `numlua.nanprod`, `numlua.nanmean`, `numlua.nanmin`, `numlua.nanmax`, `numlua.nanvar`, `numlua.nanstd`

NaN-aware counterparts of `sum`, `prod`, `mean`, `min`, `max`, `var`, and
`std`. They accept the same `axis`/`keepdims` arguments; the variance pair also
accepts `ddof`, and all of `nansum`/`nanprod`/`nanmean`/`nanmin`/`nanmax`/
`nanvar`/`nanstd` accept a non-empty table of unique axes. `nansum` treats NaN as zero and `nanprod` treats NaN as one, so
an all-NaN product reduces to `1`; the other reductions ignore NaN values and
return NaN when a slice has no valid values. Integer input follows
the ordinary reduction aliases (no promotion for `nansum`/`nanprod`/`nanmin`/
`nanmax`, `float64` for `nanmean`/`nanvar`/`nanstd`); floating input keeps its
dtype. Complex inputs treat any NaN component as missing: `nansum`/`nanprod`/
`nanmean`/`nanmin`/`nanmax` preserve the complex dtype (`nanmin`/`nanmax` use
lexicographic ordering and return a complex NaN for all-missing slices), while
`nanvar`/`nanstd` return real squared-magnitude deviations (`float32`/`float64`
matching complex precision).

### `numlua.nanmedian(t[, axis[, keepdims]])`

NaN-aware median. Ignores NaNs in each slice, returns NaN for an all-NaN slice,
and follows the ordinary `median`/reduction shape rules. With an axis the
reduced dimension is removed unless `keepdims` is true; integer input follows
`median`'s dtype behavior, while floating input keeps its dtype. Complex inputs
treat entries with any NaN component as missing, return complex NaN for
all-missing slices, and average middle pairs in lexicographic order.

### `numlua.nanquantile(t, q[, axis[, keepdims[, method]]])`, `numlua.nanpercentile`

NaN-aware quantiles. `q` is a number in `[0, 1]` or a non-empty table; NaN
values are removed per slice and an all-NaN slice yields NaN. A scalar q with
no axis returns a 0-D tensor; with an axis the reduced dimension follows the
usual `keepdims` rules, and `axis` may be a non-empty table of unique axes
(selected dimensions are combined by transpose/flatten). A q table stacks
results along the first result axis. Complex inputs treat any NaN component
as missing, sort lexicographically, and interpolate component-wise.
`method` is `"linear"` (default), `"lower"`, `"higher"`, `"midpoint"`,
`"nearest"`, `"interpolated_inverted_cdf"`, `"hazen"`, `"weibull"`,
`"median_unbiased"`, `"normal_unbiased"`, `"inverted_cdf"`,
`"averaged_inverted_cdf"`, or `"closest_observation"`. `nanpercentile`
accepts `0..100` and the same trailing method.

### `numlua.nan_to_num(t[, nan[, posinf[, neginf]]])`

Accepts a tensor, table, or number and replaces NaN and infinities with finite
values. With no replacement arguments,
ATen uses the dtype's maximum finite value for positive and negative infinity
and `0` for NaN. Replacement values must be numbers or nil; integer and bool
input is returned unchanged. Complex tensors are cleaned component-wise on
their real and imaginary parts and recombined into a complex tensor.

```lua
numlua.nan_to_num(numlua.array({ 0 / 0, math.huge }), 7, 8, 9)
-- {7, 8}
```

### `numlua.nancumsum(t[, axis])`, `numlua.nancumprod`

NaN-aware cumulative reductions. NaN is treated as zero for `nancumsum` and as
one for `nancumprod`; an omitted axis flattens the input, while a 1-based axis
accumulates along that dimension. Integer input follows the ordinary cumulative
reduction and floating input keeps its dtype. Complex inputs treat entries with
any NaN component as missing (zero/one complex fill) and preserve the complex
dtype.

### `numlua.max(t[, axis[, keepdims]])`

### `numlua.min(t[, axis[, keepdims]])`

Return values only. With `axis`, luatorch also computes indices, but `numlua`
discards them. Complex inputs use lexicographic real-then-imaginary ordering.
`axis` may be `nil`, a number, or a non-empty table of unique 1-based/negative
axes; table reductions preserve or squeeze all selected axes
according to `keepdims`.

### `numlua.minmax(t[, axis[, keepdims]])`

Returns the minimum and maximum as two tensors. `axis` may be `nil`, a number,
or a non-empty table of unique 1-based/negative axes; table reductions keep or
squeeze all selected axes according to `keepdims`.

### `numlua.ptp(t[, axis[, keepdims]])`

Returns the peak-to-peak range `max - min` over the selected axis (or
non-empty table of unique axes), using the same `axis`/`keepdims` rules as
`max`/`min`. The dtype follows the subtraction,
so it matches the input for numeric dtypes; bool input is cast to `int64`.
NaN values propagate through the extrema.

### `numlua.trapezoid(t[, x[, dx[, axis]]])`, `numlua.trapz`

Accepts a tensor, table, or number. Integrates `t` along `axis` with the
trapezoidal rule, following
`np.trapezoid` (and its historical `np.trapz` spelling). The axis defaults to
the last one and is 1-based. With `x` omitted, `dx` is the uniform spacing
(default `1`). With `x`, the coordinate array may be 1-D and match the selected
axis (it is expanded across the other dimensions) or have the input's full
shape. Empty and single-point intervals return zero. Integer/bool input
promotes to `float64`, floating and complex input keep their dtype, and
coordinate arrays are promoted with `numlua.result_type` against the values
dtype.

```lua
numlua.trapezoid(numlua.array({ 1, 2, 3 }))          -- 4
numlua.trapezoid(numlua.array({ 1, 2, 3 }), nil, 2)  -- 8
numlua.trapezoid(numlua.array({ 1, 2, 3 }), { 0, 1, 3 }) -- 6.5
```

### `numlua.convolve(a, v[, mode])`, `numlua.correlate(a, v[, mode])`

Compute 1-D discrete convolution/correlation with `mode = "full"` (default),
`"same"`, or `"valid"`. Results use the promoted numeric dtype; complex
operands return complex results and `correlate` conjugates its second operand
like NumPy. Boolean operands and empty/non-1-D inputs are rejected.

### `numlua.i0(t)`

Evaluates the modified Bessel function of order zero using its power series.

### `numlua.nextafter(x, y)`, `numlua.spacing(x)`

Return the next representable Lua double toward `y`, or the distance to the
adjacent double in the direction of infinity. Number-only calls return Lua
numbers; `float64` tensor/table inputs are broadcast elementwise and return a
`float64` tensor.

### `numlua.interp(x, xp, fp[, left[, right[, period]]])`

Linear interpolation of the 1-D strictly increasing grid `xp`/`fp` at `x`.
`x` may be a number, tensor, or table and keeps its shape; the result is
`float64`, or preserves a complex `fp` dtype (`complex64`/`complex128`).
Values outside the grid use `left`/`right`, defaulting to `fp[1]`/`fp[-1]`
(complex endpoints are supported; numeric boundary scalars are treated as
real). A positive `period` wraps coordinates cyclically and must cover the
grid span. NaN coordinates produce NaN.

```lua
numlua.interp(2, numlua.array({ 1, 3, 5 }), numlua.array({ 10, 30, 50 }))
-- 20 (0-D float64 tensor)
```

### `numlua.unwrap(t[, discont[, axis[, period]]])`

Accepts a tensor, table, or number. Removes phase jumps larger than `discont`
along a 1-based axis by adding
multiples of `period`, following `np.unwrap`. `axis` defaults to the last
dimension, `period` defaults to `2*pi`, and `discont` defaults to
`period/2`. Integer input is promoted to `float64`; the result owns independent
storage. `period` must be positive and finite, and `discont` must be finite
and non-negative.

```lua
numlua.unwrap(numlua.array({ 0, 3.5, 7 })) -- {0, -2.7832, -5.5664}
```

### `numlua.polyval(coefficients, x)`

Evaluates a polynomial with descending-degree coefficients using Horner's
rule. `coefficients` is a 1-D tensor, table, or `poly1d` object; `x` may be a
number, tensor, table, or `poly1d`. When `x` is a `poly1d`, `polyval` returns
the composed `poly1d` object (NumPy-style polynomial composition). Two `float32` operands produce `float32`; other real combinations produce `float64`, while complex coefficients or points promote to `complex64`/`complex128` and preserve Horner evaluation over complex arithmetic.

### `numlua.polyfit(x, y, degree[, rcond[, full[, w[, cov]]]])`

Least-squares polynomial fit of 1-D `x` and 1-D or 2-D `y`, returning
descending-degree `float64` coefficients for real `y` or `complex128`
coefficients for complex `y` (a vector for 1-D `y`, or an `(degree+1, columns)`
matrix for 2-D `y`). `degree` must be a non-negative
integer smaller than the number of points. The optional arguments follow
NumPy's order: `rcond` controls the SVD cutoff, `full` also returns
`residuals, rank, singular_values, rcond` (and takes precedence over `cov`),
`w` supplies observation weights, and `cov` accepts `true`, `false`, or
`"unscaled"` and returns the coefficient covariance matrix (for 2-D `y`,
shape `(degree+1, degree+1, columns)`).

### `numlua.roots(coefficients)`

Returns the roots of a descending-coefficient polynomial (tensor, table, or
`poly1d`). Real-coefficient polynomials with non-real roots return a complex
tensor (`complex128`); complex coefficients are accepted as well, and purely
real roots stay `float64`.

### `numlua.poly(roots)`

Builds descending-degree `float64` coefficients for the monic polynomial with
the given 1-D real roots, or `complex128` coefficients when roots are complex.
An empty root sequence returns `{1}` (complex `{1}` for an empty complex
tensor).

### `numlua.polyadd(left, right)`, `numlua.polysub`, `numlua.polymul`, `numlua.polydiv`

Descending-coefficient polynomial arithmetic. `numlua.polyadd`/`numlua.polysub` align the
leading degrees, `numlua.polymul` convolves coefficients, and `numlua.polydiv`
returns quotient and remainder. Inputs are 1-D tensors, tables, or `poly1d`
objects; real results are `float64`, complex inputs return `complex128`, and
results trim exact leading zeros. A zero divisor raises an error.

### `numlua.polyder(coefficients[, order])`, `numlua.polyint(coefficients[, constant])`

Differentiate or integrate descending-degree coefficients (tensors, tables,
or `poly1d` objects). `order` is a non-negative integer (default `1`);
`constant` is the integration constant (default `0`). Results are `float64`
for real inputs or `complex128` for complex coefficients, with exact leading
zeros trimmed.

### `numlua.poly1d(coefficients[, r[, variable]])`

Legacy callable polynomial object using descending-degree coefficients:
real input is converted to `float64`, while complex input preserves
`complex64`/`complex128` through construction, evaluation, arithmetic, powers,
calculus, string formatting, equality, and roots. With `r = true`, the first
argument is treated as roots and the coefficients are built with
`numlua.poly`. Leading zeros are trimmed; an all-zero input becomes `{0}` of
the matching real/complex dtype. Fields/aliases include `c`, `coef`, `coeffs`,
`coefficients`, `order`/`o`, `variable`, and lazy `roots`. Indexing with
`p[k]` returns the coefficient of `x^k` (0 outside `0..order`), and calling
`p(x)` evaluates through `numlua.polyval` (tensor result). Operators `+`, `-`,
`*`, unary `-`, scalar `/`, polynomial `/` (quotient only in the operator; use
`p:divmod(q)` for quotient/remainder), and `^` are supported, including scalar
left operands (`2 + p`, `2 - p`, `2 * p`, and coefficient-wise `2 / p`).
Coefficient assignment `p[k] = value` updates existing degrees and extends with
leading zeros when `k > order`; negative powers raise an error. Assigning a
complex pair table `{real, imag}` preserves/promotes complex dtype, and
scalar-left division supports complex coefficient-wise division.
Methods `deriv([order])` and `integ([order[, constant]])` return new `poly1d`
objects.
Lua 5.1/LuaJIT tables do not honor a `__len` metamethod here, so use
`p.order` rather than `#p`. Complex coefficients and complex roots are
supported. As with NumPy's `__array__`, `poly1d` objects are accepted as
array-like inputs by `array`/`asarray`, core shape/reduction helpers,
manipulation helpers (including `concatenate`/`stack`/`broadcast_arrays`/
`meshgrid`), `linalg` array-input helpers, comparison helpers
(`isclose`/`allclose`/`array_equal`/`array_equiv`), elementwise ufuncs, and
the npy/npz writers (`save`/`tofile`/`savez`/`savez_compressed`), and
`savetxt`, using their coefficient tensor.

### Polynomial classes (`numlua.polynomial.Polynomial`, `Chebyshev`, `Legendre`, `Hermite`, `HermiteE`, `Laguerre`)

Callable class tables mirroring NumPy's polynomial classes over the existing
basis helper modules. Each constructor takes `(coef[, domain[, window[,
symbol]]])`; coefficients are ascending 1-D tensors/tables/numbers and preserve
complex dtypes (`complex64`/`complex128`) or promote real inputs to `float64`.
Defaults: `Polynomial`/`Chebyshev`/`Legendre`/`Hermite`/`HermiteE` use domain
and window `{-1, 1}`, while `Laguerre` uses `{0, 1}`; `symbol` defaults to
`"x"`. Non-identical domain/window pairs map evaluation points from `domain` to
`window` before evaluating the basis.

Instances expose `coef`, `domain`, `window`, and `symbol`, are callable (`p(x)`)
and provide `:val(x)`, `:degree()`, `:trim([tol])`, `:deriv([m[, scl]])`,
`:integ([m[, k[, lbnd[, scl]]]])`, `:roots()`, `:companion()`, `:copy()`,
`:cutdeg(deg)`, `:truncate(deg)`, `:linspace([n[, domain]])`,
`:mapparms()`, `:has_samecoef(other)`, `:has_samedomain(other)`,
`:has_samewindow(other)`, `:has_sametype(other)`,
`:convert([domain[, window[, kind]]])` (also accepting NumPy's
`domain, kind, window` order), and `:divmod(other)`, plus the `basis_name`
field. Arithmetic metamethods support `+`, `-`, unary `-`, `*`, `/`,
`^` (non-negative integer power), and `==` for matching class instances and
Lua-number/scalar-complex coefficients. Class factories are `Class.basis(deg[,
domain[, window[, symbol]]])`, `Class.identity([domain[, window[, symbol]]])`,
`Class.fromroots(roots[, domain[, window[, symbol]]])` (mapping roots from
domain/window and deriving a covering domain when omitted),
`Class.cast(series[, domain[, window]])`, and
`Class.fit(x, y, deg[, options])` (options may include `domain`, `window`,
`symbol`, and the basis fit options such as `w`/`rcond`/`full`). `identity`
satisfies `p(x) == x` for custom domain/window pairs.
`convert(domain, window, kind)` preserves the represented function across
target class/domain/window changes by affine remapping through the power basis
and defaults omitted domain/window to the target class defaults.
`deriv`/`integ` apply the domain→window map scale (with `lbnd` mapped for
integration), and `roots` maps roots from window back to domain.
`Class.fit` maps sample `x` from its fitting domain to the class window, derives
the default domain from `x` (expanding a degenerate interval by ±1), and
supports `domain = {}` to request the class default domain.
`Chebyshev.interpolate(func, deg[, domain[, args]])` builds a Chebyshev instance
from callback samples, mapping the default window to an optional domain.

```lua
local p = numlua.polynomial.Polynomial({ 1, 2, 3 })
p(2)                       -- 17
(p * p)(2)                 -- 289
p:deriv()(2)               -- 14
numlua.polynomial.Chebyshev.basis(2)(0.5) -- -0.5
```

### `numlua.polynomial.chebyshev.chebval(x, c[, tensor])`, `chebval2d`, `chebval3d`, `chebvalnd`, `chebgrid2d`, `chebgrid3d`, `chebfit`, `chebadd`, `chebsub`, `chebmul`, `chebmulx`, `chebline`, `chebder`, `chebint`, `chebdiv`, `chebpow`, `chebvander`, `chebvander2d`, `chebvander3d`, `chebtrim`, `chebroots`, `chebweight`, `chebgauss`, `chebinterpolate`, `chebpts1`, `chebpts2`, `chebcompanion`, `cheb2poly`, `poly2cheb`, `chebfromroots`

Ascending-degree Chebyshev series helpers (`c` is a 1-D tensor or table and
results are `float64`). `chebval` evaluates with Clenshaw's algorithm, accepts scalar/table/tensor
points, and supports multidimensional coefficient arrays with `tensor = true`
(default) or `tensor = false`; complex coefficients/points are accepted by
Chebyshev, Legendre, Hermite, HermiteE, and Laguerre `*val` evaluators,
`*add`/`*sub`/`*trim`/`*mulx`, `*der`/`*int`, `*mul`/`*div`/`*pow`,
`*fromroots`/`*roots`/`*companion`, and basis-to-power/power-to-basis
conversions, and promote to `complex128`; `chebvalnd` evaluates generic N-D series from a
table of point arrays. `chebadd`/`chebsub` align coefficient lists, `chebmul`
applies `T_m*T_n = (T_{m+n} + T_|m-n|)/2`, and `chebder` differentiates `m`
times (optional `scl` scales the result). `chebint`
integrates `m` times with optional per-step constants `k`, lower bound `lbnd`,
and scale `scl`; `chebdiv` returns quotient and remainder; `chebpow` raises a series to a non-negative integer power with optional
`maxpower` limit (default 16); `chebvander(x, deg)` returns the
Chebyshev Vandermonde matrix; `chebtrim(c[, tol])` drops trailing coefficients within tolerance.
`chebval2d`/`chebval3d` evaluate pairwise multidimensional series with
broadcast point arrays (lower-rank coefficient arrays are padded with trailing
singleton dimensions), `chebgrid2d`/`chebgrid3d` evaluate tensor-product grids
from 1-D axes, and `chebfit(x, y, deg[, options])` returns the Chebyshev
least-squares coefficients (`options.w` weights, `options.rcond`, and
`options.full` are supported; `full=true` returns coefficients plus residuals,
rank, singular values, and rcond). `chebvander2d`/`chebvander3d` return flattened tensor-product
pseudo-Vandermonde columns ordered with the last degree varying fastest. `chebroots` converts to the monomial basis and uses the
real-root solver; `chebweight` returns `1/sqrt(1-x^2)`; `chebgauss(deg)` returns
Gauss-Chebyshev nodes/weights; `chebinterpolate(func, deg[, args])`
interpolates at first-kind Chebyshev
points using discrete Chebyshev orthogonality. `chebpts1`/`chebpts2` return first/second-kind Chebyshev points in ascending
order (`chebpts2` requires `npts >= 2`), `chebmulx` multiplies by `x`,
`chebline(off, scl)` returns the linear series `off + scl*x` (as do the five
basis `*line` helpers; `off`/`scl` may be Lua numbers or scalar complex tensors),
`chebinterpolate` accepts complex-valued callback results,
`chebcompanion` returns NumPy's scaled symmetric companion matrix,
`cheb2poly`/`poly2cheb` convert to/from ascending power-basis coefficients, and
`chebfromroots` builds a series from real roots. Basis constants `chebdomain`,
`chebzero`, `chebone`, and `chebx` are exposed as `float64` tensors.

### `numlua.polynomial.legendre.legval(x, c[, tensor])`, `legval2d`, `legval3d`, `legvalnd`, `leggrid2d`, `leggrid3d`, `legadd`, `legsub`, `legmul`, `legdiv`, `legpow`, `legmulx`, `legvander`, `legvander2d`, `legvander3d`, `legder`, `legint`, `legline`, `legtrim`, `legweight`, `leggauss`, `legfit`, `leg2poly`, `poly2leg`, `legfromroots`, `legroots`, `legcompanion`

Ascending-degree Legendre series helpers (`c` is a 1-D tensor or table, results
are `float64`). `legval` evaluates via the Legendre recurrence at scalar, table, or tensor
points and supports multidimensional coefficient arrays with `tensor=true`
(default) or `tensor=false`; `legadd`/`legsub` align coefficient lists;
`legmul`/`legdiv` convert through the monomial basis for multiplication and
quotient/remainder; `legpow` raises to a non-negative integer power with
`maxpower` (default 16); `legmulx` applies
`x P_n = ((n+1)P_{n+1} + n P_{n-1})/(2n+1)`; `legvander(x, deg)` returns the
Legendre Vandermonde matrix. `legder`/`legint` differentiate and integrate
`m` times (with optional scale and integration constants/lower bound),
`legline(off, scl)` returns the linear series (omitting the slope when zero),
and `legtrim(c[, tol])` removes trailing coefficients within tolerance.
`legweight` returns ones, `leggauss(deg)` returns Gauss-Legendre nodes/weights,
`legfit(x, y, deg[, options])` fits with optional `w`/`rcond`/`full`
(`full=true` returns coefficients plus residuals, rank, singular values, and
rcond),
`leg2poly`/`poly2leg` convert to/from ascending power coefficients,
`legval2d`/`legval3d`/`legvalnd` evaluate multidimensional series with
coefficient padding, `leggrid2d`/`leggrid3d` evaluate tensor-product grids, and
`legvander2d`/`legvander3d` return flattened tensor-product Vandermonde
columns. `legfromroots` builds a series from real roots, `legroots` returns real
roots via the monomial basis, and `legcompanion` returns NumPy's scaled
companion matrix. Basis constants `legdomain`, `legzero`, `legone`, and `legx` are
`float64` tensors.

### `numlua.polynomial.hermite.hermval(x, c[, tensor])`, `hermval2d`, `hermval3d`, `hermvalnd`, `hermgrid2d`, `hermgrid3d`, `hermadd`, `hermsub`, `hermmul`, `hermdiv`, `hermpow`, `hermmulx`, `hermvander`, `hermvander2d`, `hermvander3d`, `hermder`, `hermint`, `hermline`, `hermtrim`, `herm2poly`, `poly2herm`, `hermfromroots`, `hermroots`, `hermcompanion`, `hermweight`, `hermgauss`, `hermfit`

Ascending-degree physicists' Hermite series helpers using recurrence
`H_{n+1} = 2x H_n - 2n H_{n-1}` (`H_0 = 1`, `H_1 = 2x`).
`hermval` evaluates at scalar/table/tensor points, supports multidimensional
coefficient arrays with `tensor=true` (default) or `tensor=false`, and
`hermval2d`/`hermval3d`/`hermvalnd` evaluate multidimensional series with
coefficient padding; `hermgrid2d`/`hermgrid3d` evaluate tensor-product grids;
`hermvander2d`/`hermvander3d` return flattened tensor-product Vandermonde
columns; `hermadd`/`hermsub` align coefficient lists; `hermmul`/`hermdiv` convert through the monomial basis for
multiplication and quotient/remainder; `hermpow` raises to a non-negative
integer power with `maxpower` (default 16); `hermmulx` applies
`x H_n = H_{n+1}/2 + n H_{n-1}`; `hermvander(x, deg)` returns the Hermite
Vandermonde matrix; `hermder`/`hermint`
differentiate and integrate `m` times with optional scale and integration
constants/lower bound; `hermline(off, scl)` returns `off + scl*x` in the Hermite
basis (omitting the slope when zero); and `hermtrim(c[, tol])` removes trailing
coefficients within tolerance; `herm2poly`/`poly2herm` convert to/from ascending power coefficients;
`hermweight` returns `exp(-x^2)`, `hermgauss(deg)` returns Gauss-Hermite
nodes/weights, and `hermfit(x, y, deg[, options])` fits with optional `w`/`rcond`/`full`
(`full=true` returns coefficients plus residuals, rank, singular values, and
rcond);
`hermfromroots` builds a series from real roots, `hermroots` returns real roots
via the monomial basis, and `hermcompanion` returns NumPy's scaled companion
matrix. Basis constants `hermdomain`, `hermzero`, `hermone`, and
`hermx` are `float64` tensors. Results are `float64`.

### `numlua.polynomial.laguerre.lagval(x, c[, tensor])`, `lagval2d`, `lagval3d`, `lagvalnd`, `laggrid2d`, `laggrid3d`, `lagadd`, `lagsub`, `lagmul`, `lagdiv`, `lagpow`, `lagmulx`, `lagvander`, `lagvander2d`, `lagvander3d`, `lagder`, `lagint`, `lagline`, `lagtrim`, `lag2poly`, `poly2lag`, `lagfromroots`, `lagroots`, `lagcompanion`, `lagweight`, `laggauss`, `lagfit`

Ascending-degree Laguerre series helpers using recurrence
`(n+1)L_{n+1} = (2n+1-x)L_n - nL_{n-1}` (`L_0=1`, `L_1=1-x`). `lagval` evaluates at scalar/table/tensor points, supports multidimensional
coefficient arrays with `tensor=true` (default) or `tensor=false`, and
`lagval2d`/`lagval3d`/`lagvalnd` evaluate multidimensional series with
coefficient padding; `laggrid2d`/`laggrid3d` evaluate tensor-product grids;
`lagvander2d`/`lagvander3d` return flattened tensor-product Vandermonde
columns; `lagadd`/`lagsub` align coefficient
lists; `lagmul`/`lagdiv` convert through the monomial basis for multiplication
and quotient/remainder; `lagpow` raises to a non-negative integer power with
`maxpower` (default 16); `lagmulx` applies
`xL_n = (2n+1)L_n - nL_{n-1} - (n+1)L_{n+1}`; `lagvander(x, deg)` returns the
Laguerre Vandermonde matrix; `lagder`/`lagint` differentiate and integrate `m`
times with optional scale and integration constants/lower bound;
`lagline(off, scl)` returns the linear series (omitting the slope when zero);
and `lagtrim(c[, tol])` removes trailing coefficients within tolerance;
`lag2poly`/`poly2lag` convert to/from ascending power coefficients;
`lagweight` returns `exp(-x)`, `laggauss(deg)` returns Gauss-Laguerre
nodes/weights, and `lagfit(x, y, deg[, options])` fits with optional `w`/`rcond`/`full`
(`full=true` returns coefficients plus residuals, rank, singular values, and
rcond);
`lagfromroots` builds a series from real roots, `lagroots` returns real roots
via the monomial basis, and `lagcompanion` returns the Laguerre companion
matrix. Basis constants `lagdomain`, `lagzero`, `lagone`, and `lagx` are `float64` tensors.
Results are `float64`.

### `numlua.polynomial.hermite_e.hermeval(x, c[, tensor])`, `hermeval2d`, `hermeval3d`, `hermevalnd`, `hermegrid2d`, `hermegrid3d`, `hermeadd`, `hermesub`, `hermemul`, `hermediv`, `hermepow`, `hermemulx`, `hermevander`, `hermevander2d`, `hermevander3d`, `hermeder`, `hermeint`, `hermeline`, `hermetrim`, `herme2poly`, `poly2herme`, `hermefromroots`, `hermeroots`, `hermecompanion`, `hermeweight`, `hermegauss`, `hermefit`

Ascending-degree probabilists' Hermite series helpers using recurrence
`He_{n+1} = x He_n - n He_{n-1}` (`He_0=1`, `He_1=x`). `hermeval` evaluates at scalar/table/tensor points, supports multidimensional
coefficient arrays with `tensor=true` (default) or `tensor=false`, and
`hermeval2d`/`hermeval3d`/`hermevalnd` evaluate multidimensional series with
coefficient padding; `hermegrid2d`/`hermegrid3d` evaluate tensor-product grids;
`hermevander2d`/`hermevander3d` return flattened tensor-product Vandermonde
columns; `hermeadd`/`hermesub` align coefficient lists; `hermemul`/`hermediv` convert through the monomial basis for
multiplication and quotient/remainder; `hermepow` raises to a non-negative
integer power with `maxpower` (default 16); `hermemulx` applies
`x He_n = He_{n+1} + n He_{n-1}`; `hermevander(x, deg)` returns the
probabilists' Hermite Vandermonde matrix; `hermeder`/`hermeint`
differentiate and integrate `m` times with optional scale and integration
constants/lower bound; `hermeline(off, scl)` returns the linear series (omitting
the slope when zero); and `hermetrim(c[, tol])` removes trailing coefficients within tolerance;
`herme2poly`/`poly2herme` convert to/from ascending power coefficients;
`hermeweight` returns `exp(-x^2/2)`, `hermegauss(deg)` returns Gauss-Hermite
probabilists nodes/weights, and `hermefit(x, y, deg[, options])` fits with
optional `w`/`rcond`/`full` (`full=true` returns coefficients plus residuals,
rank, singular values, and rcond);
`hermefromroots` builds a series from real roots, `hermeroots` returns real
roots via the monomial basis, and `hermecompanion` returns NumPy's scaled
companion matrix. Basis constants `hermedomain`, `hermezero`, `hermeone`, and `hermex` are `float64`
tensors. Results are `float64`.

### `numlua.polynomial.polynomial.polyval(x, c[, tensor])`, `polyvalfromroots`, `polyval2d`, `polyval3d`, `polyvalnd`, `polygrid2d`, `polygrid3d`, `polyadd`, `polysub`, `polymul`, `polydiv`, `polypow`, `polymulx`, `polyvander`, `polyvander2d`, `polyvander3d`, `polyder`, `polyint`, `polyline`, `polytrim`, `polyfromroots`, `polyroots`, `polycompanion`, `polyfit`, `poly2cheb`, `cheb2poly`

Ascending-coefficient power-basis helpers, matching the NumPy
`numpy.polynomial.polynomial` convention (distinct from the legacy
descending-coefficient top-level `numlua.polyval`/`polyadd` family). `polyval`
evaluates by Horner's rule at scalar/table/tensor points, supports
multidimensional coefficient arrays with `tensor=true` (default) or
`tensor=false`, and `polyval2d`/`polyval3d`/`polyvalnd` evaluate
multidimensional series with coefficient padding; `polyvalfromroots` evaluates
products of `(x - root)` with multidimensional root/tensor modes; `polygrid2d`/`polygrid3d` evaluate tensor-product grids;
`polyvander2d`/`polyvander3d` return flattened tensor-product Vandermonde
columns; `polyadd`/`polysub`
align coefficient lists; `polymul`/`polydiv` multiply and divide ascending
coefficients; `polypow` raises with optional `maxpower` (default 16);
`polymulx` multiplies by `x`; `polyvander(x, deg)` returns the power
Vandermonde matrix; `polyder`/`polyint` differentiate and integrate `m` times
with optional scale and integration constants/lower bound;
`polyline(off, scl)` builds a linear series (with optional scalar complex
tensors), `polytrim(c[, tol])` drops
trailing coefficients, `polyval`/`polyvalfromroots` preserve complex
coefficients/points and promote to `complex128`, `polyadd`/`polysub`/`polymul`/
`polydiv`/`polypow`/`polymulx`/`polytrim`/`polyder`/`polyint` preserve complex
coefficients as `complex128`, `polyfromroots` builds monomial coefficients from
real roots, `polyroots` returns complex roots when needed, and `polycompanion` returns the standard companion matrix; `polyfit(x, y, deg[,
options])` fits with optional `w`/`rcond`/`full` (`full=true` returns
coefficients plus residuals, rank, singular values, and rcond); and `poly2cheb`/`cheb2poly` convert
between power and Chebyshev bases. Results are `float64`. Basis constants
`polyzero`, `polyone`, `polyx`, and `polydomain` are exposed as `float64`
tensors (`{0}`, `{1}`, `{0,1}`, `{-1,1}`).

### `numlua.polynomial.polyutils`

Low-level polynomial helpers: `trimseq(seq)` removes trailing zeros from a 1-D
sequence (returning the first zero when all entries are zero); `trimcoef(c[,
tol])` trims trailing coefficients whose absolute value is `<= tol` (returning
a single zero when all are trimmed and supporting complex values);
`as_series(alist[, trim])` converts a list of scalar/1-D coefficient arrays to
`float64` or `complex128` 1-D tensors (trimming trailing zeros by default and
rejecting empty/non-1-D entries); `format_float(x[, parens])` formats a number
using `get_printoptions` precision/floatmode/sign/nanstr/infstr, choosing
scientific notation outside the positional range and optionally wrapping
scientific text in parentheses; `getdomain(x)` returns the real min/max interval
or complex bounding box; `mapparms(old, new)` returns the affine `offset, scale`
between two-element domains (real Lua numbers or 0-D complex tensors); and
`mapdomain(x, old, new)` applies that affine map to points/tensors/tables.

### `numlua.argmax(t[, axis[, keepdims]])`

Returns an `int64` tensor of 1-based indices. If `axis` is omitted, the result
is the flat C-order index of the maximum (a 0-D tensor). With `axis`, the
reduced axis is removed unless `keepdims` is true. Complex inputs compare
lexicographically by real then imaginary part.

### `numlua.median(t[, axis[, keepdims]])`

Returns the median. With no axis this is a Lua number for real inputs (a 0-D
complex tensor for complex inputs); with an axis it returns a tensor with the
reduced axis removed unless `keepdims` is true (when supported by the
underlying luatorch median path). Complex inputs are sorted lexicographically
by real then imaginary part and middle pairs are averaged. `axis` may also be a
non-empty table of unique axes; selected dimensions are transposed to the end
and flattened before the median kernel, preserving the remaining axis order.

### `numlua.fft.fft(a[, n[, axis[, norm]]])`, `ifft`, `rfft`, `irfft`

1-D transforms over a selected 1-based axis (default last axis). `a` may be a
tensor, table, or number; non-floating real inputs are promoted to `float64`.
`n` optionally pads/truncates the transformed axis; `norm` is `"backward"`
(default), `"ortho"`, or `"forward"`. `fft`/`ifft`/`rfft`/`ihfft` return
luatorch complex tensors (`complex64`/`complex128`), while `irfft`/`hfft`
return real tensors. `fft`/`ifft` accept complex tensors; `rfft`/`ihfft`
expect real inputs; `irfft`/`hfft` expect complex inputs.

### `numlua.fft.fft2(a[, s[, axes[, norm]]])`, `ifft2`, `rfft2`, `irfft2`

2-D transforms over two 1-based axes (default last two). `s` is an optional
table with one target size per selected axis; `axes` must contain two unique
axes. Complex-output variants return complex tensors; `irfft2` returns real
values and expects a complex half-spectrum.

### `numlua.fft.fftn(a[, s[, axes[, norm]]])`, `ifftn`, `rfftn`, `irfftn`

N-D transforms over all axes by default or a table of unique 1-based axes.
`axes` and `s` must have matching lengths; `rfftn`/`irfftn` transform the
half-spectrum only over the last selected axis.

### `numlua.fft.hfft(a[, n[, axis[, norm]]])`, `ihfft`

Hermitian half-spectrum transforms over one axis (`axis` defaults to last,
1-based). `hfft` expects a complex tensor and returns real values; `ihfft`
expects real input and returns a complex tensor.

### `numlua.fft.fftshift(t[, axes])`, `numlua.fft.ifftshift(t[, axes])`, `numlua.fft.fftfreq(n[, d])`, `numlua.fft.rfftfreq(n[, d])`

FFT helpers. `fftshift`/`ifftshift` roll selected 1-based axes by half their
length (all axes by default) and accept tensors, tables, or numbers.
`fftfreq` returns the `n` DFT sample frequencies and `rfftfreq` returns the
`n // 2 + 1` non-negative frequencies, both as `float64` tensors with spacing
`d` (default `1.0`).

### `numlua.quantile(t, q[, axis[, keepdims[, method]]])`

Returns the `q`-quantile using the selected interpolation method. `q` may be a
number in `[0, 1]` or a non-empty table of probabilities; a table returns a
tensor with the quantile axis first. With no axis the input is flattened and a
Lua number is returned for real inputs (a 0-D complex tensor for complex
inputs). With an axis (or a non-empty table of unique axes, combined by
transpose/flatten) the reduced axis is removed unless `keepdims` is true.
Complex inputs are sorted lexicographically by real then imaginary part and
interpolated component-wise. `method` is `"linear"` (default), `"lower"`, `"higher"`,
`"midpoint"`, `"nearest"`, `"interpolated_inverted_cdf"`, `"hazen"`,
`"weibull"`, `"median_unbiased"`, `"normal_unbiased"`, `"inverted_cdf"`,
`"averaged_inverted_cdf"`, or `"closest_observation"`; `percentile` accepts
the same trailing method.

### `numlua.iqr(t[, axis[, keepdims]])`

Interquartile range, `quantile(0.75) - quantile(0.25)`, using the same axis and
`keepdims` rules as `quantile`, including non-empty table axes. A no-axis
scalar result is a 0-D tensor.

### `numlua.searchsorted(sorted, values[, side[, sorter]])`

Binary-search insertion positions in a 1-D sorted tensor. `side` is `"left"`
(default) or `"right"`. Scalar values return a number; tables/tensors return an
`int64` tensor. Complex inputs use lexicographic real-then-imaginary ordering
for both the sorted axis and queries. An optional 1-based `sorter` permutation
is applied before the search; it must be a 1-D integer tensor/table with the
same length and values in `1 .. numel(sorted)`.

### `numlua.digitize(x, bins[, right])`

Accepts tensors, tables, or numbers for `x` and `bins`.

Returns 1-based insertion positions for `x` relative to a sorted 1-D `bins`
tensor, using left-side insertion by default and right-side when `right = true`.
This is the facade's 1-based counterpart to `np.digitize` (NumPy returns
0-based bin numbers). Scalars return a 0-D `int64` tensor; N-D inputs preserve
their shape.

### `numlua.bincount(input[, weights[, minlength]])`

Count non-negative integer values; delegates to luatorch's `bincount`.

### `numlua.histogram(t[, options])`, `numlua.histogram_bin_edges(t[, options])`

`histogram` and `histogram_bin_edges` accept a tensor, table, or number.
`histogram` returns counts and `float64` bin edges. Options are `bins` (a
positive integer, an explicit edge table/tensor, or one of the estimators
`auto`, `fd`, `sturges`, `scott`, `rice`, `sqrt`), `range` (a `{min, max}`
pair for numeric/string bins), `weights`, and `density`. Bins are left-closed and the
last bin is closed on both ends; values outside the range are ignored.
Explicit edges must be strictly increasing and cannot be combined with
`range`. Complex weights preserve their complex dtype (`complex64`/`complex128`)
and accumulate component-wise; density normalization works in complex
arithmetic. `histogram_bin_edges` returns only the edges and accepts `bins` and
`range`.

```lua
numlua.histogram(numlua.array({ 0, 1, 2, 3, 4 }), { bins = 2 })
-- counts {2, 3}, edges {0, 2, 4}
```

### `numlua.histogram2d(x, y[, options])`

Two-sample histogram returning counts, x edges, and y edges. `x` and `y` must
be equal-length 1-D tensors. `bins` may be one integer/string estimator for
both axes, `{nx, ny}` (integers or estimator names), a shared explicit edge
tensor/table, or `{xedges, yedges}`. `range`,
`weights`, and `density` follow `histogram`; explicit edges cannot be combined
with `range`. Counts are `float64` for real weights or preserve complex weights
as complex tensors.

### `numlua.histogramdd(samples[, options])`

N-dimensional histogram. `samples` is an `(N, D)` 2-D tensor, a table of D
1-D column tensors, or a rectangular `N x D` Lua table. `bins` is an
integer/string estimator, a shared edge tensor, or a table with one
integer/estimator/edge entry per axis;
`range` has one `{min, max}` pair per axis; `weights` and `density` follow
`histogram`. Returns counts (complex when weights are complex) plus a table of
per-axis edges, all `float64`.

### `numlua.bitwise_and(left, right)`, `numlua.bitwise_or(left, right)`, `numlua.bitwise_xor(left, right)`, `numlua.invert(t)`, `numlua.bitwise_not`, `numlua.bitwise_invert`, `numlua.left_shift(left, right)`, `numlua.right_shift(left, right)`, `numlua.bitwise_left_shift`, `numlua.bitwise_right_shift`, `numlua.bitwise_count(t)`

Apply elementwise bitwise operations with luatorch broadcasting. Integer Lua
tables are converted to `int32` (values must fit) before the operation. Results
keep the promoted integer dtype (`bool`, `int8`, `uint8`, `int16`, or `int32`) and
wrap to that dtype's width. `invert`/`bitwise_not` are unary. Shift counts must
be non-negative; shifts at or beyond the dtype width follow NumPy's zero/sign
rules. `bitwise_count` returns the number of set bits as `uint8`. `int64` is
rejected because the LuaJIT `bit` library operates on 32-bit words.

### `numlua.packbits(t[, bitorder[, axis]])`, `numlua.unpackbits(t[, count[, bitorder[, axis]]])`

Accept a tensor, table, or number. Pack truthy values into `uint8` bytes, or
expand `uint8` bytes into 0/1 elements. `bitorder` is `"big"` (default, most-significant bit first) or
`"little"`. `unpackbits` uses `count` to truncate or zero-pad the output. With
`axis`, packing/unpacking is applied along that 1-based dimension and other
dimensions are preserved; without it the input is flattened.

### `numlua.binary_repr(value[, width])`

Formats an integer in binary. Without `width`, negative values use a leading
`-`; with `width` in `1..53`, negative values use two's-complement form and
positive values are zero-padded. Values that do not fit the requested width
raise an error.

### `numlua.base_repr(value[, base[, padding]])`

Formats an integer in bases `2..36` (default `2`), with optional zero padding.
Negative values receive a leading `-`.

### `numlua.array2string(t[, options])`, `numlua.array_str`

Accepts a tensor, table, or number and formats it as a simple bracketed string
rather than `tensor(...)`.
Options are `precision` (default `8`), `separator` (default `" "`), `prefix`,
`suffix`, `threshold` (default `0`, disabled), `edgeitems` (default `3`),
`max_line_width` (default `nil`, disabled; `linewidth` is accepted as an
alias and must agree if both are supplied), `sign` (`"-"`, `"+"`, or `" "`),
`formatter` (a function or table mapping dtype names, `"int"`/`"float"`/
`"bool"` categories, and `"all"` fallbacks to functions; precedence is exact
dtype, then category, then `"all"`), `nanstr`/`infstr`
(default `"nan"`/`"inf"`), and `floatmode` (`"fixed"`, `"unique"`,
`"maxprec"`, or `"maxprec_equal"`). `array_str` is an
alias. Multi-dimensional rows are separated by newlines; `threshold`
summarizes flattened output, 2-D rows/columns, or recursively N-D axes, and
`max_line_width` wraps flat and nested rows.
Complex tensors are formatted as `a+bj`/`a-bj` pairs (each component through
the configured precision/formatter/sign rules). This is not a byte-for-byte
copy of NumPy's aligned/wrapped printer.

### `numlua.array_repr(t[, options])`

Wraps `array2string` output as `array(...)`, accepting the same formatting
options plus `dtype`: `true` appends `dtype=<name>`, `"auto"` appends it for
non-`float32` tensors, and `false` suppresses it.

### `numlua.set_printoptions([options])`, `numlua.get_printoptions()`

Updates or returns the process-wide defaults used by `array2string`,
`array_str`, and `array_repr`: `precision`, `separator`, `prefix`, `suffix`,
`threshold`, `edgeitems`, `max_line_width` (with `linewidth` accepted as an
alias), `sign`, `formatter`, `nanstr`, `infstr`, and `floatmode`.
`get_printoptions()` also mirrors `max_line_width` under `linewidth`. Passing
`nil` resets the defaults.

### `numlua.printoptions(options[, callback])`

Applies temporary formatting options. With `callback`, calls it and restores
the previous options afterward, returning the callback's results; without a
callback, returns a restore function.

### `numlua.set_string_function(callback[, repr])`

Installs an optional custom formatter for `numlua.array_str` (`repr=false`) or
`numlua.array_repr` (`repr=true`, default). The callback receives the tensor and
must return a string; passing `nil` resets the hook. Options passed directly to
`array_str`/`array_repr` bypass the hooks and use the built-in formatting.

### `numlua.format_float_positional(value[, options])`, `numlua.format_float_scientific(value[, options])`

Format one number with `precision` (default `6`), `trim` (`"k"`, `"0"`, or
`"-"`), optional `sign`, `unique` (shortest round-trip), and
`pad_left`/`pad_right` spaces. `positional` uses fixed notation; `scientific`
uses an exponent.

### `numlua.percentile(t, q[, axis[, keepdims]])`

Percent-scaled alias for `numlua.quantile`; `q` is in `[0, 100]` and may also
be a table of percentages. `axis` follows `quantile`, including non-empty
table axes; complex handling matches `quantile`.

### `numlua.compress(condition, t[, axis])`

`t` may be a tensor, table, or number.

Selects elements where `condition` is true, following `np.compress`.
`condition` may be a boolean tensor/table or a numeric tensor/table, in which
case nonzero values are true. With no `axis`, the input is flattened in C order
and a short condition selects a prefix of it. With a 1-based `axis`, the
condition must be 1-D and selects slices along that axis; a condition shorter
than the axis is used as a prefix, while a longer condition raises a
`numlua.compress:` error. The result owns independent storage and keeps the
input dtype.

```lua
local t = numlua.array({ { 10, 20, 30 }, { 40, 50, 60 } })
numlua.compress({ true, false }, t)          -- {10} (flat prefix)
numlua.compress({ true, false, true }, t, 2) -- {{10, 30}, {40, 60}}
```

`numlua.extract(condition, t)` is the flattened form: both operands are
raveled in C order and a short condition selects a prefix, like `np.extract`.

### `numlua.trim_zeros(t[, trim[, axis]])`

Accepts a tensor, table, or number and removes leading and/or trailing
all-zero slices, matching NumPy 2.2 `trim_zeros`. `trim` is `"fb"` (default),
`"bf"`, `"f"`, or `"b"`; booleans use `false` as zero and NaN counts as
nonzero. With `axis = nil`, trims every axis to the bounding box of nonzero
values. With an integer axis or table of axes (1-based, negative allowed),
trims only those axes (`"f"` trims the front/low-index edge, `"b"` the
back/high-index edge). Results are views; all-zero selected axes have length
zero, an empty axis table returns the input unchanged, and 0-D input is
returned unchanged.

### `numlua.argmin(t[, axis[, keepdims]])`

The minimum counterpart of `argmax`: returns an `int64` tensor of 1-based
indices, using a flat C-order index when `axis` is omitted. The same 1-based
axis and `keepdims` rules apply. The reduction is luatorch's `argmin` kernel;
numlua only validates arguments and exposes the name.

```lua
local t = numlua.array({ { 4, 7 }, { 2, 6 } })
numlua.argmin(t):item()     -- 3, the flat index of 2
numlua.argmin(t, 1)         -- {2, 2}
numlua.argmin(t, 2)         -- {1, 1}
```

### `numlua.nanargmin(t[, axis[, keepdims]])`, `numlua.nanargmax`

NaN-aware argmin/argmax. NaNs are ignored and an all-NaN slice raises a
`numlua.nanargmin:`/`numlua.nanargmax:` error rather than returning an index.
Results are `int64` 1-based indices with the same axis/`keepdims` rules as
`argmin`/`argmax`; integer input follows the ordinary arg reductions. Complex
inputs treat entries with any NaN component as missing and compare values
lexicographically by real then imaginary part.

## Predicates and selection

### `numlua.isrealobj(value)`, `numlua.iscomplexobj(value)`, `numlua.isscalar(value)`, `numlua.isfortran(t)`

`isrealobj` is always true and `iscomplexobj` always false because no complex
dtypes are supported. `isscalar` is true for Lua numbers/booleans and false for
tensors/tables. `isfortran` detects F-contiguous tensors with more than one
dimension that are not C-contiguous. `numlua.asfortranarray(t[, dtype])`
materializes an F-contiguous copy by transposing/contiguous/transposing back,
preserving shape and values.

### `numlua.where(condition, x, y)`

Selects elements from `x` where `condition` is true and from `y` elsewhere.
`condition`, `x`, and `y` may be tensors, numeric tables, or Lua scalars
(`number`/`boolean`);
scalar operands become 0-D luatorch tensors, so ATen performs all broadcasting
between the three operands. A non-boolean `condition` tensor or number is
truth-tested as `condition ~= 0`. The result is a luatorch tensor.

```lua
local condition = numlua.array({ { true }, { false } })
numlua.where(condition, numlua.array({ { 1, 2, 3 } }), -1)
-- {{1, 2, 3}, {-1, -1, -1}}
```

Scalar numeric branches are materialized as `float32` 0-D tensors; tensor
branches keep luatorch/ATen's dtype promotion.

### `numlua.select(condlist, choicelist[, default])`

NumPy's `np.select`: `condlist` and `choicelist` are non-empty Lua tables of the
same length. Each condition follows `where`'s truth testing (a `bool` tensor is
used directly, a numeric tensor or number is tested as `~= 0`, and a boolean
scalar is accepted), while each choice may be a tensor, numeric table, or Lua
`number`/`boolean`. `default` may also be a tensor, numeric table, or scalar. Conditions are tested in order, the first true condition
wins, and elements where every condition is false take `default`, which
defaults to `0`. All operands broadcast through ATen; tensor choices keep their
own dtype under ATen's promotion, while scalar choices and a scalar default are
materialized as 0-D `float32` (or `bool`) tensors, exactly like `where` scalar
branches. Wrap a scalar in a typed array when a specific dtype is required.
Empty condition/choice tensors are valid when they broadcast, and 0-D
conditions, choices, or defaults behave like `where` scalars. Empty or
length-mismatched lists, non-tensor/non-scalar entries, and choices that do not
broadcast raise a `numlua.select:` error.

```lua
local values = numlua.array({ -2, -1, 0, 1, 2 })
local negative = values:lt(0)
local positive = values:gt(0)
numlua.select({ negative, positive }, { -1, 1 }, 0)
-- {-1, -1, 0, 1, 1}
```

### `numlua.choose(indices, choices[, mode])`

Selects `choices[indices[i]]` from a non-empty choices table using a 0-based
integer index tensor. In the default `"raise"` mode, indices must be in
`0 .. #choices - 1`; `"wrap"` wraps cyclically and `"clip"` clamps to the valid
range. Choices and the index tensor broadcast through `select`.

### `numlua.piecewise(x, condlist, funclist[, ...])`

Accepts numeric table inputs.

Evaluates each `funclist` entry against `x` where the corresponding condition is
true and folds the results with `select`. Entries may be callbacks or constants;
a trailing funclist entry is the default. Callbacks receive `x` followed by any
extra arguments and must return a tensor, number, or boolean. Scalar conditions
are expanded to `x`'s shape, and mismatched list lengths raise a
`numlua.piecewise:` error.

```lua
local x = numlua.array({ -2, -1, 0, 1, 2 })
numlua.piecewise(x, { x:lt(0), x:gt(0) },
  { function(v) return numlua.negative(v) end,
    function(v) return v:mul(2) end }, 0)
-- {2, 1, 0, 2, 4}
```

### `numlua.clip(t, minimum, maximum)`

Accepts `t` as a tensor, table, or number and clamps every element to the
inclusive `[minimum, maximum]` range. Bounds may be numbers, tensors, or numeric
tables and broadcast by ATen's elementwise `maximum`/`minimum`; scalar bounds
use luatorch's clamp kernel. Complex inputs/bounds use lexicographic
real-then-imaginary ordering, with real bounds converted to zero-imaginary
complex bounds. The result is a luatorch tensor. NaN input values are preserved, and if
`minimum > maximum` the result is `maximum`, matching luatorch/NumPy clamping.
Missing or non-numeric/non-tensor bounds raise a `numlua.clip:` error.

```lua
numlua.clip(numlua.array({ -2, -0.5, 0, 0.5, 2 }), -1, 1)
-- {-1, -0.5, 0, 0.5, 1}
```

### `numlua.isnan(t)`

Returns a `bool` tensor that is true where `t` is NaN and false elsewhere.
Infinities are not NaN. Integer and boolean inputs produce an all-false mask.
The implementation uses the IEEE rule that NaN is not equal to itself
(`t:ne(t)`), so no separate native kernel is needed.

### `numlua.isclose(a, b[, rtol[, atol[, equal_nan]]])`

Returns a `bool` tensor using NumPy's closeness rule
`|a - b| <= atol + rtol * |b|`, with `rtol = 1e-5` and `atol = 1e-8` by
default. Operands may be tensors, numeric tables, or Lua numbers and broadcast
through ATen.
Equal infinities are close, opposite or finite/infinite pairs are not, and a
NaN is close only when `equal_nan = true`. Complex operands are promoted to a
common complex dtype and compared by the NumPy magnitude formula
`|a - b| <= atol + rtol * |b|`; matching NaNs follow `equal_nan`. Mixed or
integral real dtypes are compared through `float64`; equal floating dtypes keep
their precision.
`rtol`/`atol` may be finite non-negative numbers, tables, or tensors and
broadcast with the operands. The result shape follows ATen broadcasting.

```lua
numlua.isclose(numlua.array({ 1, 2, math.huge }),
  numlua.array({ 1 + 1e-6, 2.5, math.huge }))
-- {true, false, true}
```

### `numlua.allclose(a, b[, rtol[, atol[, equal_nan]]])`

Returns a Lua boolean that is true when `numlua.isclose` is true for every
broadcast element, matching `np.allclose`. It is a scalar predicate, not a
tensor reduction; use `:item()` on `isclose` when a tensor is wanted.

```lua
assert(numlua.allclose(numlua.array({ 1, 2 }), numlua.array({ 1, 2 })))
```

### `numlua.array_equal(a, b[, equal_nan])`

Returns a Lua boolean. Shapes must match exactly, every element must compare
equal, and NaN is unequal unless `equal_nan = true`. Dtype differences are
allowed when the values compare equal, as in NumPy.

### `numlua.array_equiv(a, b)`

Returns a Lua boolean. Unlike `array_equal`, shapes only need to be
broadcast-compatible, so a scalar is equivalent to a matching array. Values
must still all compare equal. Incompatible shapes return `false` rather than
raising, matching `np.array_equiv`; NaN never compares equal.

```lua
assert(numlua.array_equiv(1, numlua.array({ 1, 1, 1 })))
assert(not numlua.array_equiv(numlua.array({ 1, 2 }),
  numlua.array({ 1, 2, 3 })))
```

### `numlua.any(t[, axis[, keepdims]])`

### `numlua.all(t[, axis[, keepdims]])`

Return a `bool` tensor. With no `axis`, the result is a 0-D tensor (or an
all-ones shape when `keepdims` is true). With an `axis`, the reduced axis is
removed unless `keepdims` is true; `axis` may also be a non-empty table of
unique axes. Axes are 1-based and may be negative. NaN values are truthy, like
NumPy.

### `numlua.count_nonzero(t[, axis[, keepdims]])`

Returns an `int64` tensor with the number of elements that are not equal to
zero. With no `axis`, the result is a 0-D tensor; with an `axis`, that axis is
reduced and removed unless `keepdims` is true. `axis` may also be a non-empty
table of unique axes. NaN counts as nonzero.

```lua
local t = numlua.array({ { 0, 1, 0 }, { 2, 0, 3 } })
numlua.count_nonzero(t):item()        -- 3
numlua.count_nonzero(t, 1):totable()  -- {1, 1, 1}
numlua.count_nonzero(t, 2):totable()  -- {1, 2}
```

## Elementwise ufuncs

Complex inputs are supported by the trigonometric/hyperbolic helpers whose
branches are documented here, including `tan`, `asin`/`arcsin`,
`acos`/`arccos`, `atan`/`arctan`, `sinh`, `cosh`, `asinh`/`arcsinh`,
`acosh`/`arccosh`, and `atanh`/`arctanh` using principal complex branches, as
well as `exp2`, `expm1`, `log2`, `log10`, `cbrt`, and the degree/radian
conversions (`degrees`/`radians`/`deg2rad`/`rad2deg`). Real-only helpers
reject complex tensors with explicit errors instead of silently discarding the
imaginary part; this covers `modf`, `frexp`, `ldexp`, `copysign`, `heaviside`,
`signbit`, `i0`, `fabs`, `hypot`, `logaddexp`/`logaddexp2`, `fmod`,
`maximum`/`minimum`, `fmax`/`fmin`, `remainder`/`divmod`/`floor_divide`,
`isposinf`/`isneginf`.
`abs`/`absolute` remain complex-aware.

All elementwise functions return a luatorch tensor and leave their inputs
unchanged. They delegate the arithmetic to luatorch/ATen; there is no separate
kernel or broadcast layer in numlua. Operands may be tensors, numeric Lua
tables, or numbers, and operands broadcast using ATen's normal right-aligned
rules. Passing two
numbers produces a 0-D tensor.

| Function | Notes |
| --- | --- |
| `numlua.add(a, b)` | elementwise addition |
| `numlua.subtract(a, b)` | elementwise subtraction |
| `numlua.multiply(a, b)` | elementwise multiplication |
| `numlua.divide(a, b)` | elementwise true division |
| `numlua.equal(a, b)` / `numlua.not_equal(a, b)` | elementwise equality predicates |
| `numlua.greater(a, b)` / `greater_equal` / `less` / `less_equal` | elementwise ordering predicates |
| `numlua.kaiser(M, beta)` / `hanning(M)` / `hamming(M)` / `blackman(M)` / `bartlett(M)` | window functions |
| `numlua.boxcar(M)` / `triang(M)` / `cosine(M)` / `blackmanharris(M)` / `barthann(M)` | additional window functions |
| `numlua.parzen(M)` / `nuttall(M)` / `bohman(M)` / `flattop(M)` / `exponential(M[, center[, tau]])` | more window functions |
| `numlua.chebwin(M, at)` | Dolph-Chebyshev window |
| `numlua.gaussian(M, std)` / `general_gaussian(M, p, sig)` / `general_cosine(M, a[, sym])` / `general_hamming(M, alpha[, sym])` | Gaussian and general cosine windows |
| `numlua.fft.fft` / `ifft` / `rfft` / `irfft` / `fft2` / `ifft2` / `rfft2` / `irfft2` / `fftn` / `ifftn` / `rfftn` / `irfftn` / `hfft` / `ihfft` | 1-D, 2-D and N-D FFT transforms over torch.fft |
| `numlua.fft.fftshift` / `ifftshift` / `fftfreq` / `rfftfreq` | FFT helper operations |
| `numlua.fv(rate, nper, pmt, pv[, when])` / `pv` / `pmt` / `nper` | financial value helpers |
| `numlua.ipmt(rate, per, nper, pv[, fv[, when]])` / `numlua.ppmt` | interest/principal portions |
| `numlua.irr(values[, guess])` / `numlua.mirr(values, fin, rein)` | IRR/MIRR cash-flow helpers |
| `numlua.rate(nper, pmt, pv[, fv[, when[, guess]]])` | solve periodic interest rate |
| `numlua.npv(rate, values)` | net present value of a cash-flow sequence |
| `numlua.floor_divide(a, b)` | elementwise floor division |
| `numlua.float_power(a, b)` | power with `float64` operands |
| `numlua.power(a, b)` | elementwise power, equivalent to ATen `pow` |
| `numlua.maximum(a, b)` | elementwise maximum |
| `numlua.fmax(a, b)` / `numlua.fmin(a, b)` | NaN-ignoring maximum/minimum |
| `numlua.minimum(a, b)` | elementwise minimum |
| `numlua.negative(t)` | unary negation |
| `numlua.abs(t)` / `numlua.absolute(t)` / `numlua.fabs(t)` | absolute value |
| `numlua.positive(t)` | unary plus copy |
| `numlua.kron(a, b)` | Kronecker product for array-like operands |
| `numlua.r_(...)` / `numlua.c_(...)` | row/column concatenation helpers |
| `numlua.vdot(a, b)` | top-level alias of `linalg.vdot` |
| `numlua.asanyarray(value[, opts])` | alias of `asarray` |
| `numlua.asarray_chkfinite(value[, dtype[, order]])` | convert and reject NaN/inf |
| `numlua.require(value[, dtype[, requirements]])` | convert dtype/layout requirements |
| `numlua.linalg.cross` / `matmul` / `outer` | linalg aliases |
| `numlua.conjugate(t)` | alias of `conj` |
| `numlua.true_divide(a, b)` | alias of `divide` |
| `numlua.real_if_close(t[, tol])` | drop negligible complex imaginary parts (NumPy tolerance rule) |
| `numlua.asfarray(t)` | convert to `float64` |
| `numlua.asinh` / `arccosh` / `arctanh` aliases | inverse hyperbolic functions |
| `numlua.fix(t)` | truncate toward zero |
| `numlua.around(t[, decimals])` / `numlua.rint(t)` | nearest-even rounding (complex parts rounded separately) |
| `numlua.isreal(value)` / `numlua.iscomplex(value)` | elementwise imaginary-part predicates for complex arrays (constant for real inputs) |
| `numlua.angle(t)` | phase of complex arrays via `atan2(imag, real)`, or 0/pi for real arrays |
| `numlua.real(t)` / `numlua.conj(t)` | real part/conjugate for complex arrays, identity for real arrays |
| `numlua.imag(t)` | imaginary part for complex arrays, same-dtype zeros for real arrays |
| `numlua.sqrt(t)` | square root |
| `numlua.exp(t)` | exponential |
| `numlua.log(t)` | natural logarithm |
| `numlua.log1p(t)` | log(1 + x) |
| `numlua.sin(t)` / `numlua.cos(t)` / `numlua.tanh(t)` | trigonometric and hyperbolic functions |
| `numlua.square(t)` | elementwise square |
| `numlua.sign(t)` | sign (`-1`, `0`, `1`) or complex unit phasor `z/|z|` |
| `numlua.floor(t)` / `numlua.ceil(t)` / `numlua.trunc(t)` | rounding toward -infinity, +infinity, and zero |
| `numlua.ndim(t)` / `numlua.size(t[, axis])` | dimension count / element count |
| `numlua.itemsize(t)` / `numlua.nbytes(t)` | bytes per element / total bytes |
| `numlua.sometrue(t)` / `numlua.alltrue(t)` | aliases of `any` / `all` |
| `numlua.where(condition)` | 1-based nonzero coordinates when only a condition is given |
| `numlua.ix_(...)` | open mesh grids for indexing |
| `numlua.finfo(dtype)` / `numlua.iinfo(dtype)` | floating / integer limits table |
| `numlua.min_scalar_type(value)` | smallest facade dtype for a scalar |
| `numlua.cumulative_sum` / `numlua.cumulative_prod` | aliases of `cumsum` / `cumprod` |
| `numlua.permuted(t[, axes])` | alias of `transpose` |
| `numlua.linalg.vecdot` / `linalg.trace` / `linalg.diagonal` / `linalg.matrix_transpose` | linalg aliases |
| `numlua.atleast_nd(t, ndim[, copy])` | promote to at least `ndim` dimensions |
| `numlua.expand_dims(t, axes)` | insert size-1 dimensions at 1-based axes |
| `numlua.pi` / `numlua.e` / `numlua.euler_gamma` / `numlua.inf` / `numlua.nan` | NumPy numeric constants |
| `numlua.little_endian` | boolean host byte-order flag (`true`) |
| `numlua.rank` / `numlua.alen` | aliases of `ndim` / `size` |
| `numlua.asscalar(t)` | extract a single-element array as a Lua value |
| `numlua.amax` / `numlua.amin` | aliases of `max` / `min` |
| `numlua.product` / `numlua.cumproduct` | aliases of `prod` / `cumprod` |
| `numlua.round_` | alias of `round` |
| `numlua.round(t[, decimals])` | round half to even; decimals delegates to `around` (complex-aware) |
| `numlua.reciprocal(t)` | multiplicative inverse |
| `numlua.isinf(t)` / `numlua.isfinite(t)` | boolean infinity/finiteness masks |
| `numlua.isposinf(t)` / `numlua.isneginf(t)` | boolean signed-infinity masks |
| `numlua.hypot(a, b)` | Euclidean norm of two operands |
| `numlua.fmod(a, b)` | tensor/table/number; C-style remainder with dividend sign |
| `numlua.remainder(a, b)` / `numlua.mod(a, b)` | Python-style elementwise remainder |
| `numlua.logical_not(t)` | boolean negation |
| `numlua.logical_and(a, b)` / `numlua.logical_or(a, b)` / `numlua.logical_xor(a, b)` | boolean logic over truth-tested operands |
| `numlua.deg2rad(t)` / `numlua.radians(t)` | tensor/table/number; degrees to radians |
| `numlua.rad2deg(t)` / `numlua.degrees(t)` | tensor/table/number; radians to degrees |
| `numlua.sinc(t)` | normalized sinc, `sin(pi*x)/(pi*x)` with `1` at zero; complex-aware |
| `numlua.heaviside(x1, x2)` | tensor/table/number input; `0` for negative, `1` for positive, `x2` for zero/NaN |
| `numlua.expm1(t)` | `exp(t) - 1`, accurate near zero |
| `numlua.logaddexp(a, b)` / `numlua.logaddexp2(a, b)` | tensor/table/number operands; logarithm of summed exponentials (base `e`/`2`) |
| `numlua.cbrt(t)` | real cube root |
| `numlua.copysign(a, b)` | magnitude of `a` with the sign of `b` |
| `numlua.ldexp(a, b)` | `a * 2^b` with integer `b` |
| `numlua.tan(t)` | tangent |
| `numlua.asin(t)` / `numlua.arcsin(t)` | inverse sine |
| `numlua.acos(t)` / `numlua.arccos(t)` | inverse cosine |
| `numlua.atan(t)` / `numlua.arctan(t)` | inverse tangent |
| `numlua.atan2(y, x)` / `numlua.arctan2(y, x)` | quadrant-aware inverse tangent |
| `numlua.sinh(t)` / `numlua.cosh(t)` | hyperbolic sine/cosine |
| `numlua.exp2(t)` / `numlua.log2(t)` / `numlua.log10(t)` | base-2/10 exponential and logarithms |
| `numlua.asinh(t)` / `numlua.acosh(t)` / `numlua.atanh(t)` | inverse hyperbolic functions |
| `numlua.modf(t)` | returns fractional and integral tensors |
| `numlua.frexp(t)` | returns mantissa and `int32` exponent tensors |
| `numlua.fmin(a, b)` / `numlua.fmax(a, b)` | NaN-ignoring minimum/maximum |
| `numlua.signbit(t)` | boolean sign-bit mask, including negative zero |
| `numlua.divmod(a, b)` | returns floor quotient and matching remainder |
| `numlua.gcd(a, b)` / `numlua.lcm(a, b)` | integer/table/array-like gcd/lcm with broadcasting |

```lua
local a = numlua.array({ 1, 2, 3 })
numlua.add(a, 10)             -- {11, 12, 13}
numlua.subtract(5, a)         -- {4, 3, 2}
numlua.multiply(a, 2)         -- {2, 4, 6}
numlua.divide(a, 2)           -- {0.5, 1, 1.5}
numlua.power(a, 2)            -- {1, 4, 9}
numlua.maximum(a, 2)          -- {2, 2, 3}
numlua.sqrt(numlua.array({ 1, 4, 9 })) -- {1, 2, 3}
numlua.deg2rad(numlua.array({ 0, 180 })) -- {0, pi}
numlua.sinc(numlua.array({ 0, 1 }))      -- {1, 0}
```

Lua booleans are not accepted as scalar operands by the arithmetic and
transcendental ufuncs; pass a `bool` tensor if you need boolean tensor
arithmetic. The logical ufuncs are the exception: they accept booleans,
numbers, tensors, and numeric tables and return `bool` tensors. Non-numeric/non-tensor operands
raise a `numlua.<function>:` error. Incompatible broadcast shapes and unsupported
dtype combinations are reported by luatorch/ATen and forwarded as-is.

### Dtype behavior

Elementwise dtype promotion is **ATen's**, not NumPy's and not the small
`numlua.promote_types` table. For example, an `int64` tensor plus a `float32`
tensor produces `float32`, even though `numlua.promote_types("float32",
"int64")` returns `"float64"`. A `float32` plus `float64` tensor produces
`float64`.

Lua scalars are untyped, so the scalar path follows ATen/luatorch's scalar
conventions:

- an integral scalar (`2`) keeps an integer input dtype for `add`, `subtract`,
  `multiply`, `power`, `maximum`, and `minimum` (bool input follows ATen's
  scalar behavior and normally becomes `int64` here);
- a fractional scalar (`2.5`) on an integral input produces `float32`;
- floating input keeps its own dtype when combined with a scalar;
- `divide` uses ATen true division, so integer/integer division produces
  `float32`, not NumPy's usual `float64`. Integer inputs are converted to a
  floating result, so division by zero yields `inf`/`nan` rather than an error;
- both-scalar calls produce a 0-D `float32` tensor, following `numlua.array`.

Unary operations accept a tensor, numeric table, or number, and split into four
groups:

- `negative`, `abs`, and `square` preserve an integral input dtype. ATen does
  not implement `abs` or negation for `bool` tensors; those calls error;
- `sign`, `floor`, `ceil`, `trunc`, and `round` preserve numeric input dtypes;
- `sqrt`, `exp`, `log`, `log1p`, `sin`, `cos`, `tanh`, and `reciprocal`
  produce `float32` for integer/bool input and preserve `float32`/`float64`
  floating input. NumPy would normally use `float64` for integral input;
- `isinf`, `isfinite`, `isposinf`, and `isneginf` always return `bool`
  tensors. The logical ufuncs truth-test their operands and return `bool`
  tensors.
- `hypot` and `remainder` follow ATen's scalar promotion; integral inputs
  normally become `float32`, while floating input keeps its dtype.

For `maximum`/`minimum` with a scalar, numlua materializes a 0-D operand with
the input's dtype for integral scalars (or `int64` for a `bool` input) and
`float32` for fractional/non-finite scalars. This only supplies the missing
scalar overload; the comparison itself is still ATen's broadcast kernel.

There are no `out=`, `where=`, `dtype=`, or `casting=` keyword arguments, and no
separate ufunc objects. Use `numlua.astype` for an explicit result dtype.

## Linear algebra

### `numlua.dot(a, b)`

Accepts tensors, tables, or numbers as operands.

Follows NumPy's `dot` shape rules: two vectors produce the 0-D inner product,
matrix/vector and matrix/matrix products behave like `matmul`, and N-D
operands sum over the last axis of `a` and the second-to-last axis of `b`.
Mixed operand dtypes are promoted with `numlua.result_type` before ATen's
`matmul` performs the multiplication.

### `numlua.tensordot(a, b, axes)`

Accepts tensors, tables, or numbers as operands.

Contracts axes of `a` and `b`. A non-negative integer contracts the last
`axes` dimensions of `a` with the first `axes` dimensions of `b`; a
`{a_axes, b_axes}` pair contracts arbitrary 1-based axes (negative axes are
normalized, duplicates are rejected). Mixed operand dtypes are promoted with
`numlua.result_type`. Free axes retain their original order, and the result
shape is `free(a) .. free(b)`.

### `numlua.einsum(subscripts, a[, b])`

Accepts tensors, tables, or numbers as operands.

Evaluates arbitrary-operand letter-subscript expressions (one or more
operands), with explicit output such as `"ij,jk,kl->il"`, `"ij,jk->ik"`,
`"i,i->"`, `"ii->i"`, or `"...ij,...jk->...ik"`, or implicit output without
`->` (labels occurring once are sorted alphabetically, with ellipsis labels
first when present). Repeated labels within an operand extract
diagonals/traces, ellipses broadcast batch dimensions across operands, and
mixed dtypes are promoted with `numlua.result_type` as each pair is
contracted. Free output axes retain the output order. `numlua.einsum_path(
subscripts, operands[, optimize])` validates the same expressions, returns a
1-based contraction path table (pairwise chain for multiple operands), and a
short human-readable info string; `optimize` accepts `"greedy"`, `"optimal"`,
`"auto"`, or `nil`.

### `numlua.inner(a, b)`

Accepts tensors, tables, or numbers as operands.

Sums the product over the last axis of both operands and returns the leading
dimensions concatenated, matching `np.inner`. Mixed operand dtypes are promoted
with `numlua.result_type`. A 1-D pair produces a 0-D tensor; an empty last axis
produces zeros with the concatenated leading shape.

```lua
numlua.inner(numlua.array({ 1, 2 }), numlua.array({ 3, 4 })) -- 11
```

### `numlua.outer(a, b)`

Accepts tensors, tables, or numbers as operands.

Flattens both operands in C order and returns their outer product, matching
`np.outer`, promoting mixed operand dtypes with `numlua.result_type`. Scalars
become length-1 vectors, so `outer(2, 3)` is a 1x1 matrix.

### `numlua.cross(a, b[, axis])`

Accepts tensors, tables, or numbers as operands.

Computes the 3-vector cross product over a 1-based `axis`, defaulting to the
last axis. Both operands must have the same non-zero rank and length 3 on the
selected axis; batch dimensions broadcast through ATen. Mixed operand dtypes
are promoted with `numlua.result_type`; matching dtypes are preserved. NumPy's
2-component cross product is not supported.

```lua
numlua.cross(numlua.array({ 1, 2, 3 }), numlua.array({ 4, 5, 6 }))
-- {-3, 6, -3}
```

### `numlua.matmul(a, b)`

Accepts tensors, tables, or numbers as operands.

Promotes mixed operand dtypes with `numlua.result_type`, then delegates to
luatorch/ATen `matmul`, including matrix-vector, matrix-matrix, batched, and
broadcasted forms. Broadcasting behavior and shape errors are ATen's.

### `numlua.linalg`

A NumPy-shaped facade for the luatorch linear-algebra methods. It is available
as both `numlua.linalg` and `require("numlua.linalg")`. Dimensions are
**1-based**, and array results are luatorch tensors.

```lua
local la = numlua.linalg
local a = numlua.array({ { 4, 7 }, { 2, 6 } }, { dtype = "float64" })

la.det(a):item()          -- 10
la.inv(a)                 -- 2x2
la.solve(a, numlua.array({ 1, 0 }, { dtype = "float64" }))
la.norm(a)                -- 0-D Frobenius norm
local u, s, vh = la.svd(a, false)
local q, r = la.qr(a)
```

| Function | Result |
| --- | --- |
| `linalg.norm(t[, p[, dim[, keepdim]]])` | tensor/table/number; vector or matrix norm |
| `linalg.inv(t)` | tensor/table/number; inverse of a square matrix or stack |
| `linalg.det(t)` | tensor/table/number; determinant |
| `linalg.solve(a, b)` | tensor/table/number; promotes mixed dtypes and solves `a * x = b` |
| `linalg.svd(t[, full_matrices])` (tensor/table/number) | returns `U, S, Vh` for a matrix or matrix stack; `full_matrices` defaults to `true` |
| `linalg.qr(t[, mode])` (tensor/table/number) | returns `Q, R` for a matrix or stack; `mode` is `"reduced"` (default), `"complete"`, or `"r"` |
| `numlua.linalg.tensorinv(t[, ind])` | tensor/table/number; tensor pseudoinverse via reshape |
| `numlua.linalg.tensorsolve(a, b[, axes])` (tensor/table/number) | solve a reshaped tensor system with an optional permutation |
| `numlua.linalg.lu(t)` (tensor/table/number) | returns `P, L, U` for a matrix or stack |
| `numlua.linalg.lu_solve(p, l, u, b)` | tensor/table/number; solves using `P, L, U` factors |
| `numlua.linalg.svdvals(t)` | tensor/table/number; singular-value vector |
| `numlua.linalg.sqrtm(t)` | tensor/table/number; principal square root (batched; eig-based real, Newton complex) |
| `numlua.linalg.vector_norm(t[, ord[, axis[, keepdims]]])` | tensor/table/number; vector norm wrapper |
| `numlua.linalg.cholesky(t)` (tensor/table/number) | lower Cholesky factor (batched) |
| `numlua.linalg.eigvals(t)` (tensor/table/number) | general real/complex-matrix eigenvalues as complex tensors (batched) |
| `numlua.linalg.eigh(t)` (tensor/table/number) | symmetric eigenvalues/eigenvectors (batched) |
| `numlua.linalg.eig(t)` (tensor/table/number) | general real/complex-matrix eigenvalues/eigenvectors as complex tensors (batched) |
| `numlua.linalg.eigvalsh(t)` (tensor/table/number) | symmetric eigenvalues only (batched) |
| `numlua.linalg.matrix_power(t, n)` | tensor/table/number; integer matrix power (batched) |
| `numlua.linalg.cond(t[, p])` | tensor/table/number; condition number (2/-2/1/inf/fro), batched |
| `numlua.linalg.vdot(a, b)` | tensor/table/number; flattened inner product |
| `numlua.linalg.multi_dot(arrays)` | tensor/table/number elements; left-to-right product of 2-D matrices or aligned batches |
| `numlua.linalg.matrix_rank(t[, tolerance])` | tensor/table/number; SVD-based numerical rank |
| `numlua.linalg.slogdet(t)` | tensor/table/number; sign/log-absolute determinant |
| `numlua.linalg.kron(a, b)` | N-D/mixed-rank Kronecker product with promoted dtype (complex-aware) |
| `numlua.linalg.matmul(a, b)` | linalg alias for matrix multiplication |
| `numlua.linalg.matvec(a, b)` / `numlua.matvec` | matrix-vector product with batch broadcasting (array-like inputs) |
| `numlua.linalg.vecmat(a, b)` / `numlua.vecmat` | vector-matrix product with batch broadcasting (array-like inputs) |
| `numlua.matrix_transpose(t)` | swap the last two axes |
| `numlua.permute_dims(t[, axes])` | NumPy 2.0 alias for `transpose` |

`svd` accepts rectangular matrices and stacks and supports
`compute_uv=false` to return only singular values. `qr` returns the ATen shapes
for the chosen mode. `inv`, `det`, `slogdet`, `cholesky`, `eigh`, `eigvalsh`, `svd`,
`svdvals`, `lu`, and `matrix_power` accept leading batch dimensions. Non-floating
real inputs to `inv`/`det`/`slogdet`/`cond`/`solve`/`lstsq`/`tensorsolve`/`qr`/
`lu`/`lu_solve`/`svd`/`svdvals`/`pinv`/`matrix_rank`/`cholesky`/`eigh`/
`eigvalsh` are promoted to `float64`; complex inputs keep their complex dtype
for ATen-backed operations (`inv`/`det`/`slogdet`/`cond`/`solve`/`lstsq`/
`tensorsolve`/`qr`/`svd`/`svdvals`/`pinv`/`matrix_rank`/`cholesky`/
`matrix_power`), `eigh`/`eigvalsh` solve Hermitian complex matrices with real
eigenvalues and complex unitary eigenvectors (and `eigvalsh` returns one
eigenvalue tensor); `lu` supports complex matrices via partial-pivoting LU. `cond` returns a real dtype for
complex inputs; `slogdet` returns a complex sign tensor and real log-absolute
determinant for complex matrices. Mixed
matrix/right-hand-side pairs use `numlua.result_type` first (and then `float64`
when the common dtype is neither floating nor complex). Singular systems and shape errors are reported by luatorch/ATen; the
facade adds clear errors for non-tensors, non-square inverses/determinants,
zero dimensions, and mismatched `solve` shapes. `eig` and `eigvals` operate on
real and complex square matrices (batched), promote non-floating real dtypes to
`float64`, preserve `complex64`/`complex128` for complex inputs, and return
luatorch complex tensors; eigenvectors are columns of the returned complex
matrix. Complex inputs use shifted QR iterations with inverse-iteration
eigenvectors.

Additional matrix helpers:

| Function | Result |
| --- | --- |
| `linalg.pinv(t[, rcond])` (tensor/table/number) | Moore-Penrose pseudoinverse via SVD (batched) |
| `linalg.lstsq(a, b[, rcond])` (tensor/table/number) | minimum-norm least-squares solution (batched) |
| `linalg.matrix_norm(t[, ord[, keepdims[, axis]]])` (tensor/table/number) | `"fro"` (default; `"f"` alias), `"nuc"`, `1`, `-1`, `2`, `-2`, infinity, or `-infinity` (batched; optional keepdims/axis pair) |

`matvec`/`vecmat` use the last matrix/vector dimensions, promote mixed operand
dtypes with `numlua.result_type`, and broadcast batch axes. `solve` promotes
mixed matrix/right-hand-side dtypes before delegating to ATen.
`matrix_transpose` requires at least 2-D input; `permute_dims` shares
`transpose` axis validation. `matrix_norm` returns a 0-D tensor for a matrix
and a batch tensor for stacks; an optional axis pair selects the two matrix
axes and `keepdims` preserves them as size 1.
`ord=2` is the spectral norm (largest singular value), `ord=-2` the smallest
singular value, and `"nuc"` the nuclear norm; all three use the SVD. `"fro"` is
the default Frobenius norm, and the remaining orders follow NumPy's max/min
absolute column- or row-sum rules. Unsupported orders raise a
`numlua.linalg.matrix_norm:` error.
`vdot` flattens both operands first, promotes mixed dtypes, and conjugates
the first operand for complex inputs (NumPy's Hermitian inner product). `multi_dot`
promotes all operands to a common dtype and multiplies left-to-right, accepting
either 2-D matrices or matching batch shapes. `matrix_rank` uses the SVD with an optional absolute
tolerance and accepts batches. `slogdet` returns `sign, logabsdet` as Lua
numbers for a single matrix and as tensors for batches. `kron` supports 1-D and
2-D operands and promotes mixed dtypes with `numlua.result_type`.
`cholesky` requires a positive-definite square matrix. `eigh` returns
eigenvalues, eigenvectors and `eigvalsh` returns only the eigenvalues;
both require symmetric input. `eig`/`eigvals` return complex tensors for general
real matrices. `matrix_power` accepts integer exponents
(including zero and negatives). `cond` supports `p = 2` (default), `-2`, `1`,
`infinity`, and `"fro"` and accepts batches; singular matrices return `inf` for
1/inf/fro. `solve`/`qr`/`lu_solve`/`pinv`/`lstsq` also accept leading
batches.
`sqrtm` computes the principal square root of real square matrices using the
`eig` decomposition (batched), returning real tensors when the result is real
to numerical precision and complex tensors otherwise; complex square matrices
use a complex Newton iteration and return complex tensors.
`tensorinv`/`tensorsolve` reshape tensor systems into matrix pinv/solve
operations. `lu` returns the ATen `P, L, U` factors, `lu_solve` solves a
vector/matrix right-hand side from those factors, `svdvals` returns the
singular-value vector, and `vector_norm` delegates to `norm`.

`lstsq` uses the SVD pseudoinverse; it is a convenience wrapper, not a LAPACK
driver.

## Array layout and selection

These functions are 1-based and return luatorch tensors:

| Function | Notes |
| --- | --- |
| `numlua.swapaxes(t, axis1, axis2)` | interchange two axes (view); negative axes accepted |
| `numlua.moveaxis(t, source, destination)` | move one or more axes (view); accepts axis tables |
| `numlua.atleast_1d(...)` / `atleast_2d` / `atleast_3d` | add size-1 dimensions (view); one result per input |
| `numlua.resize(t, shape)` | tensor/table/number; zero-fill/truncate to a new shape (materialized) |
| `numlua.diag(v[, k])` | tensor/table/number; construct from a vector or extract a diagonal (materialized) |
| `numlua.diagflat(t[, k])` | tensor/table/number; flatten and construct a diagonal matrix (materialized) |
| `numlua.diagonal(t[, offset[, axis1[, axis2]]])` | tensor/table/number; extract a diagonal (view for numeric input) |
| `numlua.trace(t[, offset[, axis1[, axis2]]])` | tensor/table/number; sum the selected diagonal, keeping batch axes |
| `numlua.tril(t[, k])` / `numlua.triu(t[, k])` | tensor/table/number; zero one triangle of the last two axes (materialized) |
| `numlua.split(t, sections[, axis])` | tensor/table/number; split along an axis; 1-based boundary tables (views) |
| `numlua.array_split(t, sections[, axis])` | split into unequal sections (views) |
| `numlua.vstack` / `hstack` / `dstack` / `column_stack` / `row_stack` | NumPy stacking wrappers over `concatenate` |
| `numlua.append(t, values[, axis])` | flattened or axis concatenation (new tensor) |
| `numlua.hsplit` / `vsplit` / `dsplit` | NumPy column/row/depth splitters (views) |
| `numlua.broadcast_to(t, shape)` | broadcast view of a tensor/table/number; NumPy-compatible right alignment |
| `numlua.broadcast_arrays(...)` | returns multiple broadcast views |
| `numlua.broadcast_shapes(...)` | pure right-aligned shape arithmetic; returns a Lua table |
| `numlua.lib.stride_tricks.as_strided(t, sizes, strides[, offset])` | raw strided view with unsafe bounds (NumPy-style) |
| `numlua.tile(t, reps)` | tensor/table/number; repeat whole blocks (materialized); `reps` is a number or table |
| `numlua.repeat_(t, repeats[, axis])` | tensor/table/number; repeat elements (materialized); `numlua["repeat"]` is the same function |
| `numlua.flip(t[, axis])` | tensor/table/number; reverse one axis, a table of axes, or all axes when omitted (materialized) |
| `numlua.fliplr(t)` | tensor/table/number; reverse axis 2; requires at least 2-D (materialized) |
| `numlua.flipud(t)` | tensor/table/number; reverse axis 1; requires at least 1-D (materialized) |
| `numlua.rot90(t[, k[, axes]])` | tensor/table/number; quarter-turn rotation (materialized; `k = 0` returns the input) |
| `numlua.roll(t, shift[, axis])` | tensor/table/number; cyclic shift; shift/axis may be tables |
| `numlua.rollaxis(t, axis[, start])` | tensor/table/number; move one axis (view) |
| `numlua.pad(t, pad_width[, mode[, value[, reflect_type]]])` | tensor/table/number; modes `"constant"`, `"edge"`, `"empty"`, `"linear_ramp"`, `"maximum"`, `"mean"`, `"median"`, `"minimum"`, `"reflect"`, `"symmetric"`, and `"wrap"`; `value` is mode-specific; `reflect_type` is `"even"`/`"odd"`; `mode` may be a per-axis table or a callable `(vector, before, after)` (materialized) |
| `numlua.diff(t[, n[, axis[, prepend[, append]]]])` | tensor/table/number; default axis is the last; optional edge values |
| `numlua.ediff1d(t[, to_end[, to_begin]])` | tensor/table/number; flatten, difference, and add optional edges |
| `numlua.gradient(t[, spacing[, axis[, options]]])` | tensor/table/number; edge/central differences; `options.edge_order` is 1 or 2 |
| `numlua.cumsum(t[, axis])` / `numlua.cumprod` | tensor/table/number; flatten when `axis` is omitted |
| `numlua.argsort(t[, axis[, descending[, stable]]])` | tensor/table/number; 1-based indices; at least 1-D input |
| `numlua.msort(t)` | sort along the first axis |
| `numlua.sort(t[, axis[, descending[, stable]]])` | tensor/table/number; sorted values; last axis by default |
| `numlua.sort_complex(t)` | lexicographically sorted complex array (always complex output) |
| `numlua.unique(t[, options])` | unique values (sorted or `sorted=false`), optionally with index/inverse/counts |
| `numlua.nonzero(t)` | one 1-based coordinate tensor per input axis |
| `numlua.argwhere(t)` | `(N, ndim)` int64 matrix of 1-based non-zero coordinates |
| `numlua.take(t, indices[, axis[, mode]])` | `indices` may be a number/table/tensor; flatten when `axis` is omitted; `mode` is `"raise"`/`"wrap"`/`"clip"` |
| `numlua.take_along_axis(t, indices[, axis])` | tensor/table/number; per-slice 1-based selection; indices may be a tensor/table; flattens when `axis` is omitted |
| `numlua.put_along_axis(t, indices, values, axis)` | per-slice in-place assignment; indices may be a tensor/table |
| `numlua.delete(t, obj[, axis])` | tensor/table/number; remove 1-based/negative indices, a boolean mask, or a `numlua.slice` (new tensor) |
| `numlua.slice(start, stop[, step])` | 1-based inclusive slice object for `delete` |
| `numlua.s_(...)` / `numlua.index_exp(...)` | aliases for `numlua.slice` (1-based inclusive) |
| `numlua.insert(t, positions, values[, axis])` | tensor/table/number; insert at one or more 1-based positions or a `numlua.slice` |
| `numlua.trim_zeros(t[, trim[, axis]])` | trim leading/trailing all-zero slices on all or selected axes |
| `numlua.apply_along_axis(func, axis, t[, ...])` | tensor/table/number; call `func` on each 1-D slice along `axis` (materialized) |
| `numlua.apply_over_axes(func, t, axes[, ...])` | tensor/table/number; apply `func` over axes, restoring each reduced axis |
| `numlua.put(t, indices, values[, mode])` | tensor/table/number; flat in-place writes; modes `"raise"`, `"wrap"`, `"clip"` |
| `numlua.flatnonzero(t)` | 1-based flat indices of non-zero entries |
| `numlua.partition(t, kth[, axis])` | sorted values satisfying the kth contract |
| `numlua.argpartition(t, kth[, axis])` | sorted indices satisfying the kth contract |
| `numlua.indices(dimensions[, opts])` | 1-based coordinate grid; `sparse` returns one tensor per axis |
| `numlua.diag_indices(n[, ndim[, opts]])` | diagonal coordinate vectors |
| `numlua.tril_indices(n[, k[, m[, opts]]])` / `triu_indices` | triangular coordinate vectors |
| `numlua.diag_indices_from(t)` / `tril_indices_from` / `triu_indices_from` | tensor/table/number; shape-derived coordinate vectors |
| `numlua.ravel_multi_index(coords, dims[, order[, mode]])` | 1-based coordinates to 1-based flat indices; `mode` is `raise`/`wrap`/`clip` |
| `numlua.unravel_index(indices, dims[, order])` | 1-based flat indices to coordinate tensors |

`numlua.diff` prepend/append values may be numbers (filling one slice) or
tensors/tables with the input's rank and matching non-axis dimensions.
`numlua.ediff1d` always flattens its input in C order first.

`numlua.broadcast_shapes(...)` accepts shape tables (including `{}` for a 0-D
shape) and returns the broadcast result table without allocating a tensor.

`numlua.ravel_multi_index(coords, dims[, order[, mode]])` and
`numlua.unravel_index(indices, dims[, order])` convert between 1-based
coordinate vectors and 1-based flat indices. `order` is `"C"` (default) or
`"F"`; `mode` is `"raise"` (default), `"wrap"`, or `"clip"` for
out-of-range coordinates. Coordinate and result tensors use `int64`.

`numlua.partition(t, kth[, axis])` and `numlua.argpartition(t, kth[, axis])`
return fully sorted values/indices; this satisfies `np.partition`'s kth-position
contract, though the order of other elements differs. `kth` may be a number or
a table of 1-based positions; negative positions count from the end.

`numlua.indices(dimensions[, opts])` returns a `(ndim, d1, ..., dn)` tensor of
1-based coordinates. With `opts.sparse = true`, it returns `ndim` tensors with
singleton axes away from each tensor's own axis, like `np.indices`. `numlua.diag_indices`, `numlua.tril_indices`, and
`numlua.triu_indices` return 1-based coordinate tensors for diagonal and
triangular positions; `opts.dtype` selects an integer dtype.
`numlua.diag_indices_from(t)`, `numlua.tril_indices_from(t[, k])`, and
`numlua.triu_indices_from(t[, k])` derive those coordinates from the input
shape; `diag_indices_from` uses the smallest dimension and works for N-D
inputs, while the triangular variants require a 2-D input. Inputs may be
tensors, tables, or numbers.
`numlua.mask_indices(n, mask_func[, k])` calls `mask_func` on an `n x n` ones
tensor (passing `k` when supplied), truth-tests the returned mask, and returns
the selected row/column coordinates.

`numlua.digitize(x, bins[, right])` returns 1-based insertion positions
relative to a sorted 1-D `bins` tensor; `right = true` uses right-side
insertion. This is `searchsorted`'s 1-based result and differs from NumPy's
0-based `digitize`.

`numlua.gradient(t[, spacing[, axis[, options]]])` computes first-order edge differences
and second-order central interior differences along every axis, or along a
1-based `axis` number/table. `spacing` may be a uniform number, a 1-D table or
tensor of coordinates for one selected axis, or a table/tensor with one
spacing per selected axis; coordinate tables may also be supplied per axis.
Coordinate values must be 1-D, match the axis size, and not repeat a position;
uniform spacings must be finite and non-zero. `options.edge_order` may be `1`
(default) or `2`; second-order edges use three-point one-sided formulas and
need at least three elements. Floating input keeps its dtype, integer/bool input
promotes to `float64`, while complex input keeps its complex dtype. With
`axis = nil`, a 1-D input returns one tensor and higher-rank input returns a
table in axis order; an integer
`axis` returns one tensor and an axis table returns a table in the requested
order. Every selected axis needs at least two elements.

```lua
local t = numlua.array({ 1, 4, 9, 16 }, { dtype = "float64" })
numlua.gradient(t)               -- {3, 4, 6, 7}
numlua.gradient(t, 2)            -- {1.5, 2, 3, 3.5}
numlua.gradient(t, {0, 1, 3, 6}) -- coordinate spacing
```

`broadcast_to` and `broadcast_arrays` follow NumPy's right-aligned rules,
including 0-D inputs and zero-size axes. `broadcast_to`, `broadcast_arrays`,
and `broadcast` also accept numbers and numeric tables. A size-1 axis
broadcast against a zero-size axis produces a zero-size result, while mismatched non-1 axes raise
`numlua.broadcast_arrays: incompatible shapes ...`. `take` accepts integer
numbers, Lua tables, or integer index tensors (`int64`, `int32`, `int16`,
`int8`, or `uint8`). The index tensor
may have any rank, following NumPy's result-shape rule: the selected axis is
replaced by the index shape, a 0-D index removes that axis (a scalar result
when no axis is given), and an N-D index contributes all of its dimensions.
With no axis, the input is flattened in C order first and the result has
exactly the index shape. Empty index tensors are allowed, including empty N-D
shapes. Negative indices count from the end (`-1` is the last element), while
`0`, values below `-size`, and values above `size` raise a `numlua.take:`
error in the default `"raise"` mode; `"wrap"` and `"clip"` normalize those
indices instead. Range errors name the offending index, the axis or flattened
input, and its size. Selecting with non-empty indices from an empty tensor or empty axis
also raises. 0-D and non-contiguous inputs are flattened in C order before
selection. All selections are 1-based.

`numlua.argsort(t[, axis[, descending[, stable]]])` accepts a tensor, table, or
number and returns 1-based indices
along `axis`
(the last axis by default). Complex values are ordered lexicographically by
real part, then imaginary part (NumPy's complex ordering). `descending` is a
numlua extension; when provided it must be a boolean or `nil`, so a typo such
as `1` or `"true"` raises an error instead of silently sorting ascending.

`numlua.sort(t[, axis[, descending[, stable]]])` accepts a tensor, table, or
number and returns the sorted values,
using the last axis by default like `np.sort`; complex tensors use
lexicographic real-then-imaginary ordering. `axis` may be negative. Passing
`descending = true` is a numlua extension that matches
`numlua.argsort(t, axis, true)`, and the result owns independent storage.
`stable = true` preserves original tie order and materializes indices per
slice. `kind` accepts `"quicksort"`, `"mergesort"`, `"heapsort"`, or
`"stable"`; `"stable"`/`"mergesort"` enable the tie-preserving path, and a
string in the `stable` slot is also interpreted as `kind`.
Inputs below 1-D are rejected, matching `argsort`; use `numlua.ravel` first if a
flat sort is wanted.

```lua
local a = numlua.array({ { 3, 1, 2 }, { 6, 4, 5 } })
numlua.sort(a)          -- {{1, 2, 3}, {4, 5, 6}}
numlua.sort(a, 2, true) -- {{3, 2, 1}, {6, 5, 4}}
```

`numlua.roll(t, shift[, axis])` accepts a tensor, table, or number and shifts
cyclically; a table of shifts may be
paired with a table of axes, and a scalar shift broadcasts over an axis table.
`numlua.rollaxis(t, axis[, start])` accepts a tensor, table, or number and
moves one axis to a 1-based destination
position and returns a view; negative destinations count from `ndim + 1`. `numlua.msort(t)` sorts along the first axis.

`numlua.unique(t[, options])` flattens the input in C order and returns the
sorted unique values by default. The input may be 0-D; the default result is
1-D. The optional `options` table accepts `return_index`, `return_inverse`, and
`return_counts` booleans plus `axis`. With `axis`, slices along that 1-based
axis are compared lexicographically and deduplicated; the values keep the input
rank and the reduced axis has one entry per unique slice. `index` contains the
1-based position along the axis of the first occurrence of each unique slice;
`inverse` has length `size(axis)` and maps each original slice to its 1-based
slot; `counts` gives each slice's multiplicity. Values keep the input dtype,
index results are `int64`, and requested results follow NumPy's fixed order:
`values[, index[, inverse[, counts]]]`. Unknown options, non-boolean flags, and
invalid axes raise a `numlua.unique:` error. `equal_nan = true` collapses NaNs
in the flat form and treats NaN-containing rows as equal along an axis.
`sorted = false` preserves first-occurrence order while keeping the same
index/inverse/count conventions. Complex values are compared lexicographically
by real then imaginary part (including slice-wise `axis` deduplication);
`equal_nan = true` collapses complex entries with NaN components.

```lua
local a = numlua.array({ { 3, 1, 2 }, { 3, 2, 1 } })
local values, index, inverse, counts = numlua.unique(a, {
  return_index = true,
  return_inverse = true,
  return_counts = true,
})
-- values  = {1, 2, 3}
-- index   = {2, 3, 1}
-- inverse = {{3, 1, 2}, {3, 2, 1}}
-- counts  = {2, 2, 2}
```

### `numlua.unique_values(t[, axis[, equal_nan[, sorted]]])`, `numlua.unique_counts(t[, axis[, equal_nan[, sorted]]])`, `numlua.unique_inverse(t[, axis[, equal_nan[, sorted]]])`, `numlua.unique_all(t[, axis[, equal_nan[, sorted]]])`

NumPy 2.0 convenience wrappers over `numlua.unique`. `unique_values` returns
values; `unique_counts` returns `values, counts`; `unique_inverse` returns
`values, inverse`; `unique_all` returns `values, index, inverse, counts`.
The optional `axis` is 1-based; `sorted = false` preserves first-occurrence
order.

### `numlua.concat(tensors[, axis])`

Alias for `numlua.concatenate` with the same 1-based axis handling; the default
axis is the first one.

### `numlua.vecdot(a, b[, axis])`

Accepts tensors, tables, or numbers as operands.

Promotes mixed operand dtypes with `numlua.result_type`, broadcasts the
operands, conjugates the first operand when complex (NumPy's Hermitian vector
dot product), multiplies elementwise, and sums along the selected 1-based axis
(the last axis by default).

### `numlua.unstack(t[, axis])`

Accepts a tensor, table, or number.

Returns a Lua table of slices along `axis` (default first axis), removing that
dimension from each slice.

### `numlua.lib.stride_tricks.as_strided(t, shape, strides[, storage_offset])`

Creates a raw strided view over a tensor/table/number using element-count
`shape` and `strides` tables of equal length; `storage_offset` is 0-based and
defaults to the input offset. Bounds are not checked, matching NumPy's
`stride_tricks.as_strided` contract. The same module exposes
`sliding_window_view`, `broadcast_to`, `broadcast_arrays`, and
`broadcast_shapes` aliases.

### `numlua.lib.array_utils.normalize_axis_index(axis, ndim[, message_prefix])`, `normalize_axis_tuple(axis, ndim[, argname[, allow_duplicate]])`, `byte_bounds(t)`

Axis normalization uses the facade's 1-based convention: `normalize_axis_index`
accepts a non-zero axis (negative counts from the end) and returns the
normalized 1-based axis; `normalize_axis_tuple` accepts a number or table,
returns a table of normalized axes, and rejects duplicates unless
`allow_duplicate` is true. `byte_bounds(t)` returns the low/high byte
addresses of a contiguous tensor/table/number (via luatorch's pointer helper);
non-contiguous views require materializing with `contiguous()` first.

### `numlua.lib.tracemalloc_domain`, `numlua.lib.add_docstring(obj, docstring)`, `numlua.lib.add_newdoc(place, obj, doc)`

`tracemalloc_domain` is the NumPy compatibility constant `389047`.
`add_docstring` validates a string docstring and stores it in `__doc__` when
`obj` is a table (functions are accepted as no-ops). `add_newdoc` resolves a
named entry in a place table or `numlua` namespace, stores `__doc__` when the
target is a table, and otherwise records the text in `numlua._docstrings` under
`place.name`.

### `numlua.lib.introspect.opt_func_info([func_name[, signature]])`

Validates optional string arguments and returns an empty table because the
facade has no CPU-dispatched ufunc kernels to introspect.

### `numlua.lib.scimath` (`numlua.emath`)

Complex-branch math helpers `sqrt`, `log`, `log2`, `log10`, `logn(n, x)`,
`power(x, p)`, `arccos`, `arcsin`, and `arctanh`. Real inputs stay real when
their domain is valid; negative inputs (or `|x| > 1` for inverse trig) are
converted to a complex tensor with the smallest supported precision
(`complex64` for small/float32 dtypes, otherwise `complex128`) and evaluated
with principal complex branches. `power` promotes negative exponents to
`float64`. `numlua.emath` is an alias of `numlua.lib.scimath`.

### `numlua.lib.Arrayterator(var[, buf_size])`, `numlua.flatiter(t)`

`Arrayterator` wraps a tensor for buffered block iteration over sub-arrays.
Fields include `var`, `buf_size`, `start`, `stop`, `step`, `shape`, `ndim`, and
`size` (1-based inclusive bounds internally). `:tensor()` materializes the
current view, `:slice(axis, start[, stop[, step]])` returns a sub-iterator
using 1-based bounds relative to the current shape, `:blocks()` returns an
iterator yielding blocks of at most `buf_size` elements (greedy partitioning
from the last axis, mirroring NumPy's Arrayterator), and `:flat()` yields
individual values. Negative slice bounds count from the end; positive steps
only and empty slices are rejected. `numlua.flatiter(t)` returns a callable
iterator object yielding the flattened C-order elements of a
tensor/table/number when called (`it()`) or via `it:next()`. It exposes the
original `base` tensor, a 0-based cursor `index` (number of elements already
returned), `it:reset()` to rewind, and `it:copy()` for an independent iterator
at the same cursor position.

### `numlua.shares_memory(a, b)` / `numlua.may_share_memory(a, b)`

`may_share_memory` checks whether the byte-bound intervals of two contiguous
tensors overlap (conservative). `shares_memory` returns false immediately for
disjoint bounds, handles contiguous operands exactly, enumerates element
intervals for small strided cases, and conservatively reports true for large
overlapping non-contiguous cases. Non-contiguous operands need materialization
before byte-range inspection.

### `numlua.sliding_window_view(t, window[, axis])`

Builds a materialized tensor of overlapping windows. `window` may be a
positive integer or a table of window sizes; `axis` may be a number or a table
of 1-based axes (default: trailing axes). The output appends one dimension per
window size. Windows larger than their axes, duplicate axes, and mismatched
window/axis lengths are rejected.

### `numlua.broadcast(...)`

Returns broadcast metadata `{ shape, ndim, numiter, iter, reset }` for the
supplied tensors, tables, or numbers. `iter` yields one table of broadcast values per position.

### `numlua.nditer(t[, options])`

Accepts a tensor, table, or number.

Returns an iterator closure and a reset function. By default it yields scalar
values in C order; `options.order = "F"` uses Fortran order, and
`options.multi_index = true` returns `value, coordinates` with 1-based axes.

`numlua.intersect1d(left, right[, assume_unique[, return_indices]])`,
`numlua.setdiff1d`, and `numlua.setxor1d` return sorted 1-D unique set results;
`assume_unique = true` skips deduplication of the inputs.
`return_indices = true` makes `intersect1d` return `values, left_indices,
right_indices`, `setdiff1d` return `values, left_indices`, and `setxor1d`
return `values, indices`; indices are 1-based into the left input followed by
the right input. `numlua.union1d` does not take those flags. Complex set inputs are promoted to
a common complex dtype and compared/returned in lexicographic order.
`numlua.isin(element,
test_elements[, invert])` returns a boolean mask with `element`'s shape;
`numlua.in1d` is the flattened form.

`numlua.nonzero(t)` returns one `int64` coordinate tensor per input axis,
matching `np.nonzero` with 1-based coordinates. The input must be at least 1-D;
columns are enumerated in C order. Because the number of return values depends
on the input rank, assign one variable per axis (for example
`local rows, columns = numlua.nonzero(a)`). `numlua.argwhere(t)` returns the
same coordinates as a single `(N, ndim)` `int64` matrix, including `(0, ndim)`
for empty input. Both functions treat NaN and any non-zero value as non-zero.
Use `numlua.flatnonzero` for a flat index vector or for 0-D input.

```lua
local a = numlua.array({ { 0, 2, 0 }, { 3, 0, 4 } })
local rows, columns = numlua.nonzero(a)
-- rows    = {1, 2, 2}
-- columns = {2, 1, 3}
numlua.argwhere(a) -- {{1, 2}, {2, 1}, {2, 3}}
```

`numlua.take_along_axis(t, indices[, axis])` is the per-slice companion to
`take`, matching `np.take_along_axis`. `indices` may be an integer tensor or
integer Lua table with the same rank as `t`; tensor indices use the usual
integer dtypes (`int64`, `int32`, `int16`, `int8`, or `uint8`). `axis`
selects the axis to index; when it is
omitted or `nil`, both operands are flattened in C order and `indices` must be
1-D. Non-axis dimensions may match or be 1 in either operand, following
NumPy's broadcasting rule, and the length along `axis` comes from `indices`; it
need not equal the input's length. Indices are 1-based and negative values
count from the end; `0` and values outside `-size .. size` raise a
`numlua.take_along_axis:` error. The result has the broadcast shape and owns
independent storage.

```lua
local a = numlua.array({ { 10, 30, 20 }, { 60, 40, 50 } })
numlua.take_along_axis(a, numlua.argsort(a, 2), 2)
-- {{10, 20, 30}, {40, 50, 60}}
```

`numlua.apply_along_axis(func, axis, t[, ...])` mirrors
`np.apply_along_axis` for Lua callbacks; `t` may be a tensor, table, or
number. `axis` is required and 1-based; it may
be negative. `func` receives a 1-D view of each slice along `axis`, followed by
any extra arguments, and must return a scalar or a 1-D result as a luatorch
tensor, Lua number, boolean, or Lua table. Returning a tensor with rank greater
than one, mixing scalar and 1-D results, or changing the result length between
calls raises a `numlua.apply_along_axis:` error. Callback errors propagate
unchanged.

The result follows NumPy's shape rule: the non-axis input dimensions come
first, and a 1-D callback result appends its length after them. A scalar
callback therefore removes the axis, a 1-D input with a scalar callback
produces a 0-D tensor, and a 1-D callback on a 1-D input produces a 1-D result.
Slices are visited in C order, with the last non-axis dimension varying
fastest. The output dtype is taken from the first callback result; later
results are cast to it. The output owns independent storage, so callbacks may
return views of the input without aliasing the source.

An empty selected axis is allowed and calls `func` on an empty 1-D slice. A
zero-size non-axis dimension has no slices, so there is no first result from
which to infer a result shape or dtype; that case raises a
`numlua.apply_along_axis:` error instead of guessing.

```lua
local rows = numlua.array({ { 1, 2, 3 }, { 4, 5, 6 } })
numlua.apply_along_axis(function(row) return numlua.flip(row, 1) end, 2, rows)
-- {{3, 2, 1}, {6, 5, 4}}
numlua.apply_along_axis(function(row) return numlua.sum(row) end, 1, rows)
-- {5, 7, 9}
```

`numlua.apply_over_axes(func, t, axes[, ...])` mirrors `np.apply_over_axes`
for Lua callbacks; `t` may be a tensor, table, or number. `axes` is a 1-based axis or a table of axes; entries may be
negative and may repeat. The axes are applied in order to the current value,
and `func` is called as `func(value, axis, ...)` with the normalized 1-based
axis and any extra positional arguments (the extra arguments are a numlua
extension; NumPy forwards none).

The callback follows `apply_along_axis`'s return spellings: a luatorch tensor,
Lua number, boolean, or Lua table. The rank rule matches NumPy. A result with
the same rank as the current value is used unchanged, which supports
keepdims-style reductions and same-shape callbacks such as `numlua.cumsum`. A
result with one fewer dimension is re-expanded with a size-1 axis at the same
1-based position, so ordinary reductions such as `numlua.sum` behave like a
`keepdims` reduction. Any other rank difference raises a
`numlua.apply_over_axes:` error; 0-D input is rejected because there is no axis
to apply. An empty `axes` table returns the input unchanged.

Because every reduced axis is restored, the result has the same rank as the
input (before any same-rank callback changes sizes). Reductions over a zero-size
axis therefore produce a size-1 axis, not an error. Callback errors propagate
unchanged. The helper delegates each call to the callback, so result storage and
dtype follow whatever the callback returns; a callback that returns a view can
keep the result aliased to the input.

```lua
local cube = numlua.arange(24):reshape(2, 3, 4)
numlua.apply_over_axes(numlua.sum, cube, { 1, 2 })
-- shape {1, 1, 4}, a keepdims-style sum over the first two axes
numlua.apply_over_axes(numlua.sum, cube, { -1 })
-- shape {2, 3, 1}
numlua.apply_over_axes(numlua.cumsum, cube, { 3 })
-- shape {2, 3, 4}, equal to numlua.cumsum(cube, 3)
```

`numlua.put(t, indices, values[, mode])` is the assignment counterpart to
`take`. It writes into the flattened elements selected by 1-based `indices`,
mutates `t` in place, and returns `t`; clone first if a copy is wanted.
Indices may be an integer tensor (`int64`, `int32`, `int16`, `int8`, or
`uint8`), a number, or a nested Lua table of integers. Index values must be
finite integers: NaN and infinities are rejected in every mode. Values may be a
tensor, number, boolean, or nested Lua table; they are flattened in C order and
reused cyclically when there are fewer values than indices, matching `np.put`.
Duplicate indices are applied in order, so the last write wins.

`mode` controls indices outside `1 .. t:numel()`:

| mode | behavior |
| --- | --- |
| `"raise"` (default) | error naming the offending index |
| `"wrap"` | wrap cyclically, so `0` selects the last element and `numel + 1` selects the first |
| `"clip"` | clamp to the first or last element |

Because the facade is 1-based, `0` and negative indices are out of range in
`"raise"` mode. Values are cast to the target dtype: booleans become `1`/`0`
for numeric targets, numeric values truth-test for a `bool` target, and
fractional values truncate toward zero for integer targets. Putting into an
empty tensor with non-empty indices, using empty values with non-empty indices,
or passing a non-finite index raises a `numlua.put:` error.

```lua
local t = numlua.arange(6)                      -- {0, 1, 2, 3, 4, 5}
numlua.put(t, { 1, 6 }, { 10, 60 })            -- {10, 1, 2, 3, 4, 60}
numlua.put(t, { 8 }, -1, "wrap")               -- writes index 2
numlua.put(t, { 99 }, 0, "clip")               -- writes index 6
```

`numlua.copyto(destination, source[, where[, casting]])` broadcasts and casts
`source` into the existing destination tensor (or a converted table
destination) and returns it; with `where`,
only masked positions are copied. `casting` defaults to `"unsafe"` for
backward compatibility and accepts the same modes as `can_cast`. `putmask`, `place`, and `fill_diagonal` accept tensors, tables, or numbers
for their input (and `putmask`/`place` also for the mask). `numlua.putmask(t, mask, values)` writes `values` where
`mask` is true (using `where` broadcasting), mutates `t`, and returns it.
`numlua.place(t, mask, values)` fills the masked flat positions, cycling the
values, and returns `t`. `numlua.fill_diagonal(t, value[, wrap])` writes a
scalar to the last-two-axis diagonal of an N-D tensor; `wrap = true` repeats
the diagonal across tall matrices.

`numlua.put_along_axis(t, indices, values, axis)` is the per-slice counterpart
of `put`: `indices` may be an integer tensor or table and must have the same
rank as `t`, non-axis dimensions may
match or be 1 in either operand, and the selected axis length comes from
`indices`. Values may be scalar/one-element or match the indices/broadcast
shape; they are cast to the input dtype. Negative indices count from the end,
the input is mutated, and `t` is returned.

`numlua.delete(t, obj[, axis])` returns a new tensor with the selected indices
removed. With no axis the input is flattened first; otherwise slices are
removed along the 1-based axis. `obj` may be an integer, a table/tensor of
integers, negative indices, a boolean mask with one entry per axis position, or
a `numlua.slice(start, stop[, step])` object. Slice bounds are 1-based and
inclusive; negative bounds count from the end.

### `numlua.slice(start, stop[, step])`

Builds a 1-based inclusive slice object accepted by `numlua.delete`. `step`
defaults to 1 and must be a non-zero integer; negative steps are supported.

`numlua.insert(t, positions, values[, axis])` returns a new tensor with
`values` inserted at one or more 1-based positions or a `numlua.slice`
(`size + 1` appends; negative positions count from the end). Insert slices may
include `size + 1` and default to all positions through the append position. A scalar payload broadcasts over
multiple positions; otherwise the payload length/axis must match the number of
positions. With no axis both operands are flattened. With an axis, `values`
must match the input rank and non-axis dimensions.

`mode` may be a table with one mode per axis, applied in axis order, or a Lua
callable invoked with each 1-D slice plus `before`/`after` padding widths. The
callable must return a tensor/table of length `before + size + after`.
`pad_width` follows NumPy's common forms: a number pads every axis equally, a
`{before, after}` pair pads every axis with that pair, and a table of per-axis
pairs pads each axis separately. `"edge"` repeats the first and last values,
`"empty"` leaves the padding uninitialized while copying the original center,
`"reflect"` mirrors without repeating the edge, `"symmetric"` mirrors with the
edge included, and `reflect_type = "odd"` reflects around the edge value
(`2*edge - value`), and `"wrap"` repeats each axis cyclically, accepting widths
larger than the axis. `"linear_ramp"` fills each side with a linear ramp from
`value` to the adjacent edge value, excluding the edge itself, so it matches
`np.pad(..., mode="linear_ramp")`. `"maximum"`, `"mean"`, `"median"`, and
`"minimum"` fill each side with that statistic of the axis. Statistic modes
apply axes in order, so a later axis sees the padding added to earlier axes
(the NumPy corner rule). Zero-size axes can be extended only with
`"constant"`; `"wrap"` may leave an empty axis at zero width but cannot extend
it.

The optional `value` argument is mode-specific and follows NumPy's keyword
forms with 1-based axes:

| mode | `value` |
| --- | --- |
| `"constant"` (default) | `constant_values`; defaults to `0` |
| `"linear_ramp"` | `end_values`; defaults to `0` |
| `"maximum"`, `"mean"`, `"median"`, `"minimum"` | `stat_length`; defaults to the whole axis |
| `"edge"`, `"reflect"`, `"symmetric"`, `"wrap"` | not accepted |

For `constant_values` and `end_values`, a number fills every side, a
`{before, after}` pair broadcasts over every axis, and a table with one entry
per axis gives each axis its own number or pair. `stat_length` uses the same
forms with positive integers; a length larger than the axis is clamped to the
axis, and the statistic is computed from the first or last `stat_length`
values on that side. Integer end values and statistics round half to even
before the result is cast back to the input dtype, matching NumPy; bool input
supports every statistic mode.

```lua
local v = numlua.array({ 1, 2, 3 })
numlua.pad(v, { 1, 2 }, "constant", { 9, 8 })
-- {9, 1, 2, 3, 8, 8}
numlua.pad(v, 2, "wrap")
-- {2, 3, 1, 2, 3, 1, 2}
numlua.pad(v, 2, "maximum")
-- {3, 3, 1, 2, 3, 3, 3}
numlua.pad(numlua.array({ 1, 2, 3, 4, 5 }), { 2, 3 }, "linear_ramp", { 5, -4 })
-- {5, 3, 1, 2, 3, 4, 5, 2, -1, -4}

local m = numlua.array({ { 1, 2 }, { 3, 4 } })
numlua.pad(m, { { 1, 0 }, { 0, 1 } }, "constant", { { 10, 11 }, { 20, 21 } })
-- {{10, 10, 10}, {1, 2, 21}, {3, 4, 21}}
```

### View and copy boundaries

Views share storage with the input, so mutating one is visible through the
other: `transpose`, `swapaxes`, `moveaxis`, `rollaxis`, `atleast_1d`,
`atleast_2d`, `atleast_3d`, `squeeze`, `unsqueeze`, `broadcast_to`,
`broadcast_arrays`, contiguous `reshape`, and contiguous `ravel`.

`diagonal` returns a writable view for non-empty numeric input (a copy for
`bool` input or an empty diagonal); `trace` only allocates its result.

`split`, `array_split`, `hsplit`, `vsplit`, and `dsplit` return views created
with `narrow`. These allocate independent storage: `resize`, `diag`,
`diagflat`, `tril`, `triu`, `tri`, `vander`, `compress`, `pad`, `tile`,
`repeat_`, `flip`, `fliplr`,
`flipud`, `rot90`, `roll`, `diff`, `ediff1d`, `gradient`, `unwrap`,
`interp`, `digitize`, `average`, `cov`, `corrcoef`, `polyval`, `polyfit`,
`poly`, `polyadd`, `polysub`, `polymul`, `polydiv`, `polyder`, `polyint`,
`iqr`, `intersect1d`, `union1d`, `setdiff1d`, `setxor1d`, `isin`, `in1d`,
`fromstring`, `fromregex`, `deg2rad`, `rad2deg`, `sinc`, `heaviside`,
`mgrid`, `ogrid`, `vstack`, `hstack`, `dstack`, `column_stack`, `row_stack`,
`block`, `append`, `insert`, `choose`, `extract`, `piecewise`, `msort`,
`tensordot`, `einsum`, `copy`, `ascontiguousarray`, `linalg.tensorinv`,
`linalg.tensorsolve`,
`histogram`, `histogram_bin_edges`, `histogram2d`, `histogramdd`,
`packbits`, `unpackbits`,
`fromiter`, `nanargmin`, `nanargmax`, `nanmedian`, `nanquantile`,
`nanpercentile`, `nan_to_num`, `nancumsum`, `nancumprod`, `cumsum`, `cumprod`,
`argsort`,
`sort`, `partition`, `argpartition`, `indices`, `diag_indices`,
`tril_indices`, `triu_indices`, `diag_indices_from`, `tril_indices_from`,
`triu_indices_from`, `mask_indices`, `unique`, `nonzero`, `argwhere`, `take`,
`take_along_axis`, `delete`, `ravel_multi_index`, `unravel_index`, and
`apply_along_axis`. `rot90(t, 0)` is the one exception and returns its input
unchanged. `reshape` and
`ravel` also copy when their input is not contiguous, because ATen must
materialize a C-order layout first. Tests cover
the view/copy boundary, including large arrays, so a regression cannot silently
turn a view into a full-size copy or make an allocating helper alias its input.
Inputs may be tensors, tables, or numbers. `take` and `take_along_axis`
allocate independent results; `put` and
`put_along_axis`, `copyto`, and `putmask` instead mutate their input in place
and return it.
`trim_zeros` returns a view created with `narrow`.

### `numlua.vectorize(func[, otypes[, excluded]])`

Returns a wrapper that broadcasts tensor/table/scalar arguments through
`broadcast_arrays` and calls `func` with each scalar tuple. The callback must
return a number, boolean, or scalar tensor. `otypes` may be a dtype string or a
table of dtype strings for multiple outputs. `excluded` is a table of 1-based
argument positions passed through unchanged; at least one argument must remain
vectorized.

### `numlua.frompyfunc(func, nin, nout)`

Wraps a fixed-arity callback, broadcasting exactly `nin` arguments and
returning one tensor per `nout` scalar result.

### `numlua.fromfunction(func, shape[, dtype])`

Calls `func` once with a table of 0-based coordinate tensors and broadcasts or
fills the returned scalar/tensor to `shape`. `dtype` defaults to the callback's
tensor dtype or `float32` for a scalar result.

### `numlua.lexsort(keys[, axis])`

Returns stable `int64` indices for keys with a shared shape, using the last key
as the primary sort key. `axis` defaults to the last axis and accepts negative
indices; 1-based axes follow the facade convention. Complex keys use
lexicographic real-then-imaginary ordering.

## Dtype

### `numlua.dtype(t)`

Accepts a tensor, table, or number.

Returns the luatorch dtype name, such as `"float32"`, `"float64"`, `"int64"`,
or `"bool"`.

### `numlua.astype(t, dtype[, order[, casting[, copy]]])`

Accepts a tensor, table, or number.

Returns a converted tensor. The source tensor is not mutated. `order` accepts
`"K"`/`"A"`/`"C"` (Fortran order is rejected), `casting` defaults to
`"unsafe"`, and `copy = false` returns the input when no conversion is needed.

```lua
local x = numlua.astype(numlua.array({ 1, 2 }), "int64")
```

### Promotion helpers

```lua
numlua.promote_types("int32", "float32") -- "float64"
numlua.result_type("bool", "int16", "float32") -- "float32"
numlua.can_cast("int8", "int64") -- true
```

This is a deliberately small safe-promotion table, documented in the README;
it is not full NumPy type-promotion parity. `result_type`, `common_type`,
`find_common_type`, and `can_cast` also infer dtypes from numeric Lua tables.
`can_cast(from, to[, casting])` accepts `"no"`, `"equiv"`, `"safe"` (default),
`"same_kind"`, or `"unsafe"`.

### `numlua.issubdtype(arg1, arg2)`, `numlua.issubclass_`

Compares a concrete dtype/tensor against another concrete dtype or a group:
`"integer"`, `"signedinteger"`, `"unsignedinteger"`, `"floating"`, `"inexact"`,
`"number"`, or `"generic"`. `issubclass_` is an alias.

### `numlua.typename(rep)`, `numlua.obj2sctype(rep[, default])`, `numlua.sctype2char(rep)`, `numlua.common_type(...)`

`typename` maps a supported type character (such as `"i"`, `"d"`, or `"?"`) or
dtype name to a dtype name. `obj2sctype` returns a dtype name for a tensor,
dtype string, or dtype id, or `default`/`nil` when invalid. `sctype2char`
returns the facade's type character for a dtype. `common_type` promotes all
supplied tensors/tables/dtypes with `result_type`.

### `numlua.issctype(rep)`, `numlua.issubsctype(arg1, arg2)`, `numlua.maximum_sctype(rep)`

`issctype` is true for supported dtype names/ids and false for tensor
instances. `issubsctype` is an alias for `issubdtype`. `maximum_sctype` returns
the largest supported dtype in the same kind (`int8` -> `int64`, `float32` ->
`float64`, `bool`/`uint8` unchanged).

### `numlua.geterr`, `numlua.seterr`, `numlua.geterrcall`, `numlua.seterrcall`, `numlua.getbufsize`, `numlua.setbufsize`

Compatibility state helpers mirroring NumPy's floating-point error and buffer
configuration. `geterr()` returns a copy of the `{divide, over, under,
invalid}` table (defaults `warn`, `warn`, `ignore`, `warn`); `seterr(options)`
validates modes (`ignore`, `warn`, `raise`, `call`, `print`, `log`) and returns
the previous table. `seterrcall`/`geterrcall` store a function or `nil` and
return the previous callback. `getbufsize` returns the stored buffer size
(default `8192`); `setbufsize` accepts a non-negative integer.
`numlua.errstate(options, callback)` runs `callback` with temporary error
settings and restores the previous state even on error (Lua has no context
manager); its return values are propagated. These settings do not alter ATen
error behavior; they exist for API compatibility. `numlua.pow` aliases
`power`, and `numlua.True_`/`numlua.False_` are boolean aliases.

### `numlua.is_busday(dates[, weekmask[, holidays]])`, `numlua.busday_count(begin, end[, weekmask[, holidays]])`, `numlua.busday_offset(dates, offsets[, roll[, weekmask[, holidays]]])`

Calendar business-day helpers using ISO `"YYYY-MM-DD"` date strings and a
7-character Monday-to-Sunday weekmask (default `"1111100"`), with optional
holiday date strings/tables. `is_busday` returns a `bool` tensor (0-D for a
scalar date or 1-D for a date table); `busday_count` counts business days in
`[begin, end)` as `int64` (negative when the range is reversed); and
`busday_offset` shifts dates by integer business-day offsets, returning an ISO
string for scalar date/offset or a table of strings. `roll` accepts `"raise"`
(default), `"forward"`/`"following"`, `"backward"`/`"preceding"`, and
`"modifiedfollowing"`/`"modifiedpreceding"`. Each function also accepts an
optional final `busdaycal` table created by
`numlua.busdaycalendar([weekmask[, holidays]])`, which stores validated
`weekmask`/`holidays` fields; passing the calendar as the `weekmask` argument is
also accepted when no other options are supplied.

### Scalar type aliases, `numlua.typecodes`, and `numlua.sctypeDict`

Supported NumPy scalar type names are exposed as dtype-string aliases:
`bool`/`bool_`, `int8`/`byte`, `uint8`/`ubyte`, `int16`/`short`, `int32`/`intc`,
`int64`/`int_`/`intp`/`long`/`longlong`, `float16`/`half`,
`float32`/`single`, `float64`/`double`, `complex64`/`csingle`, and
`complex128`/`cdouble`. Type-category aliases `generic`, `number`, `integer`,
`signedinteger`, `unsignedinteger`, `floating`, `complexfloating`, and
`inexact` are strings usable with `issubdtype`. `typecodes` maps `Float`,
`Integer`, `Character`, `Complex` (`"FD"`), and `All` to facade type-character
strings, and `sctypeDict` maps supported names and character aliases to dtype
names. Complex tensors can be constructed from real inputs by
`array`/`asarray`/`astype` using `complex64`/`complex128`; text I/O supports
complex dtypes, while complex `.npy`/`.npz` are not exposed.

### `numlua.mintypecode(typechars[, typeset[, default]])`, `numlua.find_common_type(array_types, scalar_types)`

`mintypecode` promotes a string/table of type characters and returns a type
character. An optional `typeset` restricts candidates; `default` is the
fallback character/dtype. `find_common_type` promotes the dtypes in two tables
and returns a dtype name, defaulting to `"float64"` when both are empty.

### `numlua.iinfo(rep)`, `numlua.finfo(rep)`

Return tables describing integer/bool or floating dtypes: `dtype`, `kind`,
`bits`, `min`, `max`; `finfo` also exposes `eps` and `tiny`. For complex
dtypes, `finfo` reports `kind = "c"`, full complex `bits` (64/128), and
real-part precision fields.

### `numlua.isdtype(rep, kind)`

Checks a dtype against NumPy-style kind strings (`"bool"`, `"signed integer"`,
`"unsigned integer"`, `"integral"`, `"real floating"`,
`"complex floating"`, `"numeric"`) or a `{ kind = ..., bits = ... }` table.

## Random

### `numlua.random.seed`, `numlua.random.rand`, `numlua.random.randn`, `numlua.random.uniform`, `numlua.random.randint`, `numlua.random.normal`, `numlua.random.binomial`, `numlua.random.choice`, `numlua.random.shuffle`, `numlua.random.permutation`, `numlua.random.standard_normal`, `numlua.random.random_sample`, `numlua.random.exponential`, `numlua.random.poisson`, `numlua.random.geometric`, `numlua.random.gamma`, `numlua.random.standard_gamma`, `numlua.random.beta`, `numlua.random.chisquare`, `numlua.random.standard_exponential`, `numlua.random.logistic`, `numlua.random.laplace`, `numlua.random.rayleigh`, `numlua.random.dirichlet`, `numlua.random.multinomial`, `numlua.random.pareto`, `numlua.random.weibull`, `numlua.random.lognormal`, `numlua.random.gumbel`, `numlua.random.standard_cauchy`, `numlua.random.standard_t`, `numlua.random.f`, `numlua.random.negative_binomial`, `numlua.random.logseries`, `numlua.random.multivariate_normal`, `numlua.random.triangular`, `numlua.random.hypergeometric`, `numlua.random.zipf`, `numlua.random.wald`, `numlua.random.vonmises`, `numlua.random.power`, `numlua.random.noncentral_chisquare`, `numlua.random.noncentral_f`, `numlua.random.random_integers`, `numlua.random.tomaxint`, `numlua.random.random`, `numlua.random.ranf`, `numlua.random.sample`, `numlua.random.bytes`, `numlua.random.multivariate_hypergeometric`, `numlua.random.get_state`, `numlua.random.set_state`

`seed(seed)`, `rand(...)`, `randn(...)`, `uniform(low, high[, size])`,
`randint(low, high[, size])`, `normal([loc[, scale[, size]]])`,
`binomial(trials, probability[, size])`,
`choice(source[, size[, replace[, probabilities]]])`, `shuffle(t[, axis])`,
`permutation(source[, axis])`, `standard_normal([size])`, `random_sample([size])`,
`exponential([scale[, size]])`, `poisson(lam[, size])`,
`geometric(probability[, size])`, `gamma(shape[, scale[, size]])`,
`standard_gamma(shape[, size])`, `beta(alpha, beta[, size])`,
`chisquare(df[, size])`, `standard_exponential([size])`,
`logistic([loc[, scale[, size]]])`, `laplace([loc[, scale[, size]]])`,
`rayleigh([scale[, size]])`, `dirichlet(alpha[, size])`,
`multinomial(trials, probabilities[, size])`, `pareto(shape[, size])`,
`weibull(shape[, size])`, `lognormal([mean[, sigma[, size]]])`,
`gumbel([loc[, scale[, size]]])`, `standard_cauchy([size])`,
`standard_t(df[, size])`, `f(dfn, dfd[, size])`,
`negative_binomial(successes, probability[, size])`,
`logseries(probability[, size])`,
`multivariate_normal(mean, covariance[, size])`,
`triangular([left[, mode[, right[, size]]]])`,
`hypergeometric(good, bad, samples[, size])`, `zipf(shape[, size])`,
`wald(mean, scale[, size])`, `vonmises([mu[, kappa[, size]]])`,
`power(shape[, size])`, `noncentral_chisquare(df, noncentrality[, size])`,
`noncentral_f(dfn, dfd, noncentrality[, size])`,
`random_integers(low[, high[, size]])`, `tomaxint([size])`,
`random`/`ranf`/`sample` aliases for `random_sample`, `bytes(length)`, and
`multivariate_hypergeometric(colors, samples[, size])`.

LuaJIT-backed random helpers. `seed` reseeds an internal xorshift32 PRNG used
by the module's random functions (installed over `math.random` for
compatibility with the existing samplers). `get_state()` returns a table with
`algorithm = "xorshift32"` and the current `state`; `set_state(state)` restores
that snapshot for repeatable sequences.
`rand`/`randn` take variadic dimensions and return `float64` tensors (a 0-D
tensor with no dimensions). `uniform` defaults to `[0, 1)` and accepts a
number/table size. `randint` uses an exclusive `high` and returns `int64`.
`normal` adds a location/scale transform; `binomial` counts Bernoulli trials.
`choice` samples from a 1-D tensor/table (or `1..n` for an integer) with
optional weights and replacement. `shuffle` mutates a tensor along `axis`
(default axis 1; 1-based/negative), and `permutation` returns a shuffled copy
(or `1..n` for an integer) using the same axis rules. `gamma`
uses Marsaglia-Tsang; `standard_gamma` fixes scale to 1, `beta` uses gamma
ratios, `chisquare` uses `gamma(df/2, 2)`, and `standard_exponential` is
`exponential(1)`. `logistic`/`laplace`/`rayleigh` use inverse-CDF sampling;
`dirichlet` normalizes gamma draws, and `multinomial` counts categorical
trials. `pareto`/`weibull`/`lognormal`/`gumbel`/`standard_cauchy` are
inverse-CDF samplers. `standard_t`/`f` combine normal and chi-square draws;
`negative_binomial` counts failures, `logseries` samples its discrete law, and
`multivariate_normal` uses a Cholesky factor. `triangular`/`wald`/`vonmises`
are continuous samplers; `hypergeometric` samples without replacement and
`zipf` uses rejection. `noncentral_chisquare`/`noncentral_f` use a Poisson
mixture, `random_integers` includes its upper bound, and `tomaxint` returns
31-bit integers. `multivariate_hypergeometric` samples without replacement
across category counts; `bytes` returns a binary Lua string.
`standard_normal`/`random_sample` are convenience aliases for normal/random
uniform generation. `exponential` uses inverse-CDF sampling, `poisson` uses an
exact loop below rate 50 and a normal approximation above, and `geometric`
returns positive trial counts. `gamma` uses the Marsaglia-Tsang method;
`standard_gamma` fixes scale to 1, `beta` uses gamma ratios, and `chisquare`
uses `gamma(df/2, 2)`. `standard_exponential` is `exponential(1)`.

### `numlua.random.default_rng([seed])`

Creates an independent Generator backed by the internal xorshift32 state.
`seed` may be an integer, another Generator (returned unchanged), or `nil`
(copies the current global PRNG state without disturbing it). Methods use Lua
colon syntax: `rng:random(size[, dtype[, out]])` (and `random_sample`/`ranf`/`sample`),
`rng:uniform(low, high, size)`, `rng:integers(low[, high[, size[, endpoint[,
dtype]]]])`, `rng:bytes(length)`, `rng:normal(loc, scale, size)`,
`rng:standard_normal(size)`, `rng:exponential(scale, size)`,
`rng:poisson(lam, size)`, `rng:binomial(trials, probability, size)`,
`rng:gamma(shape, scale, size)`, `rng:beta(alpha, beta, size)`,
`rng:geometric(probability, size)`, `rng:choice(source[, size[, replace[,
probabilities]]])`, `rng:shuffle(t[, axis])`,
`rng:permutation(source[, axis])`, `rng:permuted(x[, axis[, out]])`,
`rng:spawn(n_children)`, `rng:get_state()`, `rng:set_state(state)`, and
`rng:seed(seed)`. It also exposes the remaining distribution wrappers:
`standard_gamma`, `chisquare`, `standard_exponential`, `logistic`, `laplace`,
`rayleigh`, `gumbel`, `standard_cauchy`, `standard_t`, `f`, `pareto`, `weibull`,
`lognormal`, `triangular`, `vonmises`, `wald`, `power`, `dirichlet`,
`multinomial`, `multivariate_normal`, `multivariate_hypergeometric`,
`hypergeometric`, `zipf`, `logseries`, `negative_binomial`,
`noncentral_chisquare`, `noncentral_f`, `random_integers`, and `tomaxint`.
`random` accepts `float16`/`float32`/`float64` dtype and optional `out`;
`permuted` shuffles copies, independently per slice when `axis` is given, and
`spawn` returns deterministic independent child generators. Calls temporarily
swap the global PRNG state so each Generator advances independently.

## NumPy `.npy` / `.npz` I/O## NumPy `.npy` / `.npz` I/O

### `numlua.lib.format.magic(major, minor)`, `read_magic(source)`, `read_array_header_1_0(source[, max_header_size])`, `read_array_header_2_0(source[, max_header_size])`, `header_data_from_array_1_0(t)`, `dtype_to_descr(rep)`, `descr_to_dtype(descr)`, `write_array_header_1_0(target, data)`, `write_array_header_2_0(target, data)`, `write_array(target, t[, options])`, `read_array(target[, options])`, `isfileobj(value)`, `open_memmap(filename[, options])`

NPY format-inspection helpers mirroring `numpy.lib.format`. `magic(major,
minor)` returns the 8-byte `\x93NUMPY` prefix for versions `1.0`, `2.0`, or
`3.0`; `read_magic(source)` returns `major, minor`; header readers return
`shape, fortran_order, dtype_name, descr` (dtype name is `nil` for unsupported
descriptors). For a path, header readers validate and skip the magic prefix;
for an open file handle they read from the current position after a prior
`read_magic(handle)`, matching NumPy. `header_data_from_array_1_0(t)` returns
`{ shape = ..., fortran_order = ..., descr = ... }` with C/F layout detection.
`dtype_to_descr(rep)` maps a supported tensor, dtype name/id, or descriptor to
its NPY descriptor; `descr_to_dtype(descr)` returns the facade dtype name
(rejecting big-endian/unsupported descriptors). `write_array_header_1_0` and
`write_array_header_2_0` write the header (accepting a `{ shape,
fortran_order = ..., descr = ... }` table) to an open handle at its current
position, or write a self-contained magic+header prefix when given a path.
`write_array(target, t[, options])` writes a complete NPY array (magic, header,
and payload), delegating to `numlua.save` semantics; `read_array(target[,
options])` reads a complete NPY array through `numlua.load`; `isfileobj(value)`
reports whether a value is an open Lua file handle or a table with callable
`read`/`write` methods. `open_memmap(filename[, options])` is an eager
compatibility wrapper (no OS memory map/write-through): modes `"r"`, `"r+"`,
and `"c"` load the existing file, while `"w+"` creates a zero `.npy` using
`shape` and optional `dtype`/`version` (C-order only; `fortran_order=true` is
rejected). Options accept `mode`, `dtype`, `shape`, `fortran_order`, `version`,
and `max_header_size`; file handles are rejected. `numlua.memmap(filename[,
options])` is the top-level alias of this eager wrapper.

### `numlua.lib.npyio`

Compatibility module table exposing aliases to the facade's I/O functions:
`load`, `save`, `savez`, `savez_compressed`, `loadz`, `fromfile`, `tofile`,
`loadtxt`, `savetxt`, `genfromtxt`, and `fromregex`.

`numlua.lib.npyio.NpzFile(path_or_file[, options])` eagerly reads an `.npz`
archive and returns an object with a sorted `files` table, member access
(`archive.name`), `:get(key[, default])`, `:keys()`, `:values()`, `:items()`,
`:close()`, and `:is_closed()`. Methods take precedence over member names;
use `:get` for names that collide with method names. Accessing members after
`close()` raises a closed-archive error; closing is idempotent.

`numlua.lib.npyio.DataSource(root)` provides local relative-path helpers:
`root` field, `:abspath(relative)`, `:exists(relative)`,
`:open(relative[, mode])` (tracks the opened handle), `:close()` (closes all
tracked handles and blocks further opens/loads/saves), `:load(relative[,
options])`, and `:save(relative, tensor[, options])`. Absolute paths passed to
`:abspath` are returned unchanged; remote URLs are not supported.

### `numlua.save(path_or_file, tensor[, options])`

Accepts a tensor, table, or number. Writes a NumPy `.npy` file in C order to a
path or an already-open Lua file handle and returns `true`. The default format is
v1.0. Pass `options.version = 2` or `3` (the strings `"2.0"` and `"3.0"` are
accepted too) to write v2.0/v3.0 instead. Those versions replace v1.0's 2-byte
header length with a 4-byte one; v3.0 additionally permits UTF-8 header text,
though this writer only emits ASCII keys. `allow_pickle` must be false (pickled
object arrays are unsupported), and `fix_imports` is accepted as a boolean
compatibility flag. Unknown options and invalid version values raise a
`numlua.save:` error before any output is written. A v1.0
header above 65535 bytes is rejected; v2.0/v3.0 headers are bounded by their
32-bit length field. A caller-owned handle is written at its current position
and is never closed by `save`; close or reposition it yourself. A closed handle
is rejected. Readers that only understand v1.0 cannot open v2.0/v3.0
output, so request a newer version only when the consumer supports it.

The tensor is detached and made contiguous before writing; autograd metadata is
not stored. Supported dtypes:

| dtype | descr | size |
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

Writing an unsupported dtype raises a `numlua.save: unsupported dtype ...`
error. Only little-endian hosts are supported. luatorch cannot construct a
`float16` tensor directly from a Lua table; create it in another dtype and
cast with `:to("float16")` first.

### `numlua.load(path_or_file[, options])`

Reads a NumPy `.npy` v1.0, v2.0, or v3.0 file from a path or an already-open
Lua file handle and returns a luatorch tensor. `allow_pickle` must be false;
`mmap_mode` is rejected; `max_header_size` (default 10000) bounds the declared
header length; `fix_imports` (boolean) and `encoding` (string) are accepted for
NumPy compatibility and ignored. Options are not accepted for `.npz` archives.
v2.0/v3.0 differ from v1.0 only in the 4-byte header-length field (and v3.0's
UTF-8 header encoding), which `load` parses directly; `save` writes v1.0 by
default and can emit v2.0/v3.0 when asked. Supports 1-D, 2-D, N-D, and 0-D
arrays with the dtypes above. For path inputs, `load` auto-detects ZIP magic
and returns the `loadz` table for `.npz`/archive files; open handles always use
the `.npy` reader.

Native-endian `descr` values (`=f2`, `=f4`, `=f8`, `=i2`, `=i4`, `=i8`, and
their byte-sized spellings) select the host byte order in NumPy. On the
supported little-endian hosts, `load` accepts them as aliases for the `<`
spellings; the data is still copied as little-endian bytes.

Rejected with explicit errors:

- big-endian `descr` values (`>...`);
- `fortran_order=True`;
- unsupported `descr` values;
- NPY versions other than 1.0, 2.0, and 3.0 (including non-zero minor
  versions);
- malformed headers, missing trailing newline, bad magic;
- data whose byte length does not match `shape * itemsize`;
- invalid targets, unreadable files, and closed file handles.

The header is validated before any tensor allocation. For a path, `load` reads
the complete file into memory; for an open handle, it reads from the current
position and leaves the handle open. If another NPY array follows in the same
handle, `load` positions the handle at the next array so subsequent calls can
read it. `save` and `load` never close caller-owned handles. Arrays with shape
`()` (0-D scalars), zero-sized dimensions, and non-contiguous source tensors
are supported; non-contiguous tensors are written in C order.

```lua
local handle = assert(io.open("arrays.npy", "w+b"))
numlua.save(handle, numlua.array({ 1, 2, 3 }))
handle:seek("set", 0)
local values = numlua.load(handle)
handle:close()
```

### `numlua.fromfile(path_or_file[, options])`

Reads elements from a path or an already-open Lua file handle and returns a
1-D tensor. Unlike `load`, there is no `.npy` header and therefore no dtype or
shape metadata: pass the matching `dtype` option. Options:

| option | default | meaning |
| --- | --- | --- |
| `dtype` | `"float64"` | element dtype, a luatorch name/id or supported `descr` |
| `count` | `-1` | number of elements to read; `-1` reads everything |
| `offset` | `0` | bytes to skip before reading |
| `sep` | `""` | `""` reads raw little-endian bytes; a non-empty string reads text |
| `like` | none | accepted for NumPy compatibility; must be a table or nil |

The supported dtypes are the same as `save` plus `complex64` and `complex128`:
`float16`, `float32`, `float64`, `int8`, `int16`, `int32`, `int64`, `uint8`,
`bool`, `complex64`, and `complex128`.

With the default binary `sep = ""`, `fromfile` consumes exactly
`offset + count * itemsize` bytes from a caller-owned handle (or to the end
when `count = -1`), leaves the handle open and positioned after the data, and
never reads past the requested count. A path is opened and closed by the call.
Truncated input, a final byte count that is not a multiple of the dtype size
when reading to the end, unsupported dtypes, negative counts/offsets, and
closed handles raise a `numlua.fromfile:` error.

With a non-empty `sep`, the remaining text is parsed as numeric fields. A
whitespace-only separator such as `" "` or `"\t"` splits on runs of whitespace;
any other separator is matched literally, with surrounding whitespace trimmed
from each field. `count` limits how many fields are parsed (extra data is
ignored, and fewer fields than `count` is not an error). Text mode reads to EOF
even when `count` is given, so a caller-owned handle ends at EOF. Floating
dtypes accept `nan`, `inf`, `-inf`, and `infinity` spellings; complex dtypes
parse NumPy-style `(real+imagj)`/`real±imagj` tokens; integers
truncate toward zero and reject non-finite values; `bool` accepts
`True`/`False` (case-insensitive) and `1`/`0`. `tofile` text mode writes
complex values as `(real+imagj)` using `format` for each component. Empty interior fields, invalid
tokens, and unsupported dtypes raise a `numlua.fromfile:` error. Text files
still carry no shape or dtype metadata.

```lua
numlua.tofile("values.bin", numlua.array({ 1, 2, 3 },
  { dtype = "int32" }))
local values = numlua.fromfile("values.bin", { dtype = "int32" })
-- {1, 2, 3}, dtype int32
local middle = numlua.fromfile("values.bin", {
  dtype = "int32", offset = 4, count = 1,
})
-- {2}

numlua.tofile("values.txt", numlua.array({ 1, 2, 3 },
  { dtype = "int32" }), { sep = "," })
numlua.fromfile("values.txt", { dtype = "int32", sep = "," }) -- {1, 2, 3}
```

### `numlua.tofile(path_or_file, tensor[, options])`

Accepts a tensor, table, or number. Writes the C-order data to a path or an
open Lua file handle and returns `true`. Autograd metadata is not written, and a non-contiguous tensor
is materialized in C order first. Caller-owned handles are written at their
current position and are never closed.

| option | default | meaning |
| --- | --- | --- |
| `sep` | `""` | `""` writes raw little-endian bytes; a non-empty string writes text |
| `format` | dtype-specific | printf-style format for text mode; requires a non-empty `sep` |

In binary mode (`sep = ""`) the output is exactly the raw little-endian
payload. In text mode each C-order value is formatted, joined with `sep`, and
followed by one trailing newline (an empty tensor writes nothing). The default
formats are `%.5g`/`%.9g`/`%.17g` for `float16`/`float32`/`float64`, `%d` for
integer dtypes, and `True`/`False` for `bool`; a custom `format` receives the
numeric value (`1`/`0` for `bool`). `format` must be a non-empty string and
requires a non-empty `sep`. Unsupported dtypes, invalid formats, invalid
targets, and write failures raise a `numlua.tofile:` error.

Raw and text files carry no shape or dtype, so `fromfile` must use the same
dtype that `tofile` wrote. Use `.npy` when self-describing files matter.

```lua
local handle = assert(io.open("stream.bin", "w+b"))
numlua.tofile(handle, numlua.array({ 4, 5 }, { dtype = "float32" }))
handle:seek("set", 0)
local values = numlua.fromfile(handle, { dtype = "float32" })
handle:close()
```

### `numlua.savez(path_or_file, arrays[, options])`

Accepts tensors, tables, or numbers as archive values. Writes a ZIP archive of
`.npy` members using the stored (uncompressed) method and returns `true`. `path_or_file` is a non-empty path or an open Lua file
handle; caller-owned handles are written at their current position and are
never closed. `arrays` is a table mapping non-empty array names to
luatorch tensors. This matches `np.savez` and has no compression dependency.
An empty `arrays` table writes a valid empty archive. Keys already ending in
`.npy` are stored unchanged; other keys get a `.npy` suffix, as in NumPy.
Because both `x` and `x.npy` therefore name the member `x.npy`, the writers
reject keys that normalize to the same member name (and the bare key `.npy`,
which would leave an empty array name) before writing any payload or creating
the output file. Unicode and spaced array names are preserved verbatim in the
ZIP directory.

`options.version` selects the NPY header version used for every member. It
accepts the same values as `numlua.save`: `1`, `2`, `3`, `"1.0"`, `"2.0"`, or
`"3.0"`. The default is v1.0, so archives without the option remain
byte-identical. `allow_pickle` must be false and `fix_imports` is accepted as a
boolean flag. `savez` rejects `fallback` (compression is not requested) and any
other unknown option, and validates the version before writing member payloads
or opening the output file.

Writing starts in ZIP32 form and writes a ZIP64 end-of-central-directory
record, locator, and member extra fields when the entry count, member sizes, or
central-directory offset exceed the classic fields. Member names (including the
`.npy` suffix) remain limited to 65535 bytes because ZIP uses a 16-bit name
length in both formats. Values beyond ZIP64's 64-bit fields, or beyond Lua's
exact 2^53 integer range, raise a `numlua.savez:`/`numlua.savez_compressed:`
error instead of silently wrapping. No output file is created on such an
error.

### `numlua.savez_compressed(path_or_file, arrays[, options])`

Writes the same archive with every member deflated (ZIP method 8), matching
`np.savez_compressed`, and returns `true`. `path_or_file` accepts an open Lua
file handle exactly like `savez`. Compression uses the optional system
zlib loaded through LuaJIT FFI; no package beyond the zlib already used for
reading deflate archives is required.

By default the call fails with a
`numlua.savez_compressed: deflate compression requires a system zlib library`
error when zlib cannot be loaded, before any file is created. Pass
`{ fallback = "stored" }` to write stored entries instead; the call then returns
`true, "stored"` so the fallback is observable. Other `fallback` values and
non-table options are rejected. `allow_pickle`/`fix_imports` are accepted like
`savez`. `options.version` is also accepted, with the same values and default
as `savez`, and may be combined with `fallback`; it
chooses the NPY member header version written by either path. An invalid
version fails before any file is created. `NUMLUA_DISABLE_ZLIB=1` forces the
no-zlib path for testing.

### `numlua.loadz(path_or_file[, options])`

Reads an `.npz` archive from a path or an open Lua file handle and returns a
table whose keys are member names with
the `.npy` suffix removed. `allow_pickle` must be false; `mmap_mode` is
rejected; `fix_imports` (boolean) and `encoding` (string) are accepted for
NumPy compatibility and ignored; `max_header_size` is forwarded to each member
reader. `numlua.load`
forwards the same options when it auto-detects an archive. Members are ordinary `.npy` files, so v1.0, v2.0,
and v3.0 member headers are all accepted; a ZIP end-of-central-directory
comment is ignored. An open handle is read from its current position to EOF and
is left open, so seek to the start of a later archive before reading it;
`loadz` cannot delimit concatenated archives on its own. Supported ZIP
compression methods are:

| method | written by | availability |
| --- | --- | --- |
| stored (0) | `np.savez`, `numlua.savez` | always, dependency-free |
| deflate (8) | `np.savez_compressed`, `numlua.savez_compressed` | read/write; requires system zlib |

Deflate support is optional and detected lazily through LuaJIT FFI: on Linux
the loader tries `libz`, `libz.so.1`, and `libz.so`, and on macOS it also tries
`libz.dylib`. No LuaRocks or compression package is required. `savez_compressed`
emits raw DEFLATE streams, so the result is an ordinary ZIP archive readable by
NumPy and other tools. Stored archives work when zlib is absent; encountering a
deflate entry then raises a
`numlua.loadz: deflate-compressed entry ... requires a system zlib library`
error. `NUMLUA_DISABLE_ZLIB=1` forces the no-zlib path for testing, and the
zlib-unavailable error names that variable when it is the cause.

The reader validates member CRCs against the uncompressed payload, checks
local and central-directory headers and sizes before copying, and reports
corrupt central directories, CRC mismatches, truncation, encryption, multi-disk
archives, and unsupported compression methods as Lua errors. ZIP64 archives are
read and written through the ZIP64 end-of-central-directory record, locator,
and central/local extra fields. ZIP64 values above Lua's exact 2^53 integer
range are rejected rather than truncated.
Before allocating a deflate output buffer, it also rejects a declared
uncompressed size beyond DEFLATE's 1032:1 expansion bound (plus a small framing
allowance), so a tiny corrupt archive cannot force a multi-gigabyte
allocation; a wrong size that is still plausible reaches zlib and fails with
the real size mismatch instead.

## Text and CSV I/O

Text I/O supports `complex64` and `complex128` in addition to the real/integer
and bool dtypes. `savetxt` writes complex entries in NumPy's parenthesized
`(real+imagj)` form (`+-` collapsed to `-`), with a single `%` format applied
to both components, a format containing both component placeholders per value,
or a row format containing `2*ncol` placeholders; `loadtxt`
and `genfromtxt` parse complex literals such as `(1+2j)`, `3-4j`, `2j`, `-j`,
and `nan+infj` when `dtype` is a complex dtype; `genfromtxt` accepts complex
`filling_values` strings and uses `nan+0j` as the default complex fill.
`fromstring`/`fromregex` accept complex dtypes and parse complex tokens.

### `numlua.frombuffer(data, dtype[, count[, offset[, like]]])`

Decodes a little-endian Lua byte string into a 1-D tensor. The default dtype
is `float64`. `like` is accepted for NumPy compatibility and must be a table or
`nil`. Supported dtypes are `uint8`, `int8`, `int16`, `int32`, `int64`, `float16`,
`float32`, `float64`, `complex64`, `complex128`, and `bool`, including NumPy
spellings such as `|u1`, `<i2`, `<i8`, `<f2`, `<f4`, `<f8`, `<c8`, and `<c16`.
Big-endian `>i2`, `>i4`, `>i8`, `>f2`, `>f4`, `>f8`, `>c8`, and `>c16`
spellings are decoded by byte reversal. `offset` is in bytes and
defaults to 0; `count` is in elements and defaults to the remaining complete
elements. Bounds and trailing partial elements are validated.

### `numlua.tobytes(t[, order])`

Accepts a tensor, table, or number.

Encodes a tensor in C (default) or Fortran (`order = "F"`) order as a
little-endian Lua byte string. Supported dtypes are `uint8`, `int8`, `int16`,
`int32`, `int64`, `float16`, `float32`, `float64`, `complex64`, `complex128`,
and `bool`; other dtypes raise an error.

### `numlua.fromstring(data, dtype, count, sep[, options])`

Parses already-loaded data into a 1-D tensor. With a non-empty text separator
it parses numeric text; with `sep` omitted or `""` it decodes the little-endian
binary buffer like `frombuffer`. `count` truncates the result (binary mode uses element counts; `-1` means all). Numeric and bool spellings match `loadtxt`.
`options.encoding` (string or `nil`) is accepted for NumPy compatibility; no
transcoding is performed. `options.like` is accepted as a table or `nil` in
both binary and text modes.

### `numlua.fromregex(source, pattern[, dtype[, count[, options]]])`

Extracts all non-overlapping Lua-pattern matches from a path or open handle and
parses the first capture (or the whole match when there is no capture) as a 1-D
tensor. A path ending in `.gz` is decompressed first when system zlib is
available (otherwise a clear `numlua.fromregex:` error is raised). `dtype`
defaults to `"float64"`; `count` truncates.
`options.encoding` is accepted for compatibility. When `dtype` is a table of
one to four matching dtype strings, each match contributes one row from the
corresponding captures and the result is 2-D. Python regular
expression syntax is not supported.

### `numlua.loadtxt(path_or_file[, options])`

Reads a whitespace- or delimiter-separated numeric text file and returns a
luatorch tensor. The source may be a path string or an already-open Lua file
handle; a caller-owned handle is read from its current position and is never
closed. A path ending in `.gz` is decompressed first when system zlib is
available (otherwise a clear `numlua.loadtxt:` error is raised). Text has no
record boundaries beyond rows, so `loadtxt` consumes the
remaining data from a handle (use `max_rows` when only a prefix is wanted).
Options:

| option | default | meaning |
| --- | --- | --- |
| `delimiter` | whitespace runs | field separator, such as `","` or `"\t"` |
| `comments` | `"#"` | comment marker, a table of markers, or `false`/`""` to disable |
| `dtype` | `"float32"` | result dtype (a luatorch dtype name or id) |
| `skiprows` | `0` | number of physical lines to skip before parsing |
| `max_rows` | all | maximum number of data rows to read after skipping |
| `usecols` | all | 1-based column number or table of column numbers to read |
| `converters` | none | function or 1-based column-to-function table applied to raw fields |
| `unpack` | `false` | transpose a 2-D result so columns become rows |
| `ndmin` | `0` | minimum result rank: `0`, `1`, or `2` |
| `quotechar` | none | single-character quote for fields containing delimiters or spaces |
| `encoding` | none | accepted for NumPy compatibility; bytes are read directly |

Blank lines and comments are ignored. Comment text starts at the first occurrence
of any configured marker on a line, so both full-line and trailing comments work.
LF, CRLF, and lone-CR line endings are accepted, matching Python's `splitlines`.
Every data row must have the same number of fields. One-row and one-column files
load as 1-D tensors, following NumPy's default squeeze behavior; a file with no
data rows returns an empty 1-D tensor. Numeric fields accept decimal, scientific,
`nan`, `inf`, and `-inf` spellings. Unknown option keys raise a
`numlua.loadtxt: unknown option ...` error instead of being ignored.

With `quotechar` set to one character, a field beginning with that character is
read atomically: delimiters, whitespace, and configured comment markers inside
the quotes are preserved, and
a doubled quote character represents one literal quote. The quotes are removed
before the numeric parser or a configured converter sees the field. Unterminated
quotes and extra characters after a closing quote raise a `numlua.loadtxt:`
error. Combining `quotechar` with a converter is useful for fields containing
the delimiter.

`skiprows` counts physical lines, including comments and blank lines, exactly
like NumPy. `max_rows` is applied after that skip and counts data rows only:
blank and comment lines do not consume the limit, and `max_rows = 0` returns an
empty 1-D tensor without parsing data rows. Both options must be non-negative
integers. Rows beyond `max_rows` are not parsed, so an error there is not
reported.

`usecols` selects columns with **1-based** indices. A positive index counts
from the left, `-1` is the last column, and a table preserves the requested
order and duplicates. Only selected fields are converted, so a malformed field
in an unselected column is ignored. The total row width must still be
rectangular and agree with the first data row. `usecols = 0` raises a clear
1-based error, and out-of-range indices raise a `numlua.loadtxt:` error once the
first data row establishes the width. An empty file has no width to check and
loads as an empty 1-D tensor.

`converters` provides per-column parsing hooks. A single function applies to
every physical input column; a table maps **1-based** physical column numbers
to functions. Each function receives the raw field string and must return one
Lua number. Converters run before the built-in numeric parser, so a sentinel
such as `"NA"` can be mapped to a value; only columns that are actually read
are converted. Converter keys refer to the file's physical columns, not to
`usecols` output positions, and are bounds-checked after the first row
establishes the width. A callback error or a non-number result raises a
`numlua.loadtxt:` error naming the line and column. Empty input has no fields
to convert and loads empty.

```lua
local values = numlua.loadtxt("data.csv", {
  delimiter = ",",
  dtype = "int64",
  converters = {
    [2] = function(field)
      if field == "NA" then return -1 end
      return tonumber(field)
    end,
  },
})
```

`ndmin` controls the result rank before unpacking. With the default `0` (and
with `1`), one-row and one-column input is squeezed to 1-D. With `2`, the
physical row/column shape is kept: a one-row file is `(1, N)` and a one-column
file is `(N, 1)`. Empty input becomes shape `(0,)` for `ndmin` 0/1 and `(0, 1)`
for `ndmin` 2. Only `0`, `1`, and `2` are legal, following NumPy.

`unpack = true` transposes a 2-D result after the normal squeeze/`ndmin`
handling, matching NumPy: a 2x3 file becomes 3x2, while an already 1-D
one-row/one-column result keeps its shape. Use it to unpack columns with:

```lua
local x, y = numlua.loadtxt("data.csv", {
  delimiter = ",",
  usecols = { 1, 2 },
  unpack = true,
})
-- With ndmin = 2, x and y are (1, N) rows instead of 1-D vectors.
```

```lua
-- data.csv:
--   # measured values
--   1.5, 2.5
--   3.5, 4.5
local values = numlua.loadtxt("data.csv", {
  delimiter = ",",
  comments = "#",
  dtype = "float64",
})
```

Malformed input raises a `numlua.loadtxt:` error that names the physical line
and, for an invalid value, the column:

```text
numlua.loadtxt: line 3 has 4 column(s), expected 3
numlua.loadtxt: line 2: invalid number 'oops' in column 2
```

Supported result dtypes are `float16`, `float32`, `float64`, `int8`, `int16`,
`int32`, `int64`, `uint8`, and `bool`. Boolean fields accept `True`/`False`
(case-insensitive) and numeric values, where zero is false; a configured
converter's numeric result is truth-tested.

### `numlua.genfromtxt(path_or_file[, options])`

Reads the same numeric/bool text shape as `loadtxt` but treats configured missing
fields as values instead of errors. The source may be a path or an
already-open Lua file handle; a caller-owned handle is read from its current
position and is never closed. A path ending in `.gz` is decompressed first when
system zlib is available. Options:

| option | default | meaning |
| --- | --- | --- |
| `delimiter` | whitespace runs | field separator |
| `comments` | `"#"` | comment marker, a table of markers, or `false`/`""` to disable |
| `dtype` | `"float32"` | result dtype, including `bool` |
| `skip_header` | `0` | number of physical lines to skip at the start |
| `skiprows` | none | alias for `skip_header`; cannot be combined with it |
| `skip_footer` | `0` | number of physical lines to skip at the end |
| `max_rows` | all | maximum data rows to read; cannot be combined with `skip_footer` |
| `usecols` | all | 1-based column number or table of columns to read |
| `converters` | none | function or 1-based physical-column-to-function table |
| `missing_values` | empty | string/number, list of markers, or per-column map |
| `filling_values` | NaN/0 | number, per-column list, or per-column map |
| `unpack` | `false` | transpose a 2-D result |
| `ndmin` | `0` | minimum result rank: `0`, `1`, or `2` |
| `quotechar` | none | single-character quote for fields containing delimiters or spaces |
| `invalid_raise` | `true` | when `false`, skip malformed rows instead of raising |
| `names` | none | `true` (first row is the header) or a table of column names; returns named column tensors |
| `deletechars` | punctuation set | characters removed from names |
| `replace_space` | `"_"` | replacement for spaces in names |
| `autostrip` | `false` | trim whitespace around parsed fields |
| `encoding` | none | accepted for NumPy compatibility; bytes are read directly |
| `like` | none | accepted for NumPy compatibility; must be a table or nil |
| `usemask` | `false` | only `false` is accepted; `true` raises a masked-array error |
| `loose` | `false` | when `true`, malformed non-missing fields use filling values |
| `case_sensitive` | `true` | when `false`, sanitized names are uppercased |
| `defaultfmt` | none | validated for compatibility; no effect without structured field names |
| `excludelist` | none | table of names that receive a `_` suffix until unique |

`missing_values` may be a string (commas split multiple markers), a number, a
list of markers applied to every column, or a table mapping **1-based physical
column numbers** to a marker or marker list. `filling_values` may be one number
for every column, a list with one value per column (remaining columns use the
default), or a per-column map. Missing floating fields default to NaN and
missing integer fields default to zero. Integer filling values must be finite.
Blank lines, comments, row-width checks, `usecols` order and negative indices,
`unpack`, `ndmin`, and the one-row/one-column squeeze follow `loadtxt`.
`quotechar` also follows `loadtxt`, with quoting applied before converters and
missing-value handling.

Converters run before missing-value handling, matching NumPy: a converter can
map a sentinel itself, and a configured missing marker is only consulted when
no converter handles that physical column. `usecols` is applied for output,
but `converters`, `missing_values`, and `filling_values` refer to physical input
columns. A field that is neither converted nor missing must still parse as a
number; with `loose = false` (the facade default) malformed fields raise, while
`loose = true` substitutes the configured filling value.
`names = true` consumes the first non-comment row as the header; a name table
must have one unique non-empty string per output column. Header labels have
default punctuation removed and spaces replaced through
`deletechars`/`replace_space`; `case_sensitive = false` uppercases them and
`excludelist` appends underscores to excluded names. Named output is a Lua table
of 1-D tensors and cannot be combined with `unpack` or `ndmin=2`.
`numlua.ndfromtxt` and `numlua.recfromtxt` are aliases for `numlua.genfromtxt`.
Structured dtypes, string columns, and masked-array output are not supported;
`usemask = true` raises an error; text I/O supports real/integer/bool and
`complex64`/`complex128` values.
`max_rows = 0` returns an empty tensor, and `max_rows` together with
`skip_footer` is rejected.

```lua
-- data.csv:
--   1,NA
--   2,3
local values = numlua.genfromtxt("data.csv", {
  delimiter = ",",
  missing_values = "NA",
  filling_values = -1,
})
-- values = {{1, -1}, {2, 3}}
```

Per-column filling uses physical 1-based columns, so it remains aligned with
`usecols`:

```lua
local values = numlua.genfromtxt("data.csv", {
  delimiter = ",",
  usecols = { 1, 3 },
  missing_values = { [3] = "N/A" },
  filling_values = { [3] = 0 },
})
```

### `numlua.recfromcsv(path_or_file[, options])`

Alias for `numlua.genfromtxt` that defaults to `delimiter = ","` and
`names = true`. Explicit options override those defaults.

### `numlua.savetxt(path_or_file, tensor[, options])`

Accepts a tensor, table, or number. Writes a 1-D or 2-D array as numeric/bool
text and returns `true`. The target may
be a path string or an already-open Lua file handle; a caller-owned handle is
written at its current position and is never closed, including when a write
fails. A path ending in `.gz` is gzip-compressed when system zlib is available
(otherwise a clear `numlua.savetxt:` error is raised). Closed handles and
invalid targets raise a `numlua.savetxt:` error.
Options:

| option | default | meaning |
| --- | --- | --- |
| `delimiter` | `" "` | field separator |
| `fmt` | dtype-aware | `printf` format string, function, or table of per-column formats |
| `header` | `""` | text written before the data, one comment-prefixed line per input line |
| `footer` | `""` | text written after the data, one comment-prefixed line per input line |
| `comments` | `"# "` | prefix applied to each header/footer line |
| `newline` | `"\n"` | line terminator for data, header, and footer |
| `encoding` | none | accepted for NumPy compatibility; bytes are written directly |

The default floating formats use enough significant digits to round-trip the
tensor's dtype (`float16`, `float32`, or `float64`); integral dtypes use base 10.
`nan`, `inf`, and `-inf` are written explicitly. Unknown option keys raise a
`numlua.savetxt: unknown option ...` error.

`header` and `footer` are written before and after the data, with `comments`
prepended to each line (including every line of a multi-line string). The
default `comments = "# "` produces lines that `loadtxt` ignores, so header and
footer text can document a file without affecting a round trip. `newline`
applies to data rows and to the header/footer lines; it defaults to `"\n"`.
Pass `comments = ""` to write bare header/footer text. Header and footer text
are written even for empty vectors and zero-column matrices.

A custom `fmt` is applied to every value. A `fmt` table supplies one format
per column, in left-to-right order; each entry may be a `printf` string or a
function, so strings and functions can be mixed. The table length must equal
the number of output columns, and a 1-D vector has one column:

```lua
numlua.savetxt("values.csv", numlua.arange(6):reshape(2, 3), {
  delimiter = ",",
  fmt = { "%.3f", "%d", "%.1e" },
})
```

Zero-dimensional and higher-than-2-D tensors are rejected. Bool tensors are
written as `True`/`False` by default; a custom `fmt` receives `1`/`0`. Text
files do not record shape or dtype, so load with the
matching `dtype` when exact integer or wider floating-point values matter; a
1xN or Nx1 matrix cannot be distinguished from a vector after loading. Integral
values are formatted through Lua numbers, so `int64` values outside the exactly
representable double range (about ±9.0e15) may round; use `.npy` for exact
large 64-bit integers.

## Introspection and version utilities

### `numlua.lib.NumpyVersion(vstring)`

Parses version strings of the form `major.minor.bugfix`, including `aN`/`bN`/
`rcN` pre-release suffixes and `.dev` markers. Returns a version object with
fields `vstring`, `version`, `major`, `minor`, `bugfix`, `pre_release`, and
`is_devversion`, plus comparison metamethods and a `compare(other)` method
accepting another version object or a version string. Invalid strings raise an
error.

### `numlua.__version__`, `numlua.version`

Version metadata aliases: `__version__` is `numlua.VERSION`, and `version` is a
table with `version`, `full_version`, `short_version`, `release`, `git_revision`,
and `git_revision_short` fields (git fields are `"unknown"` in this
source-distributed facade).

### `numlua.show_config([mode])`, `numlua.show_runtime([mode])`, `numlua.get_include()`

`show_config()` prints and returns a table with numlua/Lua/LuaJIT version and
OS/architecture fields; `mode = "dicts"` returns the table without printing,
while `mode = "stdout"` or omitted prints the lines. `show_runtime()` prints
and returns runtime fields including Lua/LuaJIT versions, OS/architecture,
`memory_kb`, and (when available) tensor memory statistics with the same mode
rules. `get_include()` returns the directory containing the loaded
`numlua/init.lua` as a header-path compatibility helper.

## Testing helpers

### `numlua.testing.assert_equal(actual, desired[, options])`, `assert_array_equal(actual, desired[, options])`

Assert equality of array-like values, returning `true` on success and raising a
`numlua.testing.*` error on mismatch. Shapes must match exactly. Options:
`equal_nan` (default `true`, treats NaNs as equal), `strict` (default `false`,
also requires identical dtypes), and `err_msg` (string appended to errors).

### `numlua.testing.assert_allclose(actual, desired[, options])`

Asserts elementwise closeness via `allclose`, returning `true` or raising.
Options: `rtol` (default `1e-7`), `atol` (default `0`), `equal_nan` (default
`true`), and `err_msg`.

### `numlua.testing.assert_array_almost_equal(actual, desired[, decimal])`

Asserts exact shape equality and absolute closeness with tolerance
`1.5 * 10^-decimal` (`decimal` defaults to `6`), returning `true` or raising.

### `numlua.testing.assert_raises(callback, ...)`

Calls `callback` with forwarded arguments and returns the error message string
when an error is raised; raises when the callback succeeds or is not a function.

### `numlua.testing.assert_almost_equal(actual, desired[, decimal])`

Checks shape equality and absolute tolerance `1.5 * 10^-decimal` (`decimal`
defaults to `7`), returning `true` or raising.

### `numlua.testing.assert_array_less(x, y[, options])`

Checks all elements of `x` are strictly less than corresponding `y` elements
(NaN in the same positions is accepted). Options: `err_msg` and `strict`
(requires matching shape and dtype).

### `numlua.testing.assert_string_equal(actual, desired)`

Asserts two Lua strings are equal, returning `true` or raising on mismatch or
non-string input.

### `numlua.testing.assert_raises_regex(callback, pattern, ...)`

Runs `callback` with forwarded arguments, requires an error whose message
matches the Lua pattern `pattern`, and returns the error message string.

### `numlua.testing.assert_approx_equal(actual, desired[, significant])`

Asserts scalar numeric values agree to `significant` digits (default `7`),
handling matching NaNs/infinities and returning `true` or raising.

### `numlua.testing.assert_warns(callback, ...)`, `assert_no_warnings(callback, ...)`

Execute `callback(...)` while recording warnings from `numlua.warnings`.
`assert_warns` requires at least one warning and returns the callback results;
`assert_no_warnings` fails if any warning is emitted and returns the callback
results.

### `numlua.testing.suppress_warnings(callback, ...)`

Runs `callback(...)` under a scoped warnings filter that ignores all warnings,
restores the previous filter stack afterward, and returns the callback results.
Errors raised by the callback propagate after filters are restored.

### `numlua.testing.assert_array_compare(comparison, actual, desired[, options])`

Compares same-shape arrays elementwise with `comparison(left, right)` (scalar
comparator callback); options accept `header`, `err_msg`, `strict` (also require
equal dtypes), and `equal_nan` (default `true`). Returns `true` on success and
raises a descriptive mismatch error otherwise.

### `numlua.testing.build_err_msg`, `print_assert_equal`, `jiffies`, `memusage`, `decorate_methods`, `break_cycles`, `assert_no_gc_cycles`

Compatibility test utilities: `build_err_msg(arrays[, options])` formats
header/error/shape/dtype/value diagnostics; `print_assert_equal(text, actual,
desired)` prints that diagnostic; `jiffies()` returns centisecond ticks based
on `os.clock()` and `memusage()` reads `/proc/self/stat` virtual memory bytes
(falling back to GC KiB); `decorate_methods(class_table, decorator[,
testmatch])` wraps matching `test*` functions; `measure(code[, times[, label]])`
loads and times a Lua code string; `runstring(code, environment)` executes code
with `environment` as its Lua environment; `temppath(callback)` provides and
cleans a temporary file path; `clear_and_catch_warnings(callback[, options])`
scopes warning filters and clears/restores the warning seen registry;
`break_cycles()` runs full Lua GC collections; `assert_no_gc_cycles(callback,
...)` invokes the callback and forces GC before returning its results.

### `numlua.testing.assert_array_max_ulp(a, b[, maxulp[, dtype]])`

Computes the ULP distance between corresponding elements of two same-shaped
arrays using `float16`/`float32`/`float64` precision (optional `dtype` casts
first; mixed dtypes promote with `numlua.result_type`). Default `maxulp = 1`.
Raises if any element exceeds `maxulp` and otherwise returns the differences as
a `float64` tensor with the input shape. Matching NaNs have distance 0; a
single NaN or infinities produce an infinite distance unless identical.

### `numlua.testing.assert_array_almost_equal_nulp(x, y[, nulp])`

Checks NumPy's spacing formula `abs(x - y) <= nulp * spacing(max(abs(x),
abs(y)))` elementwise (after promoting to a common floating dtype), raising
with an ULP error when violated and returning `true` otherwise.

### `numlua.format_parser(formats[, names[, titles[, aligned[, byteorder]]]])`

Builds a structured-format metadata parser for NumPy-style format lists such as
`"i4,f8,c16"` or `{"f4", "f8"}`. Exposed fields are `formats` (normalized
facade dtype names), `names`, `titles`, `aligned`, `byteorder`, `delimiter`,
and `dtype` (a metadata table). `parser:parse(data[, delimiter])` /
`parser.parse(data[, delimiter])` parses delimited text into a table of 1-D
column tensors keyed by `names`, supporting numeric, bool, and complex columns.

## Top-level compatibility helpers

- `numlua.disp(obj[, max_line_width[, precision[, suppress_small]]])` prints
  `array2string` output and returns `nil`.
- `numlua.info(object[, maxwidth[, output[, toplevel]]])` prints/writes tensor,
  function, table, or module summaries; `numlua.source(object[, output])`
  extracts Lua function source when available; `numlua.lookfor(what[, module])`
  returns sorted `{name, doc}` matches by name/docstring substring.
- `numlua.sctypes` groups dtype class tables by category (`int`, `uint`,
  `float`, `complex`, `others`).
- `numlua.bmat`, `numlua.mat`, `numlua.asmatrix` provide matrix/block-matrix
  construction helpers documented with `block` above.
- Top-level `numlua.byte_bounds(t)` and `numlua.tracemalloc_domain` mirror the
  `numlua.lib.array_utils` and `numlua.lib` metadata helpers.
- NumPy constants and sentinels are exposed as `Inf`/`Infinity`/`infty`/`PINF`,
  `NINF`, `NAN`/`NaN`/`nan`, `PZERO`, `NZERO`, and `newaxis`.
- `numlua.geterrobj()`/`numlua.seterrobj(obj)` expose the legacy
  `{bufsize, errormask, errcallback}` view over `seterr`/`setbufsize`/
  `seterrcall`; `numlua.deprecate(message)`/`deprecate_with_doc(message)`
  return callback decorators; `numlua.add_newdoc`/`add_newdoc_ufunc` update the
  docstring storage used by `numlua.lib.add_newdoc`.

## Compatibility modules

- `numlua.exceptions` — callable marker classes for `AxisError`,
  `DTypePromotionError`, `TooHardError`, `ComplexWarning`,
  `VisibleDeprecationWarning`, `ModuleDeprecationWarning`, and `RankWarning`.
  Instances stringify to their message; `AxisError(axis, ndim[, msg_prefix])`
  exposes `axis`, `ndim`, `msg_prefix`, and the NumPy-style message.
- `numlua.warnings` — `warn`, `warn_explicit`, `formatwarning`,
  `showwarning`, `filterwarnings(action, message, category, module, lineno,
  append)`, `simplefilter`, `resetwarnings`, and scoped `catch_warnings(callback
  [, options])` with `record = true`/`records` capture and filter/showwarning
  restoration. Actions support `default`, `error`, `ignore`, `always`,
  `module`, and `once`.
- `numlua.dtypes` — dtype class tables for supported concrete dtypes
  (`BoolDType`, `Int8DType`/`ByteDType`, `UInt8DType`/`UByteDType`,
  `Int16DType`/`ShortDType`, `Int32DType`/`IntDType`, `Int64DType`/
  `LongDType`/`LongLongDType`, `Float32DType`, `Float64DType`,
  `Complex64DType`, `Complex128DType`, plus unsupported-name aliases) with
  `name`/`kind`/`bits`/`itemsize`; calling a concrete class returns its dtype
  string. Abstract classes cannot be instantiated and unsupported dtypes raise
  clear errors. `register_dlpack_dtype({code, bits}, dtype)` stores a validated
  registry mapping and rejects conflicting registrations.
- `numlua.typing` — annotation marker aliases (`ArrayLike`, `DTypeLike`,
  `NDArray`, `DType`, `NBit*`, `ChannelType`, `SupportsDType`, etc.).
- `numlua.lib.mixins` — `NDArrayOperatorsMixin` metatable/table implementing
  arithmetic/comparison/unary operators by dispatching to an object's
  `__array_ufunc__(self, operator, left, right)` method.

## Errors

Invalid arguments raise ordinary Lua errors with a `numlua.<function>:` prefix
where the facade validates them. Errors from luatorch/ATen regarding shape,
dtype, or backend constraints are forwarded as-is.

## Differences from NumPy and known limits

- Axes/indices are 1-based; NumPy examples must shift axes by one.
- Default dtypes differ: `float32` is the luatorch default for constructors and
  Lua numeric tables; NumPy usually defaults to `float64`.
- `logspace` and `geomspace` are 1-D only (NumPy's `axis` keyword is not
  accepted), require finite endpoints, and default to `float32`. `geomspace`
  rejects zero endpoints and requires both endpoints to share a sign.
- `tri`, `vander`, and `identity` keep the facade's `float32` default unless a
  `dtype` is supplied; `vander` accepts a 1-D tensor or Lua table.
- `ptp` is `max - min`; bool input is cast to `int64` so the subtraction is
  defined, and NaN values propagate.
- `compress` uses 1-based axes; with an axis its condition must be 1-D, and a
  condition longer than the selected axis is an error.
- Reductions, including `any`, `all`, and `count_nonzero`, take a single axis
  only, not a tuple of axes.
- The facade has no NumPy-style general dtype-promotion system of its own.
  `mean` promotes integer/bool input to `float64`; elementwise ufuncs delegate
  promotion to ATen. Scalar `where` branches are materialized as 0-D `float32`
  (or `bool`) tensors before ATen broadcasting.
- `dot`/`matmul`/`tensordot`/`einsum` follow NumPy's shape rules where
  documented; `dot`, `matmul`, `inner`, `outer`, `cross`, `tensordot`,
  `einsum`, `vdot`, and `multi_dot` promote mixed operand dtypes with
  `numlua.result_type` before delegating arithmetic to ATen. `vecdot` and
  `linalg.vdot` conjugate their first complex operand. `linalg.sqrtm` supports
  real square matrices (using the eig-based principal root) and complex square
  matrices via Newton iteration. `cross` supports 2-component (scalar z-component result) and 3-component
  vectors, requires the same rank for both operands, and broadcasts batch axes
  through ATen.
- `linalg.vdot` flattens and promotes both operands; `linalg.multi_dot`
  promotes and chains 2-D matrices left-to-right or aligned batches; `linalg.matrix_rank` uses the SVD with an optional absolute
  tolerance; `linalg.slogdet` returns Lua sign/log numbers for one matrix and
  tensors for batches; `linalg.kron` supports N-D and mixed-rank operands
  (including complex tensors) and promotes mixed dtypes with
  `numlua.result_type`. `linalg.cholesky` needs positive-definite input,
  `eigh`/`eigvalsh` need symmetric/Hermitian input, `matrix_power` takes integer
  exponents, and `cond` supports p = 2, -2, 1, infinity, or `"fro"`; `lu`
  returns ATen's `P, L, U`, `lu_solve` solves from those factors, `svdvals`
  returns a 1-D vector for a matrix (or `batch .. min` for stacks), and
  `vector_norm` delegates to `norm`. `inv`/`det`/`slogdet`/`cholesky`/`eigh`/
  `eigvalsh`/`svd`/`svdvals`/`lu`/`lu_solve`/`solve`/`qr`/`cond`/
  `matrix_rank`/`matrix_power`/`pinv`/`lstsq`/`matrix_norm` accept leading
  batch axes. `norm` uses matrix semantics for 2-D+ inputs when `dim` is omitted,
  accepts axis tables and uses matrix semantics with two axes; `vector_norm`
  flattens selected axes; `matrix_norm` supports `keepdims`
  and an axis pair; `tensorsolve` accepts an axes permutation and
  `tensorinv` negative `ind`. `matvec`/`vecmat` use the last dimensions,
  promote mixed dtypes, and broadcast batch axes; `matmul` is a linalg alias
  with promotion. Non-floating real LAPACK/SVD/Solve inputs promote to
  `float64`; complex inputs keep complex dtype for ATen-backed operations
  (`eigh`/`eigvalsh` use a complex Hermitian Jacobi solver; `lu` supports
  complex partial pivoting),
  and mixed pairs use
  `numlua.result_type` before any fallback promotion. `matrix_transpose` needs at least
  2-D input, and `permute_dims` reuses `transpose` validation.
- `trapezoid`/`trapz` integrate along one 1-based axis. A coordinate array may
  be 1-D for the selected axis or have the full input shape; integer/bool input
  promotes to `float64`, complex input keeps its dtype, and coordinates are
  promoted with `numlua.result_type`.
- `convolve`/`correlate` are 1-D only, reject empty or boolean operands, and
  support complex operands (`correlate` conjugates its second operand);
  `i0` uses a truncated power series. `nextafter`/`spacing` support scalar Lua numbers and
  float16/float32/float64 tensors (preserving tensor dtype, with weak scalar
  promotion) and do not cover every subnormal/overflow boundary.
- `interp` requires a strictly increasing 1-D `xp` grid and returns `float64`;
  `left`/`right`/`period` are positional scalars and default to the first/last
  `fp` value and no wrapping.
- `unwrap` takes `discont`, `axis`, and `period` positionally (NumPy exposes
  `discont`/`axis`/`period` as keywords), rejects complex input, preserves
  integer dtypes when `period` is integer-valued (unsigned/bool inputs with
  integer period are rejected), promotes to `float64` for floating periods, and
  returns independent storage.
- `average` accepts no weights, 1-D weights along one axis, or full-shape
  weights; a zero weighted sum raises an error.
- `nanargmin`/`nanargmax` ignore NaNs and raise on all-NaN slices.
- `diff` prepend/append values must match the input rank and non-axis shape
  (numbers fill one slice); `ediff1d` always flattens.
- `broadcast_shapes(...)` returns a Lua shape table and does not allocate a
  tensor. `mgrid`/`ogrid` use `{start, stop[, step]}` slice tables instead of
  Python slice syntax; `ndindex` yields 1-based C-order coordinate tables and
  `ndenumerate` adds values; `block` assembles N-D tiles with at least 2-D
  leaves and uniform nesting.
- `tensordot` contracts trailing/leading axes or explicit axis pairs; free axes
  retain their original order. `einsum` supports one/two operands with repeated
  labels, ellipses, and implicit sorted outputs.
  `binary_repr` widths are limited to 1..53 bits; `base_repr` supports 2..36.
- `copy` clones and `ascontiguousarray` may reuse already-contiguous storage.
  `array`/`asarray` support `ndmin`, `copy`, and C/A/K order; Fortran order is
  rejected. Allocation helpers also validate but otherwise ignore order;
  `eye`/`identity` validate order and support rectangular shapes/offsets;
  `linspace` supports `endpoint` and `retstep`;
  `linalg.tensorinv`/`tensorsolve` reshape tensor systems and do not implement
  the NumPy `axes` permutation.
- `vectorize` broadcasts scalar/tensor/table arguments and applies a Lua
  callback per element; `excluded` arguments pass through unchanged and an
  `otypes` table requests multiple outputs. `frompyfunc` requires fixed arity,
  and `lexsort` supports N-D keys along an axis.
- `numlua.random` uses the global `math.random` state;
  `rand`/`randn`/`uniform`/`normal`/`standard_normal`/`random_sample`/
  `exponential` return `float64`, and `randint`/`binomial`/`poisson`/
  `geometric` return `int64` (`randint` uses an exclusive upper bound).
  `poisson` switches to a normal approximation at rate 50. `gamma` uses
  Marsaglia-Tsang, `beta` uses gamma ratios, and `chisquare` uses
  `gamma(df/2, 2)`. `logistic`/`laplace`/`rayleigh` use inverse-CDF sampling;
  `dirichlet` normalizes gamma draws, and `multinomial` counts categorical
  trials. `pareto`/`weibull`/`lognormal`/`gumbel`/`standard_cauchy` are
  inverse-CDF samplers. `standard_t`/`f` combine normal/chi-square draws,
  `negative_binomial` counts failures, `logseries` uses inverse CDF, and
  `multivariate_normal` requires a Cholesky-compatible covariance.
  `triangular`/`wald`/`vonmises` are continuous samplers; `hypergeometric`
  samples without replacement, and `zipf` uses rejection.
  `noncentral_chisquare`/`noncentral_f` use a Poisson mixture,
  `random_integers` includes its upper bound, and `tomaxint` returns 31-bit
  integers. `multivariate_hypergeometric` samples without replacement across
  category counts; `bytes` returns a binary Lua string. `shuffle` mutates
  along an optional 1-based axis (default first axis), and `permutation`
  returns a shuffled copy (or `1..n` for an integer source).
- `array2string`/`array_str` use a simple bracketed layout without NumPy's
  full alignment; `set_printoptions` changes process-wide defaults and
  `printoptions` scopes them. `threshold`/`edgeitems` summarize flattened
  output, or recursively N-D axes, and `max_line_width` wraps flat/nested
  rows. `linewidth` aliases `max_line_width`; `formatter` callbacks customize
  values by exact dtype, `"int"`/`"float"`/`"bool"` category, or `"all"`
  fallback; `nanstr`/`infstr` rename non-finite values, and `floatmode` selects
  fixed/unique rendering. `format_float_positional`/
  `format_float_scientific` produce standalone float strings. `fromregex` uses Lua patterns and one
  capture (or the whole match) per value, or up to four same-dtype columns from
  a dtype table.
- Core array construction supports the real dtypes plus explicit
  `complex64`/`complex128` construction from real inputs via `array`/`asarray`/
  `astype`. `fft`, `linalg.eig`, and `linalg.eigvals` return luatorch complex
  tensors with `:real()`, `:imag()`, and `:conj()`, and `iscomplexobj`
  recognizes them. `real`/`imag`/`conj`/`angle`/`real_if_close`,
  `sign`/`nan_to_num`/`isreal`/`iscomplex`/`isclose`/`allclose`, and
  `array2string` handle complex tensors; `mean`/`average` preserve complex dtypes
  while `var`/`std` return real squared-magnitude deviations. Text I/O supports
  complex types, while complex `.npy`/`.npz` are not exposed; complex
  literals/pairs in Lua tables are not interpreted automatically. `isfortran` is always false. Non-floating FFT/`eig` inputs
  promote to `float64`.
- `copyto`/`putmask` mutate their destination; `copyto` accepts optional
  `where` and `casting` arguments (default `unsafe`), `putmask` requires
  broadcastable replacement values, `place` cycles values over masked flat
  positions, and `fill_diagonal` supports N-D tensors with scalar values and
  optional wrapping.
  `astype` supports `order`/`casting`/`copy`, rejecting Fortran order.
- `typename`/`obj2sctype`/`sctype2char`/`common_type` cover only the facade's
  dtypes and type characters. `issctype` accepts dtype names/ids, not tensor
  instances; `maximum_sctype` maps to the supported maximum of the same kind;
  `mintypecode`/`find_common_type` use the safe-promotion table. `can_cast`
  supports the documented casting modes; `iinfo`/`finfo` report the facade's
  dtype limits. `nextafter`/`spacing` vectorize on float16/float32/float64 tensors and
  preserve float dtype.
- `cov` defaults to sample covariance (`ddof = 1`) and supports 1-D/2-D input,
  `rowvar = false`, optional `y`, `fweights`/`aweights`; `corrcoef` clips
  round-off to `[-1, 1]`.
- `polyval`/`polyfit` use descending-degree coefficients; `polyfit` returns
  `float64` and supports `rcond`/`full`/weights/covariance in NumPy's positional
  order. `poly` builds coefficients
  from roots; polynomial arithmetic and calculus also use descending
  coefficients, return `float64`, and trim exact leading zeros; `iqr` is
  `quantile(0.75) - quantile(0.25)`.
- Set helpers return sorted 1-D unique results; `isin` preserves the input
  shape while `in1d` flattens. `fromstring` requires a non-empty text separator
  and does not implement binary parsing.
- `deg2rad`/`rad2deg` and `sinc` promote non-floating input to `float64`;
  `heaviside` uses the `x2` branch for zero and NaN. `expm1`, `logaddexp`,
  `logaddexp2`, `cbrt`, `copysign`, `ldexp`, `tan`, `asin`/`arcsin`,
  `acos`/`arccos`, `atan`/`arctan`, `atan2`/`arctan2`, `sinh`, `cosh`,
  `exp2`, `log2`, `log10`, `asinh`, `acosh`, `atanh`, `modf`, and `frexp`
  keep floating input dtypes and promote non-floating input to `float32`;
  `ldexp` requires integer exponents; `frexp` returns an `int32` exponent.
  `fmin`/`fmax` preserve integer/bool dtypes, `signbit` returns `bool`,
  `divmod` uses floor semantics, and `gcd`/`lcm` support signed/unsigned
  integer dtypes through `int64` and promote mixed dtypes via `result_type`.
- `histogram` edges are `float64`; `auto`/`fd`/`sturges`/`scott`/`rice`/`sqrt`
  bin estimators are supported, explicit edges must be strictly increasing, and
  `range` cannot be combined with explicit edges. `histogram2d` accepts
  integer/string/shared/per-axis bins and normalizes density by in-range total
  weight.
  `histogramdd` accepts an `(N, D)` sample tensor or D 1-D column tensors.
- `packbits`/`unpackbits` flatten by default or accept a trailing `axis`, and
  use `uint8` output;
- bitwise operations support `bool`, `int8`, `uint8`, `int16`, and `int32`
  only, wrap to the operand width, and use LuaJIT's 32-bit `bit` semantics.
  `bitwise_count` returns `uint8`; `isdtype` supports the documented kind
  strings and `{ kind, bits }` tables;
  `fromiter` requires a dtype and stops early at `nil`; `mask_indices` requires
  an `n x n` mask callback.
- `ravel_multi_index`/`unravel_index` use 1-based coordinates and flat indices,
  support `"C"`/`"F"` order, and return `int64` tensors.
- `nan_to_num` uses ATen's dtype-maximum defaults when replacement values are
  omitted and applies complex replacements separately to the real/imaginary
  parts; `nancumsum`/`nancumprod` skip NaN rather than returning NaN.
- Elementwise ufuncs delegate dtype promotion to ATen rather than to NumPy's
  promotion rules or `numlua.promote_types`. In particular, `int64` + `float32`
  stays `float32`, integer/integer division produces `float32` (not `float64`),
  and transcendental functions on integral input produce `float32`.
- Elementwise ufuncs have no `out=`, `where=`, `dtype=`, or `casting=` options.
  Arithmetic scalar operands are numbers only; the logical ufuncs additionally
  accept Lua booleans.
- Fancy indexing is not exposed; use the returned luatorch tensors and `torch`
  directly.
- Broadcasting is not reimplemented; it is whatever luatorch/ATen does for the
  delegated operation.
- `.npy` reading supports v1.0, v2.0, and v3.0 headers; writing defaults to
  v1.0 and can emit v2.0/v3.0 with the `version` option. Files must be C order
  on little-endian hosts and use the dtypes listed above. Native-endian `=`
  descr values are only aliases for the little-endian `<` spellings. `save`,
  `load`, `savez`, `savez_compressed`, and `loadz` accept open Lua file handles
  in addition to paths; `loadz` reads from the current handle position to EOF.
- `take` follows NumPy's scalar/N-D index result shapes, uses 1-based indices,
  and resolves negative indices relative to the end of the axis.
- `take_along_axis` uses 1-based indices and resolves negative indices relative
  to the end of the axis; `put` still rejects negative indices in `"raise"`
  mode.
- `put_along_axis` resolves negative indices and broadcasts singleton non-axis
  input dimensions, but values must be scalar or match the indices/broadcast
  size. `delete` accepts integer/table indices, not slice objects; `insert`
  supports one scalar 1-based position at a time.
- `choose` uses 0-based integer indices and accepts `raise`/`wrap`/`clip`
  modes; `extract` flattens both operands and permits a shorter condition
  prefix; `trim_zeros` supports N-D bounding-box and per-axis trimming with
  1-based axes.
- `nanmedian`/`nanquantile`/`nanpercentile` materialize each slice's valid
  values; the median follows `median`'s integer-input dtype behavior, q tables
  stack along the first result axis, and all-NaN slices return NaN.
  `quantile`/`percentile`/`nanquantile`/`nanpercentile` support
  linear/lower/higher/midpoint/nearest interpolation.
- `searchsorted` sorters are 1-based permutations of the sorted axis,
  `*_indices_from` derive 1-based coordinates from the input shape, and complex
  search uses lexicographic ordering.
- `partition`/`argpartition` return a fully sorted result, which satisfies the
  kth-position contract but not NumPy's unspecified ordering of other elements;
  complex inputs use lexicographic ordering.
- `indices`, `diag_indices`, `tril_indices`, and `triu_indices` return 1-based
  integer tensors; `indices` adds a leading axis of length `ndim`.
- `digitize` returns 1-based insertion positions; NumPy returns 0-based bins.
- `vstack`/`hstack`/`dstack`/`column_stack` are wrappers over `concatenate`
  and do not add NumPy's mixed-rank promotion beyond their documented rank
  rules; `hstack` rejects mixed 1-D/N-D inputs. `concatenate`/`stack`/`append`/
  `block` and the stacking wrappers promote mixed dtypes with
  `numlua.result_type`.
- `rollaxis` uses a 1-based destination position and returns a view; `msort`
  always sorts along the first axis.
- `piecewise` callbacks must return a tensor, number, or boolean; scalar
  conditions are expanded to the input shape, and a trailing funclist entry is
  the default.
- `split` boundary tables are 1-based; `split` with an integer section count
  requires an even division, while `array_split` distributes the remainder.
  `hsplit`, `vsplit`, and `dsplit` require at least 1-D, 2-D, and 3-D input.
- `diag`, `diagflat`, `tril`, and `triu` support all facade dtypes including
  `bool`; `tril`/`triu` apply to the last two axes and reject input below 2-D.
- `isclose` compares mixed or integral real dtypes through `float64`, and
  complex operands through a common complex dtype with the NumPy magnitude
  rule; `allclose`, `array_equal`, and `array_equiv` return Lua booleans rather
  than tensors.
- `fromfile`/`tofile` default to binary (`sep = ""`) and carry no shape/dtype
  metadata; both binary and text modes support `complex64`/`complex128`. A non-empty `sep` selects simple numeric text mode, not
  `loadtxt`/`savetxt`: text mode has no headers, comments, quoting, or column
  selection, and it reads a caller-owned handle to EOF. `fromfile` defaults to
  `float64`, so pass the dtype written by `tofile`. Use `.npy` for
  self-describing files.
- `apply_along_axis` takes a Lua callback rather than a NumPy ufunc and has no
  keyword arguments; extra positional arguments are forwarded. Its callback
  must return a scalar or 1-D result, matching NumPy's restriction, and input
  with a zero-size non-axis dimension is rejected because there is no first
  slice to infer the output dtype and shape.
- `apply_over_axes` uses 1-based axes and takes a Lua callback rather than a
  NumPy ufunc; extra positional arguments are a numlua extension. A callback
  result must keep the input rank or drop exactly one dimension (which is
  restored at the same position); NumPy's scalar and table return spellings
  are not accepted by `np.apply_over_axes`, which expects an ndarray.
- `var`/`std`, `nanvar`/`nanstd`, `minmax`, `sum`, `prod`, `mean`, `ptp`,
  `nansum`/`nanprod`/`nanmean`, `nanmin`/`nanmax`, `median`, `nanmedian`,
  `max`/`min`, `any`/`all`, `count_nonzero`, `quantile`/`percentile`/
  `nanquantile`/`nanpercentile`, and `average` accept a non-empty table of
  unique axes (empty tables are rejected); other reductions accept one axis at
  a time. `ddof` must be finite (NumPy permits any value); variance
  denominators are not rounded, and NaN slices return NaN without emitting
  NumPy's runtime warning. Integer/bool `var`/`std` and the NaN statistics
  promote to `float64`, while floating input keeps its dtype.
- `meshgrid` requires 1-D inputs and promotes mixed dtypes with luatorch's
  promotion table (which can differ from NumPy's full promotion table).
  `copy = false` returns expanded views (or materialized promoted values when a
  cast is needed), and the options table is a Lua extension rather than NumPy
  keyword arguments.
- `gradient` defaults to `edge_order = 1` and accepts `{ edge_order = 2 }` as
  its fourth argument; second-order edges need at least three elements. Spacing
  may be uniform, a coordinate vector for one selected axis, or one entry per
  selected axis. Integer/bool input promotes to `float64`; complex input keeps
  its complex dtype.
- Text I/O stores numeric and bool fields: no shape/dtype metadata, quoted
  string columns, or parsed header metadata. `quotechar` makes quoted fields
  atomic during reading, including embedded comment markers, but `savetxt`
  never writes quotes. `loadtxt`/`savetxt`
  accept caller-owned file
  handles at their current position and never close them. Paths ending in
  `.gz` are transparently gzip-compressed/decompressed for `loadtxt`/
  `genfromtxt`/`fromregex`/`savetxt` when the optional system zlib library is
  available; with `NUMLUA_DISABLE_ZLIB=1` those operations raise a clear zlib
  error. `savetxt`
  header/footer text is written as comments, so `loadtxt` ignores it rather
  than interpreting it. `loadtxt`
  defaults to `float32`, and one-row/one-column files are squeezed to 1-D
  unless `ndmin = 2`. `usecols` uses **1-based** column numbers (NumPy uses
  0-based columns), though negative columns count from the end in both. Bool
  fields use `True`/`False` or numeric zero/nonzero spellings. Unknown option
  keys are rejected, and `int64` text output can round values beyond the
  exactly representable double range; use `.npy` when exact large integers
  matter.
- `genfromtxt` keeps the numeric/bool-only text scope: no structured dtypes,
  string columns, or masked-array output (`usemask = true` raises). `loose`
  defaults to `false` (strict) instead of NumPy's `true`; `defaultfmt` is
  validated but unused without structured names. `names` returns a Lua table of
  1-D columns and cannot be combined with `unpack`/`ndmin=2`.
  Missing/filling/converters use 1-based physical column numbers (NumPy uses
  0-based keys), default dtype is `float32`, and a malformed field that is
  neither converted nor missing is an error unless `loose = true` uses the
  filling value or `invalid_raise = false` skips the row. `max_rows` and
  `skip_footer` cannot be combined.
- `argsort` and `sort` accept a `descending` flag that is a numlua extension;
  NumPy has no descending argument. The flag must be a boolean or `nil`.
  `sort` defaults to the last axis and rejects 0-D input, like `argsort`.
- `unique` flattens by default or deduplicates slices with `{ axis = ... }`;
  `equal_nan` is supported but there is no unsorted mode. Its first-occurrence
  and inverse indices are 1-based.
- `nonzero` and `argwhere` return 1-based coordinates in C order and reject
  0-D input; use `flatnonzero` for flat indices or a 0-D scalar.
- `.npz` writing is stored by default and deflate through
  `savez_compressed`; reading and writing support stored, deflate, and ZIP64
  archives. Deflate
  needs a system zlib library through LuaJIT FFI, while stored archives and
  writing remain dependency-free. Writers switch to ZIP64 when classic
  entry/size/offset fields overflow; member names remain limited to 65535
  bytes, and ZIP64 values above Lua's exact integer range are rejected.
- LuaRocks installs the Lua facade; the native `libluatorch.so` must be built
  separately against libtorch.
