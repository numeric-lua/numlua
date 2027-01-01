--
-- numlua.linalg: NumPy-shaped linear algebra names over luatorch tensors.
--
-- Dimensions are 1-based.  Every array result is a luatorch Tensor; scalar
-- results (det, norm) are 0-dimensional Tensors.  No kernels or dtype rules
-- live here.
--
local torch = require("torch")

local linalg = {}

local function tensor(value, name)
  if not torch.is_tensor(value) then
    error(string.format("numlua.linalg.%s expects a tensor, got %s",
      name, type(value)), 3)
  end
  return value
end

local function array_input(value, name)
  if type(value) == "table" then
    local mt = getmetatable(value)
    if mt ~= nil and rawget(mt, "__numlua_poly1d") then
      return rawget(value, "_c")
    end
  end
  if torch.is_tensor(value) then return value end
  if type(value) == "number" or type(value) == "boolean" then
    return torch.tensor(value)
  end
  if type(value) == "table" then
    local ok, converted = pcall(torch.tensor, value)
    if not ok then
      error("numlua.linalg." .. name .. ": input is not numeric", 3)
    end
    return converted
  end
  error(string.format("numlua.linalg.%s expects a tensor, got %s",
    name, type(value)), 3)
end

local function result_dtype(left, right)
  local numlua = package.loaded["numlua"]
  if numlua ~= nil and numlua.result_type ~= nil then
    return numlua.result_type(left, right)
  end
  return torch.dtype_name(torch.promote_types(left, right))
end

local function promote_pair(a, b)
  local dtype = result_dtype(a:dtype(), b:dtype())
  if a:dtype() ~= dtype then a = a:to(dtype) end
  if b:dtype() ~= dtype then b = b:to(dtype) end
  return a, b
end

local function working_float(t)
  local complex = t.is_complex and t:is_complex()
  if not t:is_floating_point() and not complex then return t:to("float64") end
  return t
end

local function promote_float_pair(a, b)
  a, b = promote_pair(a, b)
  local complex = (a.is_complex and a:is_complex()) or
    (b.is_complex and b:is_complex())
  if not a:is_floating_point() and not complex then
    a, b = a:to("float64"), b:to("float64")
  end
  return a, b
end

local function promote_float_list(values)
  local dtype = values[1]:dtype()
  for index = 2, #values do
    dtype = result_dtype(dtype, values[index]:dtype())
  end
  local probe = torch.zeros(0, { dtype = dtype })
  local complex = probe.is_complex and probe:is_complex()
  if not probe:is_floating_point() and not complex then dtype = "float64" end
  for index = 1, #values do
    if values[index]:dtype() ~= dtype then
      values[index] = values[index]:to(dtype)
    end
  end
  return values
end

local function square(value, name)
  value = array_input(value, name)
  local sizes = value:sizes()
  if #sizes < 2 or sizes[#sizes - 1] ~= sizes[#sizes] then
    error(string.format(
      "numlua.linalg.%s expects a square matrix, got %s",
      name, table.concat(sizes, "x")), 3)
  end
  return value
end

local function batch_matrix(value, name)
  tensor(value, name)
  if value:dim() < 2 then
    error(string.format(
      "numlua.linalg.%s expects a matrix, got %d dimensions",
      name, value:dim()), 3)
  end
  return value
end

local function batch_prefix_matches(a, b, count)
  for index = 1, count do
    if a:size(index) ~= b:size(index) then return false end
  end
  return true
end

local function batch_shape(value)
  local shape = {}
  for index = 1, value:dim() - 2 do shape[index] = value:size(index) end
  return shape
end

local function batch_count(value)
  local count = 1
  for index = 1, value:dim() - 2 do count = count * value:size(index) end
  return count
end

local function matrix(value, name)
  tensor(value, name)
  if value:dim() ~= 2 then
    error(string.format(
      "numlua.linalg.%s expects a matrix, got %d dimensions",
      name, value:dim()), 3)
  end
  return value
end

-- norm(t[, p[, dim[, keepdim]]]) delegates to Tensor:norm.  p defaults to 2;
-- dim is 1-based.  With no dim the result is a 0-D flattened/Frobenius norm.
local function norm_axes(t, p, axes, keepdim, name)
  if type(axes) ~= "table" or #axes == 0 then
    error("numlua.linalg." .. name .. ": axis table must not be empty", 2)
  end
  local normalized, seen = {}, {}
  for index = 1, #axes do
    local axis = axes[index]
    if type(axis) ~= "number" or axis % 1 ~= 0 or axis == 0 then
      error("numlua.linalg." .. name .. ": axes must be non-zero integers", 2)
    end
    local dim = axis > 0 and axis or t:dim() + axis + 1
    if dim < 1 or dim > t:dim() then
      error("numlua.linalg." .. name .. ": axis is out of range", 2)
    end
    if seen[dim] then
      error("numlua.linalg." .. name .. ": axes must be unique", 2)
    end
    seen[dim] = true
    normalized[index] = dim
  end
  local selected = {}
  for index = 1, #normalized do selected[normalized[index]] = true end
  local order, free = {}, {}
  for dim = 1, t:dim() do
    if not selected[dim] then
      order[#order + 1] = dim
      free[#free + 1] = dim
    end
  end
  for index = 1, #normalized do order[#order + 1] = normalized[index] end
  local moved = t:permute(order)
  local flat_shape, product = {}, 1
  for index = 1, #free do flat_shape[index] = t:size(free[index]) end
  for index = 1, #normalized do product = product * t:size(normalized[index]) end
  flat_shape[#flat_shape + 1] = product
  local flat = moved:reshape(flat_shape)
  local result = flat:norm(p or 2, #flat_shape, false)
  if keepdim then
    local shape = t:sizes()
    for index = 1, #normalized do shape[normalized[index]] = 1 end
    result = result:reshape(shape)
  end
  return result
end

function linalg.norm(t, p, dim, keepdim)
  t = array_input(t, "norm")
  if p ~= nil and type(p) ~= "number" and p ~= "fro" and p ~= "nuc" then
    error("numlua.linalg.norm: p must be a number, 'fro', 'nuc', or nil", 2)
  end
  if dim ~= nil and type(dim) ~= "number" and type(dim) ~= "table" then
    error("numlua.linalg.norm: dim must be an integer, table, or nil", 2)
  end
  if keepdim ~= nil and type(keepdim) ~= "boolean" then
    error("numlua.linalg.norm: keepdim must be a boolean or nil", 2)
  end
  if type(dim) == "table" then
    if #dim == 2 and (p == nil or p == "fro" or p == "nuc" or p == 1 or
        p == 2 or p == -1 or p == -2 or p == math.huge or
        p == -math.huge) then
      return linalg.matrix_norm(t, p, keepdim, dim)
    end
    if type(p) == "string" then
      error("numlua.linalg.norm: matrix ord requires two axes", 2)
    end
    return norm_axes(t, p, dim, keepdim, "norm")
  end
  if dim == nil and t:dim() >= 2 then
    return linalg.matrix_norm(t, p, keepdim)
  end
  if type(p) == "string" then
    error("numlua.linalg.norm: 'fro'/'nuc' require a two-axis table", 2)
  end
  if dim == 0 then
    error("numlua.linalg.norm: dimensions are 1-based; dim 0 is invalid", 2)
  end
  return t:norm(p, dim, keepdim)
end

function linalg.inv(t)
  return working_float(square(t, "inv")):inverse()
end

function linalg.det(t)
  return working_float(square(t, "det")):det()
end

function linalg.solve(a, b)
  a = square(a, "solve")
  b = array_input(b, "solve")
  local ndim = a:dim()
  local n = a:size(ndim - 1)
  local batch_rank = ndim - 2
  local bdims = b:sizes()
  local valid = false
  if #bdims == 1 and bdims[1] == n then
    valid = true
  elseif #bdims == batch_rank + 1 and bdims[#bdims] == n and
      batch_prefix_matches(a, b, batch_rank) then
    valid = true
  elseif #bdims == batch_rank + 2 and bdims[#bdims - 1] == n and
      batch_prefix_matches(a, b, batch_rank) then
    valid = true
  end
  if not valid then
    error(string.format(
      "numlua.linalg.solve: incompatible right-hand side shape %s for " ..
      "%s (first dimension must match)", table.concat(bdims, "x"),
      table.concat(a:sizes(), "x")), 2)
  end
  a, b = promote_float_pair(a, b)
  return a:solve(b)
end

-- svd(t[, full_matrices]) returns U, S, Vh.  full_matrices defaults to true,
-- following luatorch/NumPy.
function linalg.svd(t, full_matrices, compute_uv)
  t = array_input(t, "svd")
  batch_matrix(t, "svd")
  t = working_float(t)
  if full_matrices ~= nil and type(full_matrices) ~= "boolean" then
    error("numlua.linalg.svd: full_matrices must be a boolean or nil", 2)
  end
  if compute_uv ~= nil and type(compute_uv) ~= "boolean" then
    error("numlua.linalg.svd: compute_uv must be a boolean or nil", 2)
  end
  if compute_uv == false then
    local _, singular = t:svd(full_matrices)
    return singular
  end
  return t:svd(full_matrices)
end

-- pinv(t[, rcond]) is the Moore-Penrose pseudoinverse via SVD.  Singular
-- values at or below rcond * largest_singular_value are treated as zero.
function linalg.pinv(t, rcond)
  t = array_input(t, "pinv")
  batch_matrix(t, "pinv")
  t = working_float(t)
  rcond = rcond or 1e-15
  if type(rcond) ~= "number" or rcond < 0 then
    error("numlua.linalg.pinv: rcond must be a non-negative number", 2)
  end
  local ndim = t:dim()
  local rows, columns = t:size(ndim - 1), t:size(ndim)
  if ndim == 2 then
    local u, s, vh = t:svd(false)
    local singular = s:reshape({ s:numel() })
    local count = singular:numel()
    local largest = singular:max():item()
    local cutoff = rcond * (largest > 0 and largest or 1)
    local complex = t.is_complex and t:is_complex()
    local real_dtype = t:dtype() == "complex64" and "float32" or
      (complex and "float64" or t:dtype())
    local inverse = torch.zeros(count, count, { dtype = real_dtype })
    for index = 1, count do
      local value = singular:get(index)
      if value > cutoff then inverse:set(index, index, 1 / value) end
    end
    if complex then
      inverse = inverse:to(t:dtype())
      return vh:conj():t():matmul(inverse):matmul(u:conj():t())
    end
    return vh:t():matmul(inverse):matmul(u:t())
  end
  local count = batch_count(t)
  local flat = t:reshape(count, rows, columns)
  local outputs = {}
  for index = 1, count do
    outputs[index] = linalg.pinv(flat:select(1, index), rcond)
  end
  local shape = batch_shape(t)
  shape[#shape + 1] = columns
  shape[#shape + 1] = rows
  if count == 0 then return torch.empty(shape, { dtype = t:dtype() }) end
  return torch.stack(outputs, 1):reshape(shape)
end

-- lstsq(a, b[, rcond]) returns the minimum-norm least-squares solution using
-- the SVD pseudoinverse.  It is a convenience wrapper, not a LAPACK driver.
function linalg.lstsq(a, b, rcond)
  a = array_input(a, "lstsq")
  b = array_input(b, "lstsq")
  a, b = promote_float_pair(a, b)
  batch_matrix(a, "lstsq")
  local ndim = a:dim()
  local rows = a:size(ndim - 1)
  local batch_rank = ndim - 2
  local bdims = b:sizes()
  local mode
  if #bdims == 1 and bdims[1] == rows then
    mode = "shared_vector"
  elseif #bdims == batch_rank + 1 and bdims[#bdims] == rows and
      batch_prefix_matches(a, b, batch_rank) then
    mode = "batch_vector"
  elseif #bdims == batch_rank + 2 and bdims[#bdims - 1] == rows and
      batch_prefix_matches(a, b, batch_rank) then
    mode = "batch_matrix"
  else
    error(string.format(
      "numlua.linalg.lstsq: incompatible right-hand side shape %s for %s",
      table.concat(bdims, "x"), table.concat(a:sizes(), "x")), 2)
  end
  if ndim == 2 and mode ~= "shared_vector" and mode ~= "batch_matrix" then
    error("numlua.linalg.lstsq: invalid right-hand side", 2)
  end
  local count = batch_count(a)
  if ndim == 2 then return linalg.pinv(a, rcond):matmul(b) end
  local flat_a = a:reshape(count, rows, a:size(ndim))
  local flat_b
  if mode == "batch_vector" then
    flat_b = b:reshape(count, rows)
  elseif mode == "batch_matrix" then
    flat_b = b:reshape(count, rows, b:size(b:dim()))
  end
  local outputs = {}
  for index = 1, count do
    local right = mode == "shared_vector" and b
      or flat_b:select(1, index)
    outputs[index] = linalg.lstsq(flat_a:select(1, index), right, rcond)
  end
  local shape = batch_shape(a)
  if mode == "batch_matrix" then
    shape[#shape + 1] = a:size(ndim)
    shape[#shape + 1] = b:size(b:dim())
  else
    shape[#shape + 1] = a:size(ndim)
  end
  if count == 0 then return torch.empty(shape, { dtype = a:dtype() }) end
  return torch.stack(outputs, 1):reshape(shape)
end

-- matrix_norm(t[, ord]) supports the Frobenius norm (default), the spectral
-- and smallest-singular-value norms (2 and -2), 1, infinity, and the nuclear
-- norm for a 2-D matrix.  ord=2, ord=-2, and "nuc" use the SVD.
function linalg.matrix_norm(t, ord, keepdims, axis_value)
  t = array_input(t, "matrix_norm")
  batch_matrix(t, "matrix_norm")
  if keepdims ~= nil and type(keepdims) ~= "boolean" then
    error("numlua.linalg.matrix_norm: keepdims must be a boolean or nil", 2)
  end
  ord = ord or "fro"
  local ndim = t:dim()
  if axis_value ~= nil then
    if type(axis_value) ~= "table" or #axis_value ~= 2 then
      error("numlua.linalg.matrix_norm: axis must be a two-entry table", 2)
    end
    local normalized, seen = {}, {}
    for index = 1, 2 do
      local axis = axis_value[index]
      if type(axis) ~= "number" or axis % 1 ~= 0 or axis == 0 then
        error("numlua.linalg.matrix_norm: axes must be non-zero integers", 2)
      end
      local dim = axis > 0 and axis or ndim + axis + 1
      if dim < 1 or dim > ndim or seen[dim] then
        error("numlua.linalg.matrix_norm: axes must be a unique pair", 2)
      end
      seen[dim] = true
      normalized[index] = dim
    end
    local selected = { [normalized[1]] = true, [normalized[2]] = true }
    local order, free = {}, {}
    for dim = 1, ndim do
      if not selected[dim] then
        order[#order + 1] = dim
        free[#free + 1] = dim
      end
    end
    order[#order + 1] = normalized[1]
    order[#order + 1] = normalized[2]
    local moved = t:permute(order)
    local flat = moved:reshape(#free == 0 and 1 or
      (function()
        local size = 1
        for index = 1, #free do size = size * t:size(free[index]) end
        return size
      end)(), t:size(normalized[1]), t:size(normalized[2]))
    local count = flat:size(1)
    local outputs = {}
    for index = 1, count do
      outputs[index] = linalg.matrix_norm(flat:select(1, index), ord, false)
    end
    local shape = {}
    for index = 1, #free do shape[index] = t:size(free[index]) end
    if keepdims then
      local target = t:sizes()
      target[normalized[1]], target[normalized[2]] = 1, 1
      return torch.stack(outputs, 1):reshape(target)
    end
    return torch.stack(outputs, 1):reshape(shape)
  end
  if ndim > 2 then
    local count = batch_count(t)
    local flat = t:reshape(count, t:size(ndim - 1), t:size(ndim))
    local outputs = {}
    for index = 1, count do
      outputs[index] = linalg.matrix_norm(flat:select(1, index), ord)
    end
    local shape = batch_shape(t)
    if keepdims then
      shape[#shape + 1] = 1
      shape[#shape + 1] = 1
    end
    if count == 0 then return torch.empty(shape, { dtype = t:dtype() }) end
    return torch.stack(outputs, 1):reshape(shape)
  end
  local function finish(value)
    if keepdims then return value:reshape({ 1, 1 }) end
    return value
  end
  if ord == "fro" or ord == "f" then
    return finish(t:norm(2))
  elseif ord == 1 then
    return finish(t:abs():sum(1):max())
  elseif ord == math.huge then
    return finish(t:abs():sum(2):max())
  elseif ord == -1 then
    return finish(t:abs():sum(1):min())
  elseif ord == -math.huge then
    return finish(t:abs():sum(2):min())
  elseif ord == 2 or ord == -2 or ord == "nuc" then
    local _, s = t:svd(false)
    local result
    if ord == "nuc" then result = s:sum()
    elseif ord == -2 then result = s:min()
    else result = s:max() end
    if keepdims then result = result:reshape({ 1, 1 }) end
    return result
  end
  error("numlua.linalg.matrix_norm: unsupported ord " .. tostring(ord), 2)
end

-- qr(t[, mode]) returns Q, R.  mode is "reduced" (default), "complete", or
-- "r"; shape and mode errors are ATen's.
function linalg.qr(t, mode)
  t = array_input(t, "qr")
  batch_matrix(t, "qr")
  t = working_float(t)
  if mode ~= nil and type(mode) ~= "string" then
    error("numlua.linalg.qr: mode must be a string or nil", 2)
  end
  return t:qr(mode)
end

local function product_shape(t, first, last)
  local product = 1
  for index = first, last do product = product * t:size(index) end
  return product
end

function linalg.tensorinv(t, ind)
  t = array_input(t, "tensorinv")
  ind = ind == nil and 2 or ind
  if type(ind) ~= "number" or ind % 1 ~= 0 then
    error("numlua.linalg.tensorinv: ind must be an integer in 1..ndim-1", 2)
  end
  if ind < 0 then ind = t:dim() + ind end
  if ind < 1 or ind >= t:dim() then
    error("numlua.linalg.tensorinv: ind must be an integer in 1..ndim-1", 2)
  end
  local left = product_shape(t, 1, ind)
  local right = product_shape(t, ind + 1, t:dim())
  if left ~= right then
    error("numlua.linalg.tensorinv: leading and trailing products must match", 2)
  end
  local inverse = linalg.pinv(t:reshape(left, right))
  local shape = {}
  for index = ind + 1, t:dim() do shape[#shape + 1] = t:size(index) end
  for index = 1, ind do shape[#shape + 1] = t:size(index) end
  return inverse:reshape(shape)
end

function linalg.tensorsolve(a, b, axes)
  a = array_input(a, "tensorsolve")
  b = array_input(b, "tensorsolve")
  a, b = promote_float_pair(a, b)
  if axes ~= nil then
    if type(axes) ~= "table" or #axes ~= a:dim() then
      error("numlua.linalg.tensorsolve: axes must be a full permutation", 2)
    end
    local seen = {}
    for index = 1, #axes do
      local axis = axes[index]
      if type(axis) ~= "number" or axis % 1 ~= 0 or axis == 0 then
        error("numlua.linalg.tensorsolve: axes must be non-zero integers", 2)
      end
      local dim = axis > 0 and axis or a:dim() + axis + 1
      if dim < 1 or dim > a:dim() or seen[dim] then
        error("numlua.linalg.tensorsolve: axes must be a unique permutation",
          2)
      end
      seen[dim] = true
    end
    a = a:permute(axes)
  end
  if a:dim() % 2 ~= 0 then
    error("numlua.linalg.tensorsolve expects an even-rank coefficient tensor", 2)
  end
  local half = math.floor(a:dim() / 2)
  local left, right = product_shape(a, 1, half),
    product_shape(a, half + 1, a:dim())
  if left ~= right then
    error("numlua.linalg.tensorsolve: coefficient halves must have equal " ..
      "products", 2)
  end
  if b:dim() ~= half then
    error("numlua.linalg.tensorsolve: b rank must match half the input rank", 2)
  end
  for index = 1, half do
    if b:size(index) ~= a:size(index) then
      error("numlua.linalg.tensorsolve: b shape does not match the " ..
        "coefficient tensor", 2)
    end
  end
  local solution = a:reshape(left, right):solve(b:reshape(left))
  local shape = {}
  for index = 1, half do shape[index] = a:size(index) end
  return solution:reshape(shape)
end

function linalg.lu(t)
  local input = square(t, "lu")
  if not (input.is_complex and input:is_complex()) then
    return working_float(input):lu()
  end
  local dtype = input:dtype()
  local real_dtype = dtype == "complex64" and "float32" or "float64"
  local ndim = input:dim()
  local n = input:size(ndim)
  local function single(matrix)
    local real_values = matrix:real():totable()
    local imag_values = matrix:imag():totable()
    local U, L, P = {}, {}, {}
    for row = 1, n do
      U[row], L[row], P[row] = {}, {}, {}
      for column = 1, n do
        U[row][column] = { real_values[row][column], imag_values[row][column] }
        L[row][column] = { 0, 0 }
        P[row][column] = { row == column and 1 or 0, 0 }
      end
    end
    local function magnitude(value)
      return math.sqrt(value[1] ^ 2 + value[2] ^ 2)
    end
    local function divide(left, right)
      local denominator = right[1] ^ 2 + right[2] ^ 2
      if denominator == 0 then return { 0, 0 }, true end
      return {
        (left[1] * right[1] + left[2] * right[2]) / denominator,
        (left[2] * right[1] - left[1] * right[2]) / denominator,
      }, false
    end
    for pivot_column = 1, n do
      local pivot_row, largest = pivot_column,
        magnitude(U[pivot_column][pivot_column])
      for row = pivot_column + 1, n do
        local candidate = magnitude(U[row][pivot_column])
        if candidate > largest then
          pivot_row, largest = row, candidate
        end
      end
      if pivot_row ~= pivot_column then
        U[pivot_column], U[pivot_row] = U[pivot_row], U[pivot_column]
        P[pivot_column], P[pivot_row] = P[pivot_row], P[pivot_column]
        for column = 1, pivot_column - 1 do
          L[pivot_column][column], L[pivot_row][column] =
            L[pivot_row][column], L[pivot_column][column]
        end
      end
      local pivot = U[pivot_column][pivot_column]
      if pivot[1] ~= 0 or pivot[2] ~= 0 then
        for row = pivot_column + 1, n do
          local factor, singular = divide(U[row][pivot_column], pivot)
          if singular then factor = { 0, 0 } end
          L[row][pivot_column] = factor
          for column = pivot_column, n do
            local product = {
              factor[1] * U[pivot_column][column][1] -
                factor[2] * U[pivot_column][column][2],
              factor[1] * U[pivot_column][column][2] +
                factor[2] * U[pivot_column][column][1],
            }
            U[row][column][1] = U[row][column][1] - product[1]
            U[row][column][2] = U[row][column][2] - product[2]
          end
        end
      end
    end
    for index = 1, n do L[index][index] = { 1, 0 } end
    local function to_tensor(items)
      local real_rows, imag_rows = {}, {}
      for row = 1, n do
        real_rows[row], imag_rows[row] = {}, {}
        for column = 1, n do
          real_rows[row][column] = items[row][column][1]
          imag_rows[row][column] = items[row][column][2]
        end
      end
      return torch.complex(
        torch.tensor(real_rows, { dtype = real_dtype }),
        torch.tensor(imag_rows, { dtype = real_dtype }))
    end
    return to_tensor(P), to_tensor(L), to_tensor(U)
  end
  if ndim == 2 then return single(input) end
  local count = batch_count(input)
  local flat = input:reshape(count, n, n)
  local Ps, Ls, Us = {}, {}, {}
  for index = 1, count do
    local P, L, U = single(flat:select(1, index))
    Ps[index], Ls[index], Us[index] = P, L, U
  end
  local shape = batch_shape(input)
  shape[#shape + 1], shape[#shape + 2] = n, n
  if count == 0 then
    local empty = torch.complex(
      torch.empty(shape, { dtype = real_dtype }),
      torch.empty(shape, { dtype = real_dtype }))
    return empty:clone(), empty:clone(), empty:clone()
  end
  return torch.stack(Ps, 1):reshape(shape),
    torch.stack(Ls, 1):reshape(shape),
    torch.stack(Us, 1):reshape(shape)
end

function linalg.lu_solve(p, l, u, b)
  p = square(p, "lu_solve")
  l = square(l, "lu_solve")
  u = square(u, "lu_solve")
  b = array_input(b, "lu_solve")
  local ndim = p:dim()
  local n = p:size(ndim - 1)
  local batch_rank = ndim - 2
  for index = 1, ndim do
    if l:size(index) ~= p:size(index) or u:size(index) ~= p:size(index) then
      error("numlua.linalg.lu_solve expects matching P, L, U factors", 2)
    end
  end
  local dims = b:sizes()
  local valid = false
  if #dims == 1 and dims[1] == n then
    valid = true
  elseif #dims == batch_rank + 1 and dims[#dims] == n and
      batch_prefix_matches(p, b, batch_rank) then
    valid = true
  elseif #dims == batch_rank + 2 and dims[#dims - 1] == n and
      batch_prefix_matches(p, b, batch_rank) then
    valid = true
  end
  if not valid then
    error(string.format(
      "numlua.linalg.lu_solve: incompatible right-hand side shape %s " ..
      "(first dimension must match)", table.concat(dims, "x")), 2)
  end
  local promoted = promote_float_list({ p, l, u, b })
  p, l, u, b = promoted[1], promoted[2], promoted[3], promoted[4]
  local right = b
  local batched_vector = batch_rank > 0 and #dims == batch_rank + 1
  if batched_vector then right = b:unsqueeze(b:dim() + 1) end
  local pb = p:matmul(right)
  if batched_vector then pb = pb:squeeze(pb:dim()) end
  return u:solve(l:solve(pb))
end

function linalg.svdvals(t)
  t = array_input(t, "svdvals")
  t = batch_matrix(t, "svdvals")
  t = working_float(t)
  local _, singular = t:svd(false)
  return singular
end

function linalg.vector_norm(t, ord, axis, keepdims)
  t = array_input(t, "vector_norm")
  if ord ~= nil and type(ord) ~= "number" then
    error("numlua.linalg.vector_norm: ord must be a number or nil", 2)
  end
  if keepdims ~= nil and type(keepdims) ~= "boolean" then
    error("numlua.linalg.vector_norm: keepdims must be a boolean or nil", 2)
  end
  if type(axis) == "table" then
    return norm_axes(t, ord, axis, keepdims, "vector_norm")
  end
  return t:norm(ord, axis, keepdims)
end

function linalg.cholesky(t)
  return working_float(square(t, "cholesky")):cholesky()
end

local function complex_qr_eig(input, want_vectors)
  local ndim = input:dim()
  if ndim < 2 or input:size(ndim - 1) ~= input:size(ndim) then
    error("numlua.linalg.eig expects square matrices", 2)
  end
  local function one(matrix)
    local n = matrix:size(1)
    local real_in, imag_in = matrix:real():totable(), matrix:imag():totable()
    local ar, ai = {}, {}
    for i = 1, n do
      ar[i], ai[i] = {}, {}
      for j = 1, n do
        ar[i][j], ai[i][j] = real_in[i][j], imag_in[i][j]
      end
    end
    local orig_ar, orig_ai = {}, {}
    for i = 1, n do
      orig_ar[i], orig_ai[i] = {}, {}
      for j = 1, n do
        orig_ar[i][j], orig_ai[i][j] = ar[i][j], ai[i][j]
      end
    end
    local vr, vi = {}, {}
    for i = 1, n do
      vr[i], vi[i] = {}, {}
      for j = 1, n do
        vr[i][j] = i == j and 1 or 0
        vi[i][j] = 0
      end
    end
    local function cmul(ar1, ai1, ar2, ai2)
      return ar1 * ar2 - ai1 * ai2, ar1 * ai2 + ai1 * ar2
    end
    local function cdiv(ar1, ai1, ar2, ai2)
      local denom = ar2 * ar2 + ai2 * ai2
      return (ar1 * ar2 + ai1 * ai2) / denom,
        (ai1 * ar2 - ar1 * ai2) / denom
    end
    local function cabs(ar1, ai1)
      return math.sqrt(ar1 * ar1 + ai1 * ai1)
    end
    local function csqrt(ar1, ai1)
      local magnitude = cabs(ar1, ai1)
      if magnitude == 0 then return 0, 0 end
      local real_part = math.sqrt((magnitude + ar1) / 2)
      local imag_part = math.sqrt((magnitude - ar1) / 2)
      if ai1 < 0 then imag_part = -imag_part end
      return real_part, imag_part
    end
    local scale = 0
    for i = 1, n do
      for j = 1, n do
        local value = cabs(ar[i][j], ai[i][j])
        if value > scale then scale = value end
      end
    end
    if scale == 0 then scale = 1 end
    local tolerance = matrix:dtype() == "complex64" and 1e-5 or 1e-12
    local max_iterations = math.max(1000, 500 * n)
    for _ = 1, max_iterations do
      local below = 0
      for i = 2, n do
        for j = 1, i - 1 do
          local value = cabs(ar[i][j], ai[i][j])
          if value > below then below = value end
        end
      end
      if below <= tolerance * scale then break end
      local shift_real, shift_imag
      if n == 1 then
        shift_real, shift_imag = ar[1][1], ai[1][1]
      else
        local a_r, a_i = ar[n - 1][n - 1], ai[n - 1][n - 1]
        local b_r, b_i = ar[n - 1][n], ai[n - 1][n]
        local c_r, c_i = ar[n][n - 1], ai[n][n - 1]
        local d_r, d_i = ar[n][n], ai[n][n]
        local diff_r, diff_i = a_r - d_r, a_i - d_i
        local diff2_r, diff2_i = cmul(diff_r, diff_i, diff_r, diff_i)
        local bc_r, bc_i = cmul(b_r, b_i, c_r, c_i)
        local disc_r, disc_i = diff2_r + 4 * bc_r, diff2_i + 4 * bc_i
        local sqrt_r, sqrt_i = csqrt(disc_r, disc_i)
        local tr_r, tr_i = a_r + d_r, a_i + d_i
        local l1_r, l1_i = (tr_r + sqrt_r) / 2, (tr_i + sqrt_i) / 2
        local l2_r, l2_i = (tr_r - sqrt_r) / 2, (tr_i - sqrt_i) / 2
        local d1 = cabs(l1_r - d_r, l1_i - d_i)
        local d2 = cabs(l2_r - d_r, l2_i - d_i)
        if d1 <= d2 then shift_real, shift_imag = l1_r, l1_i
        else shift_real, shift_imag = l2_r, l2_i end
      end
      -- Orthonormal basis of (A - shift I) by modified Gram-Schmidt.
      local qr_r, qr_i = {}, {}
      for row = 1, n do qr_r[row], qr_i[row] = {}, {} end
      for column = 1, n do
        local v_r, v_i = {}, {}
        for row = 1, n do
          v_r[row] = ar[row][column]
          v_i[row] = ai[row][column]
          if row == column then
            v_r[row] = v_r[row] - shift_real
            v_i[row] = v_i[row] - shift_imag
          end
        end
        for _ = 1, 2 do
          for previous = 1, column - 1 do
            local dot_r, dot_i = 0, 0
            for row = 1, n do
              local cr, ci = cmul(qr_r[row][previous],
                -qr_i[row][previous], v_r[row], v_i[row])
              dot_r, dot_i = dot_r + cr, dot_i + ci
            end
            for row = 1, n do
              local pr, pi = cmul(qr_r[row][previous],
                qr_i[row][previous], dot_r, dot_i)
              v_r[row], v_i[row] = v_r[row] - pr, v_i[row] - pi
            end
          end
        end
        local norm = 0
        for row = 1, n do
          norm = norm + v_r[row] * v_r[row] + v_i[row] * v_i[row]
        end
        norm = math.sqrt(norm)
        if norm <= 1e-14 then
          for basis = 1, n do
            local w_r, w_i = {}, {}
            for row = 1, n do
              w_r[row] = row == basis and 1 or 0
              w_i[row] = 0
            end
            for previous = 1, column - 1 do
              local dot_r, dot_i = 0, 0
              for row = 1, n do
                local cr, ci = cmul(qr_r[row][previous],
                  -qr_i[row][previous], w_r[row], w_i[row])
                dot_r, dot_i = dot_r + cr, dot_i + ci
              end
              for row = 1, n do
                local pr, pi = cmul(qr_r[row][previous],
                  qr_i[row][previous], dot_r, dot_i)
                w_r[row], w_i[row] = w_r[row] - pr, w_i[row] - pi
              end
            end
            local candidate = 0
            for row = 1, n do
              candidate = candidate + w_r[row] * w_r[row] +
                w_i[row] * w_i[row]
            end
            if candidate > 1e-24 then
              v_r, v_i = w_r, w_i
              norm = math.sqrt(candidate)
              break
            end
          end
        end
        if norm <= 1e-14 then norm = 1 end
        for row = 1, n do
          qr_r[row][column] = v_r[row] / norm
          qr_i[row][column] = v_i[row] / norm
        end
      end
      -- A_new = Q^H A Q, computed directly to preserve similarity.
      local temp_r, temp_i = {}, {}
      for row = 1, n do
        temp_r[row], temp_i[row] = {}, {}
        for column = 1, n do
          local sr, si = 0, 0
          for k = 1, n do
            local pr, pi = cmul(ar[row][k], ai[row][k],
              qr_r[k][column], qr_i[k][column])
            sr, si = sr + pr, si + pi
          end
          temp_r[row][column], temp_i[row][column] = sr, si
        end
      end
      local new_r, new_i = {}, {}
      for row = 1, n do
        new_r[row], new_i[row] = {}, {}
        for column = 1, n do
          local sr, si = 0, 0
          for k = 1, n do
            local pr, pi = cmul(qr_r[k][row], -qr_i[k][row],
              temp_r[k][column], temp_i[k][column])
            sr, si = sr + pr, si + pi
          end
          new_r[row][column], new_i[row][column] = sr, si
        end
      end
      ar, ai = new_r, new_i
      -- V = V Q
      local new_vr, new_vi = {}, {}
      for row = 1, n do
        new_vr[row], new_vi[row] = {}, {}
        for column = 1, n do
          local sr, si = 0, 0
          for k = 1, n do
            local pr, pi = cmul(vr[row][k], vi[row][k],
              qr_r[k][column], qr_i[k][column])
            sr, si = sr + pr, si + pi
          end
          new_vr[row][column], new_vi[row][column] = sr, si
        end
      end
      vr, vi = new_vr, new_vi
    end
    local order = {}
    for index = 1, n do order[index] = index end
    table.sort(order, function(left, right)
      if ar[left][left] == ar[right][right] then
        if ai[left][left] == ai[right][right] then return left < right end
        return ai[left][left] < ai[right][right]
      end
      return ar[left][left] < ar[right][right]
    end)
    local value_real, value_imag = {}, {}
    for index = 1, n do
      local source = order[index]
      value_real[index], value_imag[index] = ar[source][source],
        ai[source][source]
    end
    local dtype = matrix:dtype() == "complex64" and "complex64" or
      "complex128"
    local real_dtype = dtype == "complex64" and "float32" or "float64"
    local result_values = torch.complex(
      torch.tensor(value_real, { dtype = real_dtype }),
      torch.tensor(value_imag, { dtype = real_dtype }))
    if not want_vectors then return result_values end
    local function solve_system(matrix_r, matrix_i, rhs_r, rhs_i)
      local m_r, m_i = {}, {}
      for row = 1, n do
        m_r[row], m_i[row] = {}, {}
        for column = 1, n do
          m_r[row][column] = matrix_r[row][column]
          m_i[row][column] = matrix_i[row][column]
        end
      end
      local x_r, x_i = {}, {}
      for row = 1, n do x_r[row], x_i[row] = rhs_r[row], rhs_i[row] end
      for column = 1, n do
        local pivot, pivot_magnitude = column, -1
        for row = column, n do
          local magnitude = cabs(m_r[row][column], m_i[row][column])
          if magnitude > pivot_magnitude then
            pivot, pivot_magnitude = row, magnitude
          end
        end
        if pivot_magnitude <= 1e-300 then return nil end
        if pivot ~= column then
          m_r[column], m_r[pivot] = m_r[pivot], m_r[column]
          m_i[column], m_i[pivot] = m_i[pivot], m_i[column]
          x_r[column], x_r[pivot] = x_r[pivot], x_r[column]
          x_i[column], x_i[pivot] = x_i[pivot], x_i[column]
        end
        for row = column + 1, n do
          local fr, fi = cdiv(m_r[row][column], m_i[row][column],
            m_r[column][column], m_i[column][column])
          for k = column + 1, n do
            local pr, pi = cmul(fr, fi, m_r[column][k], m_i[column][k])
            m_r[row][k], m_i[row][k] = m_r[row][k] - pr, m_i[row][k] - pi
          end
          m_r[row][column], m_i[row][column] = 0, 0
          local br, bi = cmul(fr, fi, x_r[column], x_i[column])
          x_r[row], x_i[row] = x_r[row] - br, x_i[row] - bi
        end
      end
      for row = n, 1, -1 do
        local sr, si = x_r[row], x_i[row]
        for k = row + 1, n do
          local pr, pi = cmul(m_r[row][k], m_i[row][k], x_r[k], x_i[k])
          sr, si = sr - pr, si - pi
        end
        x_r[row], x_i[row] = cdiv(sr, si, m_r[row][row], m_i[row][row])
      end
      return x_r, x_i
    end
    local vector_real, vector_imag = {}, {}
    for index = 1, n do
      local lambda_real, lambda_imag = value_real[index], value_imag[index]
      local vec_r, vec_i = {}, {}
      for row = 1, n do vec_r[row], vec_i[row] = 1, (row % 2) * 0.5 end
      local perturb = tolerance * scale
      for _ = 1, 4 do
        local shifted_r, shifted_i = {}, {}
        for row = 1, n do
          shifted_r[row], shifted_i[row] = {}, {}
          for column = 1, n do
            shifted_r[row][column] = orig_ar[row][column]
            shifted_i[row][column] = orig_ai[row][column]
            if row == column then
              shifted_r[row][column] = shifted_r[row][column] -
                lambda_real + perturb
              shifted_i[row][column] = shifted_i[row][column] - lambda_imag
            end
          end
        end
        local solved_r, solved_i = solve_system(shifted_r, shifted_i,
          vec_r, vec_i)
        if solved_r == nil then break end
        vec_r, vec_i = solved_r, solved_i
        local norm = 0
        for row = 1, n do norm = norm + vec_r[row] * vec_r[row] +
          vec_i[row] * vec_i[row] end
        norm = math.sqrt(norm)
        if norm == 0 then norm = 1 end
        for row = 1, n do vec_r[row], vec_i[row] = vec_r[row] / norm,
          vec_i[row] / norm end
      end
      for row = 1, n do
        vector_real[row] = vector_real[row] or {}
        vector_imag[row] = vector_imag[row] or {}
        vector_real[row][index] = vec_r[row]
        vector_imag[row][index] = vec_i[row]
      end
    end
    local result_vectors = torch.complex(
      torch.tensor(vector_real, { dtype = real_dtype }),
      torch.tensor(vector_imag, { dtype = real_dtype }))
    return result_values, result_vectors
  end
  if ndim > 2 then
    local count = batch_count(input)
    local size = input:size(ndim)
    local flat = input:reshape(count, size, size)
    local value_list, vector_list = {}, {}
    for index = 1, count do
      local v, w = one(flat:select(1, index))
      value_list[index] = v
      if want_vectors then vector_list[index] = w end
    end
    local value_shape = batch_shape(input)
    value_shape[#value_shape + 1] = size
    local result = torch.stack(value_list, 1):reshape(value_shape)
    if not want_vectors then return result end
    local vector_shape = batch_shape(input)
    vector_shape[#vector_shape + 1] = size
    vector_shape[#vector_shape + 1] = size
    return result, torch.stack(vector_list, 1):reshape(vector_shape)
  end
  return one(input)
end

local function complex_jacobi_eigh(input, want_vectors)
  local ndim = input:dim()
  if ndim < 2 or input:size(ndim - 1) ~= input:size(ndim) then
    error("numlua.linalg.eigh expects square matrices", 2)
  end
  if ndim > 2 then
    local count = batch_count(input)
    local size = input:size(ndim)
    local flat = input:reshape(count, size, size)
    local values_list, vectors_list = {}, {}
    for index = 1, count do
      local values, vectors = complex_jacobi_eigh(flat:select(1, index),
        want_vectors)
      values_list[index] = values
      if want_vectors then vectors_list[index] = vectors end
    end
    local value_shape = batch_shape(input)
    value_shape[#value_shape + 1] = size
    local result
    if count == 0 then
      result = torch.empty(value_shape,
        { dtype = working_float(input):dtype() })
    else
      result = torch.stack(values_list, 1):reshape(value_shape)
    end
    if not want_vectors then return result end
    local vector_shape = batch_shape(input)
    vector_shape[#vector_shape + 1] = size
    vector_shape[#vector_shape + 1] = size
    local vector_result
    if count == 0 then
      vector_result = torch.empty(vector_shape, { dtype = input:dtype() })
    else
      vector_result = torch.stack(vectors_list, 1):reshape(vector_shape)
    end
    return result, vector_result
  end
  local size = input:size(1)
  local real_dtype = input:dtype() == "complex64" and "float32" or "float64"
  local areal, aimag = input:real():totable(), input:imag():totable()
  local a_r, a_i = {}, {}
  for row = 1, size do
    a_r[row], a_i[row] = {}, {}
    for column = 1, size do
      a_r[row][column] = areal[row][column]
      a_i[row][column] = aimag[row][column]
    end
  end
  local v_r, v_i = {}, {}
  for row = 1, size do
    v_r[row], v_i[row] = {}, {}
    for column = 1, size do
      v_r[row][column] = row == column and 1 or 0
      v_i[row][column] = 0
    end
  end
  local scale = 0
  for row = 1, size do
    local diagonal = math.abs(a_r[row][row])
    if diagonal > scale then scale = diagonal end
  end
  if scale == 0 then scale = 1 end
  local tolerance = real_dtype == "float32" and 1e-7 or 1e-15
  local threshold = tolerance * scale
  for _ = 1, 100 do
    local largest = 0
    for p = 1, size - 1 do
      for q = p + 1, size do
        local br, bi = a_r[p][q], a_i[p][q]
        local magnitude = math.sqrt(br * br + bi * bi)
        if magnitude > largest then largest = magnitude end
        if magnitude > threshold then
          local phase_r = magnitude > 0 and br / magnitude or 1
          local phase_i = magnitude > 0 and -bi / magnitude or 0
          local tau = (a_r[q][q] - a_r[p][p]) / (2 * magnitude)
          local tangent
          if tau == 0 then
            tangent = 1
          else
            local absolute = math.abs(tau)
            local root = math.sqrt(1 + tau * tau)
            local sign = tau > 0 and 1 or -1
            tangent = -sign / (absolute + root)
          end
          local cosine = 1 / math.sqrt(1 + tangent * tangent)
          local sine = tangent * cosine
          local qpp_r, qpp_i = cosine, 0
          local qpq_r, qpq_i = -sine, 0
          local qqp_r, qqp_i = phase_r * sine, phase_i * sine
          local qqq_r, qqq_i = phase_r * cosine, phase_i * cosine
          -- B = A * Q (columns p and q)
          local b_r, b_i = {}, {}
          for row = 1, size do
            b_r[row], b_i[row] = {}, {}
            for column = 1, size do
              b_r[row][column] = a_r[row][column]
              b_i[row][column] = a_i[row][column]
            end
            local arp, aip = a_r[row][p], a_i[row][p]
            local arq, aiq = a_r[row][q], a_i[row][q]
            b_r[row][p] = arp * qpp_r - aip * qpp_i +
              arq * qqp_r - aiq * qqp_i
            b_i[row][p] = arp * qpp_i + aip * qpp_r +
              arq * qqp_i + aiq * qqp_r
            b_r[row][q] = arp * qpq_r - aip * qpq_i +
              arq * qqq_r - aiq * qqq_i
            b_i[row][q] = arp * qpq_i + aip * qpq_r +
              arq * qqq_i + aiq * qqq_r
          end
          -- C = Q^H * B (rows p and q)
          local c_r, c_i = {}, {}
          for row = 1, size do
            c_r[row], c_i[row] = {}, {}
            for column = 1, size do
              c_r[row][column] = b_r[row][column]
              c_i[row][column] = b_i[row][column]
            end
          end
          for column = 1, size do
            local bpr, bpi = b_r[p][column], b_i[p][column]
            local bqr, bqi = b_r[q][column], b_i[q][column]
            c_r[p][column] = qpp_r * bpr + qpp_i * bpi +
              qqp_r * bqr + qqp_i * bqi
            c_i[p][column] = qpp_r * bpi - qpp_i * bpr +
              qqp_r * bqi - qqp_i * bqr
            c_r[q][column] = qpq_r * bpr + qpq_i * bpi +
              qqq_r * bqr + qqq_i * bqi
            c_i[q][column] = qpq_r * bpi - qpq_i * bpr +
              qqq_r * bqi - qqq_i * bqr
          end
          a_r, a_i = c_r, c_i
          -- V = V * Q
          for row = 1, size do
            local vrp, vip = v_r[row][p], v_i[row][p]
            local vrq, viq = v_r[row][q], v_i[row][q]
            v_r[row][p] = vrp * qpp_r - vip * qpp_i +
              vrq * qqp_r - viq * qqp_i
            v_i[row][p] = vrp * qpp_i + vip * qpp_r +
              vrq * qqp_i + viq * qqp_r
            v_r[row][q] = vrp * qpq_r - vip * qpq_i +
              vrq * qqq_r - viq * qqq_i
            v_i[row][q] = vrp * qpq_i + vip * qpq_r +
              vrq * qqq_i + viq * qqq_r
          end
        end
      end
    end
    if largest <= threshold then break end
  end
  local order = {}
  for index = 1, size do order[index] = index end
  table.sort(order, function(left, right)
    local lv, rv = a_r[left][left], a_r[right][right]
    if lv == rv then return left < right end
    return lv < rv
  end)
  local values = {}
  for index = 1, size do values[index] = a_r[order[index]][order[index]] end
  local result_values = torch.tensor(values, { dtype = real_dtype })
  if not want_vectors then return result_values end
  local vector_real, vector_imag = {}, {}
  for row = 1, size do
    vector_real[row], vector_imag[row] = {}, {}
    for index = 1, size do
      local source = order[index]
      vector_real[row][index] = v_r[row][source]
      vector_imag[row][index] = v_i[row][source]
    end
  end
  local result_vectors = torch.complex(
    torch.tensor(vector_real, { dtype = real_dtype }),
    torch.tensor(vector_imag, { dtype = real_dtype }))
  return result_values, result_vectors
end

function linalg.eigh(t)
  t = square(t, "eigh")
  if t.is_complex and t:is_complex() then
    return complex_jacobi_eigh(t, true)
  end
  return working_float(t):eigh()
end

function linalg.eigvalsh(t)
  t = square(t, "eigvalsh")
  if t.is_complex and t:is_complex() then
    return complex_jacobi_eigh(t, false)
  end
  local values = working_float(t):eigh()
  return values
end

local function eig_pair_to_complex(result)
  if result.is_complex and result:is_complex() then return result end
  local dim = result:dim()
  if dim >= 1 and result:size(dim) == 2 then
    return torch.complex(result:select(dim, 1), result:select(dim, 2))
  end
  return result
end

function linalg.eig(t)
  local input = array_input(t, "eig")
  if input.is_complex and input:is_complex() then
    return complex_qr_eig(square(input, "eig"), true)
  end
  input = working_float(square(input, "eig"))
  local values, vectors = torch.linalg.eig(input)
  return eig_pair_to_complex(values), eig_pair_to_complex(vectors)
end

function linalg.eigvals(t)
  local input = array_input(t, "eigvals")
  if input.is_complex and input:is_complex() then
    return complex_qr_eig(square(input, "eigvals"), false)
  end
  input = working_float(square(input, "eigvals"))
  return eig_pair_to_complex(torch.linalg.eigvals(input))
end

function linalg.sqrtm(t)
  local input = array_input(t, "sqrtm")
  input = working_float(input)
  local ndim = input:dim()
  if ndim < 2 then
    error("numlua.linalg.sqrtm expects at least a 2-D tensor", 2)
  end
  if input:size(ndim - 1) ~= input:size(ndim) then
    error("numlua.linalg.sqrtm expects square matrices", 2)
  end
  if ndim > 2 then
    local count = batch_count(input)
    local size = input:size(ndim)
    local flat = input:reshape(count, size, size)
    local outputs = {}
    for index = 1, count do
      outputs[index] = linalg.sqrtm(flat:select(1, index))
    end
    local shape = batch_shape(input)
    shape[#shape + 1] = size
    shape[#shape + 1] = size
    if count == 0 then
      return torch.empty(shape, { dtype = input:dtype() })
    end
    return torch.stack(outputs, 1):reshape(shape)
  end
  if input.is_complex and input:is_complex() then
    local size = input:size(1)
    local current = input:clone()
    local tolerance = input:dtype() == "complex64" and 1e-5 or 1e-12
    for _ = 1, 100 do
      local inverse = current:inverse()
      local next = current:add(input:matmul(inverse)):mul(0.5)
      local difference = next:sub(current):abs():max():item()
      current = next
      if difference <= tolerance * math.max(1,
          current:abs():max():item()) then
        break
      end
    end
    return current
  end
  local values, vectors = linalg.eig(input)
  local roots = values:sqrt()
  local size = roots:numel()
  local root_real, root_imag = roots:real():totable(),
    roots:imag():totable()
  local diag_real, diag_imag = {}, {}
  for row = 1, size do
    diag_real[row], diag_imag[row] = {}, {}
    for column = 1, size do
      diag_real[row][column] = 0
      diag_imag[row][column] = 0
    end
    diag_real[row][row] = root_real[row]
    diag_imag[row][row] = root_imag[row]
  end
  local real_dtype = roots:dtype() == "complex64" and "float32" or "float64"
  local diagonal = torch.complex(
    torch.tensor(diag_real, { dtype = real_dtype }),
    torch.tensor(diag_imag, { dtype = real_dtype }))
  local result = vectors:matmul(diagonal):matmul(vectors:inverse())
  local imag_max = result:imag():abs():max():item()
  local real_max = result:real():abs():max():item()
  if imag_max <= 1e-10 * math.max(1, real_max) then
    return result:real()
  end
  return result
end

function linalg.matrix_power(t, exponent)
  t = square(t, "matrix_power")
  if type(exponent) ~= "number" or exponent % 1 ~= 0 then
    error("numlua.linalg.matrix_power: exponent must be an integer", 2)
  end
  local base = t
  if exponent < 0 then
    base = t:inverse()
    exponent = -exponent
  end
  local ndim = t:dim()
  local n = t:size(ndim - 1)
  local eye_shape, full = {}, {}
  for index = 1, ndim - 2 do
    eye_shape[index] = 1
    full[index] = t:size(index)
  end
  eye_shape[#eye_shape + 1] = n
  eye_shape[#eye_shape + 1] = n
  full[#full + 1] = n
  full[#full + 1] = n
  local result = torch.eye(n, { dtype = t:dtype() }):reshape(eye_shape)
    :expand(full)
  while exponent > 0 do
    if exponent % 2 == 1 then result = result:matmul(base) end
    exponent = math.floor(exponent / 2)
    if exponent > 0 then base = base:matmul(base) end
  end
  return result
end

function linalg.cond(t, p)
  t = square(t, "cond")
  p = p == nil and 2 or p
  local complex = t.is_complex and t:is_complex()
  local result_dtype
  if t:is_floating_point() then
    result_dtype = t:dtype()
  elseif complex then
    result_dtype = t:dtype() == "complex64" and "float32" or "float64"
  else
    result_dtype = "float64"
  end
  local compute_dtype = complex and t:dtype() or result_dtype
  if t:dtype() ~= compute_dtype then t = t:to(compute_dtype) end
  local ndim = t:dim()
  if p == 2 or p == -2 then
    local _, singular = t:svd(false)
    local values = singular
    if values:numel() == 0 then
      return torch.tensor(0, { dtype = result_dtype })
    end
    local largest = values:max(values:dim())
    local smallest = values:min(values:dim())
    local ratio, zero
    if p == 2 then
      ratio, zero = largest:div(smallest), smallest:eq(0)
    else
      ratio, zero = smallest:div(largest), largest:eq(0)
    end
    local infinite = zero:mul(0):add(math.huge)
    return torch.where(zero, infinite, ratio):to(result_dtype)
  end
  if p ~= 1 and p ~= math.huge and p ~= "fro" and p ~= "f" then
    error("numlua.linalg.cond: unsupported p " .. tostring(p), 2)
  end
  local ok, inverse = pcall(function() return t:inverse() end)
  if not ok then
    return t:abs():sum(ndim):sum(ndim - 1):mul(0):add(math.huge)
      :to(result_dtype)
  end
  local function norm_value(value)
    if p == 1 then return value:abs():sum(ndim - 1):max(ndim - 1) end
    if p == math.huge then return value:abs():sum(ndim):max(ndim - 1) end
    return value:abs():pow(2):sum(ndim):sum(ndim - 1):sqrt()
  end
  return norm_value(t):mul(norm_value(inverse)):to(result_dtype)
end

function linalg.matvec(a, b)
  a = array_input(a, "matvec")
  b = array_input(b, "matvec")
  if a:dim() < 2 or b:dim() < 1 then
    error("numlua.linalg.matvec expects a matrix and a vector", 2)
  end
  if a:size(a:dim()) ~= b:size(b:dim()) then
    error("numlua.linalg.matvec: incompatible matrix/vector shapes", 2)
  end
  a, b = promote_pair(a, b)
  local result = a:matmul(b:unsqueeze(b:dim() + 1))
  return result:squeeze(result:dim())
end

function linalg.vecmat(a, b)
  a = array_input(a, "vecmat")
  b = array_input(b, "vecmat")
  if a:dim() < 1 or b:dim() < 2 then
    error("numlua.linalg.vecmat expects a vector and a matrix", 2)
  end
  if a:size(a:dim()) ~= b:size(b:dim() - 1) then
    error("numlua.linalg.vecmat: incompatible vector/matrix shapes", 2)
  end
  a, b = promote_pair(a, b)
  local shape = a:sizes()
  table.insert(shape, #shape, 1)
  local vector = a:reshape(shape)
  local result = vector:matmul(b)
  return result:squeeze(a:dim())
end

function linalg.matmul(a, b)
  a = array_input(a, "matmul")
  b = array_input(b, "matmul")
  a, b = promote_pair(a, b)
  return a:matmul(b)
end

function linalg.vdot(a, b)
  if not torch.is_tensor(a) then
    local ok, converted = pcall(torch.tensor, a)
    if type(a) ~= "table" or not ok then
      error("numlua.linalg.vdot expects a tensor, got " .. type(a), 3)
    end
    a = converted
  end
  if not torch.is_tensor(b) then
    local ok, converted = pcall(torch.tensor, b)
    if type(b) ~= "table" or not ok then
      error("numlua.linalg.vdot expects a tensor, got " .. type(b), 3)
    end
    b = converted
  end
  if a:numel() ~= b:numel() then
    error("numlua.linalg.vdot: operands must have the same number of " ..
      "elements", 2)
  end
  a, b = promote_pair(a, b)
  local complex = (a.is_complex and a:is_complex()) or
    (b.is_complex and b:is_complex())
  if complex then a = a:conj() end
  return a:reshape({ a:numel() }):dot(b:reshape({ b:numel() }))
end

local function multi_dot_2d(arrays)
  local result = matrix(arrays[1], "multi_dot")
  for index = 2, #arrays do
    local next_matrix = matrix(arrays[index], "multi_dot")
    if result:size(2) ~= next_matrix:size(1) then
      error(string.format(
        "numlua.linalg.multi_dot: incompatible shapes %dx%d and %dx%d",
        result:size(1), result:size(2), next_matrix:size(1),
        next_matrix:size(2)), 2)
    end
    result = result:matmul(next_matrix)
  end
  return result
end

function linalg.multi_dot(arrays)
  if type(arrays) ~= "table" or #arrays == 0 then
    error("numlua.linalg.multi_dot expects a non-empty table", 2)
  end
  local converted = {}
  for index = 1, #arrays do
    converted[index] = array_input(arrays[index], "multi_dot")
  end
  arrays = converted
  local promoted = arrays[1]:dtype()
  for index = 2, #arrays do
    promoted = result_dtype(promoted, arrays[index]:dtype())
  end
  for index = 1, #arrays do
    if arrays[index]:dtype() ~= promoted then
      arrays[index] = arrays[index]:to(promoted)
    end
  end
  local first = arrays[1]
  tensor(first, "multi_dot")
  if first:dim() == 2 then return multi_dot_2d(arrays) end
  if first:dim() < 2 then
    error("numlua.linalg.multi_dot expects matrix operands", 2)
  end
  local batch_rank = first:dim() - 2
  local shape = {}
  local count = 1
  for index = 1, batch_rank do
    shape[index] = first:size(index)
    count = count * first:size(index)
  end
  local rows = first:size(first:dim() - 1)
  local last = arrays[#arrays]
  tensor(last, "multi_dot")
  local columns = last:size(last:dim())
  local slices = {}
  for index = 1, #arrays do
    local value = arrays[index]
    tensor(value, "multi_dot")
    if value:dim() ~= first:dim() then
      error("numlua.linalg.multi_dot expects matching batch ranks", 2)
    end
    for dim = 1, batch_rank do
      if value:size(dim) ~= first:size(dim) then
        error("numlua.linalg.multi_dot expects matching batch shapes", 2)
      end
    end
    slices[index] = value:reshape(count, value:size(value:dim() - 1),
      value:size(value:dim()))
  end
  local outputs = {}
  for batch = 1, count do
    local operands = {}
    for index = 1, #slices do operands[index] = slices[index]:select(1, batch) end
    outputs[batch] = multi_dot_2d(operands)
  end
  shape[#shape + 1] = rows
  shape[#shape + 1] = columns
  if count == 0 then return torch.empty(shape, { dtype = first:dtype() }) end
  return torch.stack(outputs, 1):reshape(shape)
end

function linalg.matrix_rank(t, tolerance)
  t = array_input(t, "matrix_rank")
  batch_matrix(t, "matrix_rank")
  t = working_float(t)
  if tolerance ~= nil and (type(tolerance) ~= "number" or tolerance < 0) then
    error("numlua.linalg.matrix_rank: tolerance must be non-negative or nil", 2)
  end
  local _, singular = t:svd(false)
  local values = singular
  local ndim = t:dim()
  if values:numel() == 0 then
    local shape = {}
    for index = 1, ndim - 2 do shape[index] = t:size(index) end
    if #shape == 0 then return torch.tensor(0, { dtype = "int64" }) end
    return torch.zeros(shape, { dtype = "int64" })
  end
  local largest = values:max(values:dim())
  local eps = (t:dtype() == "float16" or t:dtype() == "float32")
    and 1.1920929e-7 or 2.220446049250313e-16
  local cutoff
  if tolerance ~= nil then
    cutoff = tolerance
  else
    cutoff = largest:mul(math.max(t:size(ndim - 1), t:size(ndim)) * eps)
  end
  local expanded = type(cutoff) == "number" and cutoff
    or cutoff:unsqueeze(values:dim())
  local rank = values:gt(expanded):sum(values:dim())
  return rank:to("int64")
end

function linalg.slogdet(t)
  t = working_float(square(t, "slogdet"))
  local value = t:det()
  if t.is_complex and t:is_complex() then
    local sign = value:sgn()
    local logabs = value:abs():log()
    if value:dim() == 0 and value:numel() == 1 then
      return sign, logabs:item()
    end
    return sign, logabs
  end
  if torch.is_tensor(value) and value:numel() > 1 then
    return value:sign(), value:abs():log()
  end
  if torch.is_tensor(value) then value = value:item() end
  if value == 0 then return 0, -math.huge end
  return value > 0 and 1 or -1, math.log(math.abs(value))
end

function linalg.kron(a, b)
  tensor(a, "kron")
  tensor(b, "kron")
  if a:dim() > 2 or b:dim() > 2 then
    error("numlua.linalg.kron supports 1-D and 2-D operands", 2)
  end
  a, b = promote_pair(a, b)
  if a:dim() == 1 and b:dim() == 1 then
    if a:numel() == 0 or b:numel() == 0 then
      return torch.empty({ 0 }, { dtype = b:dtype() })
    end
    local parts = {}
    for index = 1, a:numel() do
      parts[index] = b:mul(a:get(index))
    end
    return torch.cat(parts, 1)
  elseif a:dim() == 2 and b:dim() == 2 then
    local rows, columns = a:size(1) * b:size(1), a:size(2) * b:size(2)
    if rows == 0 or columns == 0 then
      return torch.empty({ rows, columns }, { dtype = b:dtype() })
    end
    local result_rows = {}
    for i = 1, a:size(1) do
      local pieces = {}
      for j = 1, a:size(2) do
        pieces[j] = b:mul(a:get(i, j))
      end
      result_rows[i] = torch.cat(pieces, 2)
    end
    return torch.cat(result_rows, 1)
  end
  error("numlua.linalg.kron requires both operands to have the same rank", 2)
end

return linalg
