--
-- numlua.manipulation: NumPy-shaped layout and selection helpers.
--
-- These functions are views or ATen operations; no kernels live here.
--
local torch = require("torch")

local unpack = table.unpack or unpack

local M = {}

local function tensor(value, name)
  if not torch.is_tensor(value) then
    error(string.format("numlua.%s expects a tensor, got %s",
      name, type(value)), 3)
  end
  return value
end

local function axis(value, ndim, name)
  if type(value) ~= "number" or value % 1 ~= 0 or value == 0 then
    error(string.format("numlua.%s: axis must be a non-zero integer", name), 3)
  end
  local normalized = value > 0 and value or ndim + value + 1
  if normalized < 1 or normalized > ndim then
    error(string.format("numlua.%s: axis %d is out of range for %d-D input",
      name, value, ndim), 3)
  end
  return normalized
end

local function long_tensor(values)
  return torch.tensor(values, { dtype = "int64" })
end

local function shape_list(value, name, required)
  if value == nil and not required then return nil end
  if type(value) ~= "table" or #value == 0 then
    error(string.format("numlua.%s expects a non-empty shape table", name), 3)
  end
  local result = {}
  for index = 1, #value do
    local dimension = value[index]
    if type(dimension) ~= "number" or dimension % 1 ~= 0 or dimension < 0 then
      error(string.format("numlua.%s: shape entries must be non-negative integers",
        name), 3)
    end
    result[index] = dimension
  end
  return result
end

local function broadcast_shape(shapes, name)
  local dimensions = 0
  for _, shape in ipairs(shapes) do dimensions = math.max(dimensions, #shape) end
  local result = {}
  for index = 1, dimensions do result[index] = 1 end
  for _, shape in ipairs(shapes) do
    local offset = dimensions - #shape
    for index = 1, #shape do
      local target = offset + index
      local current, incoming = result[target], shape[index]
      if current ~= incoming then
        -- Right-aligned broadcasting: a size-1 axis can grow to any size,
        -- including 0.  A zero-size axis therefore wins over 1, as in NumPy.
        if current == 1 then
          result[target] = incoming
        elseif incoming == 1 then
          result[target] = current
        else
          error(string.format(
            "numlua.%s: incompatible shapes at dimension %d (%d vs %d)",
            name, target, current, incoming), 3)
        end
      end
    end
  end
  return result
end

-- Expose NumPy's broadcast_shapes() as pure shape arithmetic.  Each argument
-- is a shape table (including {} for a 0-D shape); no tensor is allocated.
function M.broadcast_shapes(...)
  local shapes = {}
  for index = 1, select("#", ...) do
    local value = select(index, ...)
    if type(value) ~= "table" then
      error(string.format(
        "numlua.broadcast_shapes: argument %d must be a shape table, got %s",
        index, type(value)), 2)
    end
    local shape = {}
    for position = 1, #value do
      local dimension = value[position]
      if type(dimension) ~= "number" or dimension % 1 ~= 0 or
          dimension < 0 then
        error("numlua.broadcast_shapes: shape entries must be " ..
          "non-negative integers", 2)
      end
      shape[position] = dimension
    end
    shapes[index] = shape
  end
  return broadcast_shape(shapes, "broadcast_shapes")
end

function M.broadcast_to(t, shape)
  if not torch.is_tensor(t) then
    if type(t) == "number" or type(t) == "boolean" then
      t = torch.tensor(t)
    elseif type(t) == "table" then
      local ok, converted = pcall(torch.tensor, t)
      if not ok then
        error("numlua.broadcast_to: input is not numeric", 2)
      end
      t = converted
    else
      error("numlua.broadcast_to expects a tensor, table, or number", 2)
    end
  end
  shape = shape_list(shape, "broadcast_to", true)
  return t:expand(shape)
end

local function poly1d_tensor(value)
  if type(value) ~= "table" then return nil end
  local mt = getmetatable(value)
  if mt ~= nil and rawget(mt, "__numlua_poly1d") then
    return rawget(value, "_c")
  end
  return nil
end

local function broadcast_input(value, index)
  local poly = poly1d_tensor(value)
  if poly ~= nil then return poly end
  if torch.is_tensor(value) then return value end
  if type(value) == "number" or type(value) == "boolean" then
    return torch.tensor(value)
  end
  if type(value) == "table" then
    local ok, converted = pcall(torch.tensor, value)
    if not ok then
      error("numlua.broadcast_arrays: argument " .. index ..
        " is not numeric", 3)
    end
    return converted
  end
  error("numlua.broadcast_arrays: argument " .. index ..
    " must be a tensor, table, or number", 3)
end

local function array_input(value, name)
  local poly = poly1d_tensor(value)
  if poly ~= nil then return poly end
  if torch.is_tensor(value) then return value end
  if type(value) == "number" or type(value) == "boolean" then
    return torch.tensor(value)
  end
  if type(value) == "table" then
    local ok, converted = pcall(torch.tensor, value)
    if not ok then
      error("numlua." .. name .. ": input is not numeric", 2)
    end
    return converted
  end
  error("numlua." .. name .. " expects a tensor, table, or number", 2)
end

function M.broadcast_arrays(...)
  local inputs = { ... }
  if #inputs == 0 then
    error("numlua.broadcast_arrays expects at least one tensor", 2)
  end
  local shapes = {}
  for index = 1, #inputs do
    inputs[index] = broadcast_input(inputs[index], index)
    shapes[index] = inputs[index]:sizes()
  end
  local target = broadcast_shape(shapes, "broadcast_arrays")
  local result = {}
  for index = 1, #inputs do result[index] = inputs[index]:expand(target) end
  return (table.unpack or unpack)(result)
end

-- Normalize an axis or table of axes for moveaxis.  Negative values count from
-- the end and duplicates are rejected, matching NumPy.
local function axis_list(value, ndim, name)
  local values = type(value) == "table" and value or { value }
  if #values == 0 then
    error(string.format("numlua.%s expects at least one axis", name), 3)
  end
  local result, seen = {}, {}
  for index = 1, #values do
    local normalized = axis(values[index], ndim, name)
    if seen[normalized] then
      error(string.format("numlua.%s: axes must be unique", name), 3)
    end
    seen[normalized] = true
    result[index] = normalized
  end
  return result
end

-- swapaxes and moveaxis are metadata-only permutations: the result shares
-- storage with the input.
function M.swapaxes(t, axis1, axis2)
  if not torch.is_tensor(t) then
    if type(t) == "number" or type(t) == "boolean" then
      t = torch.tensor(t)
    elseif type(t) == "table" then
      local ok, converted = pcall(torch.tensor, t)
      if not ok then
        error("numlua.swapaxes: input is not numeric", 2)
      end
      t = converted
    else
      error("numlua.swapaxes expects a tensor, table, or number", 2)
    end
  end
  local ndim = t:dim()
  local first = axis(axis1, ndim, "swapaxes")
  local second = axis(axis2, ndim, "swapaxes")
  if first == second then return t end
  return t:transpose(first, second)
end

function M.moveaxis(t, source, destination)
  if not torch.is_tensor(t) then
    if type(t) == "number" or type(t) == "boolean" then
      t = torch.tensor(t)
    elseif type(t) == "table" then
      local ok, converted = pcall(torch.tensor, t)
      if not ok then
        error("numlua.moveaxis: input is not numeric", 2)
      end
      t = converted
    else
      error("numlua.moveaxis expects a tensor, table, or number", 2)
    end
  end
  local ndim = t:dim()
  local sources = axis_list(source, ndim, "moveaxis")
  local destinations = axis_list(destination, ndim, "moveaxis")
  if #sources ~= #destinations then
    error("numlua.moveaxis: source and destination must have the same " ..
      "number of axes", 2)
  end

  local moved = {}
  for index = 1, #sources do moved[sources[index]] = true end
  local order = {}
  for index = 1, ndim do
    if not moved[index] then order[#order + 1] = index end
  end
  local placements = {}
  for index = 1, #sources do
    placements[index] = {
      destination = destinations[index],
      source = sources[index],
    }
  end
  table.sort(placements, function(left, right)
    return left.destination < right.destination
  end)
  for index = 1, #placements do
    local placement = placements[index]
    table.insert(order, placement.destination, placement.source)
  end
  return t:permute(order)
end

-- rollaxis moves one axis to `start` (1..ndim+1), matching np.rollaxis with
-- 1-based positions.  The result is a view.
function M.rollaxis(t, axis_value, start)
  t = array_input(t, "rollaxis")
  local ndim = t:dim()
  local source = axis(axis_value, ndim, "rollaxis")
  start = start == nil and 1 or start
  if type(start) ~= "number" or start % 1 ~= 0 then
    error("numlua.rollaxis: start must be an integer in 1..ndim+1", 2)
  end
  if start < 0 then start = ndim + 1 + start end
  if start < 1 or start > ndim + 1 then
    error("numlua.rollaxis: start must be an integer in 1..ndim+1", 2)
  end
  local order = {}
  for index = 1, ndim do
    if index ~= source then order[#order + 1] = index end
  end
  if start > #order + 1 then start = #order + 1 end
  table.insert(order, start, source)
  return t:permute(order)
end

local function atleast_one(t, rank, name)
  if not torch.is_tensor(t) then
    if type(t) == "number" or type(t) == "boolean" then
      t = torch.tensor(t)
    elseif type(t) == "table" then
      local ok, converted = pcall(torch.tensor, t)
      if not ok then
        error("numlua." .. name .. ": input is not numeric", 2)
      end
      t = converted
    else
      error("numlua." .. name ..
        " expects tensors, tables, or numbers", 2)
    end
  end
  local ndim = t:dim()
  if ndim >= rank then return t end
  if rank == 1 then return t:unsqueeze(1) end
  if rank == 2 then
    if ndim == 0 then return t:unsqueeze(1):unsqueeze(1) end
    return t:unsqueeze(1)
  end
  if ndim == 0 then
    return t:unsqueeze(1):unsqueeze(1):unsqueeze(1)
  elseif ndim == 1 then
    return t:unsqueeze(1):unsqueeze(3)
  end
  return t:unsqueeze(3)
end

-- Like broadcast_arrays, atleast_* accept one or more tensors and return one
-- result per input.  Promotion only adds size-1 dimensions, so it is a view.
local function atleast(rank, name, ...)
  local inputs = { ... }
  if #inputs == 0 then
    error(string.format("numlua.%s expects at least one tensor", name), 2)
  end
  local results = {}
  for index = 1, #inputs do
    results[index] = atleast_one(inputs[index], rank, name)
  end
  return (table.unpack or unpack)(results)
end

function M.atleast_1d(...) return atleast(1, "atleast_1d", ...) end
function M.atleast_2d(...) return atleast(2, "atleast_2d", ...) end
function M.atleast_3d(...) return atleast(3, "atleast_3d", ...) end
function M.ix_(...)
  local inputs = { ... }
  if #inputs == 0 then
    error("numlua.ix_ expects at least one 1-D input", 2)
  end
  local result = {}
  for index = 1, #inputs do
    local value = inputs[index]
    if not torch.is_tensor(value) then
      local ok, converted = pcall(torch.tensor, value)
      if type(value) ~= "table" or not ok then
        error("numlua.ix_: input " .. index .. " is not a 1-D sequence", 2)
      end
      value = converted
    end
    if value:dim() ~= 1 then
      error("numlua.ix_: input " .. index .. " must be 1-D", 2)
    end
    local shape = {}
    for axis = 1, #inputs do shape[axis] = 1 end
    shape[index] = value:numel()
    result[index] = value:reshape(shape)
  end
  return unpack(result, 1, #result)
end


local MESHGRID_OPTIONS = {
  indexing = true,
  sparse = true,
  copy = true,
}

-- meshgrid(*xi[, options]) accepts 1-D tensors or Lua numeric tables and an
-- optional trailing options table.  The options table is recognized by its
-- string keys so coordinate arrays remain plain positional inputs.
local function meshgrid_arguments(...)
  local inputs = { ... }
  local options = {}
  if #inputs > 0 then
    local candidate = inputs[#inputs]
    if type(candidate) == "table" and not torch.is_tensor(candidate) then
      local has_option = false
      for key in pairs(candidate) do
        if type(key) ~= "number" then
          has_option = true
          break
        end
      end
      if has_option then
        options = table.remove(inputs)
        for key in pairs(options) do
          if not MESHGRID_OPTIONS[key] then
            error("numlua.meshgrid: unknown option '" .. tostring(key) .. "'", 3)
          end
        end
      end
    end
  end
  return inputs, options
end

local function meshgrid_input(value, index)
  local result
  local poly = poly1d_tensor(value)
  if poly ~= nil then
    result = poly
  elseif torch.is_tensor(value) then
    result = value
  elseif type(value) == "table" then
    local ok, converted = pcall(torch.tensor, value)
    if not ok then
      error(string.format(
        "numlua.meshgrid: input %d is not a numeric table: %s",
        index, tostring(converted)), 3)
    end
    result = converted
  else
    error(string.format(
      "numlua.meshgrid: input %d must be a 1-D tensor or table, got %s",
      index, type(value)), 3)
  end
  if result:dim() ~= 1 then
    error(string.format(
      "numlua.meshgrid: input %d must be 1-D, got %d dimension(s)",
      index, result:dim()), 3)
  end
  return result
end

-- Meshgrid follows NumPy's coordinate ordering: indexing="xy" (the default)
-- swaps the first two output axes, while indexing="ij" keeps input order.
-- sparse=true returns size-1 axes away from each input's own axis.  Results
-- own independent storage unless copy=false is requested.
function M.meshgrid(...)
  local inputs, options = meshgrid_arguments(...)
  if #inputs == 0 then
    error("numlua.meshgrid expects at least one 1-D input", 2)
  end
  local indexing = options.indexing or "xy"
  if indexing ~= "xy" and indexing ~= "ij" then
    error("numlua.meshgrid: indexing must be 'xy' or 'ij'", 2)
  end
  if options.sparse ~= nil and type(options.sparse) ~= "boolean" then
    error("numlua.meshgrid: sparse must be a boolean or nil", 2)
  end
  if options.copy ~= nil and type(options.copy) ~= "boolean" then
    error("numlua.meshgrid: copy must be a boolean or nil", 2)
  end
  local sparse = options.sparse == true
  local copy = options.copy ~= false

  local size = {}
  for index = 1, #inputs do
    inputs[index] = meshgrid_input(inputs[index], index)
    size[index] = inputs[index]:size(1)
  end
  local promoted = inputs[1]:dtype_id()
  for index = 2, #inputs do
    promoted = torch.promote_types(promoted, inputs[index]:dtype_id())
  end
  local promoted_name = torch.dtype_name(promoted)
  for index = 1, #inputs do
    if inputs[index]:dtype_id() ~= promoted then
      inputs[index] = inputs[index]:to(promoted_name)
    end
  end

  local rank = #inputs
  local target = {}
  if indexing == "xy" and rank >= 2 then
    target[1] = size[2]
    target[2] = size[1]
    for index = 3, rank do target[index] = size[index] end
  else
    for index = 1, rank do target[index] = size[index] end
  end

  local function output_axis(index)
    if indexing == "ij" or rank == 1 then return index end
    if index <= 2 then return 3 - index end
    return index
  end

  local results = {}
  for index = 1, rank do
    local axis = output_axis(index)
    local own_shape = {}
    for dimension = 1, rank do own_shape[dimension] = 1 end
    own_shape[axis] = size[index]

    local output_shape = {}
    if sparse then
      for dimension = 1, rank do output_shape[dimension] = 1 end
      output_shape[axis] = size[index]
    else
      for dimension = 1, rank do output_shape[dimension] = target[dimension] end
    end

    local result = inputs[index]:reshape(own_shape):expand(output_shape)
    if copy then result = result:clone() end
    results[index] = result
  end
  return results
end

function M.tile(t, reps)
  t = array_input(t, "tile")
  if type(reps) == "number" then reps = { reps } end
  if type(reps) ~= "table" or #reps == 0 then
    error("numlua.tile expects a repetition table or number", 2)
  end
  local shape = t:sizes()
  local ndim = #shape
  local target = {}
  if #reps < ndim then
    for index = 1, ndim - #reps do target[index] = 1 end
  end
  for index = 1, #reps do
    local count = reps[index]
    if type(count) ~= "number" or count % 1 ~= 0 or count < 1 then
      error("numlua.tile: repetitions must be positive integers", 2)
    end
    target[#target + 1] = count
  end
  local result_shape = {}
  local result_dims = math.max(ndim, #target)
  local padded = {}
  for index = 1, result_dims - ndim do padded[index] = 1 end
  for index = 1, ndim do padded[#padded + 1] = shape[index] end
  local view = t
  if result_dims > ndim then view = t:reshape(padded) end
  for dim = 1, result_dims do
    result_shape[dim] = padded[dim] * target[dim]
    if target[dim] > 1 then
      local indices = {}
      for block = 1, target[dim] do
        for value = 1, padded[dim] do indices[#indices + 1] = value end
      end
      view = view:index_select(dim, long_tensor(indices))
    end
  end
  return view
end

-- Normalize one split boundary.  Positive values are 1-based positions in
-- `1 .. size + 1` and negative values count from the end of the axis, so -1
-- splits just before the last element.  Values outside the range are clamped,
-- matching NumPy's treatment of out-of-range split points.
local function split_boundary(value, size, name)
  if type(value) ~= "number" or value ~= value or value % 1 ~= 0 or
      value == math.huge or value == -math.huge then
    error(string.format(
      "numlua.%s: split indices must be finite integers", name), 3)
  end
  local position = value < 0 and size + value + 1 or value
  if position < 1 then return 1 end
  if position > size + 1 then return size + 1 end
  return position
end

-- Shared implementation for split() and array_split().  An integer sections
-- argument divides the selected axis; split requires an even division while
-- array_split gives the remainder to the leading chunks.  A table argument
-- contains split boundaries and always produces #boundaries + 1 chunks.
local function split_impl(t, sections, axis_value, name, allow_uneven)
  t = array_input(t, name)
  local dim = axis_value == nil and 1 or axis(axis_value, t:dim(), name)
  local size = t:size(dim)
  local result = {}

  if type(sections) == "number" then
    if sections ~= sections or sections % 1 ~= 0 or sections < 1 or
        sections == math.huge or sections == -math.huge then
      error(string.format(
        "numlua.%s: sections must be a positive integer", name), 3)
    end
    if not allow_uneven and size % sections ~= 0 then
      error(string.format(
        "numlua.%s: axis %d with size %d cannot be split into %d equal " ..
        "parts (use array_split for uneven sections)", name, dim, size,
        sections), 3)
    end
    local base = math.floor(size / sections)
    local extra = size % sections
    local start = 1
    for index = 1, sections do
      local count = base + (index <= extra and 1 or 0)
      result[index] = t:narrow(dim, start, count)
      start = start + count
    end
    return result
  end

  if type(sections) ~= "table" then
    error(string.format(
      "numlua.%s expects an integer section count or a table of split " ..
      "indices", name), 3)
  end

  local previous = 1
  for index = 1, #sections do
    local position = split_boundary(sections[index], size, name)
    local count = position - previous
    if count < 0 then count = 0 end
    result[index] = t:narrow(dim, previous, count)
    previous = position
  end
  result[#result + 1] = t:narrow(dim, previous, size + 1 - previous)
  return result
end

-- split() follows np.split: an integer section count must divide the axis
-- evenly, while a table lists 1-based boundaries.  Use array_split() when an
-- uneven integer division is wanted.
function M.split(t, sections, axis_value)
  return split_impl(t, sections, axis_value, "split", false)
end

function M.array_split(t, sections, axis_value)
  return split_impl(t, sections, axis_value, "array_split", true)
end

-- hsplit splits columns (1-based axis 2) above 1-D; for a 1-D input it
-- splits the only axis.  vsplit splits rows (1-based axis 1) and dsplit
-- splits depth (1-based axis 3), requiring the matching input rank.
function M.hsplit(t, sections)
  t = array_input(t, "hsplit")
  if t:dim() == 0 then
    error("numlua.hsplit expects at least a 1-D tensor", 2)
  end
  return split_impl(t, sections, t:dim() == 1 and 1 or 2, "hsplit", false)
end

function M.vsplit(t, sections)
  t = array_input(t, "vsplit")
  if t:dim() < 2 then
    error("numlua.vsplit expects at least a 2-D tensor", 2)
  end
  return split_impl(t, sections, 1, "vsplit", false)
end

function M.dsplit(t, sections)
  t = array_input(t, "dsplit")
  if t:dim() < 3 then
    error("numlua.dsplit expects at least a 3-D tensor", 2)
  end
  return split_impl(t, sections, 3, "dsplit", false)
end

-- Validate a diagonal offset.  Positive values select diagonals above the
-- main one and negative values below it, matching NumPy.
local function diagonal_offset(value, name)
  if value == nil then return 0 end
  if type(value) ~= "number" or value ~= value or value % 1 ~= 0 or
      value == math.huge or value == -math.huge then
    error(string.format("numlua.%s: offset must be a finite integer", name), 3)
  end
  return math.floor(value)
end

local function bool_diag_vector(t, offset)
  local n = t:size(1)
  local size = n + math.abs(offset)
  if size == 0 then return torch.zeros({ 0, 0 }, { dtype = "bool" }) end
  local rows = {}
  for i = 1, size do
    rows[i] = {}
    for j = 1, size do rows[i][j] = false end
  end
  for i = 1, n do
    local row = offset >= 0 and i or i - offset
    local column = offset >= 0 and i + offset or i
    rows[row][column] = t:get(i)
  end
  return torch.tensor(rows, { dtype = "bool" })
end

-- diag(v[, k]) constructs a matrix from a 1-D tensor or extracts a diagonal
-- from a 2-D tensor.  The vector path uses scatter so the work stays in ATen;
-- bool has a small Lua fallback because scatter does not support it.
function M.diag(t, k)
  t = array_input(t, "diag")
  local offset = diagonal_offset(k, "diag")
  local ndim = t:dim()
  if ndim == 1 then
    local n = t:size(1)
    local size = n + math.abs(offset)
    local dtype = t:dtype()
    if dtype == "bool" then
      return bool_diag_vector(t, offset)
    end
    local result = torch.zeros({ size, size }, { dtype = dtype })
    if n == 0 then return result end
    local indices = {}
    for i = 1, n do
      indices[i] = { offset >= 0 and i + offset or i }
    end
    local index = torch.tensor(indices, { dtype = "int64" })
    return result:scatter(2, index, t:reshape({ n, 1 }))
  end
  if ndim ~= 2 then
    error("numlua.diag expects a 1-D or 2-D tensor", 2)
  end
  if t:dtype() ~= "bool" then
    return t:diagonal(offset)
  end

  local rows, columns = t:size(1), t:size(2)
  local start_row, start_column, length
  if offset >= 0 then
    length = math.max(0, math.min(rows, columns - offset))
    start_row, start_column = 1, offset + 1
  else
    length = math.max(0, math.min(rows + offset, columns))
    start_row, start_column = -offset + 1, 1
  end
  if length == 0 then return torch.empty({ 0 }, { dtype = "bool" }) end
  local values = {}
  for i = 1, length do
    values[i] = t:get(start_row + i - 1, start_column + i - 1)
  end
  return torch.tensor(values, { dtype = "bool" })
end

-- diagflat flattens any-rank input in C order before constructing the matrix,
-- following np.diagflat.
function M.diagflat(t, k)
  t = array_input(t, "diagflat")
  return M.diag(t:reshape({ t:numel() }), k)
end

local function diagonal_axes(t, axis1, axis2, name)
  tensor(t, name)
  if t:dim() < 2 then
    error(string.format("numlua.%s expects at least a 2-D tensor", name), 2)
  end
  local first = axis1 == nil and 1 or axis(axis1, t:dim(), name)
  local second = axis2 == nil and 2 or axis(axis2, t:dim(), name)
  if first == second then
    error(string.format("numlua.%s: axes must be different", name), 2)
  end
  return first, second
end

-- diagonal(t[, offset[, axis1[, axis2]]]) extracts a diagonal from the plane
-- spanned by two axes, appending the diagonal dimension last like NumPy.  The
-- offset is positive above and negative below the main diagonal.  Non-empty
-- numeric diagonals alias the input, matching NumPy's view; bool input is
-- routed through uint8 because ATen's diagonal does not accept bool, so bool
-- diagonals are materialized.
function M.diagonal(t, offset, axis1, axis2)
  t = array_input(t, "diagonal")
  local first, second = diagonal_axes(t, axis1, axis2, "diagonal")
  local k = diagonal_offset(offset, "diagonal")
  if t:dtype() == "bool" then
    return t:to("uint8"):diagonal(k, first, second):ne(0)
  end
  return t:diagonal(k, first, second)
end

-- trace sums the selected diagonal over its last axis and leaves the batch
-- dimensions intact, like np.trace.  A 2-D input therefore returns a 0-D
-- tensor; higher-rank input returns the batch shape.  The dtype is whatever
-- the diagonal's sum produces (bool and narrow integers follow
-- luatorch/ATen's reduction dtype).
function M.trace(t, offset, axis1, axis2)
  local diagonal = M.diagonal(t, offset, axis1, axis2)
  return diagonal:sum(diagonal:dim())
end

local function triangular(t, k, upper, name)
  t = array_input(t, name)
  if t:dim() < 2 then
    error(string.format("numlua.%s expects at least a 2-D tensor", name), 2)
  end
  local offset = diagonal_offset(k, name)
  local sizes = t:sizes()
  local rows, columns = sizes[#sizes - 1], sizes[#sizes]
  local row_index = torch.arange(rows, { dtype = "int64" }):unsqueeze(2)
  local column_index = torch.arange(columns, { dtype = "int64" }):unsqueeze(1)
  local difference = row_index:sub(column_index)
  local keep = upper and difference:le(-offset) or difference:ge(-offset)
  return t:masked_fill(keep:logical_not(), 0)
end

-- tril and triu apply to the last two dimensions of an N-D tensor and zero the
-- other triangle.  The offset selects a diagonal above (+) or below (-) the
-- main one.
function M.tril(t, k) return triangular(t, k, false, "tril") end
function M.triu(t, k) return triangular(t, k, true, "triu") end

local function non_negative_integer(value, name, label)
  if type(value) ~= "number" or value % 1 ~= 0 or value < 0 then
    error(string.format(
      "numlua.%s: %s must be a non-negative integer, got %s",
      name, label, tostring(value)), 3)
  end
  return value
end

-- tri(N[, M[, k[, opts]]]) builds an array with ones on and below the k-th
-- diagonal and zeros above it, following np.tri.  The default dtype is
-- float32; only the `dtype` option is accepted.
function M.tri(N, columns, k, opts)
  if type(columns) == "table" then
    if k ~= nil or opts ~= nil then
      error("numlua.tri: options must be the last argument", 2)
    end
    opts, columns = columns, nil
  elseif type(k) == "table" then
    if opts ~= nil then
      error("numlua.tri: options must be the last argument", 2)
    end
    opts, k = k, nil
  end
  non_negative_integer(N, "tri", "N")
  columns = columns == nil and N
    or non_negative_integer(columns, "tri", "M")
  k = k == nil and 0 or k
  if type(k) ~= "number" or k % 1 ~= 0 then
    error("numlua.tri: k must be an integer", 2)
  end
  if opts ~= nil then
    if type(opts) ~= "table" then
      error("numlua.tri: options must be a table or nil", 2)
    end
    for key in pairs(opts) do
      if key ~= "dtype" then
        error(string.format(
          "numlua.tri: unknown option '%s'", tostring(key)), 2)
      end
    end
  end
  local base = opts ~= nil and torch.ones(N, columns, opts)
    or torch.ones(N, columns)
  return M.tril(base, k)
end

-- vander(x[, N[, increasing]]) delegates to luatorch's Vandermonde constructor.
-- `x` may be a 1-D tensor or a Lua numeric table; N defaults to len(x).
function M.vander(x, N, increasing)
  if not torch.is_tensor(x) then
    if type(x) == "table" then
      x = torch.tensor(x)
    else
      error("numlua.vander expects a 1-D tensor or table, got " ..
        type(x), 2)
    end
  end
  if x:dim() ~= 1 then
    error("numlua.vander expects a 1-D tensor or table", 2)
  end
  if N == nil then
    N = x:size(1)
  else
    non_negative_integer(N, "vander", "N")
  end
  if increasing ~= nil and type(increasing) ~= "boolean" then
    error("numlua.vander: increasing must be a boolean or nil", 2)
  end
  return torch.vander(x, N, increasing)
end

-- resize returns a new tensor with the requested shape.  It follows NumPy's
-- ndarray.resize data rule: keep the C-order elements that fit, zero-fill any
-- new space, and drop surplus elements.  Unlike np.resize, it never tiles the
-- input, and unlike ndarray.resize, it does not mutate the input.
function M.resize(t, ...)
  t = array_input(t, "resize")
  local shape
  if select("#", ...) == 1 and type((...)) == "table" then
    shape = shape_list((...), "resize", true)
  else
    shape = shape_list({ ... }, "resize", true)
  end

  local target_count = 1
  for index = 1, #shape do target_count = target_count * shape[index] end
  local dtype = t:dtype()
  if target_count == 0 then
    return torch.zeros(shape, { dtype = dtype })
  end

  local old_count = t:numel()
  local keep = math.min(old_count, target_count)
  local result
  if keep > 0 then
    result = t:reshape({ old_count }):narrow(1, 1, keep):clone()
  else
    result = torch.zeros({ 0 }, { dtype = dtype })
  end
  if keep < target_count then
    result = torch.cat({ result,
      torch.zeros({ target_count - keep }, { dtype = dtype }) }, 1)
  end
  return result:reshape(shape)
end

M["repeat"] = function(t, repeats, axis_value)
  t = array_input(t, "repeat")
  if type(repeats) == "number" then
    if repeats % 1 ~= 0 or repeats < 1 then
      error("numlua.repeat: repeats must be a positive integer", 2)
    end
    if axis_value == nil then
      local flat = t:reshape({ t:numel() })
      local indices = {}
      for index = 1, flat:numel() do
        for _ = 1, repeats do indices[#indices + 1] = index end
      end
      return flat:index_select(1, long_tensor(indices))
    end
    local dim = axis(axis_value, t:dim(), "repeat")
    local indices = {}
    for index = 1, t:size(dim) do
      for _ = 1, repeats do indices[#indices + 1] = index end
    end
    return t:index_select(dim, long_tensor(indices))
  end
  if type(repeats) ~= "table" then
    error("numlua.repeat: repeats must be a number or integer table", 2)
  end
  if axis_value == nil then
    t = t:reshape(-1)
    axis_value = 1
  end
  local dim = axis(axis_value, t:dim(), "repeat")
  if #repeats ~= t:size(dim) then
    error("numlua.repeat: repeats must have one entry per element on the axis", 2)
  end
  local indices = {}
  for index = 1, #repeats do
    local count = repeats[index]
    if type(count) ~= "number" or count % 1 ~= 0 or count < 1 then
      error("numlua.repeat: repeats must be positive integers", 2)
    end
    for _ = 1, count do indices[#indices + 1] = index end
  end
  return t:index_select(dim, long_tensor(indices))
end

function M.flip(t, axis_value)
  t = array_input(t, "flip")
  local axes
  if axis_value == nil then
    axes = {}
    for index = 1, t:dim() do axes[index] = index end
  else
    axes = type(axis_value) == "table" and axis_value or { axis_value }
  end
  local result = t
  for _, value in ipairs(axes) do
    result = result:flip(axis(value, t:dim(), "flip"))
  end
  return result
end

-- fliplr/flipud are the axis-specific flips NumPy exposes for matrices and
-- stacks of vectors.  They use flip(), which materializes an independent
-- result in luatorch/ATen.
function M.fliplr(t)
  t = array_input(t, "fliplr")
  if t:dim() < 2 then
    error("numlua.fliplr expects at least a 2-D tensor", 2)
  end
  return M.flip(t, 2)
end

function M.flipud(t)
  t = array_input(t, "flipud")
  if t:dim() < 1 then
    error("numlua.flipud expects at least a 1-D tensor", 2)
  end
  return M.flip(t, 1)
end

-- rot90(t[, k[, axes]]) rotates in the plane spanned by two axes.  A positive
-- k rotates counter-clockwise, k is reduced modulo 4, and the default axes are
-- the first two (NumPy's axes=(0, 1)).  Each quarter turn is a transpose plus
-- a flip; luatorch materializes flip, so k = 1, 2, 3 allocate independent
-- storage.  k = 0 returns the input unchanged.
function M.rot90(t, k, axes_value)
  t = array_input(t, "rot90")
  local ndim = t:dim()
  if ndim < 2 then
    error("numlua.rot90 expects at least a 2-D tensor", 2)
  end
  k = k == nil and 1 or k
  if type(k) ~= "number" or k ~= k or k % 1 ~= 0 or
      k == math.huge or k == -math.huge then
    error("numlua.rot90: k must be a finite integer", 2)
  end
  k = k % 4

  local first, second = 1, 2
  if axes_value ~= nil then
    if type(axes_value) ~= "table" or #axes_value ~= 2 then
      error("numlua.rot90: axes must be a table of two axes", 2)
    end
    first = axis(axes_value[1], ndim, "rot90")
    second = axis(axes_value[2], ndim, "rot90")
    if first == second then
      error("numlua.rot90: axes must be different", 2)
    end
  end
  if k == 0 then return t end

  local order = {}
  for index = 1, ndim do order[index] = index end
  order[first], order[second] = order[second], order[first]

  local result = t
  for _ = 1, k do
    result = result:permute(order):flip(first)
  end
  return result
end

local function roll_axis(t, shift, dim)
  local size = t:size(dim)
  if size == 0 then return t:clone() end
  shift = shift % size
  if shift == 0 then return t:clone() end
  local left = t:narrow(dim, size - shift + 1, shift)
  local right = t:narrow(dim, 1, size - shift)
  return torch.cat({ left, right }, dim)
end

function M.roll(t, shift, axis_value)
  t = array_input(t, "roll")
  local shifts = type(shift) == "table" and shift or { shift }
  if #shifts == 0 then
    error("numlua.roll: shift must not be empty", 2)
  end
  for index = 1, #shifts do
    local value = shifts[index]
    if type(value) ~= "number" or value % 1 ~= 0 then
      error("numlua.roll: shifts must be integers", 2)
    end
  end
  if axis_value == nil then
    if type(shift) == "table" then
      local total = 0
      for index = 1, #shifts do total = total + shifts[index] end
      shifts = { total }
    end
    local flat = t:reshape({ t:numel() })
    return roll_axis(flat, shifts[1], 1):reshape(t:sizes())
  end
  local axes = type(axis_value) == "table" and axis_value or { axis_value }
  if type(shift) ~= "table" and #axes > 1 then
    shifts = {}
    for index = 1, #axes do shifts[index] = shift end
  end
  if #axes ~= #shifts then
    error("numlua.roll: shift and axis lengths differ", 2)
  end
  local result = t
  for index = 1, #axes do
    result = roll_axis(result, shifts[index],
      axis(axes[index], t:dim(), "roll"))
  end
  return result
end

local function pad_entry(pair)
  if type(pair) ~= "table" then
    error("numlua.pad: each pad_width pair must be a table", 2)
  end
  local before, after
  if #pair == 1 then
    before, after = pair[1], pair[1]
  elseif #pair == 2 then
    before, after = pair[1], pair[2]
  else
    error("numlua.pad: each pad_width pair must have one or two entries", 2)
  end
  if type(before) ~= "number" or type(after) ~= "number" or
      before % 1 ~= 0 or after % 1 ~= 0 or before < 0 or after < 0 then
    error("numlua.pad: each pad_width pair must be non-negative integers", 2)
  end
  return { before, after }
end

local function pad_pair(pad_width, ndim)
  local function broadcast(before, after)
    if type(before) ~= "number" or type(after) ~= "number" or
        before % 1 ~= 0 or after % 1 ~= 0 or before < 0 or after < 0 then
      error("numlua.pad: pad_width must be non-negative integers", 2)
    end
    local result = {}
    for index = 1, ndim do result[index] = { before, after } end
    return result
  end
  if type(pad_width) == "number" then
    return broadcast(pad_width, pad_width)
  end
  if type(pad_width) ~= "table" or #pad_width == 0 then
    error("numlua.pad: pad_width must be a number or non-empty table", 2)
  end
  if type(pad_width[1]) == "number" then
    if #pad_width == 1 then
      return broadcast(pad_width[1], pad_width[1])
    end
    if #pad_width == 2 and type(pad_width[2]) == "number" then
      return broadcast(pad_width[1], pad_width[2])
    end
    error("numlua.pad: pad_width must be a number or table of pairs", 2)
  end

  local first = pad_entry(pad_width[1])
  if #pad_width == 1 then
    return broadcast(first[1], first[2])
  end
  if #pad_width ~= ndim then
    error("numlua.pad: per-axis pad_width must have one pair per dimension", 2)
  end
  local result = { first }
  for index = 2, ndim do result[index] = pad_entry(pad_width[index]) end
  return result
end

-- Normalize one per-axis fill-value entry: a number fills both sides, a one-
-- or two-entry table gives the before/after values separately.  The label
-- keeps the diagnostic specific to the mode being configured.
local function pad_value_entry(value, label)
  if type(value) == "number" then
    return { value, value }
  end
  if type(value) ~= "table" then
    error(string.format(
      "numlua.pad: %s entries must be numbers or pairs", label), 2)
  end
  local before, after
  if #value == 1 then
    before, after = value[1], value[1]
  elseif #value == 2 then
    before, after = value[1], value[2]
  else
    error(string.format(
      "numlua.pad: %s pairs must have one or two entries", label), 2)
  end
  if type(before) ~= "number" or type(after) ~= "number" then
    error(string.format("numlua.pad: %ss must be numeric", label), 2)
  end
  return { before, after }
end

-- Normalize an optional per-axis value argument using NumPy's common
-- broadcasting forms: a number fills every side, a numeric pair gives the
-- before/after values for every axis, and a table with one entry per
-- dimension gives per-axis entries (each a number or a before/after pair).
-- `nil` returns `default` on every side.  This backs constant_values and
-- linear_ramp's end_values.
local function pad_value_pairs(value, ndim, label, default)
  local function broadcast(before, after)
    if type(before) ~= "number" or type(after) ~= "number" then
      error(string.format("numlua.pad: %ss must be numeric", label), 2)
    end
    local result = {}
    for index = 1, ndim do result[index] = { before, after } end
    return result
  end
  if value == nil then
    return broadcast(default, default)
  end
  if type(value) == "number" then
    return broadcast(value, value)
  end
  if type(value) ~= "table" or #value == 0 then
    error(string.format(
      "numlua.pad: %s must be a number or non-empty table", label), 2)
  end
  if type(value[1]) == "number" then
    if #value == 1 then
      return broadcast(value[1], value[1])
    end
    if #value == 2 then
      return broadcast(value[1], value[2])
    end
    error(string.format(
      "numlua.pad: %s must be a number, a pair, or per-axis entries",
      label), 2)
  end
  if #value ~= ndim then
    error(string.format(
      "numlua.pad: per-axis %ss must have one entry per dimension",
      label), 2)
  end
  local result = {}
  for index = 1, ndim do
    result[index] = pad_value_entry(value[index], label)
  end
  return result
end

-- Validate one stat_length entry.  NumPy accepts zero here but maximum and
-- minimum cannot reduce an empty chunk; requiring a positive integer keeps
-- every statistic mode well-defined.
local function pad_stat_entry(value)
  if type(value) == "number" then
    return { value, value }
  end
  if type(value) ~= "table" then
    error("numlua.pad: stat length entries must be positive integers", 2)
  end
  local before, after
  if #value == 1 then
    before, after = value[1], value[1]
  elseif #value == 2 then
    before, after = value[1], value[2]
  else
    error("numlua.pad: stat length pairs must have one or two entries", 2)
  end
  if type(before) ~= "number" or type(after) ~= "number" or
      before % 1 ~= 0 or after % 1 ~= 0 or before < 1 or after < 1 then
    error("numlua.pad: stat lengths must be positive integers", 2)
  end
  return { before, after }
end

-- Normalize stat_length using the same number/pair/per-axis forms as NumPy.
-- A nil entry means the whole axis, and lengths larger than the axis are
-- clamped by the caller.
local function pad_stat_lengths(value, ndim)
  local function broadcast(before, after)
    if type(before) ~= "number" or type(after) ~= "number" or
        before % 1 ~= 0 or after % 1 ~= 0 or before < 1 or after < 1 then
      error("numlua.pad: stat lengths must be positive integers", 2)
    end
    local result = {}
    for index = 1, ndim do result[index] = { before, after } end
    return result
  end
  if value == nil then
    local result = {}
    for index = 1, ndim do result[index] = { nil, nil } end
    return result
  end
  if type(value) == "number" then
    return broadcast(value, value)
  end
  if type(value) ~= "table" or #value == 0 then
    error("numlua.pad: stat length must be a positive integer or " ..
      "non-empty table", 2)
  end
  if type(value[1]) == "number" then
    if #value == 1 then
      return broadcast(value[1], value[1])
    end
    if #value == 2 then
      return broadcast(value[1], value[2])
    end
    error("numlua.pad: stat length must be a positive integer, a pair, " ..
      "or per-axis entries", 2)
  end
  if #value ~= ndim then
    error("numlua.pad: per-axis stat lengths must have one entry per " ..
      "dimension", 2)
  end
  local result = {}
  for index = 1, ndim do
    result[index] = pad_stat_entry(value[index])
  end
  return result
end

-- Round half to even, matching NumPy's np.round for integer linear_ramp
-- end_values.  Lua's math.floor handles negative values correctly here.
local function round_half_even(value)
  local floor = math.floor(value)
  local fraction = value - floor
  if fraction > 0.5 then
    return floor + 1
  end
  if fraction < 0.5 then
    return floor
  end
  return floor % 2 == 0 and floor or floor + 1
end

-- Build linear_ramp weights for one side of one axis.  The ramp excludes the
-- edge value: np.pad uses linspace(end_value, edge, width, endpoint=False),
-- then reverses the right ramp.
local function pad_ramp_weights(dim, width, ndim, reverse)
  local values = {}
  for index = 1, width do
    if reverse then
      values[index] = (width - index) / width
    else
      values[index] = (index - 1) / width
    end
  end
  local shape = {}
  for index = 1, ndim do shape[index] = 1 end
  shape[dim] = width
  return torch.tensor(values, { dtype = "float64" }):reshape(shape)
end

-- Build one ramp side from a size-1 edge slice.  Arithmetic is done in
-- float64 and cast back, so integer ramps truncate toward zero like NumPy's
-- linspace(..., dtype=int) and float16 does not lose the end value early.
local function pad_ramp_side(edge, end_value, dim, width, ndim, dtype, reverse)
  local weights = pad_ramp_weights(dim, width, ndim, reverse)
  local ramp = edge:to("float64"):mul(weights)
  ramp = ramp:add(weights:mul(-1):add(1):mul(end_value))
  return ramp:to(dtype)
end

-- Reduce an edge chunk along one axis for the maximum, mean, median, and
-- minimum pad modes.  Bool is not a valid reduction dtype in ATen, so those
-- statistics are computed through uint8 (max/min) or float64 (mean/median)
-- and cast back; NumPy likewise casts the statistic to the input dtype.
local function pad_stat_value(chunk, dim, mode, dtype)
  local value
  if mode == "maximum" or mode == "minimum" then
    local source = dtype == "bool" and chunk:to("uint8") or chunk
    if mode == "maximum" then
      value = source:max(dim, true)
    else
      value = source:min(dim, true)
    end
    return value:to(dtype)
  end
  local source = chunk:is_floating_point() and chunk or chunk:to("float64")
  if mode == "mean" then
    value = source:mean(dim, true)
  else
    value = source:median(dim)
  end
  -- NumPy rounds integer statistics (np.round, half to even) before casting;
  -- bool is not an integer dtype there, so nonzero fractions stay true.
  if dtype ~= "bool" and not dtype:match("float") then
    value = value:round()
  end
  return value:to(dtype)
end

-- Build the source indices for one axis.  edge clamps to the first/last
-- element, reflect mirrors without repeating the edge, symmetric mirrors with
-- the edge included, and wrap repeats the axis cyclically.
local function pad_indices(size, before, after, mode)
  local total = before + size + after
  local indices = {}
  if mode == "edge" then
    for index = 1, before do indices[index] = 1 end
    for index = 1, size do indices[before + index] = index end
    for index = 1, after do indices[before + size + index] = size end
  elseif mode == "reflect" then
    if size == 1 then
      for index = 1, total do indices[index] = 1 end
    else
      local period = 2 * (size - 1)
      for index = 1, total do
        local position = (index - before - 1) % period
        if position < size then
          indices[index] = position + 1
        else
          indices[index] = period - position + 1
        end
      end
    end
  elseif mode == "symmetric" then
    local period = 2 * size
    for index = 1, total do
      local position = (index - before - 1) % period
      if position < size then
        indices[index] = position + 1
      else
        indices[index] = period - position
      end
    end
  elseif mode == "wrap" then
    for index = 1, total do
      indices[index] = ((index - before - 1) % size) + 1
    end
  end
  return long_tensor(indices)
end

local PAD_STAT_MODES = {
  maximum = true,
  mean = true,
  median = true,
  minimum = true,
}

local PAD_MODES = {
  constant = true,
  edge = true,
  linear_ramp = true,
  maximum = true,
  mean = true,
  median = true,
  minimum = true,
  reflect = true,
  symmetric = true,
  wrap = true,
  empty = true,
}


local function pad_callable(t, pairs, callback)
  local result = t
  local ndim = t:dim()
  for dim = 1, ndim do
    local before, after = pairs[dim][1], pairs[dim][2]
    if before > 0 or after > 0 then
      local size = result:size(dim)
      local moved = M.moveaxis(result, dim, ndim)
      local sizes = moved:sizes()
      local count = 1
      for index = 1, ndim - 1 do count = count * sizes[index] end
      if count == 0 then
        local shape = {}
        for index = 1, ndim - 1 do shape[index] = sizes[index] end
        shape[#shape + 1] = size + before + after
        result = M.moveaxis(torch.empty(shape, { dtype = result:dtype() }),
          ndim, dim)
      else
        local rows = moved:reshape(count, size)
        local outputs = {}
        for row = 1, count do
          local value = callback(rows:select(1, row), before, after)
          local tensor
          if torch.is_tensor(value) then
            tensor = value
          elseif type(value) == "table" then
            local ok, converted = pcall(torch.tensor, value,
              { dtype = result:dtype() })
            if not ok then
              error("numlua.pad: callable mode returned non-numeric data", 2)
            end
            tensor = converted
          else
            error("numlua.pad: callable mode must return a tensor or table", 2)
          end
          tensor = tensor:reshape(-1):to(result:dtype())
          if tensor:numel() ~= size + before + after then
            error(string.format(
              "numlua.pad: callable mode returned %d values, expected %d",
              tensor:numel(), size + before + after), 2)
          end
          outputs[row] = tensor
        end
        local shape = {}
        for index = 1, ndim - 1 do shape[index] = sizes[index] end
        shape[#shape + 1] = size + before + after
        result = M.moveaxis(torch.stack(outputs, 1):reshape(shape), ndim, dim)
      end
    end
  end
  return result
end

local PAD_MODE_LIST = "'constant', 'edge', 'empty', 'linear_ramp', " ..
  "'maximum', 'mean', 'median', 'minimum', 'reflect', 'symmetric', or 'wrap'"

function M.pad(t, pad_width, mode, value, reflect_type)
  t = array_input(t, "pad")
  local ndim = t:dim()
  local dtype = t:dtype()
  local pairs = pad_pair(pad_width, ndim)
  if type(mode) == "function" then
    if value ~= nil then
      error("numlua.pad: callable mode does not accept a value", 2)
    end
    if reflect_type ~= nil then
      error("numlua.pad: callable mode does not accept reflect_type", 2)
    end
    return pad_callable(t, pairs, mode)
  end
  if type(mode) == "table" then
    if #mode ~= ndim then
      error("numlua.pad: mode table must have one entry per axis", 2)
    end
    local result = t
    for dim = 1, ndim do
      if not PAD_MODES[mode[dim]] then
        error(string.format("numlua.pad: invalid mode '%s'; expected %s",
          tostring(mode[dim]), PAD_MODE_LIST), 2)
      end
      local width = {}
      for index = 1, ndim do width[index] = { 0, 0 } end
      width[dim] = pairs[dim]
      local dim_reflect = (mode[dim] == "reflect" or
        mode[dim] == "symmetric") and reflect_type or nil
      local dim_value = (mode[dim] == "constant" or
        mode[dim] == "linear_ramp" or PAD_STAT_MODES[mode[dim]]) and value
        or nil
      result = M.pad(result, width, mode[dim], dim_value, dim_reflect)
    end
    return result
  end
  mode = mode or "constant"
  if not PAD_MODES[mode] then
    error(string.format("numlua.pad: invalid mode '%s'; expected %s",
      tostring(mode), PAD_MODE_LIST), 2)
  end
  reflect_type = reflect_type or "even"
  if reflect_type ~= "even" and reflect_type ~= "odd" then
    error("numlua.pad: reflect_type must be 'even' or 'odd'", 2)
  end
  if reflect_type == "odd" and mode ~= "reflect" and mode ~= "symmetric" then
    error("numlua.pad: reflect_type is only valid for reflect/symmetric", 2)
  end

  -- `value` is mode-specific, following NumPy's keyword names: the default
  -- fill for constant, end_values for linear_ramp, and stat_length for the
  -- four statistic modes.  The other modes take no value.
  local constants, end_values, stat_lengths
  if mode == "constant" then
    constants = pad_value_pairs(value, ndim, "constant value", 0)
  elseif mode == "linear_ramp" then
    end_values = pad_value_pairs(value, ndim, "end value", 0)
    if dtype ~= "bool" and not dtype:match("float") then
      for dim = 1, ndim do
        end_values[dim][1] = round_half_even(end_values[dim][1])
        end_values[dim][2] = round_half_even(end_values[dim][2])
      end
    end
  elseif PAD_STAT_MODES[mode] then
    stat_lengths = pad_stat_lengths(value, ndim)
  elseif value ~= nil then
    error(string.format(
      "numlua.pad: mode '%s' does not accept a value", mode), 2)
  end

  if mode == "empty" then
    if value ~= nil then
      error("numlua.pad: mode 'empty' does not accept a value", 2)
    end
    local target = {}
    for dim = 1, ndim do
      target[dim] = t:size(dim) + pairs[dim][1] + pairs[dim][2]
    end
    local result = torch.empty(target, { dtype = dtype })
    local function region(view, dim)
      if dim > ndim then return view end
      return region(view:narrow(dim, pairs[dim][1] + 1, t:size(dim)),
        dim + 1)
    end
    region(result, 1):copy_(t)
    return result
  end

  local result = t:clone()

  if mode == "constant" then
    -- The historical scalar form keeps working; tables extend it to NumPy's
    -- per-axis constant_values, including separate before/after values.
    for dim = ndim, 1, -1 do
      local before, after = pairs[dim][1], pairs[dim][2]
      if before > 0 or after > 0 then
        local shape = result:sizes()
        local parts = {}
        if before > 0 then
          local fill_shape = { unpack(shape) }
          fill_shape[dim] = before
          parts[#parts + 1] = torch.full(fill_shape, constants[dim][1],
            { dtype = dtype })
        end
        parts[#parts + 1] = result
        if after > 0 then
          local fill_shape = { unpack(shape) }
          fill_shape[dim] = after
          parts[#parts + 1] = torch.full(fill_shape, constants[dim][2],
            { dtype = dtype })
        end
        result = torch.cat(parts, dim)
      end
    end
    return result
  end

  local shape = t:sizes()
  for dim = 1, ndim do
    if shape[dim] == 0 and (pairs[dim][1] > 0 or pairs[dim][2] > 0) then
      error(string.format(
        "numlua.pad: can't extend empty axis %d using mode '%s'; use " ..
        "'constant'", dim, mode), 2)
    end
  end

  -- Axes are padded in order, as in NumPy: later statistics and ramps see the
  -- values added to earlier axes, which is what makes the corners consistent.
  for dim = 1, ndim do
    local before, after = pairs[dim][1], pairs[dim][2]
    if before > 0 or after > 0 then
      if mode == "linear_ramp" then
        local size = result:size(dim)
        local parts = {}
        if before > 0 then
          parts[#parts + 1] = pad_ramp_side(result:narrow(dim, 1, 1),
            end_values[dim][1], dim, before, ndim, dtype, false)
        end
        parts[#parts + 1] = result
        if after > 0 then
          parts[#parts + 1] = pad_ramp_side(result:narrow(dim, size, 1),
            end_values[dim][2], dim, after, ndim, dtype, true)
        end
        result = torch.cat(parts, dim)
      elseif PAD_STAT_MODES[mode] then
        local size = result:size(dim)
        local lengths = stat_lengths[dim]
        local left_length = math.min(size, lengths[1] or size)
        local right_length = math.min(size, lengths[2] or size)
        local left_stat = pad_stat_value(
          result:narrow(dim, 1, left_length), dim, mode, dtype)
        local right_stat = pad_stat_value(
          result:narrow(dim, size - right_length + 1, right_length), dim,
          mode, dtype)
        local parts = {}
        if before > 0 then
          local fill_shape = result:sizes()
          fill_shape[dim] = before
          parts[#parts + 1] = left_stat:expand(fill_shape)
        end
        parts[#parts + 1] = result
        if after > 0 then
          local fill_shape = result:sizes()
          fill_shape[dim] = after
          parts[#parts + 1] = right_stat:expand(fill_shape)
        end
        result = torch.cat(parts, dim)
      else
        local padded = result:index_select(dim,
          pad_indices(result:size(dim), before, after, mode))
        if reflect_type == "odd" then
          local edge_before = result:narrow(dim, 1, 1)
          local edge_after = result:narrow(dim, result:size(dim), 1)
          if before > 0 then
            local part = padded:narrow(dim, 1, before)
            local doubled = edge_before:clone():mul(2):expand(part:sizes())
            part:copy_(doubled:sub(part))
          end
          if after > 0 then
            local part = padded:narrow(dim, padded:size(dim) - after + 1,
              after)
            local doubled = edge_after:clone():mul(2):expand(part:sizes())
            part:copy_(doubled:sub(part))
          end
        end
        result = padded
      end
    end
  end
  return result
end

local function diff_edge(value, t, dim, name, label)
  if value == nil then return nil end
  local part
  if type(value) == "number" then
    local shape = t:sizes()
    shape[dim] = 1
    local dtype = t:dtype()
    local fill = value
    if dtype == "bool" then
      fill = value ~= 0 and 1 or 0
      dtype = "uint8"
    end
    part = torch.full(shape, fill, { dtype = dtype })
    if t:dtype() == "bool" then part = part:to("bool") end
  else
    if torch.is_tensor(value) then
      part = value
    elseif type(value) == "table" then
      local ok, converted = pcall(torch.tensor, value)
      if not ok then
        error(string.format(
          "numlua.%s: %s must be numeric, got %s",
          name, label, tostring(converted)), 2)
      end
      part = converted
    else
      error(string.format(
        "numlua.%s: %s must be a tensor, table, number, or nil, got %s",
        name, label, type(value)), 2)
    end
    if part:dim() == 0 then
      local item = part:item()
      if type(item) == "boolean" then item = item and 1 or 0 end
      return diff_edge(item, t, dim, name, label)
    end
    if part:dim() ~= t:dim() then
      error(string.format(
        "numlua.%s: %s must have rank %d", name, label, t:dim()), 2)
    end
    for index = 1, t:dim() do
      if index ~= dim and part:size(index) ~= t:size(index) then
        error(string.format(
          "numlua.%s: %s shape does not match the input on dimension %d",
          name, label, index), 2)
      end
    end
    if part:dtype() ~= t:dtype() then part = part:to(t:dtype()) end
  end
  return part
end

function M.diff(t, n, axis_value, prepend, append)
  t = array_input(t, "diff")
  if t:dim() == 0 then
    error("numlua.diff expects at least a 1-D tensor", 2)
  end
  n = n or 1
  if type(n) ~= "number" or n % 1 ~= 0 or n < 0 then
    error("numlua.diff: n must be a non-negative integer", 2)
  end
  local dim = axis_value == nil and t:dim() or axis(axis_value, t:dim(), "diff")
  local parts = {}
  local before = diff_edge(prepend, t, dim, "diff", "prepend")
  local after = diff_edge(append, t, dim, "diff", "append")
  if before ~= nil then parts[#parts + 1] = before end
  parts[#parts + 1] = t
  if after ~= nil then parts[#parts + 1] = after end
  local source = #parts == 1 and t or torch.cat(parts, dim)

  local result = source
  for _ = 1, n do
    local size = result:size(dim)
    if size <= 1 then
      result = result:narrow(dim, 1, 0)
    else
      result = result:narrow(dim, 2, size - 1):sub(
        result:narrow(dim, 1, size - 1))
    end
  end
  return result
end

-- ediff1d flattens its input in C order, differences it, and optionally
-- prepends/appends extra values, matching np.ediff1d.
function M.ediff1d(ary, to_end, to_begin)
  ary = array_input(ary, "ediff1d")
  local flat = ary:reshape(-1)
  local result
  if flat:size(1) <= 1 then
    result = flat:narrow(1, 1, 0)
  else
    result = flat:narrow(1, 2, flat:size(1) - 1):sub(
      flat:narrow(1, 1, flat:size(1) - 1))
  end

  local function edge(value, label)
    if value == nil then return nil end
    local part
    if torch.is_tensor(value) then
      part = value:reshape(-1)
    elseif type(value) == "table" then
      local ok, converted = pcall(torch.tensor, value)
      if not ok then
        error(string.format(
          "numlua.ediff1d: %s must be numeric, got %s",
          label, tostring(converted)), 2)
      end
      part = converted:reshape(-1)
    elseif type(value) == "number" then
      part = torch.tensor({ value }):reshape(-1)
    else
      error(string.format(
        "numlua.ediff1d: %s must be a tensor, table, number, or nil, got %s",
        label, type(value)), 2)
    end
    if result:dtype() == "bool" then
      part = part:ne(0)
    elseif part:dtype() ~= result:dtype() then
      part = part:to(result:dtype())
    end
    return part
  end

  local parts = {}
  local before = edge(to_begin, "to_begin")
  local after = edge(to_end, "to_end")
  if before ~= nil then parts[#parts + 1] = before end
  parts[#parts + 1] = result
  if after ~= nil then parts[#parts + 1] = after end
  if #parts == 1 then return result end
  return torch.cat(parts, 1)
end

local function gradient_coordinates(value, size, label)
  local coordinates
  if torch.is_tensor(value) then
    coordinates = value
  elseif type(value) == "table" then
    local ok, converted = pcall(torch.tensor, value)
    if not ok then
      error(string.format(
        "numlua.gradient: %s coordinates are not numeric: %s",
        label, tostring(converted)), 3)
    end
    coordinates = converted
  else
    error(string.format(
      "numlua.gradient: %s spacing must be a number, table, or tensor",
      label), 3)
  end
  if coordinates:dim() ~= 1 then
    error(string.format(
      "numlua.gradient: %s coordinates must be 1-D", label), 3)
  end
  if coordinates:numel() ~= size then
    error(string.format(
      "numlua.gradient: %s coordinates have %d value(s), expected %d",
      label, coordinates:numel(), size), 3)
  end
  if not coordinates:is_floating_point() then
    coordinates = coordinates:to("float64")
  end
  if coordinates:numel() > 1 then
    local gaps = coordinates:narrow(1, 2, coordinates:numel() - 1):sub(
      coordinates:narrow(1, 1, coordinates:numel() - 1))
    if gaps:abs():min():item() == 0 then
      error(string.format(
        "numlua.gradient: %s coordinates must not repeat a position", label), 3)
    end
  end
  return coordinates
end

-- Normalize spacing to one spec per selected axis.  A number means uniform
-- spacing; a 1-D table/tensor is either coordinates for a single axis or one
-- scalar spacing per axis; a table may also contain per-axis coordinates.
local function gradient_spacings(spacing, axes, t)
  local specs = {}
  local function uniform(value)
    if type(value) ~= "number" or value ~= value or
        value == math.huge or value == -math.huge or value == 0 then
      error("numlua.gradient: spacing values must be finite and non-zero", 3)
    end
    return { kind = "uniform", value = value }
  end
  local function coordinates(value, axis)
    return {
      kind = "coordinates",
      value = gradient_coordinates(value, t:size(axis), "axis " .. axis),
    }
  end
  local function all_uniform(value)
    local spec = uniform(value)
    for index = 1, #axes do specs[index] = spec end
  end

  if spacing == nil then
    all_uniform(1)
  elseif type(spacing) == "number" then
    all_uniform(spacing)
  elseif torch.is_tensor(spacing) then
    if spacing:dim() == 0 then
      all_uniform(spacing:item())
    elseif spacing:dim() ~= 1 then
      error("numlua.gradient: spacing tensor must be 0-D or 1-D", 2)
    elseif #axes == 1 and spacing:numel() == t:size(axes[1]) then
      specs[1] = coordinates(spacing, axes[1])
    elseif spacing:numel() == #axes then
      local values = spacing:totable()
      for index = 1, #axes do specs[index] = uniform(values[index]) end
    else
      error(string.format(
        "numlua.gradient: spacing has %d value(s), expected %d coordinate " ..
        "value(s) or one spacing per axis", spacing:numel(),
        #axes == 1 and t:size(axes[1]) or #axes), 2)
    end
  elseif type(spacing) == "table" then
    if #axes == 1 and #spacing == t:size(axes[1]) then
      specs[1] = coordinates(spacing, axes[1])
    elseif #spacing == #axes then
      for index = 1, #axes do
        local value = spacing[index]
        if type(value) == "number" then
          specs[index] = uniform(value)
        elseif torch.is_tensor(value) or type(value) == "table" then
          specs[index] = coordinates(value, axes[index])
        else
          error(string.format(
            "numlua.gradient: spacing %d must be a number, table, or tensor",
            index), 2)
        end
      end
    else
      error("numlua.gradient: spacing length must match the selected axes " ..
        "or the size of a single axis", 2)
    end
  else
    error("numlua.gradient: spacing must be a number, table, tensor, or nil", 2)
  end

  return specs
end

local function gradient_axis(source, axis_value, spec, edge_order)
  local size = source:size(axis_value)
  if size < edge_order + 1 then
    error(string.format(
      "numlua.gradient: axis %d needs at least %d elements for edge_order %d",
      axis_value, edge_order + 1, edge_order), 3)
  end
  local function interval(index)
    if spec.kind == "uniform" then return spec.value end
    return spec.value:get(index + 1) - spec.value:get(index)
  end

  local first, last
  if edge_order == 1 then
    first = source:narrow(axis_value, 2, 1):sub(
      source:narrow(axis_value, 1, 1)):div(interval(1))
    last = source:narrow(axis_value, size, 1):sub(
      source:narrow(axis_value, size - 1, 1)):div(interval(size - 1))
  else
    -- Three-point one-sided Lagrange derivative at each edge.
    local h1, h2 = interval(1), interval(2)
    local f0 = source:narrow(axis_value, 1, 1)
    local f1 = source:narrow(axis_value, 2, 1)
    local f2 = source:narrow(axis_value, 3, 1)
    local c0 = -(2 * h1 + h2) / (h1 * (h1 + h2))
    local c1 = (h1 + h2) / (h1 * h2)
    local c2 = -h1 / (h2 * (h1 + h2))
    first = f0:mul(c0):add(f1:mul(c1)):add(f2:mul(c2))

    local g0 = source:narrow(axis_value, size - 2, 1)
    local g1 = source:narrow(axis_value, size - 1, 1)
    local g2 = source:narrow(axis_value, size, 1)
    h1, h2 = interval(size - 2), interval(size - 1)
    c0 = h2 / (h1 * (h1 + h2))
    c1 = -(h1 + h2) / (h1 * h2)
    c2 = (h1 + 2 * h2) / (h2 * (h1 + h2))
    last = g0:mul(c0):add(g1:mul(c1)):add(g2:mul(c2))
  end
  if size == 2 then
    return torch.cat({ first, last }, axis_value)
  end

  local width = size - 2
  local left = source:narrow(axis_value, 1, width)
  local right = source:narrow(axis_value, 3, width)
  local delta
  if spec.kind == "uniform" then
    delta = 2 * spec.value
  else
    local shape = {}
    for dimension = 1, source:dim() do shape[dimension] = 1 end
    shape[axis_value] = width
    delta = spec.value:narrow(1, 3, width):sub(
      spec.value:narrow(1, 1, width)):reshape(shape)
  end
  local interior = right:sub(left):div(delta)
  return torch.cat({ first, interior, last }, axis_value)
end

-- gradient(t[, spacing[, axis[, options]]]) follows np.gradient's edge and
-- central interior differences.  `options.edge_order` is 1 (default) or 2.
-- axis defaults to every axis in order; a numeric axis returns one tensor,
-- while a table of axes returns a table in the requested order.
function M.gradient(t, spacing, axis_value, options)
  t = array_input(t, "gradient")
  local edge_order = 1
  if options ~= nil then
    if type(options) ~= "table" then
      error("numlua.gradient: options must be a table or nil", 2)
    end
    for key in pairs(options) do
      if key ~= "edge_order" then
        error("numlua.gradient: unknown option '" .. tostring(key) .. "'", 2)
      end
    end
    if options.edge_order ~= nil then
      if options.edge_order ~= 1 and options.edge_order ~= 2 then
        error("numlua.gradient: edge_order must be 1 or 2", 2)
      end
      edge_order = options.edge_order
    end
  end
  local rank = t:dim()
  if rank == 0 then
    error("numlua.gradient expects at least a 1-D tensor", 2)
  end

  local axes = {}
  local multiple
  if axis_value == nil then
    for index = 1, rank do axes[index] = index end
    multiple = rank > 1
  elseif type(axis_value) == "number" then
    axes[1] = axis(axis_value, rank, "gradient")
    multiple = false
  elseif type(axis_value) == "table" then
    if #axis_value == 0 then
      error("numlua.gradient: axis table must not be empty", 2)
    end
    local seen = {}
    for index = 1, #axis_value do
      local normalized = axis(axis_value[index], rank, "gradient")
      if seen[normalized] then
        error("numlua.gradient: axes must be unique", 2)
      end
      seen[normalized] = true
      axes[index] = normalized
    end
    multiple = true
  else
    error("numlua.gradient: axis must be an integer, table, or nil", 2)
  end

  local specs = gradient_spacings(spacing, axes, t)
  local complex = t.is_complex and t:is_complex()
  local source = (t:is_floating_point() or complex) and t or t:to("float64")
  local results = {}
  for index = 1, #axes do
    results[index] = gradient_axis(source, axes[index], specs[index],
      edge_order)
  end
  if multiple then return results end
  return results[1]
end

function M.cumsum(t, axis_value)
  t = array_input(t, "cumsum")
  if axis_value == nil then return t:reshape({ t:numel() }):cumsum(1) end
  return t:cumsum(axis(axis_value, t:dim(), "cumsum"))
end

function M.cumprod(t, axis_value)
  t = array_input(t, "cumprod")
  if axis_value == nil then return t:reshape({ t:numel() }):cumprod(1) end
  return t:cumprod(axis(axis_value, t:dim(), "cumprod"))
end

local function stable_indices(t, dim, descending)
  local moved = M.moveaxis(t, dim, t:dim())
  local sizes = moved:sizes()
  local length = sizes[#sizes]
  local shape = {}
  for index = 1, #sizes - 1 do shape[index] = sizes[index] end
  local count = 1
  for index = 1, #shape do count = count * shape[index] end
  if length == 0 then
    return torch.empty(t:sizes(), { dtype = "int64" })
  end
  local complex = t.is_complex and t:is_complex()
  local rows = moved:reshape(count, length)
  local real_rows, imag_rows
  if complex then
    real_rows = moved:real():reshape(count, length)
    imag_rows = moved:imag():reshape(count, length)
  end
  local result = {}
  for row = 1, count do
    local values = rows:select(1, row):totable()
    local real_values, imag_values
    if complex then
      real_values = real_rows:select(1, row):totable()
      imag_values = imag_rows:select(1, row):totable()
    end
    local order = {}
    for index = 1, length do order[index] = index end
    table.sort(order, function(left, right)
      if complex then
        local ar, ai = real_values[left], imag_values[left]
        local br, bi = real_values[right], imag_values[right]
        if ar ~= br then
          if ar ~= ar then return false end
          if br ~= br then return true end
          if descending then return ar > br end
          return ar < br
        end
        if ai ~= bi then
          if ai ~= ai then return false end
          if bi ~= bi then return true end
          if descending then return ai > bi end
          return ai < bi
        end
        return left < right
      end
      local a, b = values[left], values[right]
      if a ~= b then
        if a ~= a then return false end
        if b ~= b then return true end
        if descending then return a > b end
        return a < b
      end
      return left < right
    end)
    result[row] = order
  end
  shape[#shape + 1] = length
  local indices = torch.tensor(result, { dtype = "int64" }):reshape(shape)
  return M.moveaxis(indices, indices:dim(), dim)
end

local SORT_KINDS = {
  quicksort = true, mergesort = true, heapsort = true, stable = true,
}

local function sort_options(stable, kind, name)
  if type(stable) == "string" and kind == nil then
    kind, stable = stable, nil
  end
  if stable ~= nil and type(stable) ~= "boolean" then
    error("numlua." .. name .. ": stable must be a boolean or nil", 2)
  end
  if kind ~= nil then
    if type(kind) ~= "string" or not SORT_KINDS[kind] then
      error("numlua." .. name .. ": kind must be quicksort, mergesort, " ..
        "heapsort, or stable", 2)
    end
    if kind == "stable" or kind == "mergesort" then stable = true end
  end
  return stable == true
end

function M.argsort(t, axis_value, descending, stable, kind)
  t = array_input(t, "argsort")
  if t:dim() == 0 then
    error("numlua.argsort expects at least a 1-D tensor", 2)
  end
  if descending ~= nil and type(descending) ~= "boolean" then
    error("numlua.argsort: descending must be a boolean or nil", 2)
  end
  stable = sort_options(stable, kind, "argsort")
  local dim = axis_value == nil and t:dim() or axis(axis_value, t:dim(), "argsort")
  if stable or (t.is_complex and t:is_complex()) then
    return stable_indices(t, dim, descending == true)
  end
  local _, indices = t:sort(dim, descending == true)
  return indices
end

-- sort returns the values in ascending order along the last axis by default,
-- matching np.sort.  The optional descending flag is the same numlua
-- extension as argsort.  The result owns independent storage.
function M.sort(t, axis_value, descending, stable, kind)
  t = array_input(t, "sort")
  if t:dim() == 0 then
    error("numlua.sort expects at least a 1-D tensor", 2)
  end
  if descending ~= nil and type(descending) ~= "boolean" then
    error("numlua.sort: descending must be a boolean or nil", 2)
  end
  stable = sort_options(stable, kind, "sort")
  local dim = axis_value == nil and t:dim() or axis(axis_value, t:dim(), "sort")
  if stable or (t.is_complex and t:is_complex()) then
    return t:gather(dim, stable_indices(t, dim, descending == true))
  end
  return (t:sort(dim, descending == true))
end

-- msort is NumPy's historical first-axis sort alias.
function M.msort(t)
  t = array_input(t, "msort")
  if t:dim() == 0 then
    error("numlua.msort expects at least a 1-D tensor", 2)
  end
  return M.sort(t, 1)
end

local function check_kth(kth, size, name)
  local values = type(kth) == "table" and kth or { kth }
  if #values == 0 then
    error("numlua." .. name .. " expects at least one kth index", 2)
  end
  for index = 1, #values do
    local value = values[index]
    if type(value) ~= "number" or value % 1 ~= 0 or value == 0 then
      error(string.format(
        "numlua.%s: kth %s is out of range for an axis of size %d",
        name, tostring(value), size), 2)
    end
    local normalized = value > 0 and value or size + value + 1
    if normalized < 1 or normalized > size then
      error(string.format(
        "numlua.%s: kth %s is out of range for an axis of size %d",
        name, tostring(value), size), 2)
    end
  end
end

-- partition returns the fully sorted values along the selected axis.  A full
-- sort satisfies np.partition's contract (the kth position is in sorted order
-- and smaller/larger values are on the correct sides) even though the
-- unspecified order of the other elements differs.
function M.partition(t, kth, axis_value)
  t = array_input(t, "partition")
  if t:dim() == 0 then
    error("numlua.partition expects at least a 1-D tensor", 2)
  end
  local dim = axis_value == nil and t:dim()
    or axis(axis_value, t:dim(), "partition")
  check_kth(kth, t:size(dim), "partition")
  if t.is_complex and t:is_complex() then return M.sort(t, dim) end
  return (t:sort(dim, false))
end

function M.argpartition(t, kth, axis_value)
  t = array_input(t, "argpartition")
  if t:dim() == 0 then
    error("numlua.argpartition expects at least a 1-D tensor", 2)
  end
  local dim = axis_value == nil and t:dim()
    or axis(axis_value, t:dim(), "argpartition")
  check_kth(kth, t:size(dim), "argpartition")
  if t.is_complex and t:is_complex() then return M.argsort(t, dim) end
  local _, indices = t:sort(dim, false)
  return indices
end

local TAKE_INDEX_DTYPES = {
  int64 = true,
  int32 = true,
  int16 = true,
  int8 = true,
  uint8 = true,
}

local function check_take_indices(indices)
  if not torch.is_tensor(indices) then
    error("numlua.take: indices must be an integer Tensor", 3)
  end
  local dtype = indices:dtype()
  if not TAKE_INDEX_DTYPES[dtype] then
    error("numlua.take: indices must be an integer Tensor, got " .. dtype, 3)
  end
end

-- Normalize 1-based and negative indices before index_select/gather so
-- errors name the facade's convention and the offending index instead of
-- ATen's 0-based message.
local function normalize_take_indices(indices, size, label, name)
  if indices:numel() == 0 then return indices end
  local lowest = indices:min():item()
  local highest = indices:max():item()
  if lowest < -size or lowest == 0 or highest > size then
    local offending = (lowest < -size or lowest == 0) and lowest or highest
    error(string.format(
      "numlua.%s: index %d is out of range for %s with size %d " ..
      "(indices are 1-based; negative indices count from the end)",
      name, offending, label, size), 3)
  end
  if lowest < 0 then
    local adjusted = indices:to("int64")
    adjusted = adjusted:add(indices:lt(0):to("int64"):mul(size + 1))
    return adjusted
  end
  return indices
end

-- NumPy's take() shape rule: indices replace the selected axis (or the whole
-- flattened input when no axis is given), and an integer index removes it.
local function take_shape(input_shape, index_shape, dim)
  local target = {}
  if dim ~= nil then
    for index = 1, dim - 1 do
      target[#target + 1] = input_shape[index]
    end
  end
  for index = 1, #index_shape do
    target[#target + 1] = index_shape[index]
  end
  if dim ~= nil then
    for index = dim + 1, #input_shape do
      target[#target + 1] = input_shape[index]
    end
  end
  return target
end

local function take_mode_indices(indices, size, mode, label, name)
  if mode == "raise" then
    return normalize_take_indices(indices, size, label, name)
  end
  local values = indices:to("int64"):reshape(-1):totable()
  for index = 1, #values do
    local value = values[index]
    if value == 0 then
      error(string.format(
        "numlua.%s: index 0 is out of range for %s with size %d " ..
        "(indices are 1-based)", name, label, size), 3)
    end
    if value < 0 then value = size + value + 1 end
    if mode == "wrap" then
      value = (value - 1) % size + 1
    elseif value < 1 then
      value = 1
    elseif value > size then
      value = size
    end
    values[index] = value
  end
  return torch.tensor(values, { dtype = "int64" })
end

local function take_index_input(value, name)
  if value == nil then return nil end
  if torch.is_tensor(value) then return value end
  if type(value) == "number" then
    if value % 1 ~= 0 then
      error("numlua." .. name .. ": indices must be integers", 3)
    end
    return torch.tensor({ value }, { dtype = "int64" })
  end
  if type(value) ~= "table" then
    error("numlua." .. name ..
      " expects indices as a number, table, or integer tensor", 3)
  end
  local function check(entry)
    if type(entry) == "boolean" then
      error("numlua." .. name .. ": indices are not numeric", 3)
    elseif type(entry) == "table" then
      for index = 1, #entry do check(entry[index]) end
    end
  end
  check(value)
  local ok, converted = pcall(torch.tensor, value, { dtype = "float64" })
  if not ok then
    error("numlua." .. name .. ": indices are not numeric", 3)
  end
  if converted:numel() > 0 and
      not converted:eq(converted:round()):all():item() then
    error("numlua." .. name .. ": indices must be integers", 3)
  end
  return converted:to("int64")
end

function M.take(t, indices, axis_value, mode)
  t = array_input(t, "take")
  indices = take_index_input(indices, "take")
  check_take_indices(indices)
  mode = mode or "raise"
  if mode ~= "raise" and mode ~= "wrap" and mode ~= "clip" then
    error("numlua.take: mode must be 'raise', 'wrap', or 'clip'", 2)
  end
  local index_shape = indices:sizes()
  local flat_indices = indices:reshape({ indices:numel() })
  if axis_value == nil then
    if t:numel() == 0 and indices:numel() > 0 then
      error("numlua.take: cannot take from an empty tensor " ..
        "with non-empty indices", 2)
    end
    flat_indices = take_mode_indices(flat_indices, t:numel(), mode,
      "the flattened input", "take")
    local selected = t:reshape({ t:numel() }):index_select(1, flat_indices)
    return selected:reshape(take_shape(t:sizes(), index_shape, nil))
  end
  local normalized = axis(axis_value, t:dim(), "take")
  if t:size(normalized) == 0 and indices:numel() > 0 then
    error("numlua.take: cannot take from empty axis " .. normalized ..
      " with non-empty indices", 2)
  end
  flat_indices = take_mode_indices(flat_indices, t:size(normalized), mode,
    "axis " .. normalized, "take")
  local selected = t:index_select(normalized, flat_indices)
  return selected:reshape(take_shape(t:sizes(), index_shape, normalized))
end

function M.slice(start, stop, step)
  step = step == nil and 1 or step
  if type(step) ~= "number" or step % 1 ~= 0 or step == 0 then
    error("numlua.slice: step must be a non-zero integer", 2)
  end
  if start ~= nil and (type(start) ~= "number" or start % 1 ~= 0) then
    error("numlua.slice: start must be an integer or nil", 2)
  end
  if stop ~= nil and (type(stop) ~= "number" or stop % 1 ~= 0) then
    error("numlua.slice: stop must be an integer or nil", 2)
  end
  return { __numlua_slice = true, start = start, stop = stop, step = step }
end

local function delete_keep_positions(value, size, name)
  local raw = {}
  if not torch.is_tensor(value) and type(value) == "table" and
      value.__numlua_slice then
    local step = value.step or 1
    local start = value.start
    local stop = value.stop
    if step > 0 then
      start = start == nil and 1 or start
      stop = stop == nil and size or stop
    else
      start = start == nil and size or start
      stop = stop == nil and 1 or stop
    end
    if start < 0 then start = size + start + 1 end
    if stop < 0 then stop = size + stop + 1 end
    if start < 1 or start > size or stop < 1 or stop > size then
      error("numlua." .. name .. ": slice bounds are out of range", 2)
    end
    local removed = {}
    if step > 0 then
      for index = start, stop, step do removed[index] = true end
    else
      for index = start, stop, step do removed[index] = true end
    end
    local keep = {}
    for index = 1, size do
      if not removed[index] then keep[#keep + 1] = index end
    end
    return torch.tensor(keep, { dtype = "int64" })
  end
  if torch.is_tensor(value) and value:dtype() == "bool" then
    raw = value:reshape(-1):totable()
    if #raw ~= size then
      error(string.format(
        "numlua.%s: boolean mask has %d entries for size %d",
        name, #raw, size), 2)
    end
    local keep = {}
    for index = 1, size do
      if not raw[index] then keep[#keep + 1] = index end
    end
    return torch.tensor(keep, { dtype = "int64" })
  end
  if torch.is_tensor(value) then
    if not TAKE_INDEX_DTYPES[value:dtype()] then
      error("numlua." .. name .. ": indices must have an integer dtype", 2)
    end
    raw = value:reshape(-1):totable()
  elseif type(value) == "table" then
    raw = value
  elseif type(value) == "number" then
    raw = { value }
  else
    error("numlua." .. name .. " expects indices as a number, table, or " ..
      "integer tensor", 2)
  end
  local boolean = #raw > 0
  for index = 1, #raw do
    if type(raw[index]) ~= "boolean" then boolean = false break end
  end
  if boolean then
    if #raw ~= size then
      error(string.format(
        "numlua.%s: boolean mask has %d entries for size %d",
        name, #raw, size), 2)
    end
    local keep = {}
    for index = 1, size do
      if not raw[index] then keep[#keep + 1] = index end
    end
    return torch.tensor(keep, { dtype = "int64" })
  end

  local removed = {}
  for index = 1, #raw do
    local position = raw[index]
    if type(position) ~= "number" or position % 1 ~= 0 then
      error("numlua." .. name .. ": indices must be integers", 2)
    end
    if position < 0 then position = size + position + 1 end
    if position < 1 or position > size then
      error(string.format(
        "numlua.%s: index %d is out of range for size %d",
        name, raw[index], size), 2)
    end
    removed[position] = true
  end

  local keep = {}
  for index = 1, size do
    if not removed[index] then keep[#keep + 1] = index end
  end
  return torch.tensor(keep, { dtype = "int64" })
end

-- delete removes 1-based (or negative) indices, returning a new tensor.
-- With no axis the input is flattened first, matching np.delete.
function M.delete(t, obj, axis_value)
  t = array_input(t, "delete")
  if axis_value == nil then
    local flat = t:reshape(-1)
    local keep = delete_keep_positions(obj, flat:numel(), "delete")
    return flat:index_select(1, keep)
  end
  local dim = axis(axis_value, t:dim(), "delete")
  local keep = delete_keep_positions(obj, t:size(dim), "delete")
  return t:index_select(dim, keep)
end

-- take_along_axis follows NumPy's shape rule: indices and input have the same
-- rank, non-axis dimensions broadcast in either direction (1 against N), and
-- the length along the axis comes from indices.  ATen's gather needs matching
-- non-axis sizes, so numlua expands both operands to the broadcast shape.
local function check_along_indices(indices, name)
  name = name or "take_along_axis"
  if not torch.is_tensor(indices) then
    error("numlua." .. name .. ": indices must be an integer Tensor", 3)
  end
  local dtype = indices:dtype()
  if not TAKE_INDEX_DTYPES[dtype] then
    error("numlua." .. name .. ": indices must be an integer Tensor, got " ..
      dtype, 3)
  end
end


function M.take_along_axis(t, indices, axis_value)
  t = array_input(t, "take_along_axis")
  indices = take_index_input(indices, "take_along_axis")
  check_along_indices(indices)
  if axis_value == nil then
    -- NumPy flattens both operands when axis is None and requires a 1-D
    -- index tensor.
    if indices:dim() ~= 1 then
      error("numlua.take_along_axis: when axis is omitted, indices must be " ..
        "1-D", 2)
    end
    indices = normalize_take_indices(indices, t:numel(),
      "the flattened input", "take_along_axis")
    return t:reshape({ t:numel() }):index_select(1, indices)
  end

  local ndim = t:dim()
  local dim = axis(axis_value, ndim, "take_along_axis")
  if indices:dim() ~= ndim then
    error(string.format(
      "numlua.take_along_axis: indices must have the same rank as the input " ..
      "(got %d for a %d-D input)", indices:dim(), ndim), 2)
  end

  local input_shape = t:sizes()
  local index_shape = indices:sizes()
  local input_target = {}
  local index_target = {}
  for index = 1, ndim do
    if index == dim then
      input_target[index] = input_shape[index]
      index_target[index] = index_shape[index]
    else
      local current, incoming = input_shape[index], index_shape[index]
      local target
      if current == incoming then
        target = current
      elseif current == 1 then
        target = incoming
      elseif incoming == 1 then
        target = current
      else
        error(string.format(
          "numlua.take_along_axis: shapes do not broadcast on axis %d " ..
          "(input %d, indices %d)", index, current, incoming), 2)
      end
      input_target[index] = target
      index_target[index] = target
    end
  end

  indices = normalize_take_indices(indices, input_shape[dim], "axis " .. dim,
    "take_along_axis")
  local input = t:expand(input_target)
  local index_tensor = indices:expand(index_target)
  return input:gather(dim, index_tensor)
end

-- put_along_axis writes values at per-slice index positions, mutating and
-- returning the input like np.put_along_axis.  Values may be a matching tensor
-- or a scalar/one-element tensor; non-axis input dimensions must match the
-- indices or be 1 (broadcast).
function M.put_along_axis(t, indices, values, axis_value)
  t = array_input(t, "put_along_axis")
  indices = take_index_input(indices, "put_along_axis")
  check_along_indices(indices, "put_along_axis")
  local ndim = t:dim()
  if indices:dim() ~= ndim then
    error("numlua.put_along_axis: indices must have the same rank as the " ..
      "input", 2)
  end
  local dim = axis(axis_value, ndim, "put_along_axis")
  local index_shape = indices:sizes()
  local target = {}
  for index = 1, ndim do
    if index == dim then
      target[index] = index_shape[index]
    else
      local current, incoming = t:size(index), index_shape[index]
      if current == incoming then
        target[index] = current
      elseif current == 1 then
        target[index] = incoming
      elseif incoming == 1 then
        target[index] = current
      else
        error(string.format(
          "numlua.put_along_axis: input size %d on dimension %d does not " ..
          "match indices size %d", current, index, incoming), 2)
      end
    end
  end
  indices = normalize_take_indices(indices, t:size(dim), "axis " .. dim,
    "put_along_axis")
  indices = indices:expand(target)

  local replacement
  if torch.is_tensor(values) then
    replacement = values
  elseif type(values) == "table" then
    local ok, converted = pcall(torch.tensor, values)
    if not ok then
      error("numlua.put_along_axis: values are not numeric: " ..
        tostring(converted), 2)
    end
    replacement = converted
  elseif type(values) == "number" then
    replacement = torch.tensor(values)
  else
    error("numlua.put_along_axis expects values to be a tensor, table, or " ..
      "number", 2)
  end
  local target_count = 1
  for index = 1, ndim do target_count = target_count * target[index] end
  local index_count = 1
  for index = 1, ndim do index_count = index_count * index_shape[index] end
  if replacement:numel() == 1 then
    -- scalar, cycled by put
  elseif replacement:numel() == index_count then
    replacement = replacement:reshape(index_shape):expand(target):reshape(-1)
  elseif replacement:numel() == target_count then
    replacement = replacement:reshape(-1)
  else
    error("numlua.put_along_axis: values must be scalar or match the " ..
      "indices or broadcast shape", 2)
  end

  local grids = M.indices(target)
  local coordinates = {}
  for index = 1, ndim do
    local grid = grids:narrow(1, index, 1):squeeze(1):reshape(-1)
    if index == dim then
      grid = indices:reshape(-1)
    elseif t:size(index) == 1 then
      grid = torch.ones(grid:sizes(), { dtype = "int64" })
    end
    coordinates[index] = grid
  end
  local flat = M.ravel_multi_index(coordinates, t:sizes())
  return M.put(t, flat, replacement)
end

-- Convert one callback result to a tensor and enforce NumPy's result-rank
-- rule: apply_along_axis callbacks may return a scalar or a 1-D array, never
-- a higher-rank array.  Lua numbers/tables are materialized through
-- torch.tensor, so a callback can stay in plain Lua.
local function apply_axis_result(value)
  if torch.is_tensor(value) then
    if value:dim() > 1 then
      error(string.format(
        "numlua.apply_along_axis: function must return a scalar or 1-D " ..
        "array, got a %d-D tensor", value:dim()), 3)
    end
    return value
  end
  if type(value) == "number" or type(value) == "boolean" then
    return torch.tensor(value)
  end
  if type(value) == "table" then
    local ok, result = pcall(torch.tensor, value)
    if not ok then
      error("numlua.apply_along_axis: function returned an invalid " ..
        "table: " .. tostring(result), 3)
    end
    if result:dim() > 1 then
      error(string.format(
        "numlua.apply_along_axis: function must return a scalar or 1-D " ..
        "array, got a %d-D tensor", result:dim()), 3)
    end
    return result
  end
  error("numlua.apply_along_axis: function must return a scalar, 1-D " ..
    "tensor, number, boolean, or table, got " .. type(value), 3)
end

-- apply_along_axis(func, axis, t[, ...]) mirrors np.apply_along_axis.  The
-- callback receives a 1-D view of each slice along `axis` and must return a
-- scalar or a 1-D tensor/table/number; any returned dimensions are appended
-- after the non-axis input dimensions, exactly as in NumPy.  Extra arguments
-- are forwarded to the callback.  Slices are visited in C order.
function M.apply_along_axis(func, axis_value, t, ...)
  t = array_input(t, "apply_along_axis")
  if type(func) ~= "function" then
    error("numlua.apply_along_axis expects a function as the first " ..
      "argument", 2)
  end
  local ndim = t:dim()
  if ndim == 0 then
    error("numlua.apply_along_axis expects at least a 1-D tensor", 2)
  end
  local dim = axis(axis_value, ndim, "apply_along_axis")

  -- Dimensions and sizes of the slice iteration space, i.e. everything except
  -- `axis`.  `outer_dims` is ascending for view selection; `coords` is indexed
  -- by position in that list.
  local outer_dims, outer_shape = {}, {}
  local count = 1
  for index = 1, ndim do
    if index ~= dim then
      outer_dims[#outer_dims + 1] = index
      outer_shape[#outer_dims] = t:size(index)
      count = count * t:size(index)
    end
  end
  if count == 0 then
    error("numlua.apply_along_axis: input has no slices along axis " ..
      dim .. " (a non-axis dimension is zero)", 2)
  end

  local args = { ... }
  local arg_count = select("#", ...)
  local coords = {}
  local out, out_shape
  local expected_dim, expected_length

  local function current_slice()
    local view = t
    -- Descending selection keeps the remaining dimension numbers valid.
    for index = #outer_dims, 1, -1 do
      view = view:select(outer_dims[index], coords[index])
    end
    return view
  end

  local function store(result)
    if #out_shape == 0 then
      return
    end
    local target = out
    for index = #coords, 1, -1 do
      target = target:select(index, coords[index])
    end
    if result:dim() == 0 then
      target:fill_(result:item())
    else
      target:copy_(result:detach())
    end
  end

  local function accept(result)
    if expected_dim == nil then
      expected_dim = result:dim()
      expected_length = expected_dim == 1 and result:size(1) or nil
      out_shape = {}
      for index = 1, #outer_shape do
        out_shape[index] = outer_shape[index]
      end
      if expected_dim == 1 then
        out_shape[#out_shape + 1] = expected_length
      end
      if #out_shape == 0 then
        -- A 1-D input with a scalar callback has no iteration axes left; the
        -- single result is the 0-D output.
        out = result:detach():clone()
      else
        out = torch.zeros(out_shape, { dtype = result:dtype() })
      end
    else
      if result:dim() ~= expected_dim then
        error(string.format(
          "numlua.apply_along_axis: function returned a %d-D result after " ..
          "a %d-D result", result:dim(), expected_dim), 2)
      end
      if expected_dim == 1 and result:size(1) ~= expected_length then
        error(string.format(
          "numlua.apply_along_axis: function returned a result of length " ..
          "%d after length %d", result:size(1), expected_length), 2)
      end
    end
    store(result)
  end

  local function visit(depth)
    if depth > #outer_shape then
      accept(apply_axis_result(func(current_slice(),
        unpack(args, 1, arg_count))))
      return
    end
    for index = 1, outer_shape[depth] do
      coords[depth] = index
      visit(depth + 1)
    end
  end
  visit(1)
  return out
end

-- Convert one apply_over_axes callback result to a tensor.  NumPy requires an
-- ndarray; numlua also accepts the scalar and Lua-table spellings that
-- apply_along_axis accepts, then applies the same rank rule.
local function apply_over_axes_result(value)
  if torch.is_tensor(value) then
    return value
  end
  if type(value) == "number" or type(value) == "boolean" then
    return torch.tensor(value)
  end
  if type(value) == "table" then
    local ok, result = pcall(torch.tensor, value)
    if not ok then
      error("numlua.apply_over_axes: function returned an invalid " ..
        "table: " .. tostring(result), 3)
    end
    return result
  end
  error("numlua.apply_over_axes: function must return a tensor, scalar, " ..
    "or table, got " .. type(value), 3)
end

-- apply_over_axes(func, t, axes[, ...]) mirrors np.apply_over_axes.  Axes are
-- applied in order to the current value and may repeat.  A callback result
-- that keeps the rank is used as-is (NumPy's keepdims-style callback); a
-- result that removed the selected axis is re-expanded at that 1-based
-- position, which keeps the rank stable across axes.  Any other rank change is
-- an error, as in NumPy.  Extra positional arguments are forwarded to the
-- callback, matching apply_along_axis.
function M.apply_over_axes(func, t, axes_value, ...)
  t = array_input(t, "apply_over_axes")
  if type(func) ~= "function" then
    error("numlua.apply_over_axes expects a function as the first " ..
      "argument", 2)
  end
  if t:dim() == 0 then
    error("numlua.apply_over_axes: function is not applied to a scalar " ..
      "(0-D) tensor", 2)
  end
  local axes = axes_value
  if type(axes) == "number" then
    axes = { axes }
  end
  if type(axes) ~= "table" then
    error("numlua.apply_over_axes expects an axis or a table of axes, got " ..
      type(axes_value), 2)
  end

  local args = { ... }
  local arg_count = select("#", ...)
  local value = t
  for index = 1, #axes do
    local ndim = value:dim()
    local dim = axis(axes[index], ndim, "apply_over_axes")
    local result = apply_over_axes_result(func(value, dim,
      unpack(args, 1, arg_count)))
    if result:dim() == ndim then
      value = result
    elseif result:dim() == ndim - 1 then
      value = result:unsqueeze(dim)
    else
      error(string.format(
        "numlua.apply_over_axes: function is not returning an array of the " ..
        "correct shape (got a %d-D result for %d-D input on axis %d; " ..
        "expected %d-D or %d-D)", result:dim(), ndim, dim, ndim, ndim - 1),
        2)
    end
  end
  return value
end

local PUT_MODES = {
  raise = true,
  wrap = true,
  clip = true,
}

-- Flatten a nested Lua table of put indices, accepting only integers.  The
-- facade is 1-based, so a value of 0 is never valid; each mode decides what
-- to do with indices outside 1 .. numel(t).
local function flatten_put_indices(value)
  local result = {}
  local function visit(item)
    if type(item) == "table" then
      for index = 1, #item do visit(item[index]) end
      return
    end
    if type(item) ~= "number" then
      error("numlua.put: indices must be integers", 0)
    end
    -- NaN and infinities have no meaningful wrap/clip result; reject them
    -- explicitly instead of letting a NaN target reach Tensor:set.
    if item ~= item or item == math.huge or item == -math.huge then
      error("numlua.put: indices must be finite integers", 0)
    end
    if item % 1 ~= 0 then
      error("numlua.put: indices must be integers", 0)
    end
    result[#result + 1] = item
  end
  visit(value)
  return result
end

local function flatten_put_values(value)
  local result = {}
  local function visit(item)
    if type(item) == "table" then
      for index = 1, #item do visit(item[index]) end
      return
    end
    if type(item) ~= "number" and type(item) ~= "boolean" then
      error("numlua.put: values must be numbers or booleans", 0)
    end
    result[#result + 1] = item
  end
  visit(value)
  return result
end

local function put_indices(value)
  if torch.is_tensor(value) then
    local dtype = value:dtype()
    if not TAKE_INDEX_DTYPES[dtype] then
      error("numlua.put: indices must be an integer Tensor, got " .. dtype, 2)
    end
    if value:numel() == 0 then return {} end
    return value:reshape({ value:numel() }):totable()
  end
  if type(value) == "number" then
    if value ~= value or value == math.huge or value == -math.huge then
      error("numlua.put: indices must be finite integers", 2)
    end
    if value % 1 ~= 0 then
      error("numlua.put: indices must be integers", 2)
    end
    return { value }
  end
  if type(value) == "table" then
    return flatten_put_indices(value)
  end
  error("numlua.put: indices must be an integer Tensor, number, or table", 2)
end

local function put_values(value)
  if torch.is_tensor(value) then
    if value:numel() == 0 then return {} end
    return value:reshape({ value:numel() }):totable()
  end
  if type(value) == "number" or type(value) == "boolean" then
    return { value }
  end
  if type(value) == "table" then
    return flatten_put_values(value)
  end
  error("numlua.put: values must be a Tensor, number, boolean, or table", 2)
end

-- Convert Lua values to what Tensor:set expects for the target dtype.
-- Integer targets follow a C-style cast (truncation toward zero) instead of
-- luatorch's floor, and booleans become 1/0 there.  A bool target truth-tests
-- numeric values, matching NumPy's cast to bool.
local function cast_put_values(values, dtype)
  local boolean_target = dtype == "bool"
  local integral_target = not boolean_target and not dtype:match("float")
  local result = {}
  for index = 1, #values do
    local value = values[index]
    if boolean_target then
      if type(value) == "boolean" then
        result[index] = value
      else
        result[index] = value ~= 0
      end
    elseif type(value) == "boolean" then
      result[index] = value and 1 or 0
    elseif integral_target and type(value) == "number" and value % 1 ~= 0 then
      result[index] = value >= 0 and math.floor(value) or math.ceil(value)
    else
      result[index] = value
    end
  end
  return result
end

-- np.put-shaped flat assignment.  numlua is 1-based, so the valid range is
-- 1 .. numel(t) and negative indices are out of range (wrap/clip handle them
-- with those 1-based bounds).  The input tensor is modified and returned, as
-- in NumPy; clone first when a copy is wanted.
function M.put(t, indices, values, mode)
  t = array_input(t, "put")
  mode = mode or "raise"
  if not PUT_MODES[mode] then
    error(string.format(
      "numlua.put: mode must be 'raise', 'wrap', or 'clip', got %s",
      tostring(mode)), 2)
  end
  local targets = put_indices(indices)
  local replacements = cast_put_values(put_values(values), t:dtype())
  local count = t:numel()

  if #targets == 0 then return t end
  if count == 0 then
    error("numlua.put: cannot put into an empty tensor " ..
      "with non-empty indices", 2)
  end
  if #replacements == 0 then
    error("numlua.put: values must not be empty when indices are " ..
      "non-empty", 2)
  end

  local flat = t:reshape({ count })
  for position = 1, #targets do
    local raw = targets[position]
    local target
    if mode == "raise" then
      if raw < 1 or raw > count then
        error(string.format(
          "numlua.put: index %d is out of range for a tensor with %d " ..
          "elements", raw, count), 2)
      end
      target = raw
    elseif mode == "wrap" then
      target = ((raw - 1) % count) + 1
    elseif raw < 1 then
      target = 1
    elseif raw > count then
      target = count
    else
      target = raw
    end
    flat:set(target, replacements[((position - 1) % #replacements) + 1])
  end

  -- A contiguous reshape above is a view, so the writes already landed in t.
  -- For non-contiguous inputs reshape materializes a copy; copy it back.
  if not t:is_contiguous() then
    t:copy_(flat:reshape(t:sizes()))
  end
  return t
end

local INDEX_DTYPES = {
  int64 = true, int32 = true, int16 = true, int8 = true, uint8 = true,
}

local function index_dtype(opts, name)
  if opts == nil then return "int64" end
  if type(opts) ~= "table" then
    error("numlua." .. name .. ": options must be a table or nil", 2)
  end
  for key in pairs(opts) do
    if key ~= "dtype" then
      error("numlua." .. name .. ": unknown option '" .. tostring(key) .. "'", 2)
    end
  end
  local dtype = opts.dtype == nil and "int64" or opts.dtype
  if type(dtype) ~= "string" and type(dtype) ~= "number" then
    error("numlua." .. name .. ": dtype must be an integer dtype", 2)
  end
  local ok, probe = pcall(torch.zeros, 0, { dtype = dtype })
  if not ok or not INDEX_DTYPES[probe:dtype()] then
    error("numlua." .. name .. ": dtype must be an integer dtype", 2)
  end
  return probe:dtype()
end

-- indices(dimensions[, opts]) returns a (ndim, d1, ..., dn) grid of 1-based
-- coordinates, following np.indices with the facade's 1-based convention.
function M.indices(dimensions, opts)
  if type(dimensions) ~= "table" or #dimensions == 0 then
    error("numlua.indices expects a non-empty dimensions table", 2)
  end
  local dims = {}
  for index = 1, #dimensions do
    local dimension = dimensions[index]
    if type(dimension) ~= "number" or dimension % 1 ~= 0 or
        dimension < 0 then
      error("numlua.indices: dimensions must be non-negative integers", 2)
    end
    dims[index] = dimension
  end
  local sparse = opts and opts.sparse
  if sparse ~= nil and type(sparse) ~= "boolean" then
    error("numlua.indices: sparse must be a boolean or nil", 2)
  end
  local clean = {}
  for key, value in pairs(opts or {}) do
    if key ~= "sparse" then clean[key] = value end
  end
  local dtype = index_dtype(next(clean) == nil and nil or clean, "indices")
  local target = { 1 }
  for index = 1, #dims do target[#target + 1] = dims[index] end
  local parts = {}
  for index = 1, #dims do
    local values = torch.arange(1, dims[index] + 1, { dtype = dtype })
    if sparse then
      local shape = {}
      for dimension = 1, #dims do shape[dimension] = 1 end
      shape[index] = dims[index]
      parts[index] = values:reshape(shape)
    else
      local shape = {}
      for dimension = 1, #dims + 1 do shape[dimension] = 1 end
      shape[index + 1] = dims[index]
      parts[index] = values:reshape(shape):expand(target)
    end
  end
  if sparse then return unpack(parts, 1, #parts) end
  return torch.cat(parts, 1)
end

-- diag_indices(n[, ndim[, opts]]) returns ndim vectors 1..n.
function M.diag_indices(n, ndim, opts)
  if type(ndim) == "table" then opts, ndim = ndim, nil end
  if type(n) ~= "number" or n % 1 ~= 0 or n < 0 then
    error("numlua.diag_indices: n must be a non-negative integer", 2)
  end
  ndim = ndim == nil and 2 or ndim
  if type(ndim) ~= "number" or ndim % 1 ~= 0 or ndim < 1 then
    error("numlua.diag_indices: ndim must be a positive integer", 2)
  end
  local dtype = index_dtype(opts, "diag_indices")
  local values = torch.arange(1, n + 1, { dtype = dtype })
  local result = {}
  for index = 1, ndim do result[index] = values:clone() end
  return (table.unpack or unpack)(result)
end

local function triangular_indices(n, k, m, opts, upper, name)
  if type(k) == "table" then opts, k = k, nil end
  if type(m) == "table" then opts, m = m, nil end
  if type(n) ~= "number" or n % 1 ~= 0 or n < 0 then
    error("numlua." .. name .. ": n must be a non-negative integer", 2)
  end
  m = m == nil and n or m
  if type(m) ~= "number" or m % 1 ~= 0 or m < 0 then
    error("numlua." .. name .. ": m must be a non-negative integer", 2)
  end
  k = k == nil and 0 or k
  if type(k) ~= "number" or k % 1 ~= 0 then
    error("numlua." .. name .. ": k must be an integer", 2)
  end
  local dtype = index_dtype(opts, name)
  local rows, columns = {}, {}
  for row = 1, n do
    for column = 1, m do
      local keep
      if upper then
        keep = row <= column - k
      else
        keep = row >= column - k
      end
      if keep then
        rows[#rows + 1] = row
        columns[#columns + 1] = column
      end
    end
  end
  return torch.tensor(rows, { dtype = dtype }),
    torch.tensor(columns, { dtype = dtype })
end

function M.tril_indices(n, k, m, opts)
  return triangular_indices(n, k, m, opts, false, "tril_indices")
end

function M.triu_indices(n, k, m, opts)
  return triangular_indices(n, k, m, opts, true, "triu_indices")
end

function M.diag_indices_from(t)
  t = array_input(t, "diag_indices_from")
  if t:dim() < 2 then
    error("numlua.diag_indices_from expects at least a 2-D tensor", 2)
  end
  local smallest = t:size(1)
  for index = 2, t:dim() do
    smallest = math.min(smallest, t:size(index))
  end
  return M.diag_indices(smallest, t:dim())
end

function M.tril_indices_from(t, k)
  t = array_input(t, "tril_indices_from")
  if t:dim() ~= 2 then
    error("numlua.tril_indices_from expects a 2-D tensor", 2)
  end
  return M.tril_indices(t:size(1), k, t:size(2))
end

function M.triu_indices_from(t, k)
  t = array_input(t, "triu_indices_from")
  if t:dim() ~= 2 then
    error("numlua.triu_indices_from expects a 2-D tensor", 2)
  end
  return M.triu_indices(t:size(1), k, t:size(2))
end

function M.mask_indices(n, mask_func, k)
  if type(n) ~= "number" or n % 1 ~= 0 or n < 0 then
    error("numlua.mask_indices: n must be a non-negative integer", 2)
  end
  if type(mask_func) ~= "function" then
    error("numlua.mask_indices expects a mask function", 2)
  end
  local ones = torch.ones(n, n, { dtype = "uint8" })
  local mask = k == nil and mask_func(ones) or mask_func(ones, k)
  if type(mask) == "table" then
    local ok, converted = pcall(torch.tensor, mask)
    if not ok then
      error("numlua.mask_indices: mask function returned an invalid table", 2)
    end
    mask = converted
  end
  if not torch.is_tensor(mask) then
    error("numlua.mask_indices: mask function must return a tensor or table", 2)
  end
  if mask:dtype() ~= "bool" then mask = mask:ne(0) end
  if mask:dim() ~= 2 or mask:size(1) ~= n or mask:size(2) ~= n then
    error("numlua.mask_indices: mask function must return an n by n mask", 2)
  end
  local coords = mask:nonzero()
  if coords:numel() == 0 then
    local empty = torch.empty({ 0 }, { dtype = "int64" })
    return empty, empty:clone()
  end
  return coords:narrow(2, 1, 1):squeeze(2),
    coords:narrow(2, 2, 1):squeeze(2)
end

local function integer_vector(value, name, label)
  if torch.is_tensor(value) then
    if not INDEX_DTYPES[value:dtype()] then
      error(string.format(
        "numlua.%s: %s must have an integer dtype, got %s",
        name, label, value:dtype()), 3)
    end
    return value:reshape(-1)
  end
  if type(value) == "table" then
    local values = {}
    for index = 1, #value do
      local entry = value[index]
      if type(entry) ~= "number" or entry % 1 ~= 0 then
        error(string.format(
          "numlua.%s: %s must contain integers", name, label), 3)
      end
      values[index] = entry
    end
    return torch.tensor(values, { dtype = "int64" })
  end
  error(string.format(
    "numlua.%s: %s must be an integer tensor or table, got %s",
    name, label, type(value)), 3)
end

local function index_dims(value, name)
  if type(value) ~= "table" or #value == 0 then
    error("numlua." .. name .. " expects a non-empty dims table", 3)
  end
  local dims, total = {}, 1
  for index = 1, #value do
    local dimension = value[index]
    if type(dimension) ~= "number" or dimension % 1 ~= 0 or
        dimension <= 0 then
      error("numlua." .. name ..
        ": dimensions must be positive integers", 3)
    end
    dims[index] = dimension
    total = total * dimension
  end
  return dims, total
end

local function index_order(value, name)
  value = value or "C"
  if value ~= "C" and value ~= "F" then
    error("numlua." .. name .. ": order must be 'C' or 'F'", 3)
  end
  return value
end

-- ravel_multi_index converts 1-based coordinate vectors into 1-based flat
-- indices using C (default) or Fortran stride order.
function M.ravel_multi_index(coords, dims, order, mode)
  if type(coords) ~= "table" or #coords == 0 then
    error("numlua.ravel_multi_index expects a non-empty table of coordinate " ..
      "vectors", 2)
  end
  dims = index_dims(dims, "ravel_multi_index")
  order = index_order(order, "ravel_multi_index")
  mode = mode or "raise"
  if mode ~= "raise" and mode ~= "wrap" and mode ~= "clip" then
    error("numlua.ravel_multi_index: mode must be 'raise', 'wrap', or 'clip'",
      2)
  end
  if #coords ~= #dims then
    error("numlua.ravel_multi_index: coordinate count does not match dims", 2)
  end
  local vectors, count = {}, nil
  for index = 1, #coords do
    local vector = integer_vector(coords[index], "ravel_multi_index",
      "coordinate " .. index)
    if count == nil then
      count = vector:numel()
    elseif vector:numel() ~= count then
      error("numlua.ravel_multi_index: coordinate vectors differ in length", 2)
    end
    vectors[index] = vector
  end

  local strides = {}
  if order == "C" then
    local stride = 1
    for index = #dims, 1, -1 do
      strides[index] = stride
      stride = stride * dims[index]
    end
  else
    local stride = 1
    for index = 1, #dims do
      strides[index] = stride
      stride = stride * dims[index]
    end
  end

  local flat = torch.zeros(count, { dtype = "int64" })
  for index = 1, #dims do
    local vector = vectors[index]
    if mode == "wrap" then
      vector = vector:sub(1):remainder(dims[index]):add(1)
    elseif mode == "clip" then
      vector = vector:clamp(1, dims[index])
    elseif vector:numel() > 0 then
      local lowest, highest = vector:min():item(), vector:max():item()
      if lowest < 1 or highest > dims[index] then
        error(string.format(
          "numlua.ravel_multi_index: coordinate %d is out of range for " ..
          "dimension %d", lowest < 1 and lowest or highest, dims[index]), 2)
      end
    end
    flat = flat:add(vector:sub(1):mul(strides[index]))
  end
  return flat:add(1)
end

-- unravel_index converts 1-based flat indices into one 1-based coordinate
-- tensor per dimension, in C (default) or Fortran order.
function M.unravel_index(indices, dims, order)
  dims = index_dims(dims, "unravel_index")
  order = index_order(order, "unravel_index")
  local vector = integer_vector(indices, "unravel_index", "indices")
  local total = 1
  for index = 1, #dims do total = total * dims[index] end
  if vector:numel() > 0 then
    local lowest, highest = vector:min():item(), vector:max():item()
    if lowest < 1 or highest > total then
      error(string.format(
        "numlua.unravel_index: index %d is out of range for %d elements",
        lowest < 1 and lowest or highest, total), 2)
    end
  end

  local flat = vector:to("int64"):sub(1)
  local coordinates = {}
  for index = 1, #dims do coordinates[index] = {} end
  for position = 1, flat:numel() do
    local remaining = flat:get(position)
    local values = {}
    if order == "C" then
      for index = #dims, 1, -1 do
        values[index] = remaining % dims[index] + 1
        remaining = math.floor(remaining / dims[index])
      end
    else
      for index = 1, #dims do
        values[index] = remaining % dims[index] + 1
        remaining = math.floor(remaining / dims[index])
      end
    end
    for index = 1, #dims do
      coordinates[index][position] = values[index]
    end
  end
  local result = {}
  for index = 1, #dims do
    result[index] = torch.tensor(coordinates[index], { dtype = "int64" })
  end
  return (table.unpack or unpack)(result)
end

M.repeat_ = M["repeat"]

return M
