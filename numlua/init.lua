--
-- numlua / init.lua
--
-- NumPy-shaped array API for LuaJIT, implemented as a thin facade over
-- luatorch tensors.  There is no second tensor engine here: array-producing
-- functions return luatorch Tensors and delegate the heavy lifting to one.
--
-- Conventions:
--   * dimensions / axes / indices are 1-based (the numeric-lua convention)
--   * reductions return luatorch Tensors, never bare Lua numbers
--   * all-axis reductions return 0-dimensional tensors
--   * dtypes are luatorch dtype names or luatorch dtype ids
--
-- See README.md and docs/api.md for the supported surface and limitations.
--

local torch = require("torch")
local bit = require("bit")
local npy = require("numlua.npy")
local text = require("numlua.text")
local linalg = require("numlua.linalg")
local manipulation = require("numlua.manipulation")
local ufunc = require("numlua.ufunc")
local npz = require("numlua.npz")

local unpack = table.unpack or unpack

local numlua = {}

local function shape_array_like(t, name)
  if torch.is_tensor(t) then return t end
  if type(t) == "number" or type(t) == "boolean" then
    return torch.tensor(t)
  end
  if type(t) == "table" then
    local mt = getmetatable(t)
    if mt ~= nil and rawget(mt, "__numlua_poly1d") then
      return rawget(t, "_c")
    end
    local ok, converted = pcall(torch.tensor, t)
    if not ok then
      error("numlua." .. name .. ": input is not numeric", 2)
    end
    return converted
  end
  error("numlua." .. name .. " expects a tensor, table, or number", 2)
end

numlua.VERSION = "0.32.0"

-- ---------------------------------------------------------------------------
-- validation helpers
-- ---------------------------------------------------------------------------

local function check_tensor(value, name)
  if not torch.is_tensor(value) then
    error(string.format("numlua.%s expects a tensor, got %s",
      name, type(value)), 3)
  end
  return value
end

local function check_axis(axis, name)
  if axis == nil then
    return nil
  end
  if type(axis) ~= "number" or axis % 1 ~= 0 then
    error(string.format("numlua.%s: axis must be an integer or nil, got %s",
      name, tostring(axis)), 3)
  end
  if axis == 0 then
    error(string.format(
      "numlua.%s: axes are 1-based; axis 0 is invalid (use axis=1 for " ..
      "the first axis)", name), 3)
  end
  return axis
end

local function check_keepdims(keepdims, name)
  if keepdims ~= nil and type(keepdims) ~= "boolean" then
    error(string.format(
      "numlua.%s: keepdims must be a boolean or nil, got %s",
      name, type(keepdims)), 3)
  end
end

local function check_tensor_list(tensors, name)
  if type(tensors) ~= "table" or #tensors == 0 then
    error(string.format(
      "numlua.%s expects a non-empty table of tensors", name), 3)
  end
  local converted = {}
  for i = 1, #tensors do
    local value = tensors[i]
    if torch.is_tensor(value) then
      converted[i] = value
    elseif type(value) == "number" or type(value) == "boolean" then
      converted[i] = torch.tensor(value)
    elseif type(value) == "table" then
      local mt = getmetatable(value)
      if mt ~= nil and rawget(mt, "__numlua_poly1d") then
        converted[i] = rawget(value, "_c")
      else
        local ok, tensor = pcall(torch.tensor, value)
        if not ok then
          error(string.format("numlua.%s: element %d is not numeric", name, i),
            3)
        end
        converted[i] = tensor
      end
    else
      error(string.format(
        "numlua.%s: element %d is not a tensor (got %s)",
        name, i, type(value)), 3)
    end
  end
  return converted
end

-- ---------------------------------------------------------------------------
-- constructors and coercion
-- ---------------------------------------------------------------------------

-- Convert a nested Lua table (or scalar) to a luatorch Tensor.  Numeric Lua
-- tables become float32 unless opts.dtype is supplied, because Lua has no
-- syntactic distinction between integers and floats.
local function tensor_options(opts, name)
  if opts ~= nil and type(opts) ~= "table" then
    error("numlua." .. name .. ": options must be a table or nil", 3)
  end
  opts = opts or {}
  local ndmin, copy, order = opts.ndmin, opts.copy, opts.order
  if ndmin ~= nil and (type(ndmin) ~= "number" or ndmin % 1 ~= 0 or
      ndmin < 0) then
    error("numlua." .. name .. ": ndmin must be a non-negative integer", 3)
  end
  if copy ~= nil and type(copy) ~= "boolean" then
    error("numlua." .. name .. ": copy must be a boolean or nil", 3)
  end
  if order ~= nil and order ~= "C" and order ~= "A" and order ~= "K" then
    error("numlua." .. name .. ": order must be 'C', 'A', or 'K'", 3)
  end
  local clean = {}
  for key, value in pairs(opts) do
    if key ~= "ndmin" and key ~= "copy" and key ~= "order" then
      clean[key] = value
    end
  end
  return clean, ndmin, copy, order
end

local function apply_ndmin(value, ndmin)
  if ndmin == nil or value:dim() >= ndmin then return value end
  local shape = {}
  for _ = 1, ndmin - value:dim() do shape[#shape + 1] = 1 end
  for _, size in ipairs(value:sizes()) do shape[#shape + 1] = size end
  return value:reshape(shape)
end

function numlua.array(value, opts)
  local clean, ndmin, copy, order = tensor_options(opts, "array")
  local source = value
  if type(source) == "table" then
    local mt = getmetatable(source)
    if mt ~= nil and rawget(mt, "__numlua_poly1d") then
      source = rawget(source, "_c")
    end
  end
  local target = clean.dtype
  if type(target) == "number" then target = torch.dtype_name(target) end
  local complex_target = target == "complex64" or target == "complex128"
  local result
  if torch.is_tensor(source) then
    if clean.dtype ~= nil then result = source:to(clean.dtype)
    elseif copy == false then result = source
    else result = source:clone() end
  elseif complex_target then
    local real_clean = {}
    for key, value in pairs(clean) do
      if key ~= "dtype" then real_clean[key] = value end
    end
    local ok, real = pcall(torch.tensor, source, real_clean)
    if not ok then
      error("numlua.array: input is not numeric: " .. tostring(real), 2)
    end
    result = real:to(target)
  else
    result = torch.tensor(source, clean)
  end
  if order == "C" then result = result:contiguous() end
  return apply_ndmin(result, ndmin)
end

-- Like array(), but an existing Tensor is returned unchanged unless a dtype
-- is requested.  copy defaults to false and can be overridden.
function numlua.asarray(value, opts)
  local clean, ndmin, copy, order = tensor_options(opts, "asarray")
  if copy == nil then copy = false end
  local source = value
  if type(source) == "table" then
    local mt = getmetatable(source)
    if mt ~= nil and rawget(mt, "__numlua_poly1d") then
      source = rawget(source, "_c")
    end
  end
  local target = clean.dtype
  if type(target) == "number" then target = torch.dtype_name(target) end
  local complex_target = target == "complex64" or target == "complex128"
  local result
  if torch.is_tensor(source) then
    if clean.dtype ~= nil then result = source:to(clean.dtype)
    elseif copy == false then result = source
    else result = source:clone() end
  elseif complex_target then
    local real_clean = {}
    for key, value in pairs(clean) do
      if key ~= "dtype" then real_clean[key] = value end
    end
    local ok, real = pcall(torch.tensor, source, real_clean)
    if not ok then
      error("numlua.asarray: input is not numeric: " .. tostring(real), 2)
    end
    result = real:to(target)
  else
    result = torch.tensor(source, clean)
  end
  if order == "C" then result = result:contiguous() end
  return apply_ndmin(result, ndmin)
end

local function tobuffer_u32(value)
  local bytes = {}
  for index = 1, 4 do
    bytes[index] = value % 256
    value = math.floor(value / 256)
  end
  return string.char(unpack(bytes))
end

local function tobuffer_float32(value)
  local bits
  if value ~= value then
    bits = 2143289344
  elseif value == math.huge then
    bits = 2139095040
  elseif value == -math.huge then
    bits = 4286578688
  elseif value == 0 then
    bits = 0
  else
    local sign = value < 0 and 1 or 0
    value = math.abs(value)
    local mantissa, exponent = math.frexp(value)
    local biased = exponent + 126
    local fraction
    if biased <= 0 then
      fraction = math.floor(value / 2 ^ -149 + 0.5)
      biased = 0
    else
      fraction = math.floor((mantissa * 2 - 1) * 2 ^ 23 + 0.5)
      if fraction >= 2 ^ 23 then fraction, biased = 0, biased + 1 end
      if biased >= 255 then fraction, biased = 0, 255 end
    end
    bits = sign * 2 ^ 31 + biased * 2 ^ 23 + fraction
  end
  return tobuffer_u32(bits)
end

local function tobuffer_float64(value)
  local low, high
  if value ~= value then
    low, high = 0, 2146959360
  elseif value == math.huge then
    low, high = 0, 2146435072
  elseif value == -math.huge then
    low, high = 0, 4294967296 - 1048576
  elseif value == 0 then
    low, high = 0, 0
  else
    local sign = value < 0 and 1 or 0
    value = math.abs(value)
    local mantissa, exponent = math.frexp(value)
    local biased = exponent + 1022
    local fraction
    if biased <= 0 then
      fraction = math.floor(value / 2 ^ -1074 + 0.5)
      biased = 0
    else
      fraction = math.floor((mantissa * 2 - 1) * 2 ^ 52 + 0.5)
      if fraction >= 2 ^ 52 then fraction, biased = 0, biased + 1 end
      if biased >= 2047 then fraction, biased = 0, 2047 end
    end
    low = fraction % 2 ^ 32
    high = sign * 2 ^ 31 + biased * 2 ^ 20 + math.floor(fraction / 2 ^ 32)
  end
  return tobuffer_u32(low) .. tobuffer_u32(high)
end

function numlua.tobytes(t, order)
  t = shape_array_like(t, "tobytes")
  order = order or "C"
  if order ~= "C" and order ~= "F" then
    error("numlua.tobytes: order must be 'C' or 'F'", 2)
  end
  local dtype = t:dtype()
  local supported = {
    uint8 = true, int8 = true, bool = true, int16 = true, int32 = true,
    int64 = true, float16 = true, float32 = true, float64 = true,
    complex64 = true, complex128 = true,
  }
  if not supported[dtype] then
    error("numlua.tobytes: unsupported dtype '" .. dtype .. "'", 2)
  end
  local function encode_float16(value)
    local bits
    if value ~= value then
      bits = 32256
    elseif value == math.huge then
      bits = 31744
    elseif value == -math.huge then
      bits = 64512
    elseif value == 0 then
      bits = 0
    else
      local sign = value < 0 and 1 or 0
      value = math.abs(value)
      local mantissa, exponent = math.frexp(value)
      local biased = exponent + 14
      local fraction
      if biased <= 0 then
        fraction = math.floor(value / 2 ^ -24 + 0.5)
        biased = 0
      else
        fraction = math.floor((mantissa * 2 - 1) * 1024 + 0.5)
        if fraction >= 1024 then fraction, biased = 0, biased + 1 end
        if biased >= 31 then fraction, biased = 0, 31 end
      end
      bits = sign * 32768 + biased * 1024 + fraction
    end
    return string.char(bits % 256, math.floor(bits / 256) % 256)
  end
  local function encode_int64(value)
    local low = value % 4294967296
    local high = math.floor(value / 4294967296) % 4294967296
    return tobuffer_u32(low) .. tobuffer_u32(high)
  end
  local source = t
  if order == "F" and t:dim() > 1 then
    local axes = {}
    for index = t:dim(), 1, -1 do axes[#axes + 1] = index end
    source = t:permute(axes)
  end
  local values = source:reshape(-1):totable()
  local parts = {}
  for index = 1, #values do
    local value = values[index]
    if dtype == "uint8" then
      parts[#parts + 1] = string.char(value % 256)
    elseif dtype == "int8" then
      parts[#parts + 1] = string.char(value % 256)
    elseif dtype == "bool" then
      parts[#parts + 1] = string.char(value and 1 or 0)
    elseif dtype == "int16" then
      local unsigned = value % 65536
      parts[#parts + 1] = string.char(unsigned % 256,
        math.floor(unsigned / 256) % 256)
    elseif dtype == "int32" then
      local unsigned = value % 2 ^ 32
      parts[#parts + 1] = tobuffer_u32(unsigned)
    elseif dtype == "int64" then
      parts[#parts + 1] = encode_int64(value)
    elseif dtype == "float16" then
      parts[#parts + 1] = encode_float16(value)
    elseif dtype == "float32" then
      parts[#parts + 1] = tobuffer_float32(value)
    elseif dtype == "float64" then
      parts[#parts + 1] = tobuffer_float64(value)
    elseif dtype == "complex64" then
      local real = rawget(value, "real") or value[1]
      local imag = rawget(value, "imag") or value[2]
      parts[#parts + 1] = tobuffer_float32(real) .. tobuffer_float32(imag)
    else
      local real = rawget(value, "real") or value[1]
      local imag = rawget(value, "imag") or value[2]
      parts[#parts + 1] = tobuffer_float64(real) .. tobuffer_float64(imag)
    end
  end
  return table.concat(parts)
end

function numlua.frombuffer(data, dtype, count, offset, like)
  if type(data) ~= "string" then
    error("numlua.frombuffer expects a string buffer", 2)
  end
  if like ~= nil and type(like) ~= "table" then
    error("numlua.frombuffer: like must be a table or nil", 2)
  end
  dtype = dtype or "float64"
  local aliases = {
    ["|u1"] = { "uint8" }, ["<u1"] = { "uint8" }, [">u1"] = { "uint8" },
    ["|i1"] = { "int8" }, ["<i1"] = { "int8" }, [">i1"] = { "int8" },
    ["<i2"] = { "int16", false }, [">i2"] = { "int16", true },
    ["<i4"] = { "int32", false }, [">i4"] = { "int32", true },
    ["<i8"] = { "int64", false }, [">i8"] = { "int64", true },
    ["<f2"] = { "float16", false }, [">f2"] = { "float16", true },
    ["<f4"] = { "float32", false }, [">f4"] = { "float32", true },
    ["<f8"] = { "float64", false }, [">f8"] = { "float64", true },
    ["<c8"] = { "complex64", false }, [">c8"] = { "complex64", true },
    ["<c16"] = { "complex128", false }, [">c16"] = { "complex128", true },
    ["|b1"] = { "bool" }, ["?"] = { "bool" },
  }
  local alias = aliases[dtype]
  local big_endian = false
  if alias ~= nil then dtype, big_endian = alias[1], alias[2] == true end
  local widths = {
    uint8 = 1, int8 = 1, bool = 1, int16 = 2, int32 = 4, int64 = 8,
    float16 = 2, float32 = 4, float64 = 8, complex64 = 8, complex128 = 16,
  }
  local width = widths[dtype]
  if width == nil then
    error("numlua.frombuffer: supported dtypes are 'uint8', 'int8', " ..
      "'int16', 'int32', 'int64', 'float16', 'float32', 'float64', " ..
      "'complex64', 'complex128', and 'bool'", 2)
  end
  offset = offset or 0
  if type(offset) ~= "number" or offset % 1 ~= 0 or offset < 0 then
    error("numlua.frombuffer: offset must be a non-negative integer or nil", 2)
  end
  local available = #data - offset
  if available < 0 then
    error("numlua.frombuffer: offset exceeds the buffer length", 2)
  end
  local elements = math.floor(available / width)
  if count == -1 then count = nil end
  count = count == nil and elements or count
  if type(count) ~= "number" or count % 1 ~= 0 or count < 0 then
    error("numlua.frombuffer: count must be a non-negative integer, -1, or nil",
      2)
  end
  if count > elements then
    error("numlua.frombuffer: requested elements exceed the buffer length", 2)
  end
  local function decode_float32(start, big)
    local bits = 0
    for byte_index = 1, 4 do
      local position = big and (5 - byte_index) or byte_index
      bits = bits + data:byte(start + position) * 256 ^ (byte_index - 1)
    end
    local sign = bits >= 2 ^ 31 and -1 or 1
    local exponent = math.floor(bits / 2 ^ 23) % 256
    local fraction = bits % 2 ^ 23
    local value
    if exponent == 0 then
      value = fraction * 2 ^ -149
    elseif exponent == 255 then
      value = fraction == 0 and math.huge or 0 / 0
    else
      value = (1 + fraction / 2 ^ 23) * 2 ^ (exponent - 127)
    end
    return sign * value
  end
  local function decode_float64(start, big)
    local low, high = 0, 0
    for byte_index = 1, 4 do
      local position = big and (9 - byte_index) or byte_index
      low = low + data:byte(start + position) * 256 ^ (byte_index - 1)
    end
    for byte_index = 1, 4 do
      local position = big and (5 - byte_index) or (4 + byte_index)
      high = high + data:byte(start + position) *
        256 ^ (byte_index - 1)
    end
    local sign = high >= 2 ^ 31 and -1 or 1
    local exponent = math.floor(high / 2 ^ 20) % 2048
    local fraction_high = high % 2 ^ 20
    local value
    if exponent == 0 then
      value = (fraction_high * 2 ^ 32 + low) * 2 ^ -1074
    elseif exponent == 2047 then
      value = (fraction_high == 0 and low == 0) and math.huge or 0 / 0
    else
      value = (1 + fraction_high / 2 ^ 20 + low / 2 ^ 52) *
        2 ^ (exponent - 1023)
    end
    return sign * value
  end
  local function decode_float16(start, big)
    local bits = 0
    for byte_index = 1, 2 do
      local position = big and (3 - byte_index) or byte_index
      bits = bits + data:byte(start + position) * 256 ^ (byte_index - 1)
    end
    local sign = bits >= 32768 and -1 or 1
    local exponent = math.floor(bits / 1024) % 32
    local fraction = bits % 1024
    local value
    if exponent == 0 then
      value = fraction * 2 ^ -24
    elseif exponent == 31 then
      value = fraction == 0 and math.huge or 0 / 0
    else
      value = (1 + fraction / 1024) * 2 ^ (exponent - 15)
    end
    return sign * value
  end
  local complex = dtype == "complex64" or dtype == "complex128"
  local values, real_values, imag_values = {}, {}, {}
  for index = 1, count do
    local start = offset + (index - 1) * width
    if complex then
      if dtype == "complex64" then
        real_values[index] = decode_float32(start, big_endian)
        imag_values[index] = decode_float32(start + 4, big_endian)
      else
        real_values[index] = decode_float64(start, big_endian)
        imag_values[index] = decode_float64(start + 8, big_endian)
      end
    elseif width == 1 then
      local byte = data:byte(start + 1)
      if dtype == "uint8" then
        values[index] = byte
      elseif dtype == "int8" then
        values[index] = byte >= 128 and byte - 256 or byte
      else
        values[index] = byte ~= 0
      end
    elseif dtype == "float16" then
      values[index] = decode_float16(start, big_endian)
    elseif dtype == "float32" then
      values[index] = decode_float32(start, big_endian)
    elseif dtype == "float64" then
      values[index] = decode_float64(start, big_endian)
    elseif dtype == "int64" then
      local low, high = 0, 0
      for byte_index = 1, 4 do
        local position = big_endian and (9 - byte_index) or byte_index
        low = low + data:byte(start + position) * 256 ^ (byte_index - 1)
      end
      for byte_index = 1, 4 do
        local position = big_endian and (5 - byte_index) or (4 + byte_index)
        high = high + data:byte(start + position) *
          256 ^ (byte_index - 1)
      end
      if high >= 2 ^ 31 then high = high - 2 ^ 32 end
      values[index] = high * 4294967296 + low
    else
      local value = 0
      for byte_index = 1, width do
        local position = big_endian and (width - byte_index + 1) or byte_index
        value = value + data:byte(start + position) * 256 ^ (byte_index - 1)
      end
      local limit = 2 ^ (8 * width - 1)
      if value >= limit then value = value - 2 ^ (8 * width) end
      values[index] = value
    end
  end
  if complex then
    local real_dtype = dtype == "complex64" and "float32" or "float64"
    return torch.complex(
      torch.tensor(real_values, { dtype = real_dtype }),
      torch.tensor(imag_values, { dtype = real_dtype }))
  end
  return torch.tensor(values, { dtype = dtype })
end

function numlua.fromiter(iterator, dtype, count, like)
  if type(iterator) ~= "function" then
    error("numlua.fromiter expects an iterator function", 2)
  end
  if type(dtype) ~= "string" then
    error("numlua.fromiter expects a dtype string", 2)
  end
  if like ~= nil and type(like) ~= "table" then
    error("numlua.fromiter: like must be a table or nil", 2)
  end
  if count == -1 then count = nil end
  if count ~= nil and (type(count) ~= "number" or count % 1 ~= 0 or
      count < 0) then
    error("numlua.fromiter: count must be a non-negative integer, -1, or nil",
      2)
  end
  local values = {}
  while count == nil or #values < count do
    local value = iterator()
    if value == nil then break end
    if type(value) ~= "number" and type(value) ~= "boolean" then
      error("numlua.fromiter: iterator must return numbers, booleans, or nil",
        2)
    end
    values[#values + 1] = value
  end
  local ok, result = pcall(torch.tensor, values, { dtype = dtype })
  if not ok then
    error("numlua.fromiter: cannot create " .. dtype .. " tensor: " ..
      tostring(result), 2)
  end
  return result
end

local function grid_specs(...)
  local specs = { ... }
  if #specs == 1 and type(specs[1]) == "table" and
      type(specs[1][1]) == "table" then
    specs = specs[1]
  end
  if #specs == 0 then
    error("numlua.mgrid expects at least one {start, stop[, step]} slice", 2)
  end
  return specs
end

local function grid_vectors(specs, name)
  local vectors, dims = {}, {}
  for index = 1, #specs do
    local spec = specs[index]
    if type(spec) ~= "table" or (#spec ~= 2 and #spec ~= 3) then
      error("numlua." .. name ..
        ": each slice must be {start, stop[, step]}", 2)
    end
    local start, stop = spec[1], spec[2]
    local step = spec[3] == nil and 1 or spec[3]
    if type(start) ~= "number" or type(stop) ~= "number" or
        type(step) ~= "number" or step == 0 then
      error("numlua." .. name .. ": slice bounds must be numbers and step " ..
        "must be non-zero", 2)
    end
    local vector = numlua.arange(start, stop, step):to("float64")
    vectors[index] = vector
    dims[index] = vector:numel()
  end
  return vectors, dims
end

function numlua.mgrid(...)
  local vectors, dims = grid_vectors(grid_specs(...), "mgrid")
  local results = {}
  for index = 1, #vectors do
    local shape = {}
    for dimension = 1, #dims do shape[dimension] = 1 end
    shape[index] = dims[index]
    results[index] = vectors[index]:reshape(shape):expand(dims):clone()
  end
  return unpack(results, 1, #results)
end

function numlua.ogrid(...)
  local vectors, dims = grid_vectors(grid_specs(...), "ogrid")
  local results = {}
  for index = 1, #vectors do
    local shape = {}
    for dimension = 1, #dims do shape[dimension] = 1 end
    shape[index] = dims[index]
    results[index] = vectors[index]:reshape(shape)
  end
  return unpack(results, 1, #results)
end

function numlua.ndindex(...)
  local dims
  if select("#", ...) == 1 and type((...)) == "table" then
    dims = ...
  else
    dims = { ... }
  end
  if type(dims) ~= "table" or #dims == 0 then
    error("numlua.ndindex expects one or more dimensions", 2)
  end
  local total = 1
  for index = 1, #dims do
    local dimension = dims[index]
    if type(dimension) ~= "number" or dimension % 1 ~= 0 or
        dimension < 0 then
      error("numlua.ndindex: dimensions must be non-negative integers", 2)
    end
    total = total * dimension
  end
  local counter = 0
  return function()
    if counter >= total then return nil end
    local value = counter
    counter = counter + 1
    local coordinates = {}
    for index = #dims, 1, -1 do
      coordinates[index] = value % dims[index] + 1
      value = math.floor(value / dims[index])
    end
    return coordinates
  end
end

function numlua.ndenumerate(t)
  t = shape_array_like(t, "ndenumerate")
  if t:dim() == 0 then
    local done = false
    return function()
      if done then return nil end
      done = true
      return {}, t:item()
    end
  end
  local flat = t:reshape(-1)
  local iterator = numlua.ndindex(t:sizes())
  local offset = 0
  return function()
    local coordinates = iterator()
    if coordinates == nil then return nil end
    offset = offset + 1
    return coordinates, flat:get(offset)
  end
end

function numlua.binary_repr(value, width)
  if type(value) ~= "number" or value % 1 ~= 0 then
    error("numlua.binary_repr expects an integer", 2)
  end
  if width ~= nil and (type(width) ~= "number" or width % 1 ~= 0 or
      width <= 0 or width > 53) then
    error("numlua.binary_repr: width must be an integer in 1..53 or nil", 2)
  end
  if value < 0 and width == nil then
    return "-" .. numlua.binary_repr(-value)
  end
  if value < 0 then
    local minimum = -2 ^ width
    if value < minimum then
      error("numlua.binary_repr: value does not fit in width", 2)
    end
    value = 2 ^ width + value
  end
  local digits = ""
  repeat
    digits = tostring(value % 2) .. digits
    value = math.floor(value / 2)
  until value == 0
  if width ~= nil then
    while #digits < width do digits = "0" .. digits end
  end
  return digits
end

function numlua.base_repr(value, base, padding)
  if type(value) ~= "number" or value % 1 ~= 0 then
    error("numlua.base_repr expects an integer", 2)
  end
  base = base == nil and 2 or base
  if type(base) ~= "number" or base % 1 ~= 0 or base < 2 or base > 36 then
    error("numlua.base_repr: base must be an integer in 2..36", 2)
  end
  padding = padding == nil and 0 or padding
  if type(padding) ~= "number" or padding % 1 ~= 0 or padding < 0 then
    error("numlua.base_repr: padding must be a non-negative integer", 2)
  end
  local digits = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
  local sign = ""
  if value < 0 then sign, value = "-", -value end
  local result = ""
  repeat
    local digit = value % base
    result = digits:sub(digit + 1, digit + 1) .. result
    value = math.floor(value / base)
  until value == 0
  while #result < padding do result = "0" .. result end
  return sign .. result
end

-- vectorize(func[, otypes]) returns a function that broadcasts its tensor
-- arguments and applies func to each scalar tuple.  otypes is a luatorch dtype
-- string; when omitted, the first result's Lua type drives tensor inference.
local ARRAY2STRING_OPTIONS = {
  precision = true, separator = true, prefix = true, suffix = true,
  threshold = true, edgeitems = true, max_line_width = true, linewidth = true,
  sign = true, formatter = true, nanstr = true, infstr = true,
  floatmode = true,
}

local PRINT_OPTIONS = {
  precision = 8, separator = " ", prefix = "", suffix = "",
  threshold = 0, edgeitems = 3, max_line_width = nil, sign = "-",
  formatter = nil, nanstr = "nan", infstr = "inf", floatmode = "maxprec",
}

local function validate_print_options(options, name)
  if options ~= nil and type(options) ~= "table" then
    error("numlua." .. name .. ": options must be a table or nil", 2)
  end
  options = options or {}
  for key in pairs(options) do
    if not ARRAY2STRING_OPTIONS[key] then
      error("numlua." .. name .. ": unknown option '" .. tostring(key) .. "'", 2)
    end
  end
  return options
end

local function nonnegative_integer(value, name, option)
  if type(value) ~= "number" or value % 1 ~= 0 or value < 0 then
    error("numlua." .. name .. ": " .. option ..
      " must be a non-negative integer", 2)
  end
end

function numlua.get_printoptions()
  local result = {}
  for key, value in pairs(PRINT_OPTIONS) do result[key] = value end
  result.linewidth = result.max_line_width
  return result
end

function numlua.set_printoptions(options)
  if options == nil then
    PRINT_OPTIONS = {
      precision = 8, separator = " ", prefix = "", suffix = "",
      threshold = 0, edgeitems = 3, max_line_width = nil, sign = "-",
      formatter = nil, nanstr = "nan", infstr = "inf",
      floatmode = "maxprec",
    }
    return
  end
  options = validate_print_options(options, "set_printoptions")
  local updated = {}
  for key, value in pairs(PRINT_OPTIONS) do updated[key] = value end
  for key, value in pairs(options) do updated[key] = value end
  if updated.linewidth ~= nil then
    nonnegative_integer(updated.linewidth, "set_printoptions", "linewidth")
    if updated.max_line_width ~= nil and
        updated.max_line_width ~= updated.linewidth then
      error("numlua.set_printoptions: linewidth and max_line_width disagree",
        2)
    end
    updated.max_line_width = updated.linewidth
  end
  updated.linewidth = nil
  nonnegative_integer(updated.precision, "set_printoptions", "precision")
  nonnegative_integer(updated.threshold, "set_printoptions", "threshold")
  nonnegative_integer(updated.edgeitems, "set_printoptions", "edgeitems")
  if updated.max_line_width ~= nil then
    nonnegative_integer(updated.max_line_width, "set_printoptions",
      "max_line_width")
  end
  if type(updated.separator) ~= "string" or type(updated.prefix) ~= "string" or
      type(updated.suffix) ~= "string" then
    error("numlua.set_printoptions: separator, prefix, and suffix must be " ..
      "strings", 2)
  end
  if updated.sign ~= "-" and updated.sign ~= "+" and updated.sign ~= " " then
    error("numlua.set_printoptions: sign must be '-', '+', or ' '", 2)
  end
  if type(updated.nanstr) ~= "string" or type(updated.infstr) ~= "string" then
    error("numlua.set_printoptions: nanstr and infstr must be strings", 2)
  end
  if updated.floatmode ~= "fixed" and updated.floatmode ~= "unique" and
      updated.floatmode ~= "maxprec" and
      updated.floatmode ~= "maxprec_equal" then
    error("numlua.set_printoptions: invalid floatmode", 2)
  end
  if updated.formatter ~= nil and type(updated.formatter) ~= "function" and
      type(updated.formatter) ~= "table" then
    error("numlua.set_printoptions: formatter must be a function, table, " ..
      "or nil", 2)
  end
  if type(updated.formatter) == "table" then
    for key, value in pairs(updated.formatter) do
      if type(key) ~= "string" or type(value) ~= "function" then
        error("numlua.set_printoptions: formatter table must map dtype " ..
          "names to functions", 2)
      end
    end
  end
  PRINT_OPTIONS = updated
end

function numlua.printoptions(options, callback)
  local previous = {}
  for key, value in pairs(PRINT_OPTIONS) do previous[key] = value end
  local function restore()
    local restored = {}
    for key, value in pairs(previous) do restored[key] = value end
    PRINT_OPTIONS = restored
  end
  numlua.set_printoptions(options)
  if callback == nil then
    return restore
  end
  if type(callback) ~= "function" then
    restore()
    error("numlua.printoptions: callback must be a function or nil", 2)
  end
  local results = { pcall(callback) }
  restore()
  if not results[1] then error(results[2], 0) end
  return unpack(results, 2)
end

function numlua.array2string(t, options)
  t = shape_array_like(t, "array2string")
  options = validate_print_options(options, "array2string")
  local settings = {}
  for key, value in pairs(PRINT_OPTIONS) do settings[key] = value end
  for key, value in pairs(options) do settings[key] = value end
  if settings.linewidth ~= nil then
    nonnegative_integer(settings.linewidth, "array2string", "linewidth")
    if settings.max_line_width ~= nil and
        settings.max_line_width ~= settings.linewidth then
      error("numlua.array2string: linewidth and max_line_width disagree", 2)
    end
    settings.max_line_width = settings.linewidth
  end
  nonnegative_integer(settings.precision, "array2string", "precision")
  nonnegative_integer(settings.threshold, "array2string", "threshold")
  nonnegative_integer(settings.edgeitems, "array2string", "edgeitems")
  if settings.max_line_width ~= nil then
    nonnegative_integer(settings.max_line_width, "array2string",
      "max_line_width")
  end
  local separator, prefix, suffix = settings.separator, settings.prefix,
    settings.suffix
  if type(separator) ~= "string" or type(prefix) ~= "string" or
      type(suffix) ~= "string" then
    error("numlua.array2string: separator, prefix, and suffix must be strings",
      2)
  end
  if settings.sign ~= "-" and settings.sign ~= "+" and settings.sign ~= " " then
    error("numlua.array2string: sign must be '-', '+', or ' '", 2)
  end
  if type(settings.nanstr) ~= "string" or type(settings.infstr) ~= "string" then
    error("numlua.array2string: nanstr and infstr must be strings", 2)
  end
  if settings.floatmode ~= "fixed" and settings.floatmode ~= "unique" and
      settings.floatmode ~= "maxprec" and
      settings.floatmode ~= "maxprec_equal" then
    error("numlua.array2string: invalid floatmode", 2)
  end
  if settings.formatter ~= nil and type(settings.formatter) ~= "function" and
      type(settings.formatter) ~= "table" then
    error("numlua.array2string: formatter must be a function, table, or nil",
      2)
  end
  local dtype = t:dtype()
  local integer = dtype == "int64" or dtype == "int32" or dtype == "int16"
    or dtype == "int8" or dtype == "uint8"
  local category = dtype == "bool" and "bool" or
    (integer and "int" or "float")
  local formatter = settings.formatter
  if type(formatter) == "table" then
    for key, value in pairs(formatter) do
      if type(key) ~= "string" or type(value) ~= "function" then
        error("numlua.array2string: formatter table must map dtype names, " ..
          "categories, or 'all' to functions", 2)
      end
    end
    formatter = formatter[dtype] or formatter[category] or formatter.all
  end
  local function format_value(value)
    if type(value) == "string" then return value end
    if formatter ~= nil then
      local text = formatter(value)
      if type(text) ~= "string" then
        error("numlua.array2string: formatter must return strings", 2)
      end
      return text
    end
    if type(value) == "boolean" then return value and "True" or "False" end
    if value ~= value then return settings.nanstr end
    if value == math.huge then return settings.infstr end
    if value == -math.huge then return "-" .. settings.infstr end
    local text
    if integer then
      text = tostring(math.floor(value))
    elseif settings.floatmode == "fixed" then
      text = string.format("%." .. settings.precision .. "f", value)
    elseif settings.floatmode == "unique" then
      for precision = 1, 17 do
        local candidate = string.format("%." .. precision .. "g", value)
        if tonumber(candidate) == value then text = candidate break end
      end
      text = text or string.format("%.17g", value)
    else
      text = string.format("%." .. settings.precision .. "g", value)
    end
    if value >= 0 and settings.sign ~= "-" then
      text = settings.sign .. text
    end
    return text
  end
  local complex_input = t.is_complex and t:is_complex()
  local complex_source
  if complex_input then
    local function format_pair(real_value, imag_value)
      local sign = (imag_value < 0 or
        (imag_value == 0 and 1 / imag_value == -math.huge)) and "-" or "+"
      return format_value(real_value) .. sign ..
        format_value(math.abs(imag_value)) .. "j"
    end
    local function build(real_values, imag_values)
      if type(real_values) ~= "table" then
        return format_pair(real_values, imag_values)
      end
      local result = {}
      for index = 1, #real_values do
        result[index] = build(real_values[index], imag_values[index])
      end
      return result
    end
    complex_source = build(t:real():totable(), t:imag():totable())
  end
  local function source_values()
    if complex_source ~= nil then return complex_source end
    return t:totable()
  end
  local function flat_source()
    if complex_source == nil then return t:reshape(-1):totable() end
    local result = {}
    local function visit(value)
      if type(value) == "table" then
        for index = 1, #value do visit(value[index]) end
      else
        result[#result + 1] = value
      end
    end
    visit(complex_source)
    return result
  end
  local function wrap_flat(parts)
    local width = settings.max_line_width
    if width == nil or width == 0 then return table.concat(parts, separator) end
    local lines, current = {}, ""
    for index = 1, #parts do
      local part = parts[index]
      if current == "" then
        current = part
      elseif #current + #separator + #part > width then
        lines[#lines + 1] = current
        current = part
      else
        current = current .. separator .. part
      end
    end
    lines[#lines + 1] = current
    return table.concat(lines, "\n")
  end
  local function render(value, depth)
    if type(value) ~= "table" then return format_value(value) end
    local parts = {}
    for index = 1, #value do parts[index] = render(value[index], depth + 1) end
    local nested = type(value[1]) == "table"
    if nested then
      local joiner = "\n" .. string.rep(" ", math.max(0, depth - 1))
      return "[" .. table.concat(parts, joiner) .. "]"
    end
    return "[" .. wrap_flat(parts) .. "]"
  end
  local root
  if settings.threshold > 0 and t:numel() > settings.threshold and
      t:dim() == 2 then
    local source = source_values()
    local function indices(count)
      local result = {}
      if count <= 2 * settings.edgeitems then
        for index = 1, count do result[#result + 1] = index end
      else
        for index = 1, settings.edgeitems do result[#result + 1] = index end
        result[#result + 1] = false
        for index = count - settings.edgeitems + 1, count do
          result[#result + 1] = index
        end
      end
      return result
    end
    local rows, columns = indices(#source), indices(#source[1])
    root = {}
    for _, row in ipairs(rows) do
      if row == false then
        root[#root + 1] = { "..." }
      else
        local values = {}
        for _, column in ipairs(columns) do
          values[#values + 1] = column == false and "..." or source[row][column]
        end
        root[#root + 1] = values
      end
    end
  elseif settings.threshold > 0 and t:numel() > settings.threshold and
      t:dim() > 2 then
    local edgeitems = settings.edgeitems
    local function summarize(value)
      local count = #value
      local function item(index)
        return type(value[index]) == "table" and summarize(value[index])
          or value[index]
      end
      local result = {}
      if count <= 2 * edgeitems then
        for index = 1, count do result[index] = item(index) end
        return result
      end
      for index = 1, edgeitems do result[#result + 1] = item(index) end
      result[#result + 1] = "..."
      for index = count - edgeitems + 1, count do
        result[#result + 1] = item(index)
      end
      return result
    end
    root = summarize(source_values())
  elseif settings.threshold > 0 and t:numel() > settings.threshold then
    local flat = flat_source()
    root = {}
    local first = math.min(settings.edgeitems, #flat)
    for index = 1, first do root[#root + 1] = flat[index] end
    root[#root + 1] = "..."
    local last_start = math.max(first + 1, #flat - settings.edgeitems + 1)
    for index = last_start, #flat do root[#root + 1] = flat[index] end
  else
    root = source_values()
  end
  if type(root) ~= "table" then return prefix .. format_value(root) .. suffix end
  if type(root[1]) ~= "table" then
    local parts = {}
    for index = 1, #root do parts[index] = format_value(root[index]) end
    return prefix .. "[" .. wrap_flat(parts) .. "]" .. suffix
  end
  return prefix .. render(root, 1) .. suffix
end

function numlua.array_str(t, options)
  if numlua._string_function_str ~= nil and options == nil then
    t = shape_array_like(t, "array_str")
    local text = numlua._string_function_str(t)
    if type(text) ~= "string" then
      error("numlua.array_str: custom string function must return a string",
        2)
    end
    return text
  end
  return numlua.array2string(t, options)
end

function numlua.array_repr(t, options)
  t = shape_array_like(t, "array_repr")
  if options ~= nil and type(options) ~= "table" then
    error("numlua.array_repr: options must be a table or nil", 2)
  end
  if numlua._string_function_repr ~= nil and options == nil then
    local text = numlua._string_function_repr(t)
    if type(text) ~= "string" then
      error("numlua.array_repr: custom string function must return a string",
        2)
    end
    return text
  end
  local printing = {}
  for key, value in pairs(options or {}) do
    if key ~= "dtype" then printing[key] = value end
  end
  local dtype_option = options and options.dtype
  if dtype_option ~= nil and type(dtype_option) ~= "boolean" and
      dtype_option ~= "auto" then
    error("numlua.array_repr: dtype must be a boolean, 'auto', or nil", 2)
  end
  local suffix = ""
  if dtype_option == true or
      (dtype_option == "auto" and t:dtype() ~= "float32") then
    suffix = ", dtype=" .. t:dtype()
  end
  return "array(" .. numlua.array2string(t, printing) .. suffix .. ")"
end

local function float_format_options(value, name, options, scientific)
  if type(value) ~= "number" then
    error("numlua." .. name .. " expects a number", 2)
  end
  options = options or {}
  if type(options) ~= "table" then
    error("numlua." .. name .. ": options must be a table or nil", 3)
  end
  for key in pairs(options) do
    if key ~= "precision" and key ~= "trim" and key ~= "sign" and
        key ~= "unique" and key ~= "pad_left" and key ~= "pad_right" then
      error("numlua." .. name .. ": unknown option '" .. tostring(key) .. "'",
        3)
    end
  end
  local precision = options.precision == nil and 6 or options.precision
  if type(precision) ~= "number" or precision % 1 ~= 0 or precision < 0 then
    error("numlua." .. name .. ": precision must be a non-negative integer",
      3)
  end
  local trim = options.trim or "k"
  if trim ~= "k" and trim ~= "0" and trim ~= "-" then
    error("numlua." .. name .. ": trim must be 'k', '0', or '-'", 3)
  end
  for _, key in ipairs({ "pad_left", "pad_right" }) do
    local amount = options[key]
    if amount ~= nil and (type(amount) ~= "number" or amount % 1 ~= 0 or
        amount < 0) then
      error("numlua." .. name .. ": " .. key ..
        " must be a non-negative integer", 3)
    end
  end
  if options.unique ~= nil and type(options.unique) ~= "boolean" then
    error("numlua." .. name .. ": unique must be a boolean or nil", 3)
  end
  local text
  if options.unique then
    local pattern = scientific and "e" or "g"
    for candidate_precision = 1, 17 do
      local candidate = string.format("%." .. candidate_precision .. pattern,
        value)
      if tonumber(candidate) == value then
        text = candidate
        break
      end
    end
    text = text or string.format(scientific and "%.17e" or "%.17g", value)
  else
    text = string.format(scientific and ("%." .. precision .. "e")
      or ("%." .. precision .. "f"), value)
  end
  if trim ~= "k" then
    local mantissa, exponent = text:match("^(.-)([eE][+-]%d+)$")
    if mantissa ~= nil then
      mantissa = mantissa:gsub("0+$", "")
      if trim == "-" then mantissa = mantissa:gsub("%.$", "") end
      text = mantissa .. exponent
    else
      text = text:gsub("0+$", "")
      if trim == "-" then text = text:gsub("%.$", "") end
    end
  end
  if options.sign and value >= 0 then text = "+" .. text end
  text = string.rep(" ", options.pad_left or 0) .. text ..
    string.rep(" ", options.pad_right or 0)
  return text
end

function numlua.format_float_positional(value, options)
  return float_format_options(value, "format_float_positional", options, false)
end

function numlua.format_float_scientific(value, options)
  return float_format_options(value, "format_float_scientific", options, true)
end

function numlua.isrealobj(value)
  return not (torch.is_tensor(value) and value:dtype() == "complex64") and
    not (torch.is_tensor(value) and value:dtype() == "complex128")
end

function numlua.iscomplexobj(value)
  return torch.is_tensor(value) and (value:dtype() == "complex64" or
    value:dtype() == "complex128")
end

function numlua.isscalar(value)
  return type(value) == "number" or type(value) == "boolean"
end

function numlua.asscalar(t)
  t = shape_array_like(t, "asscalar")
  if t:numel() ~= 1 then
    error("numlua.asscalar expects a single-element array", 2)
  end
  return t:item()
end

function numlua.isfortran(t)
  t = shape_array_like(t, "isfortran")
  local ndim = t:dim()
  if ndim <= 1 then return false end
  if t:is_contiguous() then return false end
  local expected = 1
  for dim = 1, ndim do
    if t:stride(dim) ~= expected then return false end
    expected = expected * t:size(dim)
  end
  return true
end

function numlua.asfortranarray(t, dtype)
  t = shape_array_like(t, "asfortranarray")
  if dtype ~= nil then t = numlua.astype(t, dtype) end
  local ndim = t:dim()
  if ndim <= 1 then return t end
  local order = {}
  for index = 1, ndim do order[index] = ndim - index + 1 end
  return t:permute(order):contiguous():permute(order)
end

local function vectorize_core(func, arguments, otypes, nout, excluded)
  local count = #arguments
  local excluded_set = {}
  for index = 1, #(excluded or {}) do
    local position = excluded[index]
    if type(position) ~= "number" or position % 1 ~= 0 or
        position < 1 or position > count then
      error("numlua.vectorize: excluded entries must be valid 1-based " ..
        "argument positions", 2)
    end
    excluded_set[position] = true
  end
  local tensors = {}
  for index = 1, count do
    if not excluded_set[index] then
      local value = arguments[index]
      if torch.is_tensor(value) then
        tensors[#tensors + 1] = value
      elseif type(value) == "number" or type(value) == "boolean" or
          type(value) == "table" then
        local ok, converted = pcall(torch.tensor, value)
        if not ok then
          error("numlua.vectorize: argument " .. index ..
            " is not numeric: " .. tostring(converted), 2)
        end
        tensors[#tensors + 1] = converted
      else
        error("numlua.vectorize: argument " .. index ..
          " must be a tensor, number, boolean, or table", 2)
      end
    end
  end
  if #tensors == 0 then
    error("numlua.vectorize: at least one argument must be vectorized", 2)
  end
  local broadcasted = { numlua.broadcast_arrays(unpack(tensors, 1, #tensors)) }
  local shape = broadcasted[1]:sizes()
  local total = broadcasted[1]:numel()
  local outputs = {}
  for output = 1, nout do outputs[output] = {} end
  for position = 1, total do
    local call_arguments, vectorized = {}, 0
    for index = 1, count do
      if excluded_set[index] then
        call_arguments[index] = arguments[index]
      else
        vectorized = vectorized + 1
        call_arguments[index] = broadcasted[vectorized]:reshape(-1):get(position)
      end
    end
    local returned = { func(unpack(call_arguments, 1, count)) }
    for output = 1, nout do
      local value = returned[output]
      if torch.is_tensor(value) then
        if value:numel() ~= 1 then
          error("numlua.vectorize: function must return scalars", 2)
        end
        value = value:item()
      end
      if type(value) ~= "number" and type(value) ~= "boolean" then
        error("numlua.vectorize: function must return a number, boolean, " ..
          "or scalar tensor", 2)
      end
      outputs[output][position] = value
    end
  end
  local results = {}
  for output = 1, nout do
    local dtype = type(otypes) == "table" and otypes[output] or otypes
    local ok, result = pcall(torch.tensor, outputs[output],
      dtype and { dtype = dtype } or nil)
    if not ok then
      error("numlua.vectorize: cannot create result tensor: " ..
        tostring(result), 2)
    end
    results[output] = result:reshape(shape)
  end
  return results
end

function numlua.vectorize(func, otypes, excluded)
  if type(func) ~= "function" then
    error("numlua.vectorize expects a function", 2)
  end
  local nout = 1
  if type(otypes) == "table" then
    nout = #otypes
    if nout == 0 then
      error("numlua.vectorize: otypes table must not be empty", 2)
    end
    for index = 1, nout do
      if type(otypes[index]) ~= "string" then
        error("numlua.vectorize: otypes entries must be dtype strings", 2)
      end
    end
  elseif otypes ~= nil and type(otypes) ~= "string" then
    error("numlua.vectorize: otypes must be a dtype string, table, or nil", 2)
  end
  if excluded ~= nil and type(excluded) ~= "table" then
    error("numlua.vectorize: excluded must be a table or nil", 2)
  end
  return function(...)
    local count = select("#", ...)
    if count == 0 then
      error("numlua.vectorize wrapper expects at least one argument", 2)
    end
    local arguments = { ... }
    local results = vectorize_core(func, arguments, otypes, nout, excluded)
    if nout == 1 then return results[1] end
    return unpack(results, 1, nout)
  end
end

function numlua.frompyfunc(func, nin, nout)
  if type(func) ~= "function" then
    error("numlua.frompyfunc expects a function", 2)
  end
  if type(nin) ~= "number" or nin % 1 ~= 0 or nin < 1 then
    error("numlua.frompyfunc: nin must be a positive integer", 2)
  end
  if type(nout) ~= "number" or nout % 1 ~= 0 or nout < 1 then
    error("numlua.frompyfunc: nout must be a positive integer", 2)
  end
  return function(...)
    if select("#", ...) ~= nin then
      error(string.format("numlua.frompyfunc wrapper expects %d arguments",
        nin), 2)
    end
    local arguments = { ... }
    local results = vectorize_core(func, arguments, nil, nout, nil)
    if nout == 1 then return results[1] end
    return unpack(results, 1, nout)
  end
end

function numlua.fromfunction(func, shape, dtype)
  if type(func) ~= "function" then
    error("numlua.fromfunction expects a function", 2)
  end
  if type(shape) == "number" then shape = { shape } end
  if type(shape) ~= "table" or #shape == 0 then
    error("numlua.fromfunction: shape must be a positive integer or table", 2)
  end
  local dimensions = {}
  for index = 1, #shape do
    local value = shape[index]
    if type(value) ~= "number" or value % 1 ~= 0 or value < 0 then
      error("numlua.fromfunction: shape entries must be non-negative " ..
        "integers", 2)
    end
    dimensions[index] = value
  end
  local grid = numlua.indices(dimensions)
  local coordinates = {}
  for index = 1, #dimensions do
    coordinates[index] = grid:select(1, index):sub(1)
  end
  local value = func(coordinates)
  if type(value) == "table" then value = numlua.array(value) end
  if torch.is_tensor(value) then
    value = numlua.broadcast_to(value, dimensions)
  else
    if type(value) ~= "number" and type(value) ~= "boolean" then
      error("numlua.fromfunction: function must return a number, table, " ..
        "or tensor", 2)
    end
    value = torch.full(dimensions, value, { dtype = dtype or "float32" })
  end
  if dtype ~= nil then value = numlua.astype(value, dtype) end
  return value
end

function numlua.copy(t)
  t = shape_array_like(t, "copy")
  return t:clone()
end

function numlua.ascontiguousarray(t)
  t = shape_array_like(t, "ascontiguousarray")
  return t:contiguous()
end

function numlua.copyto(destination, source, where, casting)
  destination = shape_array_like(destination, "copyto")
  source = shape_array_like(source, "copyto")
  casting = casting or "unsafe"
  if not numlua.can_cast(source:dtype(), destination:dtype(), casting) then
    error("numlua.copyto: cannot cast from " .. source:dtype() .. " to " ..
      destination:dtype() .. " with casting '" .. casting .. "'", 2)
  end
  if where ~= nil then
    where = shape_array_like(where, "copyto")
    destination:copy_(numlua.where(where, source, destination))
  else
    destination:copy_(source)
  end
  return destination
end

function numlua.putmask(t, mask, values)
  t = shape_array_like(t, "putmask")
  mask = shape_array_like(mask, "putmask")
  local replacement = numlua.where(mask, values, t)
  t:copy_(replacement)
  return t
end

function numlua.place(t, mask, values)
  t = shape_array_like(t, "place")
  mask = shape_array_like(mask, "place")
  local flat_mask = mask:reshape(-1)
  if flat_mask:numel() > t:numel() then
    error(string.format(
      "numlua.place: mask has %d elements but the input has only %d",
      flat_mask:numel(), t:numel()), 2)
  end
  local positions = numlua.flatnonzero(flat_mask)
  return numlua.put(t, positions, values)
end

function numlua.fill_diagonal(t, value, wrap)
  t = shape_array_like(t, "fill_diagonal")
  if t:dim() < 2 then
    error("numlua.fill_diagonal expects at least a 2-D tensor", 2)
  end
  if type(value) ~= "number" and type(value) ~= "boolean" then
    error("numlua.fill_diagonal: value must be a number or boolean", 2)
  end
  if wrap ~= nil and type(wrap) ~= "boolean" then
    error("numlua.fill_diagonal: wrap must be a boolean or nil", 2)
  end
  local ndim = t:dim()
  local rows, columns = t:size(ndim - 1), t:size(ndim)
  if rows == 0 or columns == 0 then return t end
  local function fill(prefix)
    if #prefix == ndim - 2 then
      if wrap then
        for row = 1, rows do
          local point = { unpack(prefix) }
          point[#point + 1] = row
          point[#point + 1] = (row - 1) % columns + 1
          point[#point + 1] = value
          t:set(unpack(point, 1, #point))
        end
      else
        for index = 1, math.min(rows, columns) do
          local point = { unpack(prefix) }
          point[#point + 1] = index
          point[#point + 1] = index
          point[#point + 1] = value
          t:set(unpack(point, 1, #point))
        end
      end
      return
    end
    local dim = #prefix + 1
    for index = 1, t:size(dim) do
      prefix[dim] = index
      fill(prefix)
    end
    prefix[dim] = nil
  end
  fill({})
  return t
end

local BITWISE_BITS = { int8 = 8, uint8 = 8, int16 = 16, int32 = 32 }

local function bitwise_table_value(value, name)
  if torch.is_tensor(value) or type(value) ~= "table" then return value end
  local ok, converted = pcall(torch.tensor, value)
  if not ok then
    error("numlua." .. name .. ": input is not numeric", 3)
  end
  if converted:dtype() == "bool" then return converted end
  if converted:is_floating_point() then
    if converted:numel() > 0 and
        not converted:eq(converted:trunc()):all():item() then
      error("numlua." .. name .. ": inputs must be integers", 3)
    end
    if converted:numel() > 0 then
      local lowest, highest = converted:min():item(), converted:max():item()
      if lowest < -2147483648 or highest > 2147483647 then
        error("numlua." .. name .. ": integer inputs must fit int32", 3)
      end
    end
    return converted:to("int32")
  end
  if BITWISE_BITS[converted:dtype()] == nil then
    if converted:numel() > 0 then
      local lowest, highest = converted:min():item(), converted:max():item()
      if lowest < -2147483648 or highest > 2147483647 then
        error("numlua." .. name .. ": integer inputs must fit int32", 3)
      end
    end
    return converted:to("int32")
  end
  return converted
end

local function bitwise_dtype(left, right, name)
  left = bitwise_table_value(left, name)
  right = bitwise_table_value(right, name)
  local dtype
  if torch.is_tensor(left) and torch.is_tensor(right) then
    dtype = numlua.result_type(left, right)
  elseif torch.is_tensor(left) then
    dtype = left:dtype()
  elseif torch.is_tensor(right) then
    dtype = right:dtype()
  else
    dtype = numlua.result_type(left, right)
  end
  if dtype ~= "bool" and not BITWISE_BITS[dtype] then
    error("numlua." .. name .. ": dtype '" .. tostring(dtype) ..
      "' is not supported (use bool/int8/uint8/int16/int32)", 3)
  end
  return dtype
end

local function bitwise_operand(value, dtype)
  if torch.is_tensor(value) then return numlua.astype(value, dtype) end
  return torch.tensor(value, { dtype = dtype })
end

local function wrap_integer(value, dtype)
  if dtype == "uint8" then return value % 256 end
  local bits = BITWISE_BITS[dtype]
  local modulus = 2 ^ bits
  local result = value % modulus
  if result >= modulus / 2 then result = result - modulus end
  return result
end

local function boolean_value(value)
  return value == true or value == 1 or value == 1.0
end

local function bitwise_binary(left, right, name, operation)
  local dtype = bitwise_dtype(left, right, name)
  local a = bitwise_operand(left, dtype)
  local b = bitwise_operand(right, dtype)
  a, b = numlua.broadcast_arrays(a, b)
  local av, bv = a:reshape(-1):totable(), b:reshape(-1):totable()
  local result = {}
  if dtype == "bool" then
    for index = 1, #av do
      local x, y = boolean_value(av[index]), boolean_value(bv[index])
      if operation == "and" then result[index] = x and y
      elseif operation == "or" then result[index] = x or y
      else result[index] = x ~= y end
    end
  else
    for index = 1, #av do
      local x, y = av[index], bv[index]
      local value
      if operation == "and" then value = bit.band(x, y)
      elseif operation == "or" then value = bit.bor(x, y)
      else value = bit.bxor(x, y) end
      result[index] = wrap_integer(value, dtype)
    end
  end
  return torch.tensor(result, { dtype = dtype }):reshape(a:sizes())
end

function numlua.bitwise_and(left, right)
  return bitwise_binary(left, right, "bitwise_and", "and")
end

function numlua.bitwise_or(left, right)
  return bitwise_binary(left, right, "bitwise_or", "or")
end

function numlua.bitwise_xor(left, right)
  return bitwise_binary(left, right, "bitwise_xor", "xor")
end

function numlua.invert(t)
  local dtype = bitwise_dtype(t, t, "invert")
  local value = bitwise_operand(t, dtype)
  local values = value:reshape(-1):totable()
  local result = {}
  if dtype == "bool" then
    for index = 1, #values do result[index] = not boolean_value(values[index]) end
  else
    for index = 1, #values do
      result[index] = wrap_integer(bit.bnot(values[index]), dtype)
    end
  end
  return torch.tensor(result, { dtype = dtype }):reshape(value:sizes())
end

numlua.bitwise_not = numlua.invert
numlua.bitwise_invert = numlua.invert

local function bitwise_shift(left, right, name, direction)
  local dtype = bitwise_dtype(left, right, name)
  if dtype == "bool" then
    error("numlua." .. name .. ": shifts require integer input", 2)
  end
  local a = bitwise_operand(left, dtype)
  local b = bitwise_operand(right, dtype)
  a, b = numlua.broadcast_arrays(a, b)
  local av, bv = a:reshape(-1):totable(), b:reshape(-1):totable()
  local result, width = {}, BITWISE_BITS[dtype]
  for index = 1, #av do
    local count = bv[index]
    if count < 0 then
      error("numlua." .. name .. ": shift counts must be non-negative", 2)
    end
    local value
    if direction == "left" then
      value = count >= width and 0 or bit.lshift(av[index], count)
    else
      if count >= width then
        value = dtype ~= "uint8" and av[index] < 0 and -1 or 0
      elseif dtype == "uint8" then
        value = bit.rshift(av[index], count)
      else
        value = bit.arshift(av[index], count)
      end
    end
    result[index] = wrap_integer(value, dtype)
  end
  return torch.tensor(result, { dtype = dtype }):reshape(a:sizes())
end

function numlua.left_shift(left, right)
  return bitwise_shift(left, right, "left_shift", "left")
end

function numlua.right_shift(left, right)
  return bitwise_shift(left, right, "right_shift", "right")
end

numlua.bitwise_left_shift = numlua.left_shift
numlua.bitwise_right_shift = numlua.right_shift

function numlua.bitwise_count(t)
  local dtype = bitwise_dtype(t, t, "bitwise_count")
  local operand = bitwise_operand(t, dtype)
  local values = operand:reshape(-1):totable()
  local bits = BITWISE_BITS[dtype]
  local result = {}
  for index = 1, #values do
    local value = values[index]
    if dtype == "bool" then
      result[index] = boolean_value(value) and 1 or 0
    else
      local unsigned = value % (2 ^ bits)
      local count = 0
      while unsigned > 0 do
        count = count + unsigned % 2
        unsigned = math.floor(unsigned / 2)
      end
      result[index] = count
    end
  end
  return torch.tensor(result, { dtype = "uint8" }):reshape(operand:sizes())
end

local function float_result_dtype(left, right)
  local dtype
  if right == nil then
    dtype = torch.is_tensor(left) and left:dtype() or "float32"
  elseif torch.is_tensor(left) and torch.is_tensor(right) then
    dtype = numlua.result_type(left, right)
  elseif torch.is_tensor(left) then
    dtype = left:dtype()
  elseif torch.is_tensor(right) then
    dtype = right:dtype()
  else
    dtype = "float32"
  end
  if dtype ~= "float16" and dtype ~= "float32" and dtype ~= "float64" then
    dtype = "float32"
  end
  return dtype
end

local function float_operand(value, dtype)
  if torch.is_tensor(value) then return numlua.astype(value, dtype) end
  return torch.tensor(value, { dtype = dtype })
end

local function unary_float(value, name, callback)
  local dtype = float_result_dtype(value)
  local operand = float_operand(value, dtype)
  local values = operand:reshape(-1):totable()
  local result = {}
  for index = 1, #values do result[index] = callback(values[index]) end
  return torch.tensor(result, { dtype = dtype }):reshape(operand:sizes())
end

local function unary_float_pair(value, name, callback, second_dtype)
  local dtype = float_result_dtype(value)
  local operand = float_operand(value, dtype)
  local values = operand:reshape(-1):totable()
  local first, second = {}, {}
  for index = 1, #values do
    local a, b = callback(values[index])
    first[index], second[index] = a, b
  end
  local shape = operand:sizes()
  return torch.tensor(first, { dtype = dtype }):reshape(shape),
    torch.tensor(second, { dtype = second_dtype or dtype }):reshape(shape)
end

local function binary_float(left, right, name, callback)
  local dtype = float_result_dtype(left, right)
  local a = float_operand(left, dtype)
  local b = float_operand(right, dtype)
  a, b = numlua.broadcast_arrays(a, b)
  local av, bv = a:reshape(-1):totable(), b:reshape(-1):totable()
  local result = {}
  for index = 1, #av do result[index] = callback(av[index], bv[index]) end
  return torch.tensor(result, { dtype = dtype }):reshape(a:sizes())
end

local function expm1_value(value)
  if value ~= value then return value end
  if value == math.huge then return math.huge end
  if value == -math.huge then return -1 end
  if math.abs(value) < 1e-5 then
    return value + value * value / 2 + value * value * value / 6
  end
  return math.exp(value) - 1
end

function numlua.expm1(value)
  if numlua._complex_math.is_complex(value) then
    local z = value
    return numlua.subtract(numlua.exp(z), numlua._complex_math.one(z))
  end
  return unary_float(value, "expm1", expm1_value)
end

local function logaddexp_value(left, right, base)
  if left == -math.huge and right == -math.huge then return -math.huge end
  if left == math.huge or right == math.huge then return math.huge end
  if left == -math.huge then return right end
  if right == -math.huge then return left end
  local maximum = math.max(left, right)
  local delta = math.abs(left - right)
  local logarithm
  if base == 2 then
    logarithm = math.log(1 + 2 ^ (-delta)) / math.log(2)
  else
    logarithm = math.log(1 + math.exp(-delta))
  end
  return maximum + logarithm
end

function numlua.logaddexp(left, right)
  if numlua._complex_math.is_complex(left) or
      numlua._complex_math.is_complex(right) then
    error("numlua.logaddexp: complex inputs are not supported", 2)
  end
  return binary_float(left, right, "logaddexp", function(a, b)
    return logaddexp_value(a, b, nil)
  end)
end

function numlua.logaddexp2(left, right)
  if numlua._complex_math.is_complex(left) or
      numlua._complex_math.is_complex(right) then
    error("numlua.logaddexp2: complex inputs are not supported", 2)
  end
  return binary_float(left, right, "logaddexp2", function(a, b)
    return logaddexp_value(a, b, 2)
  end)
end

-- fmod follows C fmod / np.fmod: the remainder has the sign of the dividend.
function numlua.fmod(left, right)
  if numlua._complex_math.is_complex(left) or
      numlua._complex_math.is_complex(right) then
    error("numlua.fmod: complex inputs are not supported", 2)
  end
  return binary_float(left, right, "fmod", function(a, b)
    return math.fmod(a, b)
  end)
end

-- fmax/fmin ignore NaNs where the other operand is numeric, unlike maximum
-- and minimum which propagate NaNs.
function numlua.fmax(left, right)
  local a = shape_array_like(left, "fmax")
  local b = shape_array_like(right, "fmax")
  local result = numlua.maximum(a, b)
  result = numlua.where(a:ne(a), b, result)
  return numlua.where(b:ne(b), a, result)
end

function numlua.fmin(left, right)
  local a = shape_array_like(left, "fmin")
  local b = shape_array_like(right, "fmin")
  local result = numlua.minimum(a, b)
  result = numlua.where(a:ne(a), b, result)
  return numlua.where(b:ne(b), a, result)
end

function numlua.float_power(left, right)
  local a = shape_array_like(left, "float_power"):to("float64")
  local b = shape_array_like(right, "float_power"):to("float64")
  return numlua.power(a, b)
end

-- The facade has real dtypes only, so real/conj are identity conversions and
-- imag is a same-dtype zero tensor, matching NumPy's real-input semantics.
function numlua.real(t)
  t = shape_array_like(t, "real")
  if t.is_complex and t:is_complex() then return t:real() end
  return t
end

function numlua.imag(t)
  t = shape_array_like(t, "imag")
  if t.is_complex and t:is_complex() then return t:imag() end
  return torch.zeros(t:sizes(), { dtype = t:dtype() })
end

function numlua.conj(t)
  t = shape_array_like(t, "conj")
  if t.is_complex and t:is_complex() then return t:conj() end
  return t
end

function numlua.fix(t)
  return numlua.trunc(t)
end

local function cbrt_value(value)
  if value ~= value or value == math.huge or value == -math.huge then
    return value
  end
  if value < 0 then return -((-value) ^ (1 / 3)) end
  return value ^ (1 / 3)
end

function numlua.cbrt(value)
  if numlua._complex_math.is_complex(value) then
    local z = value
    return numlua.exp(numlua.divide(numlua.log(z),
      numlua._complex_math.scalar(z, 3, 0)))
  end
  return unary_float(value, "cbrt", cbrt_value)
end

local function copysign_value(magnitude, sign)
  local absolute = math.abs(magnitude)
  local negative = sign < 0 or (sign == 0 and 1 / sign == -math.huge)
  return negative and -absolute or absolute
end

function numlua.copysign(left, right)
  if numlua._complex_math.is_complex(left) or
      numlua._complex_math.is_complex(right) then
    error("numlua.copysign: complex inputs are not supported", 2)
  end
  return binary_float(left, right, "copysign", copysign_value)
end

function numlua.ldexp(left, right)
  if numlua._complex_math.is_complex(left) or
      numlua._complex_math.is_complex(right) then
    error("numlua.ldexp: complex inputs are not supported", 2)
  end
  return binary_float(left, right, "ldexp", function(value, exponent)
    if exponent % 1 ~= 0 then
      error("numlua.ldexp: exponents must be integers", 2)
    end
    return value * 2 ^ exponent
  end)
end

numlua._complex_math = {}

function numlua._complex_math.is_complex(value)
  return torch.is_tensor(value) and value.is_complex and value:is_complex()
end

function numlua._complex_math.scalar(value, real, imag)
  local real_dtype = value:dtype() == "complex64" and "float32" or "float64"
  return torch.complex(
    torch.tensor(real, { dtype = real_dtype }),
    torch.tensor(imag, { dtype = real_dtype }))
end

function numlua._complex_math.one(value)
  return numlua._complex_math.scalar(value, 1, 0)
end

function numlua._complex_math.i(value)
  return numlua._complex_math.scalar(value, 0, 1)
end

function numlua.tan(value)
  if numlua._complex_math.is_complex(value) then
    return numlua.divide(numlua.sin(value), numlua.cos(value))
  end
  return unary_float(value, "tan", math.tan)
end

function numlua.asin(value)
  if numlua._complex_math.is_complex(value) then
    local z = value
    local i = numlua._complex_math.i(z)
    local one = numlua._complex_math.one(z)
    local root = numlua.sqrt(
      numlua.subtract(one, numlua.multiply(z, z)))
    local log_value = numlua.log(
      numlua.add(numlua.multiply(z, i), root))
    return numlua.multiply(log_value, numlua._complex_math.scalar(z, 0, -1))
  end
  return unary_float(value, "asin", math.asin)
end

numlua.arcsin = numlua.asin

function numlua.acos(value)
  if numlua._complex_math.is_complex(value) then
    local z = value
    local i = numlua._complex_math.i(z)
    local one = numlua._complex_math.one(z)
    local root = numlua.sqrt(
      numlua.subtract(one, numlua.multiply(z, z)))
    local log_value = numlua.log(
      numlua.add(z, numlua.multiply(i, root)))
    return numlua.multiply(log_value, numlua._complex_math.scalar(z, 0, -1))
  end
  return unary_float(value, "acos", math.acos)
end

numlua.arccos = numlua.acos

function numlua.atan(value)
  if numlua._complex_math.is_complex(value) then
    local z = value
    local i = numlua._complex_math.i(z)
    local one = numlua._complex_math.one(z)
    local iz = numlua.multiply(i, z)
    local ratio = numlua.divide(
      numlua.add(one, iz), numlua.subtract(one, iz))
    local log_value = numlua.log(ratio)
    return numlua.multiply(log_value, numlua._complex_math.scalar(z, 0, -0.5))
  end
  return unary_float(value, "atan", math.atan)
end

numlua.arctan = numlua.atan

function numlua.atan2(y, x)
  return binary_float(y, x, "atan2", math.atan2)
end

numlua.arctan2 = numlua.atan2

function numlua.sinh(value)
  if numlua._complex_math.is_complex(value) then
    local positive = numlua.exp(value)
    local negative = numlua.exp(value:neg())
    return numlua.subtract(positive, negative):div(2)
  end
  return unary_float(value, "sinh", function(argument)
    return (math.exp(argument) - math.exp(-argument)) / 2
  end)
end

function numlua.cosh(value)
  if numlua._complex_math.is_complex(value) then
    local positive = numlua.exp(value)
    local negative = numlua.exp(value:neg())
    return numlua.add(positive, negative):div(2)
  end
  return unary_float(value, "cosh", function(argument)
    return (math.exp(argument) + math.exp(-argument)) / 2
  end)
end

function numlua.exp2(value)
  if numlua._complex_math.is_complex(value) then
    local z = value
    return numlua.exp(z:mul(math.log(2)))
  end
  return unary_float(value, "exp2", function(argument)
    return 2 ^ argument
  end)
end

function numlua.log2(value)
  if numlua._complex_math.is_complex(value) then
    return numlua.divide(numlua.log(value),
      numlua._complex_math.scalar(value, math.log(2), 0))
  end
  return unary_float(value, "log2", function(argument)
    return math.log(argument) / math.log(2)
  end)
end

function numlua.log10(value)
  if numlua._complex_math.is_complex(value) then
    return numlua.divide(numlua.log(value),
      numlua._complex_math.scalar(value, math.log(10), 0))
  end
  return unary_float(value, "log10", function(argument)
    return math.log(argument) / math.log(10)
  end)
end

function numlua.asinh(value)
  if numlua._complex_math.is_complex(value) then
    local z = value
    local one = numlua._complex_math.one(z)
    return numlua.log(numlua.add(z,
      numlua.sqrt(numlua.add(numlua.multiply(z, z), one))))
  end
  return unary_float(value, "asinh", function(argument)
    local absolute = math.abs(argument)
    local result = math.log(absolute + math.sqrt(absolute * absolute + 1))
    return argument < 0 and -result or result
  end)
end

function numlua.acosh(value)
  if numlua._complex_math.is_complex(value) then
    local z = value
    local one = numlua._complex_math.one(z)
    local root = numlua.multiply(
      numlua.sqrt(numlua.subtract(z, one)),
      numlua.sqrt(numlua.add(z, one)))
    return numlua.log(numlua.add(z, root))
  end
  return unary_float(value, "acosh", function(argument)
    return math.log(argument + math.sqrt(argument * argument - 1))
  end)
end

function numlua.atanh(value)
  if numlua._complex_math.is_complex(value) then
    local z = value
    local one = numlua._complex_math.one(z)
    local difference = numlua.subtract(
      numlua.log(numlua.add(one, z)),
      numlua.log(numlua.subtract(one, z)))
    return difference:mul(0.5)
  end
  return unary_float(value, "atanh", function(argument)
    return math.log((1 + argument) / (1 - argument)) / 2
  end)
end

function numlua.modf(value)
  if numlua._complex_math.is_complex(value) then
    error("numlua.modf: complex inputs are not supported", 2)
  end
  return unary_float_pair(value, "modf", function(argument)
    local integral, fractional = math.modf(argument)
    return fractional, integral
  end)
end

function numlua.frexp(value)
  if numlua._complex_math.is_complex(value) then
    error("numlua.frexp: complex inputs are not supported", 2)
  end
  return unary_float_pair(value, "frexp", function(argument)
    return math.frexp(argument)
  end, "int32")
end

local function numeric_result_dtype(left, right)
  local dtype
  if torch.is_tensor(left) and torch.is_tensor(right) then
    dtype = numlua.result_type(left, right)
  elseif torch.is_tensor(left) then
    dtype = left:dtype()
  elseif torch.is_tensor(right) then
    dtype = right:dtype()
  else
    dtype = "float32"
  end
  return dtype
end

local function numeric_operand(value, dtype)
  if torch.is_tensor(value) then return numlua.astype(value, dtype) end
  return torch.tensor(value, { dtype = dtype })
end

local function binary_numeric(left, right, name, callback)
  local dtype = numeric_result_dtype(left, right)
  local a = numeric_operand(left, dtype)
  local b = numeric_operand(right, dtype)
  a, b = numlua.broadcast_arrays(a, b)
  local av, bv = a:reshape(-1):totable(), b:reshape(-1):totable()
  local result = {}
  for index = 1, #av do result[index] = callback(av[index], bv[index]) end
  return torch.tensor(result, { dtype = dtype }):reshape(a:sizes())
end

local function fmin_value(left, right)
  if left ~= left then return right end
  if right ~= right then return left end
  if type(left) == "boolean" then return left and right end
  return math.min(left, right)
end

local function fmax_value(left, right)
  if left ~= left then return right end
  if right ~= right then return left end
  if type(left) == "boolean" then return left or right end
  return math.max(left, right)
end

function numlua.fmin(left, right)
  if numlua._complex_math.is_complex(left) or
      numlua._complex_math.is_complex(right) then
    error("numlua.fmin: complex inputs are not supported", 2)
  end
  return binary_numeric(left, right, "fmin", fmin_value)
end

function numlua.fmax(left, right)
  if numlua._complex_math.is_complex(left) or
      numlua._complex_math.is_complex(right) then
    error("numlua.fmax: complex inputs are not supported", 2)
  end
  return binary_numeric(left, right, "fmax", fmax_value)
end

function numlua.signbit(value)
  local operand = torch.is_tensor(value) and value or torch.tensor(value)
  if numlua._complex_math.is_complex(operand) then
    error("numlua.signbit: complex inputs are not supported", 2)
  end
  local values = operand:reshape(-1):totable()
  local result = {}
  for index = 1, #values do
    local item = values[index]
    if type(item) == "boolean" then
      result[index] = false
    else
      result[index] = item < 0 or
        (item == 0 and 1 / item == -math.huge)
    end
  end
  return torch.tensor(result, { dtype = "bool" }):reshape(operand:sizes())
end

-- around/rint follow np.around/np.rint with a decimal count; ATen's round
-- kernel provides the nearest-even tie behavior.
function numlua.around(t, decimals)
  t = shape_array_like(t, "around")
  decimals = decimals == nil and 0 or decimals
  if type(decimals) ~= "number" or decimals ~= decimals or
      decimals == math.huge or decimals == -math.huge or
      decimals % 1 ~= 0 then
    error("numlua.around: decimals must be a finite integer or nil", 2)
  end
  if t.is_complex and t:is_complex() then
    local function round_part(part)
      if decimals == 0 then return part:round() end
      local scale = 10 ^ math.abs(decimals)
      if decimals > 0 then return part:mul(scale):round():div(scale) end
      return part:div(scale):round():mul(scale)
    end
    return torch.complex(round_part(t:real()), round_part(t:imag()))
  end
  if decimals == 0 then return t:round() end
  local scale = 10 ^ math.abs(decimals)
  if decimals > 0 then return t:mul(scale):round():div(scale) end
  return t:div(scale):round():mul(scale)
end

function numlua.rint(t)
  return numlua.around(t, 0)
end

local function realness(value, name, answer)
  if torch.is_tensor(value) then
    if value.is_complex and value:is_complex() then
      if name == "isreal" then return value:imag():eq(0) end
      return value:imag():ne(0)
    end
    return torch.full(value:sizes(), answer and 1 or 0,
      { dtype = "bool" })
  end
  if type(value) == "number" or type(value) == "boolean" then
    return answer
  end
  if type(value) == "table" then
    local ok, converted = pcall(torch.tensor, value)
    if not ok then
      error("numlua." .. name .. ": input is not numeric", 2)
    end
    return torch.full(converted:sizes(), answer and 1 or 0,
      { dtype = "bool" })
  end
  error("numlua." .. name .. " expects a tensor, table, or number", 2)
end

function numlua.isreal(value)
  return realness(value, "isreal", true)
end

function numlua.iscomplex(value)
  return realness(value, "iscomplex", false)
end

-- angle returns the phase of real-only inputs: 0 for non-negative values and
-- pi for negative values, with NaN preserved.
function numlua.angle(value)
  local t = shape_array_like(value, "angle")
  if t.is_complex and t:is_complex() then
    return t:imag():atan2(t:real())
  end
  if not t:is_floating_point() then t = t:to("float64") end
  local result = t:lt(0):to(t:dtype()):mul(math.pi)
  local nan = t:ne(t)
  return torch.where(nan, torch.full(t:sizes(), 0 / 0, { dtype = t:dtype() }),
    result)
end

function numlua.divmod(left, right)
  if numlua._complex_math.is_complex(left) or
      numlua._complex_math.is_complex(right) then
    error("numlua.divmod: complex inputs are not supported", 2)
  end
  local dtype = numeric_result_dtype(left, right)
  if dtype == "bool" then
    error("numlua.divmod: boolean operands are not supported", 2)
  end
  local integer = numlua.issubdtype(dtype, "integer")
  local a = numeric_operand(left, dtype)
  local b = numeric_operand(right, dtype)
  a, b = numlua.broadcast_arrays(a, b)
  local av, bv = a:reshape(-1):totable(), b:reshape(-1):totable()
  local quotient, remainder = {}, {}
  for index = 1, #av do
    local x, y = av[index], bv[index]
    if y == 0 and integer then
      error("numlua.divmod: integer division by zero", 2)
    end
    local q = math.floor(x / y)
    local r = x - q * y
    if integer and dtype ~= "int64" then
      q, r = wrap_integer(q, dtype), wrap_integer(r, dtype)
    end
    quotient[index], remainder[index] = q, r
  end
  return torch.tensor(quotient, { dtype = dtype }):reshape(a:sizes()),
    torch.tensor(remainder, { dtype = dtype }):reshape(a:sizes())
end

local GCD_DTYPES = {
  int8 = true, uint8 = true, int16 = true, int32 = true, int64 = true,
}

local function gcd_operand(value, name)
  if torch.is_tensor(value) then
    if not GCD_DTYPES[value:dtype()] then
      error("numlua." .. name .. ": only integer dtypes are supported", 2)
    end
    return value
  end
  if type(value) == "number" then
    if value ~= value or value % 1 ~= 0 or value == math.huge or
        value == -math.huge then
      error("numlua." .. name .. ": operands must be integers", 2)
    end
    if value >= -2147483648 and value <= 2147483647 then
      return torch.tensor(value, { dtype = "int32" })
    end
    return torch.tensor(value, { dtype = "int64" })
  end
  if type(value) == "table" then
    local converted = bitwise_table_value(value, name)
    if converted:dtype() == "bool" then
      error("numlua." .. name .. ": only integer dtypes are supported", 2)
    end
    return converted
  end
  error("numlua." .. name .. ": operands must be tensors, tables, or integers",
    2)
end

local function gcd_lcm(left, right, name, lcm)
  local a = gcd_operand(left, name)
  local b = gcd_operand(right, name)
  local dtype = numlua.result_type(a, b)
  if not GCD_DTYPES[dtype] then
    error("numlua." .. name .. ": only integer dtypes are supported", 2)
  end
  a, b = a:to(dtype), b:to(dtype)
  a, b = numlua.broadcast_arrays(a, b)
  local shape = a:sizes()
  local flat_a = a:reshape({ a:numel() })
  local flat_b = b:reshape({ b:numel() })
  local result
  if lcm then result = torch.lcm(flat_a, flat_b)
  else result = torch.gcd(flat_a, flat_b) end
  return result:reshape(shape)
end

function numlua.gcd(left, right)
  return gcd_lcm(left, right, "gcd", false)
end

function numlua.lcm(left, right)
  return gcd_lcm(left, right, "lcm", true)
end

local function vector_1d(value, name)
  local result = torch.is_tensor(value) and value or numlua.array(value)
  if result:dim() ~= 1 then
    error("numlua." .. name .. " expects 1-D operands", 2)
  end
  if result:numel() == 0 then
    error("numlua." .. name .. " expects non-empty operands", 2)
  end
  return result
end

local function convolution(left, right, name, reverse)
  local a = vector_1d(left, name)
  local b = vector_1d(right, name)
  local dtype = numlua.result_type(a, b)
  if dtype == "bool" then
    error("numlua." .. name .. ": boolean operands are not supported", 2)
  end
  a, b = numlua.astype(a, dtype), numlua.astype(b, dtype)
  local complex = a.is_complex and a:is_complex()
  local av, bv = a:totable(), b:totable()
  local n, m = #av, #bv
  if complex then
    local ar, ai = a:real():totable(), a:imag():totable()
    local br, bi = b:real():totable(), b:imag():totable()
    local full_real, full_imag = {}, {}
    for index = 1, n + m - 1 do
      full_real[index] = 0
      full_imag[index] = 0
    end
    for i = 1, n do
      for j = 1, m do
        local position = reverse and (m - j + 1) or j
        local b_imag = reverse and -bi[position] or bi[position]
        local real_part = ar[i] * br[position] - ai[i] * b_imag
        local imag_part = ar[i] * b_imag + ai[i] * br[position]
        full_real[i + j - 1] = full_real[i + j - 1] + real_part
        full_imag[i + j - 1] = full_imag[i + j - 1] + imag_part
      end
    end
    return full_real, n, m, full_imag, dtype
  end
  local full = {}
  for index = 1, n + m - 1 do full[index] = 0 end
  for i = 1, n do
    for j = 1, m do
      local value = reverse and bv[m - j + 1] or bv[j]
      full[i + j - 1] = full[i + j - 1] + av[i] * value
    end
  end
  return full, n, m
end

local function convolution_mode(left, right, mode, name, reverse)
  if mode == nil then mode = "full" end
  if mode ~= "full" and mode ~= "same" and mode ~= "valid" then
    error("numlua." .. name .. ": mode must be 'full', 'same', or 'valid'", 2)
  end
  local full, n, m, full_imag, complex_dtype =
    convolution(left, right, name, reverse)
  local start, length
  if mode == "full" then
    start, length = 1, n + m - 1
  elseif mode == "same" then
    start, length = math.floor((math.min(n, m) - 1) / 2) + 1,
      math.max(n, m)
  else
    start, length = math.min(n, m), math.abs(n - m) + 1
  end
  local result, result_imag = {}, {}
  for index = 1, length do
    result[index] = full[start + index - 1]
    if full_imag ~= nil then result_imag[index] = full_imag[start + index - 1] end
  end
  local dtype = numlua.result_type(vector_1d(left, name), vector_1d(right, name))
  if full_imag ~= nil then
    local real_dtype = complex_dtype == "complex64" and "float32" or "float64"
    return torch.complex(
      torch.tensor(result, { dtype = real_dtype }),
      torch.tensor(result_imag, { dtype = real_dtype }))
  end
  return torch.tensor(result, { dtype = dtype })
end

function numlua.convolve(left, right, mode)
  return convolution_mode(left, right, mode, "convolve", false)
end

function numlua.correlate(left, right, mode)
  return convolution_mode(left, right, mode, "correlate", true)
end

function numlua.i0(value)
  if numlua._complex_math.is_complex(value) then
    error("numlua.i0: complex inputs are not supported", 2)
  end
  return unary_float(value, "i0", function(argument)
    local term, sum = 1, 1
    local scaled = argument * argument / 4
    for index = 1, 256 do
      term = term * scaled / (index * index)
      sum = sum + term
      if math.abs(term) <= math.abs(sum) * 1e-16 then break end
    end
    return sum
  end)
end

local function window_length(value, name)
  if type(value) ~= "number" or value ~= value or value % 1 ~= 0 or
      value < 0 or value == math.huge or value == -math.huge then
    error("numlua." .. name .. ": M must be a non-negative integer", 2)
  end
  return value
end

local function bessel_i0(argument)
  local term, sum = 1, 1
  local scaled = argument * argument / 4
  for index = 1, 256 do
    term = term * scaled / (index * index)
    sum = sum + term
    if math.abs(term) <= math.abs(sum) * 1e-16 then break end
  end
  return sum
end

function numlua.kaiser(M, beta)
  M = window_length(M, "kaiser")
  if type(beta) ~= "number" or beta ~= beta or beta == math.huge or
      beta == -math.huge then
    error("numlua.kaiser: beta must be a finite number", 2)
  end
  if M == 0 then return torch.tensor({}, { dtype = "float64" }) end
  if M == 1 then return torch.tensor({ 1 }, { dtype = "float64" }) end
  local alpha = (M - 1) / 2
  local denominator = bessel_i0(beta)
  local values = {}
  for index = 1, M do
    local n = index - 1
    local ratio = (n - alpha) / alpha
    local argument = beta * math.sqrt(math.max(0, 1 - ratio * ratio))
    values[index] = bessel_i0(argument) / denominator
  end
  return torch.tensor(values, { dtype = "float64" })
end

function numlua.hanning(M)
  M = window_length(M, "hanning")
  if M == 0 then return torch.tensor({}, { dtype = "float64" }) end
  if M == 1 then return torch.tensor({ 1 }, { dtype = "float64" }) end
  local values = {}
  for index = 1, M do
    local n = index - 1
    values[index] = 0.5 - 0.5 * math.cos(2 * math.pi * n / (M - 1))
  end
  return torch.tensor(values, { dtype = "float64" })
end

function numlua.hamming(M)
  M = window_length(M, "hamming")
  if M == 0 then return torch.tensor({}, { dtype = "float64" }) end
  if M == 1 then return torch.tensor({ 1 }, { dtype = "float64" }) end
  local values = {}
  for index = 1, M do
    local n = index - 1
    values[index] = 0.54 - 0.46 * math.cos(2 * math.pi * n / (M - 1))
  end
  return torch.tensor(values, { dtype = "float64" })
end

function numlua.blackman(M)
  M = window_length(M, "blackman")
  if M == 0 then return torch.tensor({}, { dtype = "float64" }) end
  if M == 1 then return torch.tensor({ 1 }, { dtype = "float64" }) end
  local values = {}
  for index = 1, M do
    local n = index - 1
    local angle = 2 * math.pi * n / (M - 1)
    values[index] = 0.42 - 0.5 * math.cos(angle) + 0.08 * math.cos(2 * angle)
  end
  return torch.tensor(values, { dtype = "float64" })
end

function numlua.bartlett(M)
  M = window_length(M, "bartlett")
  if M == 0 then return torch.tensor({}, { dtype = "float64" }) end
  if M == 1 then return torch.tensor({ 1 }, { dtype = "float64" }) end
  local half = (M - 1) / 2
  local values = {}
  for index = 1, M do
    local n = index - 1
    values[index] = 1 - math.abs((n - half) / half)
  end
  return torch.tensor(values, { dtype = "float64" })
end

function numlua.boxcar(M)
  M = window_length(M, "boxcar")
  local values = {}
  for index = 1, M do values[index] = 1 end
  return torch.tensor(values, { dtype = "float64" })
end

function numlua.triang(M)
  M = window_length(M, "triang")
  if M == 0 then return torch.tensor({}, { dtype = "float64" }) end
  if M == 1 then return torch.tensor({ 1 }, { dtype = "float64" }) end
  local values = {}
  for index = 1, M do
    local n = index
    if M % 2 == 0 then
      local w = (2 * n - 1) / M
      values[index] = 1 - math.abs(w - 1)
    else
      values[index] = 1 - math.abs((2 * n - 1 - M) / (M + 1))
    end
  end
  return torch.tensor(values, { dtype = "float64" })
end

function numlua.cosine(M)
  M = window_length(M, "cosine")
  if M == 0 then return torch.tensor({}, { dtype = "float64" }) end
  if M == 1 then return torch.tensor({ 1 }, { dtype = "float64" }) end
  local values = {}
  for index = 1, M do
    local n = index - 1
    values[index] = math.sin(math.pi * n / (M - 1))
  end
  return torch.tensor(values, { dtype = "float64" })
end

function numlua.blackmanharris(M)
  M = window_length(M, "blackmanharris")
  if M == 0 then return torch.tensor({}, { dtype = "float64" }) end
  if M == 1 then return torch.tensor({ 1 }, { dtype = "float64" }) end
  local a0, a1, a2, a3 = 0.35875, 0.48829, 0.14128, 0.01168
  local values = {}
  for index = 1, M do
    local n = index - 1
    local angle = 2 * math.pi * n / (M - 1)
    values[index] = a0 - a1 * math.cos(angle) + a2 * math.cos(2 * angle) -
      a3 * math.cos(3 * angle)
  end
  return torch.tensor(values, { dtype = "float64" })
end

function numlua.barthann(M)
  M = window_length(M, "barthann")
  if M == 0 then return torch.tensor({}, { dtype = "float64" }) end
  if M == 1 then return torch.tensor({ 1 }, { dtype = "float64" }) end
  local values = {}
  for index = 1, M do
    local x = (index - 1) / (M - 1)
    values[index] = 0.62 - 0.48 * math.abs(x - 0.5) -
      0.38 * math.cos(2 * math.pi * x)
  end
  return torch.tensor(values, { dtype = "float64" })
end

function numlua.parzen(M)
  M = window_length(M, "parzen")
  if M == 0 then return torch.tensor({}, { dtype = "float64" }) end
  if M == 1 then return torch.tensor({ 1 }, { dtype = "float64" }) end
  local values = {}
  local half = M / 2
  local center = (M - 1) / 2
  for index = 1, M do
    local offset = math.abs((index - 1) - center)
    local value
    if offset > M / 4 then
      value = 2 * (1 - offset / half) ^ 3
    else
      local ratio = offset / half
      value = 1 - 6 * ratio * ratio + 6 * ratio * ratio * ratio
    end
    values[index] = value
  end
  return torch.tensor(values, { dtype = "float64" })
end

local function cosine_sum_window(M, coefficients, name)
  M = window_length(M, name)
  if M == 0 then return torch.tensor({}, { dtype = "float64" }) end
  if M == 1 then return torch.tensor({ 1 }, { dtype = "float64" }) end
  local values = {}
  for index = 1, M do
    local n = index - 1
    local angle = 2 * math.pi * n / (M - 1)
    local value = 0
    for term = 1, #coefficients do
      local sign = ((term - 1) % 2 == 0) and 1 or -1
      value = value + sign * coefficients[term] *
        math.cos((term - 1) * angle)
    end
    values[index] = value
  end
  return torch.tensor(values, { dtype = "float64" })
end

function numlua.nuttall(M)
  return cosine_sum_window(M,
    { 0.355768, 0.487396, 0.144232, 0.012604 }, "nuttall")
end

function numlua.flattop(M)
  return cosine_sum_window(M,
    { 0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368 },
    "flattop")
end

function numlua.bohman(M)
  M = window_length(M, "bohman")
  if M == 0 then return torch.tensor({}, { dtype = "float64" }) end
  if M == 1 then return torch.tensor({ 1 }, { dtype = "float64" }) end
  local values = {}
  local half = (M - 1) / 2
  for index = 1, M do
    local x = math.abs((index - 1) - half) / half
    values[index] = (1 - x) * math.cos(math.pi * x) +
      math.sin(math.pi * x) / math.pi
  end
  return torch.tensor(values, { dtype = "float64" })
end

function numlua.exponential(M, center, tau)
  M = window_length(M, "exponential")
  tau = tau == nil and 1.0 or tau
  if type(tau) ~= "number" or tau ~= tau or tau <= 0 or
      tau == math.huge then
    error("numlua.exponential: tau must be a positive finite number", 2)
  end
  if M == 0 then return torch.tensor({}, { dtype = "float64" }) end
  if M == 1 then return torch.tensor({ 1 }, { dtype = "float64" }) end
  if center == nil then center = (M - 1) / 2 end
  if type(center) ~= "number" or center ~= center or
      center == math.huge or center == -math.huge then
    error("numlua.exponential: center must be a finite number or nil", 2)
  end
  local values = {}
  for index = 1, M do
    values[index] = math.exp(-math.abs((index - 1) - center) / tau)
  end
  return torch.tensor(values, { dtype = "float64" })
end

function numlua.gaussian(M, std)
  M = window_length(M, "gaussian")
  if type(std) ~= "number" or std ~= std or std <= 0 or std == math.huge then
    error("numlua.gaussian: std must be a positive finite number", 2)
  end
  if M == 0 then return torch.tensor({}, { dtype = "float64" }) end
  if M == 1 then return torch.tensor({ 1 }, { dtype = "float64" }) end
  local values = {}
  local center = (M - 1) / 2
  for index = 1, M do
    local offset = ((index - 1) - center) / std
    values[index] = math.exp(-0.5 * offset * offset)
  end
  return torch.tensor(values, { dtype = "float64" })
end

function numlua.general_gaussian(M, p, sig)
  M = window_length(M, "general_gaussian")
  if type(p) ~= "number" or p ~= p or p <= 0 or p == math.huge then
    error("numlua.general_gaussian: p must be positive and finite", 2)
  end
  if type(sig) ~= "number" or sig ~= sig or sig <= 0 or sig == math.huge then
    error("numlua.general_gaussian: sig must be positive and finite", 2)
  end
  if M == 0 then return torch.tensor({}, { dtype = "float64" }) end
  if M == 1 then return torch.tensor({ 1 }, { dtype = "float64" }) end
  local values = {}
  local center = (M - 1) / 2
  for index = 1, M do
    local offset = math.abs(((index - 1) - center) / sig)
    values[index] = math.exp(-0.5 * offset ^ (2 * p))
  end
  return torch.tensor(values, { dtype = "float64" })
end

function numlua.general_cosine(M, a, sym)
  M = window_length(M, "general_cosine")
  if type(a) ~= "table" or #a == 0 then
    error("numlua.general_cosine: a must be a non-empty coefficient table", 2)
  end
  if sym ~= nil and type(sym) ~= "boolean" then
    error("numlua.general_cosine: sym must be a boolean or nil", 2)
  end
  if sym == nil then sym = true end
  local coefficients = {}
  for index = 1, #a do
    local value = a[index]
    if type(value) ~= "number" then
      error("numlua.general_cosine: coefficients must be numeric", 2)
    end
    coefficients[index] = value
  end
  if M == 0 then return torch.tensor({}, { dtype = "float64" }) end
  if M == 1 then return torch.tensor({ 1 }, { dtype = "float64" }) end
  local denominator = sym and (M - 1) or M
  local values = {}
  for index = 1, M do
    local n = index - 1
    local value = 0
    for term = 1, #coefficients do
      value = value + coefficients[term] *
        math.cos(2 * math.pi * (term - 1) * n / denominator)
    end
    values[index] = value
  end
  return torch.tensor(values, { dtype = "float64" })
end

function numlua.general_hamming(M, alpha, sym)
  if type(alpha) ~= "number" then
    error("numlua.general_hamming: alpha must be a number", 2)
  end
  return numlua.general_cosine(M, { alpha, alpha - 1 }, sym)
end

local function cosh_value(x)
  return (math.exp(x) + math.exp(-x)) / 2
end

local function acosh_value(x)
  return math.log(x + math.sqrt(x * x - 1))
end

local function chebyshev_poly(order, x)
  if math.abs(x) <= 1 then
    return math.cos(order * math.acos(x))
  end
  local magnitude = cosh_value(order * acosh_value(math.abs(x)))
  if x > 0 or order % 2 == 0 then return magnitude end
  return -magnitude
end

function numlua.chebwin(M, at)
  M = window_length(M, "chebwin")
  if type(at) ~= "number" or at ~= at or at == math.huge or
      at == -math.huge then
    error("numlua.chebwin: at must be a finite number", 2)
  end
  if M == 0 then return torch.tensor({}, { dtype = "float64" }) end
  if M == 1 then return torch.tensor({ 1 }, { dtype = "float64" }) end
  if at <= 0 then
    local ones = {}
    for index = 1, M do ones[index] = 1 end
    return torch.tensor(ones, { dtype = "float64" })
  end
  local order = M - 1
  local beta = cosh_value(acosh_value(10 ^ (at / 20)) / order)
  local denominator = chebyshev_poly(order, beta)
  local spectrum = {}
  for index = 0, M - 1 do
    local x = beta * math.cos(math.pi * index / M)
    spectrum[index] = chebyshev_poly(order, x) / denominator
  end
  local values = {}
  local peak = 0
  for index = 0, M - 1 do
    local sum = 0
    for k = 0, M - 1 do
      sum = sum + spectrum[k] *
        math.cos(2 * math.pi * k * (index - order / 2) / M)
    end
    local value = sum / M
    values[index + 1] = value
    if math.abs(value) > peak then peak = math.abs(value) end
  end
  if peak ~= 0 then
    for index = 1, M do values[index] = values[index] / peak end
  end
  return torch.tensor(values, { dtype = "float64" })
end

local SMALLEST_SUBNORMAL = 2 ^ -1074

numlua._adjacent_formats = {
  float16 = { precision = 11, smallest = 2 ^ -24 },
  float32 = { precision = 24, smallest = 2 ^ -149 },
  float64 = { precision = 53, smallest = SMALLEST_SUBNORMAL },
}

local function nextafter_scalar(x, y, dtype)
  if type(x) ~= "number" or type(y) ~= "number" then
    error("numlua.nextafter expects numbers or floating tensors", 3)
  end
  dtype = dtype or "float64"
  local format = numlua._adjacent_formats[dtype]
  if format == nil then
    error("numlua.nextafter: unsupported floating dtype " .. tostring(dtype),
      3)
  end
  if x ~= x or y ~= y then return 0 / 0 end
  if x == y then return y end
  if x == 0 then
    return y > 0 and format.smallest or -format.smallest
  end
  if x == math.huge or x == -math.huge then return x end
  local mantissa, exponent = math.frexp(x)
  local up = y > x
  local ulp = 2 ^ (exponent - format.precision)
  local power_of_two = math.abs(mantissa) == 0.5
  if (up and x < 0 and power_of_two) or
      (not up and x > 0 and power_of_two) then
    ulp = ulp / 2
  end
  return x + (up and ulp or -ulp)
end

local function spacing_scalar(value, dtype)
  if type(value) ~= "number" then
    error("numlua.spacing expects numbers or floating tensors", 3)
  end
  dtype = dtype or "float64"
  local format = numlua._adjacent_formats[dtype]
  if format == nil then
    error("numlua.spacing: unsupported floating dtype " .. tostring(dtype),
      3)
  end
  if value ~= value then return value end
  if value == math.huge or value == -math.huge then return 0 / 0 end
  local target = value >= 0 and math.huge or -math.huge
  return nextafter_scalar(value, target, dtype) - value
end

local function adjacent_operand(value, name)
  if torch.is_tensor(value) then
    if numlua._adjacent_formats[value:dtype()] == nil then
      error("numlua." .. name ..
        ": tensor inputs must be float16, float32, or float64", 2)
    end
    return value
  end
  if type(value) == "number" then
    return torch.tensor(value, { dtype = "float64" })
  end
  if type(value) == "table" then
    local ok, converted = pcall(torch.tensor, value, { dtype = "float64" })
    if not ok then
      error("numlua." .. name .. ": input is not numeric", 2)
    end
    return converted
  end
  error("numlua." .. name ..
    ": expected numbers or floating tensors", 2)
end

function numlua.nextafter(x, y)
  if type(x) == "number" and type(y) == "number" then
    return nextafter_scalar(x, y)
  end
  local x_is_tensor, y_is_tensor = torch.is_tensor(x), torch.is_tensor(y)
  local a = adjacent_operand(x, "nextafter")
  local b = adjacent_operand(y, "nextafter")
  local dtype
  if x_is_tensor and y_is_tensor then
    dtype = numlua.result_type(a:dtype(), b:dtype())
  elseif x_is_tensor then
    dtype = a:dtype()
  elseif y_is_tensor then
    dtype = b:dtype()
  else
    dtype = "float64"
  end
  if numlua._adjacent_formats[dtype] == nil then dtype = "float64" end
  if a:dtype() ~= dtype then a = a:to(dtype) end
  if b:dtype() ~= dtype then b = b:to(dtype) end
  a, b = numlua.broadcast_arrays(a, b)
  local av, bv = a:reshape(-1):totable(), b:reshape(-1):totable()
  local result = {}
  for index = 1, #av do
    result[index] = nextafter_scalar(av[index], bv[index], dtype)
  end
  return torch.tensor(result, { dtype = dtype }):reshape(a:sizes())
end

function numlua.spacing(value)
  if type(value) == "number" then return spacing_scalar(value) end
  local operand = adjacent_operand(value, "spacing")
  local dtype = operand:dtype()
  local values = operand:reshape(-1):totable()
  local result = {}
  for index = 1, #values do
    result[index] = spacing_scalar(values[index], dtype)
  end
  return torch.tensor(result, { dtype = dtype }):reshape(operand:sizes())
end

-- packbits/unpackbits operate on flattened 1-D data and return uint8 tensors.
-- The default bit order is most-significant-bit first.
local function pack_values(values, bitorder)
  local result = {}
  for start = 1, #values, 8 do
    local byte = 0
    for offset = 0, 7 do
      local index = start + offset
      if index <= #values then
        local value = values[index]
        if value ~= 0 and value ~= false then
          byte = byte + (bitorder == "big" and 2 ^ (7 - offset)
            or 2 ^ offset)
        end
      end
    end
    result[#result + 1] = byte
  end
  return result
end

local function unpack_values(values, count, bitorder)
  local total = count or #values * 8
  local result = {}
  for index = 1, #values do
    local byte = values[index]
    if type(byte) ~= "number" or byte % 1 ~= 0 or byte < 0 or byte > 255 then
      error("numlua.unpackbits: input bytes must be integers in 0..255", 2)
    end
    for offset = 0, 7 do
      if #result >= total then break end
      local bit
      if bitorder == "big" then
        bit = math.floor(byte / 2 ^ (7 - offset)) % 2
      else
        bit = math.floor(byte / 2 ^ offset) % 2
      end
      result[#result + 1] = bit
    end
    if #result >= total then break end
  end
  while #result < total do result[#result + 1] = 0 end
  return result
end

local function bits_axis(t, axis_value, name)
  check_axis(axis_value, name)
  local dim = axis_value > 0 and axis_value or t:dim() + axis_value + 1
  if dim < 1 or dim > t:dim() then
    error(string.format(
      "numlua.%s: axis %d is out of range for a %d-D tensor",
      name, axis_value, t:dim()), 2)
  end
  return dim
end

function numlua.packbits(t, bitorder, axis_value)
  t = shape_array_like(t, "packbits")
  if type(bitorder) == "number" then
    axis_value, bitorder = bitorder, axis_value
  end
  bitorder = bitorder or "big"
  if bitorder ~= "big" and bitorder ~= "little" then
    error("numlua.packbits: bitorder must be 'big' or 'little'", 2)
  end
  if axis_value == nil then
    return torch.tensor(pack_values(t:reshape(-1):totable(), bitorder),
      { dtype = "uint8" })
  end
  local dim = bits_axis(t, axis_value, "packbits")
  local moved = numlua.moveaxis(t, dim, t:dim())
  local batch_shape, count = {}, 1
  for index = 1, t:dim() - 1 do
    batch_shape[index] = moved:size(index)
    count = count * moved:size(index)
  end
  local length = moved:size(t:dim())
  local rows = moved:reshape(count, length)
  local result = {}
  for row = 1, count do
    result[row] = pack_values(rows:select(1, row):totable(), bitorder)
  end
  local shape = {}
  for index = 1, #batch_shape do shape[index] = batch_shape[index] end
  shape[#shape + 1] = math.ceil(length / 8)
  if count == 0 or length == 0 then
    return torch.empty(shape, { dtype = "uint8" })
  end
  local output = torch.tensor(result, { dtype = "uint8" }):reshape(shape)
  return numlua.moveaxis(output, output:dim(), dim)
end

function numlua.unpackbits(t, count, bitorder, axis_value)
  t = shape_array_like(t, "unpackbits")
  if type(bitorder) == "number" then
    axis_value, bitorder = bitorder, nil
  end
  bitorder = bitorder or "big"
  if bitorder ~= "big" and bitorder ~= "little" then
    error("numlua.unpackbits: bitorder must be 'big' or 'little'", 2)
  end
  if count == -1 then count = nil end
  if count ~= nil and (type(count) ~= "number" or count % 1 ~= 0 or
      count < 0) then
    error("numlua.unpackbits: count must be a non-negative integer, -1, or nil",
      2)
  end
  if axis_value == nil then
    return torch.tensor(unpack_values(t:reshape(-1):totable(), count,
      bitorder), { dtype = "uint8" })
  end
  local dim = bits_axis(t, axis_value, "unpackbits")
  local moved = numlua.moveaxis(t, dim, t:dim())
  local batch_shape, batch_count = {}, 1
  for index = 1, t:dim() - 1 do
    batch_shape[index] = moved:size(index)
    batch_count = batch_count * moved:size(index)
  end
  local length = moved:size(t:dim())
  local rows = moved:reshape(batch_count, length)
  local output_length = count or length * 8
  local result = {}
  for row = 1, batch_count do
    result[row] = unpack_values(rows:select(1, row):totable(), output_length,
      bitorder)
  end
  local shape = {}
  for index = 1, #batch_shape do shape[index] = batch_shape[index] end
  shape[#shape + 1] = output_length
  if batch_count == 0 or output_length == 0 then
    return torch.empty(shape, { dtype = "uint8" })
  end
  local output = torch.tensor(result, { dtype = "uint8" }):reshape(shape)
  return numlua.moveaxis(output, output:dim(), dim)
end

local function allocation_options(opts, name)
  if opts == nil then return nil end
  if type(opts) ~= "table" then
    error("numlua." .. name .. ": options must be a table or nil", 3)
  end
  local clean = {}
  for key, value in pairs(opts) do
    if key == "order" then
      if value ~= "C" and value ~= "A" and value ~= "K" then
        error("numlua." .. name .. ": order must be 'C', 'A', or 'K'", 3)
      end
    else
      clean[key] = value
    end
  end
  return clean
end

local function allocation_args(args, name)
  local count = #args
  if count > 1 and type(args[count]) == "table" then
    local clean = allocation_options(args[count], name)
    if next(clean) == nil then
      args[count] = nil
      count = count - 1
    else
      args[count] = clean
    end
  end
  return unpack(args, 1, count)
end

function numlua.zeros(...)
  return torch.zeros(allocation_args({ ... }, "zeros"))
end

function numlua.ones(...)
  return torch.ones(allocation_args({ ... }, "ones"))
end

function numlua.empty(...)
  return torch.empty(allocation_args({ ... }, "empty"))
end

-- full(shape, fill_value[, opts]), where shape is a table or a single integer.
function numlua.full(shape, fill_value, opts)
  if type(shape) ~= "table" and type(shape) ~= "number" then
    error("numlua.full expects a shape table or a dimension", 2)
  end
  local complex_fill, complex_fill_dtype =
    numlua._poly_util.complex_scalar(fill_value)
  if complex_fill == nil and type(fill_value) ~= "number" then
    error("numlua.full expects a numeric fill value, got " ..
      type(fill_value), 2)
  end
  if opts ~= nil and type(opts) ~= "table" then
    error("numlua.full: options must be a table or nil", 2)
  end
  local dims = type(shape) == "table" and shape or { shape }
  if #dims == 0 then
    error("numlua.full expects a non-empty shape", 2)
  end
  opts = allocation_options(opts, "full")
  if complex_fill ~= nil then
    local dtype = opts and opts.dtype or complex_fill_dtype or "complex128"
    if dtype ~= "complex64" and dtype ~= "complex128" then
      dtype = "complex128"
    end
    local real_dtype = dtype == "complex64" and "float32" or "float64"
    local real_opts = {}
    if opts ~= nil then
      for key, value in pairs(opts) do
        if key ~= "dtype" then real_opts[key] = value end
      end
    end
    real_opts.dtype = real_dtype
    return torch.complex(
      torch.full(dims, complex_fill[1], real_opts),
      torch.full(dims, complex_fill[2], real_opts))
  end
  if opts ~= nil and next(opts) ~= nil then
    return torch.full(dims, fill_value, opts)
  end
  return torch.full(dims, fill_value)
end

function numlua.eye(n, m, opts)
  if type(m) == "table" then opts, m = m, nil end
  if type(n) ~= "number" or n % 1 ~= 0 or n < 0 then
    error("numlua.eye: n must be a non-negative integer", 2)
  end
  m = m == nil and n or m
  if type(m) ~= "number" or m % 1 ~= 0 or m < 0 then
    error("numlua.eye: m must be a non-negative integer", 2)
  end
  if opts ~= nil and type(opts) ~= "table" then
    error("numlua.eye: options must be a table or nil", 2)
  end
  opts = opts or {}
  local offset = opts.k or 0
  if type(offset) ~= "number" or offset % 1 ~= 0 then
    error("numlua.eye: k must be an integer", 2)
  end
  local clean = {}
  for key, value in pairs(opts) do
    if key == "order" then
      if value ~= "C" and value ~= "A" and value ~= "K" then
        error("numlua.eye: order must be 'C', 'A', or 'K'", 2)
      end
    elseif key ~= "k" then
      clean[key] = value
    end
  end
  if clean.dtype == "complex64" or clean.dtype == "complex128" then
    local real_dtype = clean.dtype == "complex64" and "float32" or "float64"
    local real_opts = {}
    for key, value in pairs(clean) do
      if key ~= "dtype" then real_opts[key] = value end
    end
    real_opts.dtype = real_dtype
    local real_result = torch.zeros(n, m, real_opts)
    for row = 1, n do
      local column = row + offset
      if column >= 1 and column <= m then
        real_result:set(row, column, 1)
      end
    end
    return torch.complex(real_result, torch.zeros_like(real_result))
  end
  local result = next(clean) == nil and torch.zeros(n, m)
    or torch.zeros(n, m, clean)
  for row = 1, n do
    local column = row + offset
    if column >= 1 and column <= m then result:set(row, column, 1) end
  end
  return result
end

-- identity(n[, opts]) is NumPy's alias for a square eye().
function numlua.identity(n, opts)
  if type(n) ~= "number" or n % 1 ~= 0 or n < 0 then
    error("numlua.identity: n must be a non-negative integer", 2)
  end
  return numlua.eye(n, n, opts)
end

-- arange([start,] stop[, step][, opts]) follows luatorch: integer bounds infer
-- int64, while non-integer bounds infer float32.
function numlua.arange(...)
  local args = { ... }
  local count = #args
  local has_complex = false
  for index = 1, count do
    if numlua._poly_util.complex_scalar(args[index]) ~= nil then
      has_complex = true
    end
  end
  if not has_complex then return torch.arange(...) end
  local opts = nil
  if count > 0 and type(args[count]) == "table" and
      not torch.is_tensor(args[count]) then
    opts = allocation_options(args[count], "arange")
    args[count] = nil
    count = count - 1
  end
  if count < 1 or count > 3 then
    error("numlua.arange: expected 1 to 3 positional arguments", 2)
  end
  local function parts(value)
    if type(value) == "number" then
      if value ~= value or math.abs(value) == math.huge then
        error("numlua.arange: arguments must be finite", 2)
      end
      return { value, 0 }
    end
    local parsed = numlua._poly_util.complex_scalar(value)
    if parsed ~= nil then
      if parsed[1] ~= parsed[1] or parsed[2] ~= parsed[2] or
          math.abs(parsed[1]) == math.huge or
          math.abs(parsed[2]) == math.huge then
        error("numlua.arange: arguments must be finite", 2)
      end
      return parsed
    end
    error("numlua.arange: arguments must be numbers or complex scalar tensors",
      2)
  end
  local start, stop, step
  if count == 1 then
    start, stop, step = { 0, 0 }, parts(args[1]), { 1, 0 }
  elseif count == 2 then
    start, stop, step = parts(args[1]), parts(args[2]), { 1, 0 }
  else
    start, stop, step = parts(args[1]), parts(args[2]), parts(args[3])
  end
  if step[1] == 0 and step[2] == 0 then
    error("numlua.arange: step must not be zero", 2)
  end
  local delta = numlua._poly_util.divide_pair(
    { stop[1] - start[1], stop[2] - start[2] }, step)
  if math.abs(delta[2]) > 1e-12 * math.max(1, math.abs(delta[1])) then
    error("numlua.arange: cannot compute length when (stop - start) / step " ..
      "has a nonzero imaginary part", 2)
  end
  local length = math.ceil(delta[1])
  if length < 0 then length = 0 end
  local dtype = opts and opts.dtype or "complex128"
  if dtype ~= "complex64" and dtype ~= "complex128" then
    dtype = "complex128"
  end
  local real_dtype = dtype == "complex64" and "float32" or "float64"
  local real_values, imag_values = {}, {}
  for index = 0, length - 1 do
    real_values[#real_values + 1] = start[1] + index * step[1]
    imag_values[#imag_values + 1] = start[2] + index * step[2]
  end
  return torch.complex(
    torch.tensor(real_values, { dtype = real_dtype }),
    torch.tensor(imag_values, { dtype = real_dtype }))
end

-- linspace(start, stop[, num][, opts]); num defaults to NumPy's 50.
function numlua.linspace(start, stop, num, opts)
  if type(num) == "table" and opts == nil then
    opts, num = num, nil
  end
  num = num or 50
  if type(num) ~= "number" or num % 1 ~= 0 or num < 0 then
    error("numlua.linspace: num must be a non-negative integer", 2)
  end
  if opts ~= nil and type(opts) ~= "table" then
    error("numlua.linspace: options must be a table or nil", 2)
  end
  opts = opts or {}
  local endpoint = opts.endpoint
  local retstep = opts.retstep
  if endpoint ~= nil and type(endpoint) ~= "boolean" then
    error("numlua.linspace: endpoint must be a boolean or nil", 2)
  end
  if retstep ~= nil and type(retstep) ~= "boolean" then
    error("numlua.linspace: retstep must be a boolean or nil", 2)
  end
  endpoint = endpoint == nil and true or endpoint
  local clean = {}
  for key, value in pairs(opts) do
    if key ~= "endpoint" and key ~= "retstep" then clean[key] = value end
  end
  local function complex_scalar_parts(value, label)
    if type(value) == "number" then
      if value ~= value or math.abs(value) == math.huge then
        error("numlua.linspace: " .. label .. " must be finite", 2)
      end
      return { value, 0 }, false
    end
    if torch.is_tensor(value) and value.is_complex and value:is_complex() and
        value:numel() == 1 then
      local r, i = value:real():item(), value:imag():item()
      if r ~= r or i ~= i or math.abs(r) == math.huge or
          math.abs(i) == math.huge then
        error("numlua.linspace: " .. label .. " must be finite", 2)
      end
      return { r, i }, true
    end
    return nil, false
  end
  local start_parts, start_complex = complex_scalar_parts(start, "start")
  local stop_parts, stop_complex = complex_scalar_parts(stop, "stop")
  if start_complex or stop_complex then
    local dtype = clean.dtype or "complex128"
    if dtype ~= "complex64" and dtype ~= "complex128" then
      dtype = "complex128"
    end
    local real_dtype = dtype == "complex64" and "float32" or "float64"
    local real_opts = {}
    for key, value in pairs(clean) do
      if key ~= "dtype" then real_opts[key] = value end
    end
    real_opts.dtype = real_dtype
    if num == 0 then
      local empty = numlua._poly_util.empty(true)
      if retstep then
        local nan = torch.complex(
          torch.tensor(0 / 0, { dtype = real_dtype }),
          torch.tensor(0 / 0, { dtype = real_dtype }))
        return empty, nan
      end
      return empty
    end
    local function component_linspace(a, b)
      if endpoint then
        return torch.linspace(a, b, num, real_opts)
      end
      local step = (b - a) / num
      return torch.linspace(a, a + step * (num - 1), num, real_opts)
    end
    local result = torch.complex(
      component_linspace(start_parts[1], stop_parts[1]),
      component_linspace(start_parts[2], stop_parts[2]))
    if retstep then
      local step_r, step_i
      if endpoint then
        if num > 1 then
          step_r = (stop_parts[1] - start_parts[1]) / (num - 1)
          step_i = (stop_parts[2] - start_parts[2]) / (num - 1)
        else
          step_r, step_i = 0 / 0, 0 / 0
        end
      else
        step_r = (stop_parts[1] - start_parts[1]) / num
        step_i = (stop_parts[2] - start_parts[2]) / num
      end
      return result, torch.complex(
        torch.tensor(step_r, { dtype = real_dtype }),
        torch.tensor(step_i, { dtype = real_dtype }))
    end
    return result
  end
  if num == 0 then
    local empty = next(clean) == nil and torch.empty({ 0 })
      or torch.empty({ 0 }, clean)
    if retstep then return empty, 0 / 0 end
    return empty
  end
  local step
  local result
  if endpoint then
    result = next(clean) == nil and torch.linspace(start, stop, num)
      or torch.linspace(start, stop, num, clean)
    step = num > 1 and (stop - start) / (num - 1) or 0 / 0
  else
    step = (stop - start) / num
    local last = start + step * (num - 1)
    result = next(clean) == nil and torch.linspace(start, last, num)
      or torch.linspace(start, last, num, clean)
  end
  if retstep then return result, step end
  return result
end

-- Shared validation for the logarithmic constructors.  The options table is
-- deliberately small: `endpoint` (default true) and `dtype` (default
-- float32), matching the rest of numlua's constructors.  NumPy's `axis`
-- argument is not meaningful for a fresh 1-D array and is not accepted.
local SPACE_OPTIONS = { dtype = true, endpoint = true }

local function check_finite_number(value, name, label)
  if type(value) ~= "number" or value ~= value or
      value == math.huge or value == -math.huge then
    error(string.format(
      "numlua.%s: %s must be a finite number, got %s",
      name, label, tostring(value)), 3)
  end
end

local function space_options(opts, name)
  if opts == nil then return true, "float32" end
  if type(opts) ~= "table" then
    error(string.format(
      "numlua.%s: options must be a table or nil", name), 3)
  end
  for key in pairs(opts) do
    if not SPACE_OPTIONS[key] then
      error(string.format(
        "numlua.%s: unknown option '%s'", name, tostring(key)), 3)
    end
  end
  if opts.endpoint ~= nil and type(opts.endpoint) ~= "boolean" then
    error(string.format(
      "numlua.%s: endpoint must be a boolean or nil", name), 3)
  end
  local dtype = opts.dtype or "float32"
  if type(dtype) ~= "string" and type(dtype) ~= "number" then
    error(string.format(
      "numlua.%s: dtype must be a name, dtype id, or nil", name), 3)
  end
  local ok, probe = pcall(torch.zeros, 0, { dtype = dtype })
  if not ok then
    error(string.format(
      "numlua.%s: invalid dtype: %s", name, tostring(probe)), 3)
  end
  if probe:dtype() == "bool" then
    error(string.format(
      "numlua.%s: bool is not a supported output dtype", name), 3)
  end
  return opts.endpoint ~= false, probe:dtype()
end

local function space_count(num, name)
  num = num == nil and 50 or num
  if type(num) ~= "number" or num % 1 ~= 0 or num < 0 then
    error(string.format(
      "numlua.%s: num must be a non-negative integer, got %s",
      name, tostring(num)), 3)
  end
  return num
end

-- Both logspace and geomspace work on base-10 exponents.  Computing the
-- exponents in float64 keeps a float32 result as accurate as NumPy's
-- compute-in-double-then-cast behavior.  `endpoint = false` takes the first
-- `num` points of a `num + 1`-point double-precision interval.
local function space_exponents(start, stop, num, endpoint)
  local count = endpoint and num or (num + 1)
  local exponents = torch.linspace(start, stop, count, { dtype = "float64" })
  if not endpoint then
    exponents = exponents:narrow(1, 1, num)
  end
  return exponents
end

-- logspace(start, stop[, num[, base[, opts]]]); opts accepts endpoint/dtype.
function numlua.logspace(start, stop, num, base, opts)
  if type(num) == "table" and base == nil and opts == nil then
    opts, num = num, nil
  end
  if type(base) == "table" and opts == nil then
    opts, base = base, nil
  end
  if opts ~= nil and type(opts) ~= "table" then
    error("numlua.logspace: options must be a table or nil", 2)
  end
  local endpoint, dtype = space_options(opts, "logspace")
  num = space_count(num, "logspace")
  local start_parts = numlua._poly_util.complex_scalar(start)
  local stop_parts = numlua._poly_util.complex_scalar(stop)
  local complex_space = start_parts ~= nil or stop_parts ~= nil
  if complex_space then
    local function finite_parts(parts, label)
      if parts == nil or parts[1] ~= parts[1] or parts[2] ~= parts[2] or
          math.abs(parts[1]) == math.huge or
          math.abs(parts[2]) == math.huge then
        error("numlua.logspace: " .. label .. " must be finite", 2)
      end
    end
    if start_parts == nil then start_parts = { start, 0 } end
    if stop_parts == nil then stop_parts = { stop, 0 } end
    finite_parts(start_parts, "start")
    finite_parts(stop_parts, "stop")
    base = base == nil and 10 or base
    check_finite_number(base, "logspace", "base")
    if base <= 0 then
      error("numlua.logspace: base must be positive", 2)
    end
    local requested = opts and opts.dtype
    local out_dtype = (requested == "complex64" or
      requested == "complex128") and requested or "complex128"
    local real_dtype = out_dtype == "complex64" and "float32" or "float64"
    if num == 0 then
      return torch.complex(
        torch.empty({ 0 }, { dtype = real_dtype }),
        torch.empty({ 0 }, { dtype = real_dtype }))
    end
    local real_exp = numlua.linspace(start_parts[1], stop_parts[1], num,
      { endpoint = endpoint, dtype = real_dtype })
    local imag_exp = numlua.linspace(start_parts[2], stop_parts[2], num,
      { endpoint = endpoint, dtype = real_dtype })
    local log_base = math.log(base)
    local re, im = {}, {}
    local er, ei = real_exp:totable(), imag_exp:totable()
    for index = 1, #er do
      local value = numlua._poly_util.exp_pair(
        { er[index] * log_base, ei[index] * log_base })
      re[index], im[index] = value[1], value[2]
    end
    return torch.complex(
      torch.tensor(re, { dtype = real_dtype }),
      torch.tensor(im, { dtype = real_dtype }))
  end
  check_finite_number(start, "logspace", "start")
  check_finite_number(stop, "logspace", "stop")
  base = base == nil and 10 or base
  check_finite_number(base, "logspace", "base")
  if base <= 0 then
    error("numlua.logspace: base must be positive", 2)
  end
  if num == 0 then
    return torch.zeros(0, { dtype = dtype })
  end
  local exponents = space_exponents(start, stop, num, endpoint)
  local base_tensor = torch.tensor(base, { dtype = "float64" })
  return base_tensor:pow(exponents):to(dtype)
end

-- geomspace(start, stop[, num[, opts]]); negative endpoints keep their common
-- sign, matching NumPy.  Zero endpoints are invalid because a geometric
-- sequence cannot include zero.
function numlua.geomspace(start, stop, num, opts)
  if type(num) == "table" and opts == nil then
    opts, num = num, nil
  end
  if opts ~= nil and type(opts) ~= "table" then
    error("numlua.geomspace: options must be a table or nil", 2)
  end
  local endpoint, dtype = space_options(opts, "geomspace")
  num = space_count(num, "geomspace")
  local start_parts = numlua._poly_util.complex_scalar(start)
  local stop_parts = numlua._poly_util.complex_scalar(stop)
  if start_parts ~= nil or stop_parts ~= nil then
    local function finite_nonzero(parts, label)
      if parts == nil or parts[1] ~= parts[1] or parts[2] ~= parts[2] or
          math.abs(parts[1]) == math.huge or
          math.abs(parts[2]) == math.huge then
        error("numlua.geomspace: " .. label .. " must be finite", 2)
      end
      if parts[1] == 0 and parts[2] == 0 then
        error("numlua.geomspace: start and stop must be non-zero", 2)
      end
    end
    if start_parts == nil then start_parts = { start, 0 } end
    if stop_parts == nil then stop_parts = { stop, 0 } end
    finite_nonzero(start_parts, "start")
    finite_nonzero(stop_parts, "stop")
    local requested = opts and opts.dtype
    local out_dtype = (requested == "complex64" or
      requested == "complex128") and requested or "complex128"
    local real_dtype = out_dtype == "complex64" and "float32" or "float64"
    if num == 0 then
      return torch.complex(
        torch.empty({ 0 }, { dtype = real_dtype }),
        torch.empty({ 0 }, { dtype = real_dtype }))
    end
    local log_start = numlua._poly_util.log_pair(start_parts)
    local log_stop = numlua._poly_util.log_pair(stop_parts)
    local real_exp = numlua.linspace(log_start[1], log_stop[1], num,
      { endpoint = endpoint, dtype = real_dtype })
    local imag_exp = numlua.linspace(log_start[2], log_stop[2], num,
      { endpoint = endpoint, dtype = real_dtype })
    local re, im = {}, {}
    local er, ei = real_exp:totable(), imag_exp:totable()
    for index = 1, #er do
      local value = numlua._poly_util.exp_pair({ er[index], ei[index] })
      re[index], im[index] = value[1], value[2]
    end
    return torch.complex(
      torch.tensor(re, { dtype = real_dtype }),
      torch.tensor(im, { dtype = real_dtype }))
  end
  check_finite_number(start, "geomspace", "start")
  check_finite_number(stop, "geomspace", "stop")
  if start == 0 or stop == 0 then
    error("numlua.geomspace: start and stop must be non-zero", 2)
  end
  if (start < 0) ~= (stop < 0) then
    error("numlua.geomspace: start and stop must have the same sign", 2)
  end
  if num == 0 then
    return torch.zeros(0, { dtype = dtype })
  end
  local sign = start < 0 and -1 or 1
  local log = math.log(10)
  local exponents = space_exponents(math.log(math.abs(start)) / log,
    math.log(math.abs(stop)) / log, num, endpoint)
  local base_tensor = torch.tensor(10, { dtype = "float64" })
  local values = base_tensor:pow(exponents):to(dtype)
  if sign < 0 then
    values = values:mul(-1)
  end
  return values
end

-- ---------------------------------------------------------------------------
-- *_like constructors
-- ---------------------------------------------------------------------------

local LIKE_OPTIONS = { dtype = true, shape = true, order = true }

-- Validate the small, NumPy-shaped options table shared by the *_like
-- constructors.  `shape` is an optional NumPy 2.x override: a dimension or a
-- table (including an empty table for 0-D).  A nil shape uses the prototype's
-- shape.  `dtype` is passed to luatorch as a name or dtype id.
local function like_options(opts, name)
  if opts ~= nil and type(opts) ~= "table" then
    error(string.format(
      "numlua.%s: options must be a table or nil", name), 3)
  end
  opts = opts or {}
  for key in pairs(opts) do
    if not LIKE_OPTIONS[key] then
      error(string.format(
        "numlua.%s: unknown option '%s'", name, tostring(key)), 3)
    end
  end
  if opts.order ~= nil and opts.order ~= "C" and opts.order ~= "A" and
      opts.order ~= "K" then
    error(string.format(
      "numlua.%s: order must be 'C', 'A', or 'K'", name), 3)
  end
  local dtype = opts.dtype
  if dtype ~= nil and type(dtype) ~= "string" and type(dtype) ~= "number" then
    error(string.format(
      "numlua.%s: dtype must be a name, dtype id, or nil", name), 3)
  end
  local shape = opts.shape
  if shape ~= nil then
    if type(shape) == "number" then
      shape = { shape }
    elseif type(shape) ~= "table" then
      error(string.format(
        "numlua.%s: shape must be a dimension or a table", name), 3)
    else
      local copy = {}
      for index = 1, #shape do copy[index] = shape[index] end
      shape = copy
    end
    for index = 1, #shape do
      local dimension = shape[index]
      if type(dimension) ~= "number" or dimension ~= dimension or
          dimension % 1 ~= 0 or dimension < 0 or
          dimension == math.huge or dimension == -math.huge then
        error(string.format(
          "numlua.%s: shape entries must be non-negative integers", name), 3)
      end
    end
  end
  return shape, dtype
end

local function like_alloc(proto, opts, name, kind, value)
  proto = shape_array_like(proto, name)
  local shape, dtype = like_options(opts, name)
  local dtype_opts = { dtype = dtype or proto:dtype() }
  if shape == nil then
    if kind == "zeros" then return torch.zeros_like(proto, dtype_opts) end
    if kind == "ones" then return torch.ones_like(proto, dtype_opts) end
    if kind == "full" then return torch.full_like(proto, value, dtype_opts) end
    if proto:dim() == 0 then
      return torch.empty({ 1 }, dtype_opts):reshape({})
    end
    return torch.empty(proto:sizes(), dtype_opts)
  end

  local scalar = #shape == 0
  local target = scalar and { 1 } or shape
  local result
  if kind == "zeros" then
    result = torch.zeros(target, dtype_opts)
  elseif kind == "ones" then
    result = torch.ones(target, dtype_opts)
  elseif kind == "full" then
    result = torch.full(target, value, dtype_opts)
  else
    result = torch.empty(target, dtype_opts)
  end
  if scalar then result = result:reshape({}) end
  return result
end

-- zeros_like / ones_like / empty_like / full_like follow np.*_like: the
-- prototype supplies shape and dtype unless overridden.  `empty_like` leaves
-- the new storage uninitialized; the other three initialize every element.
function numlua.zeros_like(t, opts)
  return like_alloc(t, opts, "zeros_like", "zeros")
end

function numlua.ones_like(t, opts)
  return like_alloc(t, opts, "ones_like", "ones")
end

function numlua.empty_like(t, opts)
  return like_alloc(t, opts, "empty_like", "empty")
end

function numlua.full_like(t, fill_value, opts)
  local complex_fill, complex_fill_dtype =
    numlua._poly_util.complex_scalar(fill_value)
  if complex_fill == nil and type(fill_value) ~= "number" then
    error("numlua.full_like expects a numeric fill value, got " ..
      type(fill_value), 2)
  end
  if complex_fill ~= nil then
    local proto = shape_array_like(t, "full_like")
    local shape, dtype = like_options(opts, "full_like")
    local target_shape = shape
    if target_shape == nil then target_shape = proto:sizes() end
    local target_dtype = dtype or proto:dtype()
    if target_dtype ~= "complex64" and target_dtype ~= "complex128" then
      target_dtype = complex_fill_dtype or "complex128"
    end
    local real_dtype = target_dtype == "complex64" and "float32" or
      "float64"
    if #target_shape == 0 then
      return torch.complex(
        torch.tensor(complex_fill[1], { dtype = real_dtype }),
        torch.tensor(complex_fill[2], { dtype = real_dtype }))
    end
    return torch.complex(
      torch.full(target_shape, complex_fill[1], { dtype = real_dtype }),
      torch.full(target_shape, complex_fill[2], { dtype = real_dtype }))
  end
  return like_alloc(t, opts, "full_like", "full", fill_value)
end

-- ---------------------------------------------------------------------------
-- shape
-- ---------------------------------------------------------------------------

function numlua.shape(t)
  t = shape_array_like(t, "shape")
  return t:sizes()
end

local ITEM_SIZES = {
  bool = 1, uint8 = 1, int8 = 1, int16 = 2, int32 = 4, int64 = 8,
  float16 = 2, float32 = 4, float64 = 8,
  complex64 = 8, complex128 = 16,
}

function numlua.ndim(t)
  return shape_array_like(t, "ndim"):dim()
end

function numlua.size(t, axis)
  t = shape_array_like(t, "size")
  if axis == nil then return t:numel() end
  if type(axis) ~= "number" or axis % 1 ~= 0 then
    error("numlua.size: axis must be an integer", 2)
  end
  local dim = axis < 0 and t:dim() + axis + 1 or axis
  if dim < 1 or dim > t:dim() then
    error("numlua.size: axis is out of range", 2)
  end
  return t:size(dim)
end

function numlua.itemsize(t)
  t = shape_array_like(t, "itemsize")
  local bytes = ITEM_SIZES[t:dtype()]
  if bytes == nil then
    error("numlua.itemsize: unsupported dtype '" .. tostring(t:dtype()) .. "'",
      2)
  end
  return bytes
end

function numlua.nbytes(t)
  t = shape_array_like(t, "nbytes")
  return t:numel() * numlua.itemsize(t)
end

function numlua.reshape(t, ...)
  t = shape_array_like(t, "reshape")
  if select("#", ...) == 0 or (...) == nil then
    error("numlua.reshape expects a shape (table or variadic dimensions)", 2)
  end
  return t:reshape(...)
end

-- transpose(t[, axes]) reverses all axes by default, like NumPy.  axes is an
-- optional table of 1-based dimensions.
function numlua.transpose(t, axes)
  t = shape_array_like(t, "transpose")
  local ndim = t:dim()
  if axes == nil then
    if ndim <= 1 then
      return t
    end
    local order = {}
    for i = 1, ndim do
      order[i] = ndim - i + 1
    end
    return t:permute(order)
  end
  if type(axes) ~= "table" then
    error("numlua.transpose: axes must be a table or nil", 2)
  end
  if #axes ~= ndim then
    error(string.format(
      "numlua.transpose expects %d axes, got %d", ndim, #axes), 2)
  end
  local seen = {}
  for i = 1, #axes do
    local axis = axes[i]
    if type(axis) ~= "number" or axis % 1 ~= 0 then
      error("numlua.transpose: axes must contain integers", 2)
    end
    if axis == 0 then
      error("numlua.transpose: axes are 1-based; axis 0 is invalid", 2)
    end
    local normalized = axis > 0 and axis or ndim + axis + 1
    if normalized < 1 or normalized > ndim then
      error(string.format(
        "numlua.transpose: axis %d is out of range for a %d-D tensor",
        axis, ndim), 2)
    end
    if seen[normalized] then
      error("numlua.transpose: axes must be unique", 2)
    end
    seen[normalized] = true
  end
  return t:permute(axes)
end

function numlua.permute_dims(t, axes)
  return numlua.transpose(t, axes)
end

function numlua.matrix_transpose(t)
  t = shape_array_like(t, "matrix_transpose")
  local ndim = t:dim()
  if ndim < 2 then
    error("numlua.matrix_transpose expects at least a 2-D tensor", 2)
  end
  local axes = {}
  for index = 1, ndim - 2 do axes[index] = index end
  axes[#axes + 1] = ndim
  axes[#axes + 1] = ndim - 1
  return numlua.transpose(t, axes)
end

-- ravel returns a C-order (contiguous) 1-D view/copy.
function numlua.ravel(t)
  t = shape_array_like(t, "ravel")
  return t:reshape({ t:numel() })
end

local function expand_axes(t, axes, name)
  local raw = type(axes) == "table" and axes or { axes }
  if #raw == 0 then
    error("numlua." .. name .. " expects at least one axis", 2)
  end
  local ndim = t:dim()
  local target = ndim + #raw
  local positions = {}
  local seen = {}
  for index = 1, #raw do
    local axis = raw[index]
    if type(axis) ~= "number" or axis ~= axis or axis % 1 ~= 0 then
      error("numlua." .. name .. ": axes must be integers", 2)
    end
    if axis < 0 then axis = axis + target + 1 end
    if axis < 1 or axis > target or seen[axis] then
      error("numlua." .. name .. ": axes must be unique and in range", 2)
    end
    seen[axis] = true
    positions[#positions + 1] = axis
  end
  table.sort(positions)
  local shape = {}
  local source = 1
  local next_position = 1
  for position = 1, target do
    if positions[next_position] == position then
      shape[position] = 1
      next_position = next_position + 1
    else
      shape[position] = t:size(source)
      source = source + 1
    end
  end
  return t:reshape(shape)
end

function numlua.squeeze(t, axis)
  t = shape_array_like(t, "squeeze")
  if axis == nil then
    return t:squeeze()
  end
  local raw = type(axis) == "table" and axis or { axis }
  if #raw == 0 then
    error("numlua.squeeze expects at least one axis", 2)
  end
  local dims, seen = {}, {}
  local ndim = t:dim()
  for index = 1, #raw do
    local value = raw[index]
    if type(value) ~= "number" or value ~= value or value % 1 ~= 0 or
        value == 0 then
      error("numlua.squeeze: axis must be a non-zero integer", 2)
    end
    local dim = value > 0 and value or ndim + value + 1
    if dim < 1 or dim > ndim then
      error("numlua.squeeze: axis " .. tostring(value) ..
        " is out of range", 2)
    end
    if seen[dim] then
      error("numlua.squeeze: duplicate axis " .. tostring(value), 2)
    end
    if t:size(dim) ~= 1 then
      error("numlua.squeeze: cannot select an axis to squeeze out which " ..
        "has size not equal to one", 2)
    end
    seen[dim] = true
    dims[#dims + 1] = dim
  end
  table.sort(dims, function(left, right) return left > right end)
  local result = t
  for _, dim in ipairs(dims) do
    result = result:squeeze(dim)
  end
  return result
end

function numlua.unsqueeze(t, axis)
  t = shape_array_like(t, "unsqueeze")
  if axis == nil then
    error("numlua.unsqueeze expects an axis", 2)
  end
  return expand_axes(t, axis, "unsqueeze")
end

-- ---------------------------------------------------------------------------
-- combining
-- ---------------------------------------------------------------------------

-- concatenate({t1, t2, ...}[, axis]) uses the first axis by default.
function numlua.concatenate(tensors, axis)
  tensors = check_tensor_list(tensors, "concatenate")
  local promoted = nil
  for index = 1, #tensors do
    if promoted == nil then
      promoted = tensors[index]:dtype()
    else
      promoted = numlua.result_type(promoted, tensors[index]:dtype())
    end
  end
  if promoted ~= nil then
    for index = 1, #tensors do
      if tensors[index]:dtype() ~= promoted then
        tensors[index] = tensors[index]:to(promoted)
      end
    end
  end
  axis = axis or 1
  check_axis(axis, "concatenate")
  return torch.cat(tensors, axis)
end

function numlua.concat(tensors, axis)
  return numlua.concatenate(tensors, axis or 1)
end

-- stack({t1, t2, ...}[, axis]) inserts a new axis; default is the first.
function numlua.stack(tensors, axis)
  tensors = check_tensor_list(tensors, "stack")
  local promoted = nil
  for index = 1, #tensors do
    if promoted == nil then
      promoted = tensors[index]:dtype()
    else
      promoted = numlua.result_type(promoted, tensors[index]:dtype())
    end
  end
  if promoted ~= nil then
    for index = 1, #tensors do
      if tensors[index]:dtype() ~= promoted then
        tensors[index] = tensors[index]:to(promoted)
      end
    end
  end
  axis = axis or 1
  check_axis(axis, "stack")
  return torch.stack(tensors, axis)
end

-- vstack/hstack/dstack/column_stack are thin wrappers over concatenate that
-- follow NumPy's rank promotion rules.  `row_stack` is NumPy's alias of
-- vstack.
function numlua.vstack(tensors)
  tensors = check_tensor_list(tensors, "vstack")
  local promoted = {}
  for index = 1, #tensors do promoted[index] = numlua.atleast_2d(tensors[index]) end
  return numlua.concatenate(promoted, 1)
end

numlua.row_stack = numlua.vstack

function numlua.hstack(tensors)
  tensors = check_tensor_list(tensors, "hstack")
  local promoted = {}
  local all_vectors = true
  for index = 1, #tensors do
    promoted[index] = numlua.atleast_1d(tensors[index])
    if promoted[index]:dim() ~= 1 then all_vectors = false end
  end
  if all_vectors then
    return numlua.concatenate(promoted, 1)
  end
  for index = 1, #promoted do
    if promoted[index]:dim() < 2 then
      error("numlua.hstack: mixed 1-D and N-D inputs are not supported", 2)
    end
  end
  return numlua.concatenate(promoted, 2)
end

function numlua.dstack(tensors)
  tensors = check_tensor_list(tensors, "dstack")
  local promoted = {}
  for index = 1, #tensors do promoted[index] = numlua.atleast_3d(tensors[index]) end
  return numlua.concatenate(promoted, 3)
end

function numlua.column_stack(tensors)
  tensors = check_tensor_list(tensors, "column_stack")
  local columns = {}
  for index = 1, #tensors do
    local value = tensors[index]
    if value:dim() == 0 then
      columns[index] = value:reshape(1, 1)
    elseif value:dim() == 1 then
      columns[index] = value:reshape(value:numel(), 1)
    elseif value:dim() == 2 then
      columns[index] = value
    else
      error("numlua.column_stack expects inputs with rank at most 2", 2)
    end
  end
  return numlua.concatenate(columns, 2)
end

-- block assembles nested rows of 2-D tensors: inner rows concatenate on axis
-- 2, then the rows concatenate on axis 1.
function numlua.block(rows)
  if type(rows) ~= "table" or #rows == 0 then
    error("numlua.block expects a non-empty nested table", 2)
  end
  local expected_ndim
  local function numeric_table(value)
    if type(value) ~= "table" or #value == 0 then return false end
    local first = value[1]
    if type(first) == "number" or type(first) == "boolean" then
      return true
    end
    if type(first) == "table" then
      local first_item = first[1]
      return type(first_item) == "number" or type(first_item) == "boolean"
    end
    return false
  end
  local function parse_node(value)
    if torch.is_tensor(value) then
      if value:dim() < 2 then
        error("numlua.block expects at least 2-D blocks", 2)
      end
      if expected_ndim == nil then
        expected_ndim = value:dim()
      elseif value:dim() ~= expected_ndim then
        error("numlua.block expects blocks with the same rank", 2)
      end
      return { leaf = value, depth = 0 }
    end
    if type(value) ~= "table" then
      error("numlua.block expects tensor or table blocks", 2)
    end
    if #value == 0 then
      error("numlua.block expects non-empty block rows", 2)
    end
    if numeric_table(value) then
      local ok, converted = pcall(torch.tensor, value)
      if not ok then
        error("numlua.block expects 2-D blocks", 2)
      end
      if converted:dim() < 2 then
        error("numlua.block expects at least 2-D blocks", 2)
      end
      if expected_ndim == nil then
        expected_ndim = converted:dim()
      elseif converted:dim() ~= expected_ndim then
        error("numlua.block expects blocks with the same rank", 2)
      end
      return { leaf = converted, depth = 0 }
    end
    local children = {}
    local child_depth
    for index = 1, #value do
      local child = parse_node(value[index])
      if child_depth == nil then
        child_depth = child.depth
      elseif child.depth ~= child_depth then
        error("numlua.block expects uniform block nesting", 2)
      end
      children[index] = child
    end
    return { children = children, depth = child_depth + 1 }
  end
  local root = parse_node(rows)
  local function assemble(node)
    if node.leaf ~= nil then return node.leaf end
    local ndim = expected_ndim
    local axis = ndim - node.depth + 1
    if axis < 1 then
      error("numlua.block: block nesting exceeds block rank", 2)
    end
    local tensors = {}
    for index = 1, #node.children do
      tensors[index] = assemble(node.children[index])
    end
    local reference = tensors[1]
    for index = 2, #tensors do
      for dim = 1, ndim do
        if dim ~= axis and tensors[index]:size(dim) ~= reference:size(dim) then
          if ndim == 2 and node.depth == 2 and axis == 1 and dim == 2 then
            error("numlua.block: every row must have the same total width", 2)
          end
          error(string.format(
            "numlua.block: block shapes do not align along axis %d", axis), 2)
        end
      end
    end
    return numlua.concatenate(tensors, axis)
  end
  return assemble(root)
end

numlua._block_leaf_table = function(value)
  if type(value) ~= "table" or #value == 0 then return false end
  local first = value[1]
  if type(first) == "number" or type(first) == "boolean" then return true end
  if type(first) == "table" then
    local first_item = first[1]
    return type(first_item) == "number" or type(first_item) == "boolean"
  end
  return false
end

function numlua.bmat(obj)
  if type(obj) ~= "table" then
    if torch.is_tensor(obj) or type(obj) == "number" or
        type(obj) == "boolean" then
      return numlua.atleast_2d(obj)
    end
    error("numlua.bmat expects a tensor, number, or nested block table", 2)
  end
  if #obj == 0 then
    error("numlua.bmat expects a non-empty nested table", 2)
  end
  local function convert(value)
    if torch.is_tensor(value) then
      return numlua.atleast_2d(value)
    end
    if type(value) == "number" or type(value) == "boolean" then
      return numlua.atleast_2d(torch.tensor(value))
    end
    if type(value) ~= "table" then
      error("numlua.bmat expects numeric or tensor blocks", 2)
    end
    if #value == 0 then
      error("numlua.bmat expects non-empty block rows", 2)
    end
    if numlua._block_leaf_table(value) then
      local ok, converted = pcall(torch.tensor, value)
      if not ok then
        error("numlua.bmat: block table is not numeric", 2)
      end
      return numlua.atleast_2d(converted)
    end
    local result = {}
    for index = 1, #value do result[index] = convert(value[index]) end
    return result
  end
  local converted = convert(obj)
  if torch.is_tensor(converted) then return converted end
  return numlua.block(converted)
end

function numlua.asmatrix(data, dtype)
  local opts
  if dtype ~= nil then
    if type(dtype) == "table" then opts = dtype
    elseif type(dtype) == "string" or type(dtype) == "number" then
      opts = { dtype = dtype }
    else
      error("numlua.asmatrix: dtype must be a dtype name, id, or table", 2)
    end
  end
  local t = numlua.asarray(data, opts)
  if t:dim() == 0 then
    return t:reshape({ 1, 1 })
  end
  if t:dim() == 1 then
    return t:reshape({ 1, t:size(1) })
  end
  if t:dim() > 2 then
    error("numlua.asmatrix: input must be at most 2-D", 2)
  end
  return t
end
numlua.mat = numlua.asmatrix

function numlua.disp(obj, max_line_width, precision, suppress_small)
  local options = {}
  if max_line_width ~= nil then options.max_line_width = max_line_width end
  if precision ~= nil then options.precision = precision end
  if suppress_small ~= nil and type(suppress_small) ~= "boolean" then
    error("numlua.disp: suppress_small must be a boolean or nil", 2)
  end
  print(numlua.array2string(obj, options))
  return nil
end

-- append(arr, values[, axis]) always returns a new tensor.  With no axis both
-- operands are flattened first; values are cast to the input dtype.
function numlua.append(arr, values, axis)
  arr = shape_array_like(arr, "append")
  local extra
  if torch.is_tensor(values) then
    extra = values
  elseif type(values) == "table" then
    local ok, converted = pcall(torch.tensor, values)
    if not ok then
      error("numlua.append: values are not numeric: " .. tostring(converted), 2)
    end
    local function visit(value)
      if type(value) == "number" then
        return value % 1 == 0, false
      elseif type(value) == "boolean" then
        return true, true
      elseif type(value) == "table" then
        local all_integer, all_boolean = true, true
        for index = 1, #value do
          local integer, boolean = visit(value[index])
          if not integer then all_integer = false end
          if not boolean then all_boolean = false end
        end
        return all_integer, all_boolean
      end
      return false, false
    end
    local all_integer, all_boolean = visit(values)
    if all_boolean then
      converted = converted:to("bool")
    elseif all_integer then
      converted = converted:to("int64")
    end
    extra = converted
  elseif type(values) == "number" then
    extra = torch.tensor(values)
  else
    error("numlua.append expects values to be a tensor, table, or number", 2)
  end
  local promoted = numlua.result_type(arr:dtype(), extra:dtype())
  if arr:dtype() ~= promoted then arr = arr:to(promoted) end
  if extra:dtype() ~= promoted then extra = extra:to(promoted) end
  if axis == nil then
    return torch.cat({ arr:reshape(-1), extra:reshape(-1) }, 1)
  end
  check_axis(axis, "append")
  return torch.cat({ arr, extra }, axis)
end

-- ---------------------------------------------------------------------------
-- reductions
-- ---------------------------------------------------------------------------

function numlua.sum(t, axis, keepdims)
  t = shape_array_like(t, "sum")
  if type(axis) ~= "table" then
    check_axis(axis, "sum")
    check_keepdims(keepdims, "sum")
    return t:sum(axis, keepdims)
  end
  check_keepdims(keepdims, "sum")
  local axes = numlua._axes_util.normalize(axis, t:dim(), "sum")
  local result = t
  for index = 1, #axes do result = result:sum(axes[index], true) end
  if not keepdims then result = numlua._axes_util.squeeze_axes(result, axes) end
  return result
end

local function insert_position(obj, size, name)
  local value = obj
  if torch.is_tensor(obj) then
    if obj:numel() ~= 1 then
      error("numlua." .. name .. ": obj must be a scalar position", 2)
    end
    value = obj:item()
  elseif type(obj) == "table" then
    if #obj ~= 1 then
      error("numlua." .. name .. ": obj must be a scalar position", 2)
    end
    value = obj[1]
  end
  if type(value) ~= "number" or value % 1 ~= 0 then
    error("numlua." .. name .. ": obj must be an integer position", 2)
  end
  if value < 0 then value = size + value + 1 end
  if value < 1 or value > size + 1 then
    error(string.format(
      "numlua.%s: insert position %d is out of range for size %d",
      name, value, size), 2)
  end
  return value
end

local function insert_positions(obj, size, name)
  local raw
  if torch.is_tensor(obj) then
    raw = obj:reshape(-1):totable()
  elseif type(obj) == "table" and obj.__numlua_slice then
    local step = obj.step or 1
    local start = obj.start
    local stop = obj.stop
    local limit = size + 1
    if step > 0 then
      start = start == nil and 1 or start
      stop = stop == nil and limit or stop
    else
      start = start == nil and limit or start
      stop = stop == nil and 1 or stop
    end
    if start < 0 then start = size + start + 1 end
    if stop < 0 then stop = size + stop + 1 end
    if start < 1 or start > limit or stop < 1 or stop > limit then
      error("numlua." .. name .. ": slice bounds are out of range", 2)
    end
    raw = {}
    for index = start, stop, step do raw[#raw + 1] = index end
  elseif type(obj) == "table" then
    raw = obj
  else
    raw = { obj }
  end
  if #raw == 0 then
    error("numlua." .. name .. ": obj must not be empty", 2)
  end
  local positions = {}
  for index = 1, #raw do
    local value = raw[index]
    if type(value) ~= "number" or value % 1 ~= 0 then
      error("numlua." .. name .. ": positions must be integers", 2)
    end
    if value < 0 then value = size + value + 1 end
    if value < 1 or value > size + 1 then
      error(string.format(
        "numlua.%s: insert position %d is out of range for size %d",
        name, value, size), 2)
    end
    positions[index] = value
  end
  return positions
end

local function sorted_insertions(positions)
  local order = {}
  for index = 1, #positions do order[index] = index end
  table.sort(order, function(left, right)
    if positions[left] == positions[right] then return left < right end
    return positions[left] < positions[right]
  end)
  return order
end

local function insert_values(value, dtype, shape, scalar)
  if type(value) == "number" then
    if scalar then
      local fill = value
      local target = dtype
      if dtype == "bool" then fill, target = value ~= 0 and 1 or 0, "uint8" end
      local result = torch.full(shape, fill, { dtype = target })
      if dtype == "bool" then result = result:to("bool") end
      return result
    end
    return torch.tensor({ value }, { dtype = dtype })
  end
  local result
  if torch.is_tensor(value) then
    result = value
  elseif type(value) == "table" then
    local ok, converted = pcall(torch.tensor, value)
    if not ok then
      error("numlua.insert: values are not numeric: " .. tostring(converted), 2)
    end
    result = converted
  else
    error("numlua.insert expects values to be a tensor, table, or number", 2)
  end
  if result:dtype() ~= dtype then result = result:to(dtype) end
  return result
end

-- insert(arr, obj, values[, axis]) inserts at one 1-based position.  With no
-- axis both operands are flattened; with an axis, values must be a scalar, a
-- 1-D value for a 1-D input, or have the input rank with matching non-axis
-- dimensions.
function numlua.insert(arr, obj, values, axis)
  arr = shape_array_like(arr, "insert")
  local dim
  if axis ~= nil then
    check_axis(axis, "insert")
    local ndim = arr:dim()
    dim = axis > 0 and axis or ndim + axis + 1
    if dim < 1 or dim > ndim then
      error(string.format(
        "numlua.insert: axis %d is out of range for a %d-D tensor", axis, ndim), 2)
    end
  end
  local positions = insert_positions(obj, axis == nil and arr:numel()
    or arr:size(dim), "insert")
  if #positions == 1 then
    if axis == nil then
      local flat = arr:reshape(-1)
      local payload = insert_values(values, arr:dtype(), { 1 }, false)
      payload = payload:reshape(-1)
      return torch.cat({
        flat:narrow(1, 1, positions[1] - 1),
        payload,
        flat:narrow(1, positions[1], flat:numel() - positions[1] + 1),
      }, 1)
    end
    check_axis(axis, "insert")
    local ndim = arr:dim()
    local dim = axis > 0 and axis or ndim + axis + 1
    if dim < 1 or dim > ndim then
      error(string.format(
        "numlua.insert: axis %d is out of range for a %d-D tensor", axis, ndim), 2)
    end
    local size = arr:size(dim)
    local payload
    if type(values) == "number" then
      local shape = arr:sizes()
      shape[dim] = 1
      payload = insert_values(values, arr:dtype(), shape, true)
    else
      payload = insert_values(values, arr:dtype(), nil, false)
      if payload:dim() ~= ndim then
        error("numlua.insert: values must match the input rank when axis is " ..
          "given", 2)
      end
      for index = 1, ndim do
        if index ~= dim and payload:size(index) ~= arr:size(index) then
          error("numlua.insert: values shape does not match the input", 2)
        end
      end
    end
    return torch.cat({
      arr:narrow(dim, 1, positions[1] - 1),
      payload,
      arr:narrow(dim, positions[1], size - positions[1] + 1),
    }, dim)
  end

  local order = sorted_insertions(positions)
  if axis == nil then
    local flat = arr:reshape(-1)
    local payload = insert_values(values, arr:dtype(), { 1 }, false)
      :reshape(-1)
    if type(values) == "number" then
      payload = payload:reshape({ 1 }):expand({ #positions }):clone()
    elseif payload:numel() ~= #positions then
      error("numlua.insert: values length must match the number of positions",
        2)
    end
    local parts, cursor = {}, 1
    for slot = 1, #order do
      local original = order[slot]
      local position = positions[original]
      if position > cursor then
        parts[#parts + 1] = flat:narrow(1, cursor, position - cursor)
      end
      parts[#parts + 1] = payload:narrow(1, original, 1)
      cursor = position
    end
    if cursor <= flat:numel() then
      parts[#parts + 1] = flat:narrow(1, cursor, flat:numel() - cursor + 1)
    end
    return torch.cat(parts, 1)
  end

  check_axis(axis, "insert")
  local ndim = arr:dim()
  local dim = axis > 0 and axis or ndim + axis + 1
  if dim < 1 or dim > ndim then
    error(string.format(
      "numlua.insert: axis %d is out of range for a %d-D tensor", axis, ndim), 2)
  end
  local size = arr:size(dim)
  local payload
  if type(values) == "number" then
    local shape = arr:sizes()
    shape[dim] = #positions
    payload = insert_values(values, arr:dtype(), shape, true)
  else
    payload = insert_values(values, arr:dtype(), nil, false)
    if payload:dim() ~= ndim then
      error("numlua.insert: values must match the input rank when axis is " ..
        "given", 2)
    end
    if payload:size(dim) ~= #positions and payload:size(dim) ~= 1 then
      error("numlua.insert: values axis length must match the number of " ..
        "positions", 2)
    end
    for index = 1, ndim do
      if index ~= dim and payload:size(index) ~= arr:size(index) then
        error("numlua.insert: values shape does not match the input", 2)
      end
    end
  end
  local parts, cursor = {}, 1
  for slot = 1, #order do
    local original = order[slot]
    local position = positions[original]
    if position > cursor then
      parts[#parts + 1] = arr:narrow(dim, cursor, position - cursor)
    end
    local source = payload:size(dim) == 1 and 1 or original
    parts[#parts + 1] = payload:narrow(dim, source, 1)
    cursor = position
  end
  if cursor <= size then
    parts[#parts + 1] = arr:narrow(dim, cursor, size - cursor + 1)
  end
  return torch.cat(parts, dim)
end

-- ATen refuses to infer an output dtype for mean() on integer/bool tensors.
-- Follow NumPy's convention there: promote non-floating input to float64,
-- then reduce.  Floating inputs keep their dtype.
function numlua.mean(t, axis, keepdims)
  t = shape_array_like(t, "mean")
  if type(axis) ~= "table" then
    check_axis(axis, "mean")
    check_keepdims(keepdims, "mean")
    if not t:is_floating_point() and not (t.is_complex and t:is_complex()) then
      t = t:to("float64")
    end
    return t:mean(axis, keepdims)
  end
  check_keepdims(keepdims, "mean")
  local axes = numlua._axes_util.normalize(axis, t:dim(), "mean")
  if not t:is_floating_point() and not (t.is_complex and t:is_complex()) then
    t = t:to("float64")
  end
  local count = 1
  for index = 1, #axes do count = count * t:size(axes[index]) end
  local result = numlua._axes_util.sum_keep(t, axes):div(count)
  if not keepdims then result = numlua._axes_util.squeeze_axes(result, axes) end
  return result
end

-- average follows np.average: an optional axis, optional weights (1-D along
-- the axis or the input's full shape), and a `returned` flag that also gives
-- the sum of weights.  The arithmetic delegates to ATen.
function numlua.average(t, axis, weights, returned, keepdims)
  t = shape_array_like(t, "average")
  if returned ~= nil and type(returned) ~= "boolean" then
    error("numlua.average: returned must be a boolean or nil", 2)
  end
  if keepdims ~= nil and type(keepdims) ~= "boolean" then
    error("numlua.average: keepdims must be a boolean or nil", 2)
  end
  local keep = keepdims == true
  if type(axis) == "table" then
    local axes = numlua._axes_util.normalize(axis, t:dim(), "average")
    if weights == nil then
      local value = numlua.mean(t, axis, keep)
      if not returned then return value end
      if t:dim() == 0 then
        return value, torch.tensor(1, { dtype = "float64" })
      end
      local ones = torch.ones(t:sizes(), { dtype = "float64" })
      return value, numlua.sum(ones, axis, keep)
    end
    if not torch.is_tensor(weights) then
      if type(weights) == "table" then
        local ok, converted = pcall(torch.tensor, weights)
        if not ok then
          error("numlua.average: weights are not numeric: " ..
            tostring(converted), 2)
        end
        weights = converted
      else
        error("numlua.average expects weights to be a tensor, table, or nil",
          2)
      end
    end
    if weights:dim() ~= t:dim() then
      error("numlua.average: weights must match the input shape when " ..
        "axis is a table", 2)
    end
    for index = 1, t:dim() do
      if weights:size(index) ~= t:size(index) then
        error("numlua.average: weights must match the input shape when " ..
          "axis is a table", 2)
      end
    end
    local denominator = numlua.sum(weights, axis, keep)
    if denominator:eq(0):any():item() then
      error("numlua.average: sum of weights must not be zero", 2)
    end
    local value = numlua.sum(t:mul(weights), axis, keep):div(denominator)
    if returned then return value, denominator end
    return value
  end
  axis = check_axis(axis, "average")
  local dim
  if axis ~= nil then
    local ndim = t:dim()
    dim = axis > 0 and axis or ndim + axis + 1
    if dim < 1 or dim > ndim then
      error(string.format(
        "numlua.average: axis %d is out of range for a %d-D tensor",
        axis, ndim), 2)
    end
  end

  if weights == nil then
    local value = numlua.mean(t, axis, keep)
    if not returned then return value end
    if t:dim() == 0 then
      return value, torch.tensor(1, { dtype = "float64" })
    end
    local ones = torch.ones(t:sizes(), { dtype = "float64" })
    return value, numlua.sum(ones, axis, keep)
  end

  if not torch.is_tensor(weights) then
    if type(weights) == "table" then
      local ok, converted = pcall(torch.tensor, weights)
      if not ok then
        error("numlua.average: weights are not numeric: " ..
          tostring(converted), 2)
      end
      weights = converted
    else
      error("numlua.average expects weights to be a tensor, table, or nil", 2)
    end
  end

  if dim == nil then
    for index = 1, t:dim() do
      if weights:dim() ~= t:dim() or weights:size(index) ~= t:size(index) then
        error("numlua.average: weights must match the input shape when " ..
          "axis is omitted", 2)
      end
    end
  else
    if weights:dim() == 1 then
      if weights:size(1) ~= t:size(dim) then
        error(string.format(
          "numlua.average: weights have %d elements but axis %d has size %d",
          weights:size(1), dim, t:size(dim)), 2)
      end
      local shape = {}
      for index = 1, t:dim() do shape[index] = 1 end
      shape[dim] = t:size(dim)
      weights = weights:reshape(shape):expand(t:sizes())
    elseif weights:dim() == t:dim() then
      for index = 1, t:dim() do
        if weights:size(index) ~= t:size(index) then
          error("numlua.average: weights shape does not match the input", 2)
        end
      end
    else
      error("numlua.average: weights must be 1-D or match the input rank", 2)
    end
  end

  local denominator = numlua.sum(weights, dim, keep)
  if denominator:eq(0):any():item() then
    error("numlua.average: sum of weights must not be zero", 2)
  end
  local value = numlua.sum(t:mul(weights), dim, keep):div(denominator)
  if returned then return value, denominator end
  return value
end

local function covariance_matrix(value, name, rowvar)
  local matrix
  if torch.is_tensor(value) then
    matrix = value
  elseif type(value) == "table" then
    local ok, converted = pcall(torch.tensor, value)
    if not ok then
      error("numlua." .. name .. ": input is not numeric: " ..
        tostring(converted), 2)
    end
    matrix = converted
  else
    error("numlua." .. name .. " expects a tensor or table", 2)
  end
  if matrix:dim() == 1 then
    matrix = matrix:reshape(1, matrix:numel())
  elseif matrix:dim() == 2 then
    if not rowvar then matrix = matrix:t() end
  else
    error("numlua." .. name .. " expects a 1-D or 2-D input", 2)
  end
  local complex = matrix.is_complex and matrix:is_complex()
  if not matrix:is_floating_point() and not complex then
    matrix = matrix:to("float64")
  end
  return matrix
end

-- cov follows np.cov's rowvar/default ddof behavior (sample covariance with
-- ddof = 1).  Optional y observations are stacked as additional variables.
function numlua.cov(m, y, rowvar, ddof, fweights, aweights)
  m = shape_array_like(m, "cov")
  if y ~= nil then y = shape_array_like(y, "cov") end
  if rowvar == nil then rowvar = true end
  if type(rowvar) ~= "boolean" then
    error("numlua.cov: rowvar must be a boolean or nil", 2)
  end
  ddof = ddof == nil and 1 or ddof
  if type(ddof) ~= "number" or ddof ~= ddof or
      ddof == math.huge or ddof == -math.huge then
    error("numlua.cov: ddof must be a finite number", 2)
  end
  local data = covariance_matrix(m, "cov", rowvar)
  if y ~= nil then
    local extra = covariance_matrix(y, "cov", rowvar)
    if extra:size(2) ~= data:size(2) then
      error("numlua.cov: m and y must have the same number of observations", 2)
    end
    data = torch.cat({ data, extra }, 1)
  end
  local count = data:size(2)
  if count == 0 then
    error("numlua.cov needs at least one observation", 2)
  end
  local function weight_vector(value, label, integer_only)
    if value == nil then return nil end
    local weights
    if torch.is_tensor(value) then
      weights = value:to("float64")
    else
      local ok
      ok, weights = pcall(torch.tensor, value, { dtype = "float64" })
      if not ok then weights = nil end
    end
    if weights == nil or weights:dim() ~= 1 or weights:numel() ~= count then
      error("numlua.cov: " .. label .. " must be 1-D and match observations",
        2)
    end
    if weights:min():item() < 0 then
      error("numlua.cov: " .. label .. " must be non-negative", 2)
    end
    if integer_only then
      for _, value in ipairs(weights:totable()) do
        if value % 1 ~= 0 then
          error("numlua.cov: fweights must be integers", 2)
        end
      end
    end
    return weights
  end
  local frequency = weight_vector(fweights, "fweights", true)
  local analytic = weight_vector(aweights, "aweights", false)
  local complex = data.is_complex and data:is_complex()
  if frequency == nil and analytic == nil then
    local centered = data:sub(data:mean(2, true))
    local right = complex and centered:conj():t() or centered:t()
    local result = centered:matmul(right):div(count - ddof)
    if result:numel() == 1 then return result:reshape({}) end
    return result
  end
  if not complex then data = data:to("float64") end
  local weights = frequency or torch.ones(count, { dtype = "float64" })
  if analytic ~= nil then weights = weights:mul(analytic) end
  local total = weights:sum():item()
  if total <= 0 then
    error("numlua.cov: weights must have positive sum", 2)
  end
  local product_weights = complex and weights:to(data:dtype()) or weights
  local mean = data:matmul(product_weights:reshape({ count, 1 })):div(total)
  local centered = data:sub(mean)
  local weighted = centered:mul(
    complex and weights:to(data:dtype()):reshape({ 1, count })
    or weights:reshape({ 1, count }))
  local numerator = weighted:matmul(
    complex and centered:conj():t() or centered:t())
  local denominator
  if analytic ~= nil then
    denominator = total - ddof * weights:mul(analytic):sum():item() / total
  else
    denominator = total - ddof
  end
  local result = numerator:div(denominator)
  if result:numel() == 1 then return result:reshape({}) end
  return result
end

-- corrcoef normalizes cov() by the per-variable standard deviations and
-- clips round-off to [-1, 1].
function numlua.corrcoef(m, y, rowvar)
  local covariance = numlua.cov(m, y, rowvar, 1)
  if covariance:dim() == 0 then
    return covariance:div(covariance)
  end
  local deviation = numlua.diagonal(covariance):sqrt()
  local denominator = deviation:outer(deviation)
  local result = covariance:div(denominator)
  if result.is_complex and result:is_complex() then
    return torch.complex(result:real():clamp(-1, 1),
      result:imag():clamp(-1, 1))
  end
  return result:clamp(-1, 1)
end

-- prod follows the same axis/keepdims rules as sum.  luatorch/ATen performs
-- the reduction, including the empty-reduction identity of 1.
function numlua.prod(t, axis, keepdims)
  t = shape_array_like(t, "prod")
  if type(axis) ~= "table" then
    check_axis(axis, "prod")
    check_keepdims(keepdims, "prod")
    return t:prod(axis, keepdims)
  end
  check_keepdims(keepdims, "prod")
  local axes = numlua._axes_util.normalize(axis, t:dim(), "prod")
  local result = t
  for index = 1, #axes do result = result:prod(axes[index], true) end
  if not keepdims then result = numlua._axes_util.squeeze_axes(result, axes) end
  return result
end

numlua._reduce_util = {}

function numlua._reduce_util.extreme(t, axis, keepdims, maximum)
  if axis == nil then
    local sorted = numlua.sort(t:reshape(-1))
    if sorted:numel() == 0 then
      error("numlua." .. (maximum and "max" or "min") ..
        ": cannot reduce an empty tensor", 2)
    end
    local position = maximum and sorted:numel() or 1
    local value = sorted:select(1, position)
    if keepdims then
      local shape = {}
      for index = 1, t:dim() do shape[index] = 1 end
      value = value:reshape(shape)
    end
    return value
  end
  local sorted = numlua.sort(t, axis)
  if sorted:size(axis) == 0 then
    error("numlua." .. (maximum and "max" or "min") ..
      ": cannot reduce an empty axis", 2)
  end
  local position = maximum and sorted:size(axis) or 1
  local value = sorted:select(axis, position)
  if keepdims then value = value:unsqueeze(axis) end
  return value
end

function numlua._reduce_util.arg_extreme(t, axis, keepdims, maximum, name)
  local flat = axis == nil and t:reshape(-1) or t
  local indices = axis == nil and numlua.argsort(flat)
    or numlua.argsort(flat, axis)
  if axis == nil then
    if indices:numel() == 0 then
      error("numlua." .. name .. ": cannot reduce an empty tensor", 2)
    end
    local position = maximum and indices:numel() or 1
    return indices:select(1, position)
  end
  if indices:size(axis) == 0 then
    error("numlua." .. name .. ": cannot reduce an empty axis", 2)
  end
  local position = maximum and indices:size(axis) or 1
  local index = indices:select(axis, position)
  if keepdims then index = index:unsqueeze(axis) end
  return index
end

function numlua._reduce_util.complex_maximum(left, right)
  local a, b = numlua.broadcast_arrays(left, right)
  local ar, ai = a:real(), a:imag()
  local br, bi = b:real(), b:imag()
  local greater = ar:gt(br):logical_or(
    ar:eq(br):logical_and(ai:ge(bi)))
  return numlua.where(greater, a, b)
end

function numlua._reduce_util.complex_minimum(left, right)
  local a, b = numlua.broadcast_arrays(left, right)
  local ar, ai = a:real(), a:imag()
  local br, bi = b:real(), b:imag()
  local less = ar:lt(br):logical_or(
    ar:eq(br):logical_and(ai:le(bi)))
  return numlua.where(less, a, b)
end

function numlua._reduce_util.complex_bound(tensor, bound, dtype, real_dtype)
  local value = torch.is_tensor(bound) and bound or torch.tensor(bound)
  if value:dtype() ~= dtype then
    if value.is_complex and value:is_complex() then
      value = value:to(dtype)
    else
      local real = value:to(real_dtype)
      value = torch.complex(real, torch.zeros_like(real))
    end
  end
  return value
end

function numlua._reduce_util.complex_fill(value, real_dtype)
  return torch.complex(
    torch.tensor(value, { dtype = real_dtype }),
    torch.tensor(value, { dtype = real_dtype }))
end

function numlua.max(t, axis, keepdims)
  t = shape_array_like(t, "max")
  if type(axis) == "table" then
    check_keepdims(keepdims, "max")
    local axes = numlua._axes_util.normalize(axis, t:dim(), "max")
    local result = t
    for index = 1, #axes do result = numlua.max(result, axes[index], true) end
    if not keepdims then
      result = numlua._axes_util.squeeze_axes(result, axes)
    end
    return result
  end
  check_axis(axis, "max")
  check_keepdims(keepdims, "max")
  if t.is_complex and t:is_complex() then
    return numlua._reduce_util.extreme(t, axis, keepdims, true)
  end
  -- luatorch returns (values, indices) for a dimensional max; numlua's max
  -- returns values only.  Use numlua.argmax/argmin for indices.
  return (t:max(axis, keepdims))
end

function numlua.min(t, axis, keepdims)
  t = shape_array_like(t, "min")
  if type(axis) == "table" then
    check_keepdims(keepdims, "min")
    local axes = numlua._axes_util.normalize(axis, t:dim(), "min")
    local result = t
    for index = 1, #axes do result = numlua.min(result, axes[index], true) end
    if not keepdims then
      result = numlua._axes_util.squeeze_axes(result, axes)
    end
    return result
  end
  check_axis(axis, "min")
  check_keepdims(keepdims, "min")
  if t.is_complex and t:is_complex() then
    return numlua._reduce_util.extreme(t, axis, keepdims, false)
  end
  return (t:min(axis, keepdims))
end

function numlua.top_k(t, k, options)
  t = shape_array_like(t, "top_k")
  if options ~= nil and type(options) ~= "table" then
    error("numlua.top_k: options must be a table or nil", 2)
  end
  options = options or {}
  for key in pairs(options) do
    if key ~= "axis" and key ~= "mode" and key ~= "sorted" then
      error("numlua.top_k: unknown option '" .. tostring(key) .. "'", 2)
    end
  end
  if type(k) ~= "number" or k ~= k or k % 1 ~= 0 or k < 0 then
    error("numlua.top_k: k must be a non-negative integer", 2)
  end
  if t:dim() == 0 then
    error("numlua.top_k: input must be at least 1-D", 2)
  end
  local dim
  if options.axis == nil then
    dim = t:dim()
  else
    local value = options.axis
    if type(value) ~= "number" or value ~= value or value % 1 ~= 0 or
        value == 0 then
      error("numlua.top_k: axis must be a non-zero integer or nil", 2)
    end
    dim = value > 0 and value or t:dim() + value + 1
    if dim < 1 or dim > t:dim() then
      error("numlua.top_k: axis is out of range", 2)
    end
  end
  local size = t:size(dim)
  if k > size then
    error("numlua.top_k: k must not exceed the selected axis size", 2)
  end
  local mode = options.mode == nil and "largest" or options.mode
  if mode ~= "largest" and mode ~= "smallest" then
    error("numlua.top_k: mode must be 'largest' or 'smallest'", 2)
  end
  if options.sorted ~= nil and type(options.sorted) ~= "boolean" then
    error("numlua.top_k: sorted must be a boolean or nil", 2)
  end
  if k == 0 then
    local shape = t:sizes()
    shape[dim] = 0
    return torch.empty(shape, { dtype = t:dtype() }),
      torch.empty(shape, { dtype = "int64" })
  end
  local indices = numlua.argsort(t, dim, mode == "largest")
  local top_indices = indices:narrow(dim, 1, k)
  local values = numlua.take_along_axis(t, top_indices, dim)
  return values, top_indices
end

function numlua.minmax(t, axis, keepdims)
  t = shape_array_like(t, "minmax")
  if type(axis) ~= "table" then
    local minimum = numlua.min(t, axis, keepdims)
    local maximum = numlua.max(t, axis, keepdims)
    return minimum, maximum
  end
  check_keepdims(keepdims, "minmax")
  local axes = numlua._axes_util.normalize(axis, t:dim(), "minmax")
  local minimum, maximum = t, t
  for index = 1, #axes do
    minimum = numlua.min(minimum, axes[index], true)
    maximum = numlua.max(maximum, axes[index], true)
  end
  if not keepdims then
    minimum = numlua._axes_util.squeeze_axes(minimum, axes)
    maximum = numlua._axes_util.squeeze_axes(maximum, axes)
  end
  return minimum, maximum
end

-- NumPy's peak-to-peak range is max - min over the same axis.  bool input is
-- cast to int64 first because ATen (like NumPy's subtraction ufunc) does not
-- define bool subtraction; the result is an int64 tensor.
function numlua.ptp(t, axis, keepdims)
  t = shape_array_like(t, "ptp")
  if type(axis) ~= "table" then check_axis(axis, "ptp") end
  check_keepdims(keepdims, "ptp")
  if t:dtype() == "bool" then
    t = t:to("int64")
  end
  if type(axis) == "table" then
    local minimum, maximum = numlua.minmax(t, axis, keepdims)
    return maximum:sub(minimum)
  end
  return numlua.max(t, axis, keepdims):sub(numlua.min(t, axis, keepdims))
end

-- Number of elements reduced along one axis.  ddof denominators need this;
-- ATen's var/std only expose the unbiased 0/1 flag, so other ddof values are
-- handled by the sum-of-squared-deviations formula below.
local function reduction_count(t, axis, name)
  if axis == nil then
    return t:numel()
  end
  local ndim = t:dim()
  local normalized = axis > 0 and axis or ndim + axis + 1
  if normalized < 1 or normalized > ndim then
    error(string.format(
      "numlua.%s: axis %d is out of range for a %d-D tensor",
      name, axis, ndim), 3)
  end
  return t:size(normalized)
end

local function check_ddof(ddof, name)
  if ddof == nil then
    return 0
  end
  if type(ddof) ~= "number" or ddof ~= ddof or
      ddof == math.huge or ddof == -math.huge then
    error(string.format(
      "numlua.%s: ddof must be a finite number or nil, got %s",
      name, tostring(ddof)), 3)
  end
  return ddof
end

-- NumPy's var/std default to ddof = 0 (population variance), unlike
-- luatorch's unbiased default.  Integer and bool input promotes to float64,
-- matching mean().
local function variance(t, axis, keepdims, ddof, name)
  ddof = check_ddof(ddof, name)
  if t.is_complex and t:is_complex() then
    local real_dtype = t:dtype() == "complex64" and "float32" or "float64"
    if type(axis) == "table" then
      local axes = numlua._axes_util.normalize(axis, t:dim(), name)
      local count = 1
      for index = 1, #axes do count = count * t:size(axes[index]) end
      local mean = numlua._axes_util.sum_keep(t, axes):div(count)
      local difference = t:sub(mean)
      local total = numlua._axes_util.sum_keep(
        difference:abs():pow(2), axes)
      local result = total:div(count - ddof):to(real_dtype)
      if not keepdims then
        result = numlua._axes_util.squeeze_axes(result, axes)
      end
      return result
    end
    if axis ~= nil then check_axis(axis, name) end
    local count = reduction_count(t, axis, name)
    local mean = t:mean(axis, true)
    local difference = t:sub(mean)
    local total = difference:abs():pow(2):sum(axis, keepdims)
    return total:div(count - ddof):to(real_dtype)
  end
  if not t:is_floating_point() then
    t = t:to("float64")
  end
  if type(axis) == "table" then
    local axes = numlua._axes_util.normalize(axis, t:dim(), name)
    local count = 1
    for index = 1, #axes do count = count * t:size(axes[index]) end
    local mean = numlua._axes_util.sum_keep(t, axes):div(count)
    local difference = t:sub(mean)
    local total = numlua._axes_util.sum_keep(difference:mul(difference), axes)
    local result = total:div(count - ddof)
    if not keepdims then
      result = numlua._axes_util.squeeze_axes(result, axes)
    end
    return result
  end
  if ddof == 0 or ddof == 1 then
    return t:var(axis, ddof == 1, keepdims)
  end
  local count = reduction_count(t, axis, name)
  local mean = t:mean(axis, true)
  local difference = t:sub(mean)
  return difference:mul(difference):sum(axis, keepdims):div(count - ddof)
end

function numlua.var(t, axis, keepdims, ddof)
  t = shape_array_like(t, "var")
  if type(axis) ~= "table" then check_axis(axis, "var") end
  check_keepdims(keepdims, "var")
  return variance(t, axis, keepdims, ddof, "var")
end

function numlua.std(t, axis, keepdims, ddof)
  t = shape_array_like(t, "std")
  if type(axis) ~= "table" then check_axis(axis, "std") end
  check_keepdims(keepdims, "std")
  return variance(t, axis, keepdims, ddof, "std"):sqrt()
end

-- NaN-aware reductions.  IEEE NaN is the only value not equal to itself, so
-- the comparison kernel supplies the mask without a native predicate.  These
-- follow NumPy's ignore-NaN semantics: nansum treats NaN as zero, the other
-- reductions count only valid values, and an all-NaN slice yields NaN.
local function nan_mask(t)
  return t:ne(t)
end

local function valid_nan_count(t, axis, keepdims)
  return nan_mask(t):logical_not():to("float64"):sum(axis, keepdims)
end

function numlua.nansum(t, axis, keepdims)
  t = shape_array_like(t, "nansum")
  if type(axis) ~= "table" then check_axis(axis, "nansum") end
  check_keepdims(keepdims, "nansum")
  local complex = t.is_complex and t:is_complex()
  if not t:is_floating_point() and not complex then
    return numlua.sum(t, axis, keepdims)
  end
  local masked = t:masked_fill(nan_mask(t), 0)
  if type(axis) == "table" then
    return numlua.sum(masked, axis, keepdims)
  end
  return masked:sum(axis, keepdims)
end

-- nanprod treats every NaN as the multiplicative identity, so all-NaN slices
-- produce 1, matching NumPy.  Non-floating input has no NaNs and uses prod.
function numlua.nanprod(t, axis, keepdims)
  t = shape_array_like(t, "nanprod")
  if type(axis) ~= "table" then check_axis(axis, "nanprod") end
  check_keepdims(keepdims, "nanprod")
  local complex = t.is_complex and t:is_complex()
  if not t:is_floating_point() and not complex then
    return numlua.prod(t, axis, keepdims)
  end
  local fill = 1
  if complex then
    local real_dtype = t:dtype() == "complex64" and "float32" or "float64"
    fill = torch.complex(
      torch.tensor(1, { dtype = real_dtype }),
      torch.tensor(0, { dtype = real_dtype }))
  end
  local masked = t:masked_fill(nan_mask(t), fill)
  if type(axis) == "table" then
    return numlua.prod(masked, axis, keepdims)
  end
  return masked:prod(axis, keepdims)
end

function numlua.nanmean(t, axis, keepdims)
  t = shape_array_like(t, "nanmean")
  if type(axis) ~= "table" then check_axis(axis, "nanmean") end
  check_keepdims(keepdims, "nanmean")
  local complex = t.is_complex and t:is_complex()
  if not t:is_floating_point() and not complex then
    return numlua.mean(t, axis, keepdims)
  end
  if type(axis) == "table" then
    local axes = numlua._axes_util.normalize(axis, t:dim(), "nanmean")
    local missing = nan_mask(t)
    local cleaned = t:masked_fill(missing, 0)
    local total = numlua._axes_util.sum_keep(cleaned, axes)
    local count = numlua._axes_util.sum_keep(
      missing:logical_not():to("float64"), axes)
    if not complex then count = count:to(t:dtype()) end
    local result = total:div(count)
    if not keepdims then
      result = numlua._axes_util.squeeze_axes(result, axes)
    end
    return result
  end
  local total = t:masked_fill(nan_mask(t), 0):sum(axis, keepdims)
  local count = valid_nan_count(t, axis, keepdims)
  if not complex then count = count:to(t:dtype()) end
  return total:div(count)
end

local function nan_extremum(t, axis, keepdims, minimum, name)
  t = shape_array_like(t, name)
  if type(axis) ~= "table" then check_axis(axis, name) end
  check_keepdims(keepdims, name)
  if t.is_complex and t:is_complex() then
    local real_dtype = t:dtype() == "complex64" and "float32" or "float64"
    local missing = numlua.isnan(t)
    local fill = numlua._reduce_util.complex_fill(
      minimum and math.huge or -math.huge, real_dtype)
    local nan_value = numlua._reduce_util.complex_fill(0 / 0, real_dtype)
    if type(axis) == "table" then
      local axes = numlua._axes_util.normalize(axis, t:dim(), name)
      local cleaned = t:masked_fill(missing, fill)
      local valid = missing:logical_not():to("float64")
      local result = cleaned
      for index = 1, #axes do
        local dim = axes[index]
        result = minimum and numlua.min(result, dim, true)
          or numlua.max(result, dim, true)
        valid = numlua._axes_util.sum_keep(valid, { dim })
      end
      result = result:masked_fill(valid:eq(0), nan_value)
      if not keepdims then
        result = numlua._axes_util.squeeze_axes(result, axes)
      end
      return result
    end
    local cleaned = t:masked_fill(missing, fill)
    local result = minimum and numlua.min(cleaned, axis, keepdims)
      or numlua.max(cleaned, axis, keepdims)
    local count = missing:logical_not():sum(axis, keepdims)
    return result:masked_fill(count:eq(0), nan_value)
  end
  if type(axis) == "table" then
    local axes = numlua._axes_util.normalize(axis, t:dim(), name)
    if not t:is_floating_point() then
      local result = t
      for index = 1, #axes do
        result = minimum and numlua.min(result, axes[index], true)
          or numlua.max(result, axes[index], true)
      end
      if not keepdims then
        result = numlua._axes_util.squeeze_axes(result, axes)
      end
      return result
    end
    local fill = minimum and math.huge or -math.huge
    local missing = nan_mask(t)
    local cleaned = t:masked_fill(missing, fill)
    local result = cleaned
    local valid = missing:logical_not():to("float64")
    for index = 1, #axes do
      local dim = axes[index]
      result = minimum and numlua.min(result, dim, true)
        or numlua.max(result, dim, true)
      valid = numlua._axes_util.sum_keep(valid, { dim })
    end
    result = result:masked_fill(valid:eq(0), 0 / 0)
    if not keepdims then
      result = numlua._axes_util.squeeze_axes(result, axes)
    end
    return result
  end
  if not t:is_floating_point() then
    return minimum and numlua.min(t, axis, keepdims)
      or numlua.max(t, axis, keepdims)
  end
  local fill = minimum and math.huge or -math.huge
  local cleaned = t:masked_fill(nan_mask(t), fill)
  local result = minimum and cleaned:min(axis, keepdims)
    or cleaned:max(axis, keepdims)
  local empty = valid_nan_count(t, axis, keepdims):eq(0)
  return result:masked_fill(empty, 0 / 0)
end

function numlua.nanmin(t, axis, keepdims)
  return nan_extremum(t, axis, keepdims, true, "nanmin")
end

function numlua.nanmax(t, axis, keepdims)
  return nan_extremum(t, axis, keepdims, false, "nanmax")
end

local function nan_variance(t, axis, keepdims, ddof, name)
  ddof = check_ddof(ddof, name)
  local complex = t.is_complex and t:is_complex()
  if complex then
    local real_dtype = t:dtype() == "complex64" and "float32" or "float64"
    local missing = nan_mask(t)
    local valid = missing:logical_not()
    if type(axis) == "table" then
      local axes = numlua._axes_util.normalize(axis, t:dim(), name)
      local cleaned = t:masked_fill(missing, 0)
      local total_values = numlua._axes_util.sum_keep(cleaned, axes)
      local count = numlua._axes_util.sum_keep(valid:to("float64"), axes)
      local mean = total_values:div(count)
      local difference = t:sub(mean)
      local magnitude = difference:abs():pow(2):masked_fill(missing, 0)
      local total = numlua._axes_util.sum_keep(magnitude, axes)
      local result = total:div(count:sub(ddof)):to(real_dtype)
      result = result:masked_fill(count:eq(0), 0 / 0)
      if not keepdims then
        result = numlua._axes_util.squeeze_axes(result, axes)
      end
      return result
    end
    local mean = numlua.nanmean(t, axis, true)
    local difference = t:sub(mean)
    local magnitude = difference:abs():pow(2):masked_fill(missing, 0)
    local total = magnitude:sum(axis, keepdims)
    local count = valid:to("float64"):sum(axis, keepdims)
    local result = total:div(count:sub(ddof)):to(real_dtype)
    return result:masked_fill(count:eq(0), 0 / 0)
  end
  if not t:is_floating_point() then
    t = t:to("float64")
  end
  local missing = nan_mask(t)
  local valid = missing:logical_not()
  if type(axis) == "table" then
    local axes = numlua._axes_util.normalize(axis, t:dim(), name)
    local cleaned = t:masked_fill(missing, 0)
    local total_values = numlua._axes_util.sum_keep(cleaned, axes)
    local count = numlua._axes_util.sum_keep(valid:to("float64"), axes)
    local mean = total_values:div(count)
    local difference = t:sub(mean)
    local total = numlua._axes_util.sum_keep(
      difference:mul(difference):masked_fill(missing, 0), axes)
    local result = total:div(count:sub(ddof))
    result = result:masked_fill(count:eq(0), 0 / 0)
    if not keepdims then
      result = numlua._axes_util.squeeze_axes(result, axes)
    end
    return result
  end
  local mean = numlua.nanmean(t, axis, true)
  local difference = t:sub(mean)
  local total = difference:mul(difference):masked_fill(missing, 0)
    :sum(axis, keepdims)
  local count = valid:to("float64"):sum(axis, keepdims):to(t:dtype())
  local result = total:div(count:sub(ddof))
  return result:masked_fill(count:eq(0), 0 / 0)
end

function numlua.nanvar(t, axis, keepdims, ddof)
  t = shape_array_like(t, "nanvar")
  if type(axis) ~= "table" then check_axis(axis, "nanvar") end
  check_keepdims(keepdims, "nanvar")
  return nan_variance(t, axis, keepdims, ddof, "nanvar")
end

function numlua.nanstd(t, axis, keepdims, ddof)
  t = shape_array_like(t, "nanstd")
  if type(axis) ~= "table" then check_axis(axis, "nanstd") end
  check_keepdims(keepdims, "nanstd")
  return nan_variance(t, axis, keepdims, ddof, "nanstd"):sqrt()
end

-- nan_to_num replaces NaN and infinities with finite values.  luatorch/ATen
-- supplies NumPy's dtype maxima when no replacement is given.
function numlua.nan_to_num(t, nan, posinf, neginf)
  t = shape_array_like(t, "nan_to_num")
  for _, entry in ipairs({
    { nan, "nan" }, { posinf, "posinf" }, { neginf, "neginf" },
  }) do
    local value, label = entry[1], entry[2]
    if value ~= nil and type(value) ~= "number" then
      error(string.format(
        "numlua.nan_to_num: %s must be a number or nil, got %s",
        label, type(value)), 2)
    end
  end
  if t.is_complex and t:is_complex() then
    local real = t:real():nan_to_num(nan, posinf, neginf)
    local imag = t:imag():nan_to_num(nan, posinf, neginf)
    return torch.complex(real, imag)
  end
  return t:nan_to_num(nan, posinf, neginf)
end

-- NaN-aware cumulative reductions treat NaN as the sum/product identity and
-- otherwise delegate the cumulative kernel to ATen.
function numlua.nancumsum(t, axis)
  t = shape_array_like(t, "nancumsum")
  check_axis(axis, "nancumsum")
  local complex = t.is_complex and t:is_complex()
  if not t:is_floating_point() and not complex then
    return numlua.cumsum(t, axis)
  end
  local fill = 0
  if complex then
    local real_dtype = t:dtype() == "complex64" and "float32" or "float64"
    fill = torch.complex(torch.tensor(0, { dtype = real_dtype }),
      torch.tensor(0, { dtype = real_dtype }))
  end
  return numlua.cumsum(t:masked_fill(numlua.isnan(t), fill), axis)
end

function numlua.nancumprod(t, axis)
  t = shape_array_like(t, "nancumprod")
  check_axis(axis, "nancumprod")
  local complex = t.is_complex and t:is_complex()
  if not t:is_floating_point() and not complex then
    return numlua.cumprod(t, axis)
  end
  local fill = 1
  if complex then
    local real_dtype = t:dtype() == "complex64" and "float32" or "float64"
    fill = torch.complex(torch.tensor(1, { dtype = real_dtype }),
      torch.tensor(0, { dtype = real_dtype }))
  end
  return numlua.cumprod(t:masked_fill(numlua.isnan(t), fill), axis)
end

-- argmax and argmin return 1-based flat indices when axis is nil, matching
-- luatorch.  Both delegate the reduction kernel to luatorch.
function numlua.median(t, axis, keepdims)
  t = shape_array_like(t, "median")
  check_keepdims(keepdims, "median")
  if t.is_complex and t:is_complex() then
    if type(axis) == "table" then
      local axes = numlua._axes_util.normalize(axis, t:dim(), "median")
      local selected_set = {}
      for index = 1, #axes do selected_set[axes[index]] = true end
      local order, remaining_shape = {}, {}
      for dim = 1, t:dim() do
        if not selected_set[dim] then
          order[#order + 1] = dim
          remaining_shape[#remaining_shape + 1] = t:size(dim)
        end
      end
      local count = 1
      for index = 1, #axes do
        order[#order + 1] = axes[index]
        count = count * t:size(axes[index])
      end
      if count == 0 then
        error("numlua.median: cannot reduce an empty axis", 2)
      end
      local rows = 1
      for index = 1, #remaining_shape do
        rows = rows * remaining_shape[index]
      end
      local moved = numlua.transpose(t, order)
      local flat = moved:reshape({ rows, count })
      local result = numlua.median(flat, 2, false):reshape(remaining_shape)
      if keepdims then
        local target = {}
        for dim = 1, t:dim() do
          target[dim] = selected_set[dim] and 1 or t:size(dim)
        end
        result = result:reshape(target)
      end
      return result
    end
    check_axis(axis, "median")
    local source, dim, scalar_all
    if axis == nil then
      source = t:reshape(-1)
      dim = 1
      scalar_all = true
    else
      source = t
      dim = axis > 0 and axis or t:dim() + axis + 1
      if dim < 1 or dim > t:dim() then
        error(string.format(
          "numlua.median: axis %d is out of range for a %d-D tensor",
          axis, t:dim()), 2)
      end
    end
    local sorted = numlua.sort(source, dim)
    local size = sorted:size(dim)
    if size == 0 then
      error("numlua.median: cannot reduce an empty axis", 2)
    end
    local lower_index = math.floor((size + 1) / 2)
    local upper_index = math.floor(size / 2) + 1
    local lower = sorted:narrow(dim, lower_index, 1)
    local upper = sorted:narrow(dim, upper_index, 1)
    local middle = lower:add(upper):div(2)
    if scalar_all then
      local value = middle:reshape({})
      if keepdims then
        local shape = {}
        for index = 1, t:dim() do shape[index] = 1 end
        return value:reshape(shape)
      end
      return value
    end
    if not keepdims then middle = middle:squeeze(dim) end
    return middle
  end
  if type(axis) ~= "table" then
    check_axis(axis, "median")
    return t:median(axis, keepdims)
  end
  local axes = numlua._axes_util.normalize(axis, t:dim(), "median")
  local selected_set = {}
  for index = 1, #axes do selected_set[axes[index]] = true end
  local order, remaining_shape, remaining = {}, {}, 0
  for dim = 1, t:dim() do
    if not selected_set[dim] then
      order[#order + 1] = dim
      remaining_shape[#remaining_shape + 1] = t:size(dim)
    end
  end
  local count = 1
  for index = 1, #axes do
    order[#order + 1] = axes[index]
    count = count * t:size(axes[index])
  end
  if count == 0 then
    error("numlua.median: cannot reduce an empty axis", 2)
  end
  local rows = 1
  for index = 1, #remaining_shape do rows = rows * remaining_shape[index] end
  local moved = numlua.transpose(t, order)
  local flat = moved:reshape({ rows, count })
  local result = numlua.median(flat, 2, false):reshape(remaining_shape)
  if keepdims then
    local target = {}
    for dim = 1, t:dim() do
      target[dim] = selected_set[dim] and 1 or t:size(dim)
    end
    result = result:reshape(target)
  end
  return result
end

local function median_of_sorted(sorted)
  local count = sorted:numel()
  if count % 2 == 1 then
    return sorted:get((count + 1) / 2)
  end
  return (sorted:get(count / 2) + sorted:get(count / 2 + 1)) / 2
end

-- nanmedian ignores NaNs and returns NaN for an all-NaN slice.  With an axis
-- the reduced dimension may contain a different number of valid values per
-- slice, so this path materializes and sorts each slice.
function numlua.nanmedian(t, axis, keepdims)
  t = shape_array_like(t, "nanmedian")
  if type(axis) ~= "table" then check_axis(axis, "nanmedian") end
  check_keepdims(keepdims, "nanmedian")
  if type(axis) == "table" then
    local axes = numlua._axes_util.normalize(axis, t:dim(), "nanmedian")
    local selected_set = {}
    for index = 1, #axes do selected_set[axes[index]] = true end
    local order, remaining_shape = {}, {}
    for dim = 1, t:dim() do
      if not selected_set[dim] then
        order[#order + 1] = dim
        remaining_shape[#remaining_shape + 1] = t:size(dim)
      end
    end
    local count = 1
    for index = 1, #axes do
      order[#order + 1] = axes[index]
      count = count * t:size(axes[index])
    end
    if count == 0 then
      error("numlua.nanmedian: cannot reduce an empty axis", 2)
    end
    local rows = 1
    for index = 1, #remaining_shape do
      rows = rows * remaining_shape[index]
    end
    local moved = numlua.transpose(t, order)
    local flat = moved:reshape({ rows, count })
    local result = numlua.nanmedian(flat, 2, false):reshape(remaining_shape)
    if keepdims then
      local target = {}
      for dim = 1, t:dim() do
        target[dim] = selected_set[dim] and 1 or t:size(dim)
      end
      result = result:reshape(target)
    end
    return result
  end
  if t.is_complex and t:is_complex() then
    local real_dtype = t:dtype() == "complex64" and "float32" or "float64"
    local missing = numlua.isnan(t)
    local function nan_value()
      return torch.complex(
        torch.tensor(0 / 0, { dtype = real_dtype }),
        torch.tensor(0 / 0, { dtype = real_dtype }))
    end
    local function middle_of(sorted)
      local count = sorted:numel()
      local lower = math.floor((count + 1) / 2)
      local upper = math.floor(count / 2) + 1
      local ar, ai = sorted:real():get(lower), sorted:imag():get(lower)
      local br, bi = sorted:real():get(upper), sorted:imag():get(upper)
      return torch.complex(
        torch.tensor((ar + br) / 2, { dtype = real_dtype }),
        torch.tensor((ai + bi) / 2, { dtype = real_dtype }))
    end
    if axis == nil then
      local flat = t:reshape(-1)
      local valid = flat:masked_select(missing:reshape(-1):logical_not())
      local value
      if valid:numel() == 0 then
        value = nan_value()
      else
        value = middle_of(numlua.sort(valid))
      end
      if keepdims then
        local shape = {}
        for index = 1, t:dim() do shape[index] = 1 end
        return value:reshape(shape)
      end
      return value
    end
    local ndim = t:dim()
    local dim = axis > 0 and axis or ndim + axis + 1
    if dim < 1 or dim > ndim then
      error(string.format(
        "numlua.nanmedian: axis %d is out of range for a %d-D tensor",
        axis, ndim), 2)
    end
    local moved = numlua.moveaxis(t, dim, ndim)
    local size = moved:size(ndim)
    if size == 0 then
      error("numlua.nanmedian: cannot reduce an empty axis", 2)
    end
    local rows = 1
    for index = 1, ndim - 1 do rows = rows * moved:size(index) end
    local slices = moved:reshape(rows, size)
    local moved_missing = numlua.moveaxis(missing, dim, ndim):reshape(rows, size)
    local real_values, imag_values = {}, {}
    for row = 1, rows do
      local slice = slices:select(1, row)
      local mask = moved_missing:select(1, row):logical_not()
      local valid = slice:masked_select(mask)
      if valid:numel() == 0 then
        real_values[row], imag_values[row] = 0 / 0, 0 / 0
      else
        local middle = middle_of(numlua.sort(valid))
        real_values[row] = middle:real():item()
        imag_values[row] = middle:imag():item()
      end
    end
    local shape = {}
    for index = 1, ndim - 1 do shape[index] = moved:size(index) end
    if keepdims then shape[#shape + 1] = 1 end
    local result = torch.complex(
      torch.tensor(real_values, { dtype = real_dtype }),
      torch.tensor(imag_values, { dtype = real_dtype })):reshape(shape)
    if keepdims then
      result = numlua.moveaxis(result, result:dim(), dim)
    end
    return result
  end
  local function delegated()
    local result = numlua.median(t, axis, keepdims)
    if type(result) == "number" then
      local dtype = t:is_floating_point() and t:dtype() or "float32"
      result = torch.tensor(result, { dtype = dtype })
    end
    if axis ~= nil and not keepdims and result:dim() == t:dim() and
        result:size(axis) == 1 then
      result = result:squeeze(axis)
    end
    return result
  end
  if not t:is_floating_point() then
    return delegated()
  end
  local missing = t:ne(t)
  if not missing:any():item() then
    return delegated()
  end

  if axis == nil then
    local flat = t:reshape(-1)
    local valid = flat:masked_select(flat:eq(flat))
    if valid:numel() == 0 then
      return torch.tensor(0 / 0, { dtype = t:dtype() })
    end
    return torch.tensor(median_of_sorted(valid:sort()),
      { dtype = t:dtype() })
  end

  local ndim = t:dim()
  local dim = axis > 0 and axis or ndim + axis + 1
  if dim < 1 or dim > ndim then
    error(string.format(
      "numlua.nanmedian: axis %d is out of range for a %d-D tensor",
      axis, ndim), 2)
  end
  local moved = numlua.moveaxis(t, dim, ndim)
  local size = moved:size(ndim)
  if size == 0 then
    error("numlua.nanmedian: cannot reduce an empty axis", 2)
  end
  local rows = 1
  for index = 1, ndim - 1 do rows = rows * moved:size(index) end
  local slices = moved:reshape(rows, size)
  local values = {}
  for row = 1, rows do
    local slice = slices:select(1, row)
    local valid = slice:masked_select(slice:eq(slice))
    if valid:numel() == 0 then
      values[row] = 0 / 0
    else
      values[row] = median_of_sorted(valid:sort())
    end
  end
  local shape = {}
  for index = 1, ndim - 1 do shape[index] = moved:size(index) end
  if keepdims then shape[#shape + 1] = 1 end
  local result = torch.tensor(values, { dtype = t:dtype() }):reshape(shape)
  if keepdims then
    result = numlua.moveaxis(result, result:dim(), dim)
  end
  return result
end

local QUANTILE_METHODS = {
  linear = true, lower = true, higher = true, midpoint = true,
  nearest = true, interpolated_inverted_cdf = true, hazen = true,
  weibull = true, median_unbiased = true, normal_unbiased = true,
  inverted_cdf = true, averaged_inverted_cdf = true,
  closest_observation = true,
}

local function quantile_of_sorted(sorted, q, method)
  local count = sorted:numel()
  if method == "inverted_cdf" then
    local index = math.min(count, math.max(1, math.ceil(q * count)))
    return sorted:get(index)
  elseif method == "averaged_inverted_cdf" then
    local m = q * count
    if m < 1 then return sorted:get(1) end
    if m >= count then return sorted:get(count) end
    local j = math.floor(m)
    if m == j then
      return (sorted:get(j) + sorted:get(j + 1)) / 2
    end
    return sorted:get(j + 1)
  elseif method == "closest_observation" then
    local index = math.min(count,
      math.max(1, math.floor(q * count + 0.5)))
    return sorted:get(index)
  end
  local position
  if method == "interpolated_inverted_cdf" then
    position = q * count
  elseif method == "hazen" then
    position = q * count + 0.5
  elseif method == "weibull" then
    position = q * (count + 1)
  elseif method == "median_unbiased" then
    position = q * (count + 1 / 3) + 1 / 3
  elseif method == "normal_unbiased" then
    position = q * (count + 1 / 4) + 3 / 8
  else
    position = q * (count - 1) + 1
  end
  position = math.min(count, math.max(1, position))
  local lower = math.floor(position)
  local upper = math.min(count, lower + 1)
  local fraction = position - lower
  if method == "lower" then
    upper, fraction = lower, 0
  elseif method == "higher" then
    if fraction > 0 then lower = upper end
    upper, fraction = lower, 0
  elseif method == "midpoint" then
    if fraction > 0 then
      fraction = 0.5
    else
      upper, fraction = lower, 0
    end
  elseif method == "nearest" then
    local nearest = math.min(count, math.max(1, math.floor(position + 0.5)))
    lower, upper, fraction = nearest, nearest, 0
  end
  local a, b = sorted:get(lower), sorted:get(upper)
  return a + (b - a) * fraction
end

local function check_nanquantile_q(q, name)
  if type(q) == "number" then
    if q ~= q or q < 0 or q > 1 then
      error("numlua." .. name .. ": q must be in [0, 1]", 3)
    end
    return
  end
  if type(q) ~= "table" or #q == 0 then
    error("numlua." .. name .. ": q must be a number or non-empty table", 3)
  end
  for index = 1, #q do
    local value = q[index]
    if type(value) ~= "number" or value ~= value or value < 0 or value > 1 then
      error("numlua." .. name .. ": every q entry must be in [0, 1]", 3)
    end
  end
end

local function nanquantile_scalar(t, q, axis, keepdims, method)
  local complex = t.is_complex and t:is_complex()
  if complex then
    local missing = numlua.isnan(t)
    local real_dtype = t:dtype() == "complex64" and "float32" or "float64"
    local function nan_value()
      return torch.complex(
        torch.tensor(0 / 0, { dtype = real_dtype }),
        torch.tensor(0 / 0, { dtype = real_dtype }))
    end
    if not missing:any():item() then
      return numlua.quantile(t, q, axis, keepdims, method)
    end
    if axis == nil then
      local flat = t:reshape(-1)
      local valid = flat:masked_select(missing:reshape(-1):logical_not())
      if valid:numel() == 0 then return nan_value() end
      return numlua.quantile(valid, q, nil, false, method)
    end
    local ndim = t:dim()
    local dim = axis > 0 and axis or ndim + axis + 1
    if dim < 1 or dim > ndim then
      error(string.format(
        "numlua.nanquantile: axis %d is out of range for a %d-D tensor",
        axis, ndim), 2)
    end
    local moved = numlua.moveaxis(t, dim, ndim)
    local moved_missing = numlua.moveaxis(missing, dim, ndim)
    local size = moved:size(ndim)
    if size == 0 then
      error("numlua.nanquantile: cannot reduce an empty axis", 2)
    end
    local rows = 1
    for index = 1, ndim - 1 do rows = rows * moved:size(index) end
    local slices = moved:reshape(rows, size)
    local missing_slices = moved_missing:reshape(rows, size)
    local real_values, imag_values = {}, {}
    for row = 1, rows do
      local slice = slices:select(1, row)
      local valid = slice:masked_select(
        missing_slices:select(1, row):logical_not())
      if valid:numel() == 0 then
        real_values[row], imag_values[row] = 0 / 0, 0 / 0
      else
        local value = numlua.quantile(valid, q, nil, false, method)
        real_values[row] = value:real():item()
        imag_values[row] = value:imag():item()
      end
    end
    local shape = {}
    for index = 1, ndim - 1 do shape[index] = moved:size(index) end
    if keepdims then shape[#shape + 1] = 1 end
    local result = torch.complex(
      torch.tensor(real_values, { dtype = real_dtype }),
      torch.tensor(imag_values, { dtype = real_dtype })):reshape(shape)
    if keepdims then
      result = numlua.moveaxis(result, result:dim(), dim)
    end
    return result
  end
  if not t:is_floating_point() or not t:ne(t):any():item() then
    local result = numlua.quantile(t, q, axis, keepdims, method)
    if type(result) == "number" then
      local dtype = t:is_floating_point() and t:dtype() or "float64"
      result = torch.tensor(result, { dtype = dtype })
    end
    return result
  end

  if axis == nil then
    local flat = t:reshape(-1)
    local valid = flat:masked_select(flat:eq(flat))
    if valid:numel() == 0 then
      return torch.tensor(0 / 0, { dtype = t:dtype() })
    end
    return torch.tensor(quantile_of_sorted(valid:sort(), q, method),
      { dtype = t:dtype() })
  end

  local ndim = t:dim()
  local dim = axis > 0 and axis or ndim + axis + 1
  if dim < 1 or dim > ndim then
    error(string.format(
      "numlua.nanquantile: axis %d is out of range for a %d-D tensor",
      axis, ndim), 2)
  end
  local moved = numlua.moveaxis(t, dim, ndim)
  local size = moved:size(ndim)
  if size == 0 then
    error("numlua.nanquantile: cannot reduce an empty axis", 2)
  end
  local rows = 1
  for index = 1, ndim - 1 do rows = rows * moved:size(index) end
  local slices = moved:reshape(rows, size)
  local values = {}
  for row = 1, rows do
    local slice = slices:select(1, row)
    local valid = slice:masked_select(slice:eq(slice))
    if valid:numel() == 0 then
      values[row] = 0 / 0
    else
      values[row] = quantile_of_sorted(valid:sort(), q, method)
    end
  end
  local shape = {}
  for index = 1, ndim - 1 do shape[index] = moved:size(index) end
  if keepdims then shape[#shape + 1] = 1 end
  local result = torch.tensor(values, { dtype = t:dtype() }):reshape(shape)
  if keepdims then
    result = numlua.moveaxis(result, result:dim(), dim)
  end
  return result
end

function numlua.nanquantile(t, q, axis, keepdims, method)
  t = shape_array_like(t, "nanquantile")
  if type(axis) == "table" then
    check_keepdims(keepdims, "nanquantile")
    local flat, remaining_shape, target_shape =
      numlua._axes_util.combine_axes(t, axis, "nanquantile")
    local result = numlua.nanquantile(flat, q, 2, keepdims, method)
    local shape = {}
    if type(q) == "table" then shape[1] = #q end
    local base = keepdims and target_shape or remaining_shape
    for index = 1, #base do shape[#shape + 1] = base[index] end
    return result:reshape(shape)
  end
  check_axis(axis, "nanquantile")
  check_keepdims(keepdims, "nanquantile")
  check_nanquantile_q(q, "nanquantile")
  method = method or "linear"
  if not QUANTILE_METHODS[method] then
    error("numlua.nanquantile: unknown interpolation method '" ..
      tostring(method) .. "'", 2)
  end
  if type(q) == "number" then
    return nanquantile_scalar(t, q, axis, keepdims, method)
  end
  local parts = {}
  for index = 1, #q do
    parts[index] = nanquantile_scalar(t, q[index], axis, keepdims, method)
  end
  if axis == nil and t.is_complex and t:is_complex() then
    local real_values, imag_values = {}, {}
    for index = 1, #parts do
      real_values[index] = parts[index]:real():item()
      imag_values[index] = parts[index]:imag():item()
    end
    local real_dtype = t:dtype() == "complex64" and "float32" or "float64"
    return torch.complex(
      torch.tensor(real_values, { dtype = real_dtype }),
      torch.tensor(imag_values, { dtype = real_dtype }))
  end
  return torch.stack(parts, 1)
end

function numlua.nanpercentile(t, q, axis, keepdims, method)
  t = shape_array_like(t, "nanpercentile")
  if type(q) == "table" then
    local scaled = {}
    for index = 1, #q do
      local value = q[index]
      if type(value) ~= "number" or value < 0 or value > 100 then
        error("numlua.nanpercentile: q entries must be in [0, 100]", 2)
      end
      scaled[index] = value / 100
    end
    return numlua.nanquantile(t, scaled, axis, keepdims, method)
  end
  if type(q) ~= "number" or q < 0 or q > 100 then
    error("numlua.nanpercentile: q must be in [0, 100]", 2)
  end
  return numlua.nanquantile(t, q / 100, axis, keepdims, method)
end

local function quantile_scalar(sorted, q, axis, keepdims, method)
  local n = axis == nil and sorted:numel() or sorted:size(axis)
  if n == 0 then error("numlua.quantile: empty input", 2) end
  local lower, upper, fraction
  if method == "inverted_cdf" then
    lower = math.min(n, math.max(1, math.ceil(q * n)))
    upper, fraction = lower, 0
  elseif method == "averaged_inverted_cdf" then
    local m = q * n
    if m < 1 then
      lower, upper, fraction = 1, 1, 0
    elseif m >= n then
      lower, upper, fraction = n, n, 0
    else
      local j = math.floor(m)
      if m == j then
        lower, upper, fraction = j, j + 1, 0.5
      else
        lower, upper, fraction = j + 1, j + 1, 0
      end
    end
  elseif method == "closest_observation" then
    lower = math.min(n, math.max(1, math.floor(q * n + 0.5)))
    upper, fraction = lower, 0
  else
    local position
    if method == "interpolated_inverted_cdf" then
      position = q * n
    elseif method == "hazen" then
      position = q * n + 0.5
    elseif method == "weibull" then
      position = q * (n + 1)
    elseif method == "median_unbiased" then
      position = q * (n + 1 / 3) + 1 / 3
    elseif method == "normal_unbiased" then
      position = q * (n + 1 / 4) + 3 / 8
    else
      position = q * (n - 1) + 1
    end
    position = math.min(n, math.max(1, position))
    lower = math.floor(position)
    upper = math.min(n, lower + 1)
    fraction = position - lower
    if method == "lower" then
      upper, fraction = lower, 0
    elseif method == "higher" then
      if fraction > 0 then lower = upper end
      upper, fraction = lower, 0
    elseif method == "midpoint" then
      if fraction > 0 then
        fraction = 0.5
      else
        upper, fraction = lower, 0
      end
    elseif method == "nearest" then
      local nearest = math.min(n, math.max(1, math.floor(position + 0.5)))
      lower, upper, fraction = nearest, nearest, 0
    end
  end
  local complex = sorted.is_complex and sorted:is_complex()
  if axis == nil then
    if complex then
      local ar, ai = sorted:real():get(lower), sorted:imag():get(lower)
      local br, bi = sorted:real():get(upper), sorted:imag():get(upper)
      local real_dtype = sorted:dtype() == "complex64" and "float32" or
        "float64"
      return torch.complex(
        torch.tensor(ar + (br - ar) * fraction, { dtype = real_dtype }),
        torch.tensor(ai + (bi - ai) * fraction, { dtype = real_dtype }))
    end
    local a = sorted:get(lower)
    local b = sorted:get(upper)
    return a + (b - a) * fraction
  end
  local a = sorted:narrow(axis, lower, 1)
  local b = sorted:narrow(axis, upper, 1)
  local value = a:mul(1 - fraction):add(b:mul(fraction))
  if not keepdims then value = value:squeeze(axis) end
  return value
end

function numlua.quantile(t, q, axis, keepdims, method)
  t = shape_array_like(t, "quantile")
  if type(axis) == "table" then
    check_keepdims(keepdims, "quantile")
    local flat, remaining_shape, target_shape =
      numlua._axes_util.combine_axes(t, axis, "quantile")
    local result = numlua.quantile(flat, q, 2, keepdims, method)
    local shape = {}
    if type(q) == "table" then shape[1] = #q end
    local base = keepdims and target_shape or remaining_shape
    for index = 1, #base do shape[#shape + 1] = base[index] end
    return result:reshape(shape)
  end
  check_axis(axis, "quantile")
  check_keepdims(keepdims, "quantile")
  method = method or "linear"
  if not QUANTILE_METHODS[method] then
    error("numlua.quantile: unknown interpolation method '" ..
      tostring(method) .. "'", 2)
  end
  if type(q) == "number" then
    if q ~= q or q < 0 or q > 1 then
      error("numlua.quantile: q must be in [0, 1]", 2)
    end
    local sorted = axis == nil and numlua.sort(t:reshape(-1)) or
      numlua.sort(t, axis)
    return quantile_scalar(sorted, q, axis, keepdims, method)
  end
  if type(q) ~= "table" or #q == 0 then
    error("numlua.quantile: q must be a number or non-empty table", 2)
  end
  for _, value in ipairs(q) do
    if type(value) ~= "number" or value ~= value or value < 0 or value > 1 then
      error("numlua.quantile: every q entry must be in [0, 1]", 2)
    end
  end
  local sorted = axis == nil and numlua.sort(t:reshape(-1)) or
    numlua.sort(t, axis)
  local complex = t.is_complex and t:is_complex()
  if axis == nil then
    local values = {}
    for i, value in ipairs(q) do
      values[i] = quantile_scalar(sorted, value, nil, false, method)
    end
    if complex then
      local real_values, imag_values = {}, {}
      for i = 1, #values do
        real_values[i] = values[i]:real():item()
        imag_values[i] = values[i]:imag():item()
      end
      local real_dtype = t:dtype() == "complex64" and "float32" or "float64"
      return torch.complex(
        torch.tensor(real_values, { dtype = real_dtype }),
        torch.tensor(imag_values, { dtype = real_dtype }))
    end
    local dtype = t:is_floating_point() and t:dtype() or "float64"
    return torch.tensor(values, { dtype = dtype })
  end
  local parts = {}
  for i, value in ipairs(q) do
    parts[i] = quantile_scalar(sorted, value, axis, keepdims, method)
  end
  return torch.stack(parts, 1)
end
local function search_one(values, target, side)
  local low, high = 1, #values + 1
  while low < high do
    local mid = math.floor((low + high) / 2)
    if values[mid] < target or (side == "right" and values[mid] == target) then
      low = mid + 1
    else
      high = mid
    end
  end
  return low
end

local SEARCH_INDEX_DTYPES = {
  int64 = true, int32 = true, int16 = true, int8 = true, uint8 = true,
}

function numlua.searchsorted(sorted, values, side, sorter)
  sorted = shape_array_like(sorted, "searchsorted")
  if sorted:dim() ~= 1 then
    error("numlua.searchsorted expects a 1-D sorted tensor", 2)
  end
  side = side or "left"
  if side ~= "left" and side ~= "right" then
    error("numlua.searchsorted side must be 'left' or 'right'", 2)
  end
  if sorter ~= nil then
    if type(sorter) == "table" then
      for index = 1, #sorter do
        local entry = sorter[index]
        if type(entry) ~= "number" or entry % 1 ~= 0 then
          error("numlua.searchsorted: sorter entries must be integers", 2)
        end
      end
      local ok, converted = pcall(torch.tensor, sorter, { dtype = "int64" })
      if not ok then
        error("numlua.searchsorted: sorter is not numeric: " ..
          tostring(converted), 2)
      end
      sorter = converted
    end
    if not torch.is_tensor(sorter) or not SEARCH_INDEX_DTYPES[sorter:dtype()] then
      error("numlua.searchsorted expects sorter to be an integer tensor or " ..
        "table", 2)
    end
    if sorter:dim() ~= 1 or sorter:numel() ~= sorted:numel() then
      error("numlua.searchsorted: sorter must be 1-D and match sorted's " ..
        "length", 2)
    end
    if sorter:numel() > 0 then
      local lowest, highest = sorter:min():item(), sorter:max():item()
      if lowest < 1 or highest > sorted:numel() then
        error("numlua.searchsorted: sorter indices are out of range", 2)
      end
    end
    sorted = sorted:index_select(1, sorter)
  end
  if sorted.is_complex and sorted:is_complex() then
    local hay_real = sorted:real():totable()
    local hay_imag = sorted:imag():totable()
    local function search_pair(target_real, target_imag, side_value)
      local low, high = 1, #hay_real + 1
      while low < high do
        local mid = math.floor((low + high) / 2)
        local ar, ai = hay_real[mid], hay_imag[mid]
        local less = ar < target_real or
          (ar == target_real and ai < target_imag)
        local equal = ar == target_real and ai == target_imag
        if less or (side_value == "right" and equal) then
          low = mid + 1
        else
          high = mid
        end
      end
      return low
    end
    if type(values) == "number" then
      return search_pair(values, 0, side)
    end
    local target_real, target_imag
    if torch.is_tensor(values) then
      if values.is_complex and values:is_complex() then
        target_real = values:reshape(-1):real():totable()
        target_imag = values:reshape(-1):imag():totable()
      else
        target_real = values:reshape(-1):totable()
        target_imag = {}
        for index = 1, #target_real do target_imag[index] = 0 end
      end
    elseif type(values) == "table" then
      local ok, converted = pcall(torch.tensor, values)
      if not ok then
        error("numlua.searchsorted values is not numeric: " ..
          tostring(converted), 2)
      end
      target_real = converted:reshape(-1):totable()
      target_imag = {}
      for index = 1, #target_real do target_imag[index] = 0 end
    else
      error("numlua.searchsorted values must be a number, table, or tensor",
        2)
    end
    local result = {}
    for index = 1, #target_real do
      result[index] = search_pair(target_real[index], target_imag[index], side)
    end
    return torch.tensor(result, { dtype = "int64" })
  end
  local haystack = sorted:totable()
  if type(values) == "number" then
    return search_one(haystack, values, side)
  end
  if torch.is_tensor(values) then values = values:reshape(-1):totable() end
  if type(values) ~= "table" then
    error("numlua.searchsorted values must be a number, table, or tensor", 2)
  end
  local result = {}
  for i = 1, #values do result[i] = search_one(haystack, values[i], side) end
  return torch.tensor(result, { dtype = "int64" })
end

-- digitize returns 1-based insertion/bin positions for x relative to a sorted
-- 1-D bins tensor.  This is searchsorted's result, shifted from NumPy's
-- 0-based convention to match the rest of the facade.
function numlua.digitize(x, bins, right)
  bins = shape_array_like(bins, "digitize")
  if bins:dim() ~= 1 then
    error("numlua.digitize expects a 1-D bins tensor", 2)
  end
  if right ~= nil and type(right) ~= "boolean" then
    error("numlua.digitize: right must be a boolean or nil", 2)
  end
  local side = right and "right" or "left"
  if type(x) == "number" then
    return torch.tensor(numlua.searchsorted(bins, x, side),
      { dtype = "int64" })
  end
  local values, shape
  if torch.is_tensor(x) then
    values, shape = x:reshape(-1), x:sizes()
  elseif type(x) == "table" then
    local ok, converted = pcall(torch.tensor, x)
    if not ok then
      error("numlua.digitize: x is not numeric: " .. tostring(converted), 2)
    end
    values, shape = converted:reshape(-1), converted:sizes()
  else
    error("numlua.digitize expects x to be a number, tensor, or table, got " ..
      type(x), 2)
  end
  return numlua.searchsorted(bins, values, side):reshape(shape)
end

function numlua.bincount(input, weights, minlength)
  input = shape_array_like(input, "bincount")
  if weights ~= nil then
    weights = shape_array_like(weights, "bincount")
    if weights.is_complex and weights:is_complex() then
      if input:dim() ~= 1 or weights:dim() ~= 1 or
          input:numel() ~= weights:numel() then
        error("numlua.bincount expects 1-D input and weights of equal length",
          2)
      end
      if minlength ~= nil and (type(minlength) ~= "number" or
          minlength ~= minlength or minlength % 1 ~= 0 or minlength < 0) then
        error("numlua.bincount: minlength must be a non-negative integer", 2)
      end
      local indices = input:totable()
      local real_w = weights:real():totable()
      local imag_w = weights:imag():totable()
      local maximum = -1
      for index = 1, #indices do
        local value = indices[index]
        if type(value) ~= "number" or value % 1 ~= 0 or value < 0 then
          error("numlua.bincount: input must contain non-negative integers", 2)
        end
        if value > maximum then maximum = value end
      end
      local length = maximum + 1
      if minlength ~= nil and minlength > length then length = minlength end
      local out_real, out_imag = {}, {}
      for index = 1, length do
        out_real[index], out_imag[index] = 0, 0
      end
      for index = 1, #indices do
        local slot = indices[index] + 1
        out_real[slot] = out_real[slot] + real_w[index]
        out_imag[slot] = out_imag[slot] + imag_w[index]
      end
      local real_dtype = weights:dtype() == "complex64" and "float32" or
        "float64"
      return torch.complex(
        torch.tensor(out_real, { dtype = real_dtype }),
        torch.tensor(out_imag, { dtype = real_dtype }))
    end
  end
  return torch.bincount(input, weights, minlength)
end

local function histogram_options(options, name, allowed)
  if options == nil then return {} end
  if type(options) ~= "table" then
    error("numlua." .. name .. ": options must be a table or nil", 2)
  end
  for key in pairs(options) do
    if not allowed[key] then
      error("numlua." .. name .. ": unknown option '" .. tostring(key) .. "'", 2)
    end
  end
  return options
end

local function histogram_edges(t, options, name)
  local bins = options.bins == nil and 10 or options.bins
  local range_value = options.range
  if type(bins) == "string" then
    local estimators = {
      auto = true, fd = true, sturges = true, scott = true, rice = true,
      sqrt = true,
    }
    if not estimators[bins] then
      error("numlua." .. name .. ": unsupported bin estimator '" .. bins ..
        "'", 2)
    end
    if t:numel() == 0 then
      error("numlua." .. name .. ": cannot estimate bins from empty input", 2)
    end
    local low, high
    if range_value ~= nil then
      if type(range_value) ~= "table" or #range_value ~= 2 then
        error("numlua." .. name .. ": range must be a {min, max} pair", 2)
      end
      low, high = range_value[1], range_value[2]
    else
      low, high = t:min():item(), t:max():item()
    end
    if type(low) ~= "number" or type(high) ~= "number" or
        low ~= low or high ~= high or low == math.huge or
        high == math.huge or low == -math.huge or high == -math.huge then
      error("numlua." .. name .. ": range endpoints must be finite numbers",
        2)
    end
    if low > high then
      error("numlua." .. name .. ": range minimum exceeds maximum", 2)
    end
    local count = t:numel()
    local span = high - low
    if span == 0 then
      low, high, span = low - 0.5, high + 0.5, 1
    end
    local bincount
    if bins == "sturges" then
      bincount = math.ceil(math.log(count) / math.log(2) + 1)
    elseif bins == "sqrt" then
      bincount = math.ceil(math.sqrt(count))
    elseif bins == "rice" then
      bincount = math.ceil(2 * count ^ (1 / 3))
    elseif bins == "fd" or bins == "auto" then
      local iqr = numlua.quantile(t, 0.75) - numlua.quantile(t, 0.25)
      local width = 2 * iqr / count ^ (1 / 3)
      local fd = width > 0 and math.ceil(span / width) or 1
      if bins == "auto" then
        bincount = math.max(fd, math.ceil(math.log(count) / math.log(2) + 1))
      else
        bincount = fd
      end
    elseif bins == "scott" then
      local deviation = numlua.std(t):item()
      local width = 3.5 * deviation / count ^ (1 / 3)
      bincount = width > 0 and math.ceil(span / width) or 1
    end
    bincount = math.max(1, bincount)
    return torch.linspace(low, high, bincount + 1, { dtype = "float64" })
  end
  if type(bins) == "number" then
    if bins % 1 ~= 0 or bins <= 0 then
      error("numlua." .. name .. ": bins must be a positive integer", 2)
    end
    local low, high
    if range_value ~= nil then
      if type(range_value) ~= "table" or #range_value ~= 2 then
        error("numlua." .. name .. ": range must be a {min, max} pair", 2)
      end
      low, high = range_value[1], range_value[2]
      if type(low) ~= "number" or type(high) ~= "number" or
          low ~= low or high ~= high or low == math.huge or
          high == math.huge or low == -math.huge or high == -math.huge then
        error("numlua." .. name .. ": range endpoints must be finite numbers", 2)
      end
      if low > high then
        error("numlua." .. name .. ": range minimum exceeds maximum", 2)
      end
    else
      if t:numel() == 0 then
        error("numlua." .. name .. ": cannot infer a range from empty input", 2)
      end
      low = t:min():item()
      high = t:max():item()
      if low ~= low or high ~= high or low == math.huge or
          high == math.huge or low == -math.huge or high == -math.huge then
        error("numlua." .. name .. ": input range must be finite", 2)
      end
    end
    if low == high then
      low, high = low - 0.5, high + 0.5
    end
    return torch.linspace(low, high, bins + 1, { dtype = "float64" })
  end

  if type(bins) ~= "table" and not torch.is_tensor(bins) then
    error("numlua." .. name ..
      ": bins must be a positive integer or an edge table/tensor", 2)
  end
  if range_value ~= nil then
    error("numlua." .. name .. ": range cannot be combined with explicit bins", 2)
  end
  local edges
  if torch.is_tensor(bins) then
    edges = bins:to("float64")
  else
    local ok, converted = pcall(torch.tensor, bins, { dtype = "float64" })
    if not ok then
      error("numlua." .. name .. ": bin edges are not numeric: " ..
        tostring(converted), 2)
    end
    edges = converted
  end
  if edges:dim() ~= 1 or edges:numel() < 2 then
    error("numlua." .. name .. ": bins must be a 1-D sequence of at least " ..
      "two edges", 2)
  end
  if not numlua.diff(edges):gt(0):all():item() then
    error("numlua." .. name .. ": bin edges must be strictly increasing", 2)
  end
  return edges
end

-- histogram_bin_edges follows np.histogram_bin_edges for integer bin counts
-- and explicit edge sequences.  Edges are returned as float64 tensors.
function numlua.histogram_bin_edges(t, options)
  t = shape_array_like(t, "histogram_bin_edges")
  options = histogram_options(options, "histogram_bin_edges",
    { bins = true, range = true })
  return histogram_edges(t, options, "histogram_bin_edges")
end

-- histogram returns counts plus bin edges.  `weights`, `density`, `bins`, and
-- `range` are accepted as options; counts use bincount, and density divides by
-- the total weight and bin widths.
function numlua.histogram(t, options)
  t = shape_array_like(t, "histogram")
  options = histogram_options(options, "histogram",
    { bins = true, range = true, weights = true, density = true })
  if options.density ~= nil and type(options.density) ~= "boolean" then
    error("numlua.histogram: density must be a boolean or nil", 2)
  end
  local edges = histogram_edges(t, options, "histogram")
  local bins = edges:numel() - 1
  local values = t:reshape(-1):to("float64")
  local weights = nil
  if options.weights ~= nil then
    if torch.is_tensor(options.weights) then
      weights = options.weights
    elseif type(options.weights) == "table" then
      local ok, converted = pcall(torch.tensor, options.weights)
      if not ok then
        error("numlua.histogram: weights are not numeric: " ..
          tostring(converted), 2)
      end
      weights = converted
    else
      error("numlua.histogram: weights must be a tensor, table, or nil", 2)
    end
    weights = weights:reshape(-1)
    if not (weights.is_complex and weights:is_complex()) then
      weights = weights:to("float64")
    end
    if weights:numel() ~= values:numel() then
      error("numlua.histogram: weights must match the input size", 2)
    end
  end

  local positions = numlua.searchsorted(edges, values, "right"):sub(2)
  positions = positions:masked_fill(values:lt(edges:get(1)), bins)
  positions = positions:masked_fill(values:ne(values), bins)
  positions = positions:masked_fill(values:eq(edges:get(edges:numel())),
    bins - 1)
  local counts = numlua.bincount(positions, weights, bins)
  if counts:numel() > bins then
    counts = counts:narrow(1, 1, bins)
  end
  if options.density then
    local total = weights ~= nil and weights:sum()
      or torch.tensor(values:numel(), { dtype = "float64" })
    local complex_total = total.is_complex and total:is_complex()
    if complex_total then
      if total:real():item() == 0 and total:imag():item() == 0 then
        error("numlua.histogram: density requires a non-zero total weight", 2)
      end
    elseif total:item() == 0 then
      error("numlua.histogram: density requires a non-zero total weight", 2)
    end
    local widths = edges:narrow(1, 2, bins):sub(
      edges:narrow(1, 1, bins))
    if counts.is_complex and counts:is_complex() then
      local total_complex = total:to(counts:dtype())
      local widths_complex = widths:to(counts:dtype())
      counts = counts:div(total_complex:mul(widths_complex))
    else
      counts = counts:to("float64"):div(total:mul(widths))
    end
  end
  return counts, edges
end

local HISTOGRAM2D_OPTIONS = {
  bins = true, range = true, weights = true, density = true,
}

local function histogram2d_edges(values, bins, range_value, name)
  if bins == nil then bins = 10 end
  if type(bins) == "string" or type(bins) == "number" then
    local options = { bins = bins }
    if range_value ~= nil then options.range = range_value end
    return numlua.histogram_bin_edges(values, options)
  end
  if torch.is_tensor(bins) then
    local edges = bins:to("float64")
    if edges:dim() ~= 1 or edges:numel() < 2 then
      error("numlua." .. name .. ": bin edges must be 1-D with at least " ..
        "two entries", 2)
    end
    if not numlua.diff(edges):gt(0):all():item() then
      error("numlua." .. name .. ": bin edges must be strictly increasing", 2)
    end
    return edges
  end
  if type(bins) ~= "table" then
    error("numlua." .. name .. ": bins must be an integer, edge table, or " ..
      "tensor", 2)
  end
  local ok, converted = pcall(torch.tensor, bins, { dtype = "float64" })
  if not ok then
    error("numlua." .. name .. ": bin edges are not numeric: " ..
      tostring(converted), 2)
  end
  if converted:dim() ~= 1 or converted:numel() < 2 then
    error("numlua." .. name .. ": bin edges must be 1-D with at least two " ..
      "entries", 2)
  end
  if not numlua.diff(converted):gt(0):all():item() then
    error("numlua." .. name .. ": bin edges must be strictly increasing", 2)
  end
  return converted
end

-- histogram2d follows np.histogram2d for 1-D x/y samples.  `bins` may be one
-- integer for both axes, {nx, ny}, a shared edge tensor, or {xedges, yedges}.
function numlua.histogram2d(x, y, options)
  x = shape_array_like(x, "histogram2d")
  y = shape_array_like(y, "histogram2d")
  if x:dim() ~= 1 or y:dim() ~= 1 then
    error("numlua.histogram2d expects 1-D x and y samples", 2)
  end
  if x:numel() ~= y:numel() then
    error("numlua.histogram2d: x and y must have the same length", 2)
  end
  if options ~= nil and type(options) ~= "table" then
    error("numlua.histogram2d: options must be a table or nil", 2)
  end
  options = options or {}
  for key in pairs(options) do
    if not HISTOGRAM2D_OPTIONS[key] then
      error("numlua.histogram2d: unknown option '" .. tostring(key) .. "'", 2)
    end
  end
  if options.density ~= nil and type(options.density) ~= "boolean" then
    error("numlua.histogram2d: density must be a boolean or nil", 2)
  end
  local range_value = options.range
  if range_value ~= nil and (type(range_value) ~= "table" or
      #range_value ~= 2) then
    error("numlua.histogram2d: range must be a table of two {min, max} pairs", 2)
  end

  local bins = options.bins
  local xedges, yedges
  if bins == nil or type(bins) == "number" or type(bins) == "string" then
    local count = bins == nil and 10 or bins
    xedges = histogram2d_edges(x, count,
      range_value and range_value[1] or nil, "histogram2d")
    yedges = histogram2d_edges(y, count,
      range_value and range_value[2] or nil, "histogram2d")
  elseif torch.is_tensor(bins) then
    if range_value ~= nil then
      error("numlua.histogram2d: range cannot be combined with explicit bins", 2)
    end
    xedges = histogram2d_edges(x, bins, nil, "histogram2d")
    yedges = histogram2d_edges(y, bins, nil, "histogram2d")
  elseif type(bins) == "table" and #bins > 2 then
    if range_value ~= nil then
      error("numlua.histogram2d: range cannot be combined with explicit bins", 2)
    end
    xedges = histogram2d_edges(x, bins, nil, "histogram2d")
    yedges = histogram2d_edges(y, bins, nil, "histogram2d")
  elseif type(bins) == "table" and #bins == 2 then
    if type(bins[1]) == "number" and type(bins[2]) == "number" then
      xedges = histogram2d_edges(x, bins[1],
        range_value and range_value[1] or nil, "histogram2d")
      yedges = histogram2d_edges(y, bins[2],
        range_value and range_value[2] or nil, "histogram2d")
    else
      if range_value ~= nil then
        error("numlua.histogram2d: range cannot be combined with explicit " ..
          "bins", 2)
      end
      xedges = histogram2d_edges(x, bins[1], nil, "histogram2d")
      yedges = histogram2d_edges(y, bins[2], nil, "histogram2d")
    end
  else
    error("numlua.histogram2d: bins must be an integer, {nx, ny}, shared " ..
      "edges, or {xedges, yedges}", 2)
  end

  local count_x, count_y = xedges:numel() - 1, yedges:numel() - 1
  local weights = nil
  if options.weights ~= nil then
    if torch.is_tensor(options.weights) then
      weights = options.weights
    elseif type(options.weights) == "table" then
      local ok, converted = pcall(torch.tensor, options.weights)
      if not ok then
        error("numlua.histogram2d: weights are not numeric: " ..
          tostring(converted), 2)
      end
      weights = converted
    else
      error("numlua.histogram2d: weights must be a tensor, table, or nil", 2)
    end
    weights = weights:reshape(-1)
    if not (weights.is_complex and weights:is_complex()) then
      weights = weights:to("float64")
    end
    if weights:numel() ~= x:numel() then
      error("numlua.histogram2d: weights must match the input size", 2)
    end
  end

  if weights ~= nil and weights.is_complex and weights:is_complex() then
    local real_dtype = weights:dtype() == "complex64" and "float32" or
      "float64"
    local real_w = weights:real():totable()
    local imag_w = weights:imag():totable()
    local counts_real, counts_imag = {}, {}
    for i = 1, count_x do
      counts_real[i], counts_imag[i] = {}, {}
      for j = 1, count_y do
        counts_real[i][j], counts_imag[i][j] = 0, 0
      end
    end
    local total_real, total_imag = 0, 0
    local xpos = numlua.digitize(x, xedges, true)
    local ypos = numlua.digitize(y, yedges, true)
    for index = 1, x:numel() do
      local i, j = xpos:get(index) - 1, ypos:get(index) - 1
      if i >= 1 and i <= count_x and j >= 1 and j <= count_y then
        local wr, wi = real_w[index], imag_w[index]
        counts_real[i][j] = counts_real[i][j] + wr
        counts_imag[i][j] = counts_imag[i][j] + wi
        total_real = total_real + wr
        total_imag = total_imag + wi
      end
    end
    if options.density then
      if total_real == 0 and total_imag == 0 then
        error("numlua.histogram2d: density requires a non-zero total weight",
          2)
      end
      for i = 1, count_x do
        local dx = xedges:get(i + 1) - xedges:get(i)
        for j = 1, count_y do
          local dy = yedges:get(j + 1) - yedges:get(j)
          local dr = total_real * dx * dy
          local di = total_imag * dx * dy
          local denominator = dr * dr + di * di
          local cr, ci = counts_real[i][j], counts_imag[i][j]
          counts_real[i][j] = (cr * dr + ci * di) / denominator
          counts_imag[i][j] = (ci * dr - cr * di) / denominator
        end
      end
    end
    local result = torch.complex(
      torch.tensor(counts_real, { dtype = real_dtype }),
      torch.tensor(counts_imag, { dtype = real_dtype }))
    return result, xedges, yedges
  end

  local xpos = numlua.digitize(x, xedges, true)
  local ypos = numlua.digitize(y, yedges, true)
  local counts = {}
  for i = 1, count_x do
    counts[i] = {}
    for j = 1, count_y do counts[i][j] = 0 end
  end
  local total = 0
  for index = 1, x:numel() do
    local i, j = xpos:get(index) - 1, ypos:get(index) - 1
    if i >= 1 and i <= count_x and j >= 1 and j <= count_y then
      local weight = weights ~= nil and weights:get(index) or 1
      counts[i][j] = counts[i][j] + weight
      total = total + weight
    end
  end
  if options.density then
    if total == 0 then
      error("numlua.histogram2d: density requires a non-zero total weight", 2)
    end
    for i = 1, count_x do
      local dx = xedges:get(i + 1) - xedges:get(i)
      for j = 1, count_y do
        local dy = yedges:get(j + 1) - yedges:get(j)
        counts[i][j] = counts[i][j] / (total * dx * dy)
      end
    end
  end
  local result = torch.tensor(counts, { dtype = "float64" })
  return result, xedges, yedges
end

local HISTOGRAMDD_OPTIONS = { bins = true, range = true, weights = true, density = true }

function numlua.histogramdd(samples, options)
  if options ~= nil and type(options) ~= "table" then
    error("numlua.histogramdd: options must be a table or nil", 2)
  end
  options = options or {}
  for key in pairs(options) do
    if not HISTOGRAMDD_OPTIONS[key] then
      error("numlua.histogramdd: unknown option '" .. tostring(key) .. "'", 2)
    end
  end
  if options.density ~= nil and type(options.density) ~= "boolean" then
    error("numlua.histogramdd: density must be a boolean or nil", 2)
  end

  local columns, count
  if torch.is_tensor(samples) then
    if samples:dim() ~= 2 then
      error("numlua.histogramdd expects a 2-D sample tensor", 2)
    end
    count = samples:size(1)
    columns = {}
    for index = 1, samples:size(2) do
      columns[index] = samples:narrow(2, index, 1):squeeze(2)
    end
  elseif type(samples) == "table" and #samples > 0 then
    if torch.is_tensor(samples[1]) then
      columns = samples
      for index = 1, #columns do
        if not torch.is_tensor(columns[index]) or columns[index]:dim() ~= 1 then
          error("numlua.histogramdd expects 1-D sample columns", 2)
        end
        if index == 1 then count = columns[index]:numel()
        elseif columns[index]:numel() ~= count then
          error("numlua.histogramdd: sample columns must have the same length", 2)
        end
      end
    else
      local ok, converted = pcall(torch.tensor, samples)
      if not ok or converted:dim() ~= 2 then
        error("numlua.histogramdd expects a rectangular 2-D sample table", 2)
      end
      count = converted:size(1)
      columns = {}
      for index = 1, converted:size(2) do
        columns[index] = converted:narrow(2, index, 1):squeeze(2)
      end
    end
  else
    error("numlua.histogramdd expects a 2-D sample tensor or table", 2)
  end
  local dimensions = #columns
  if dimensions == 0 then
    error("numlua.histogramdd expects at least one sample dimension", 2)
  end
  if options.range ~= nil and (type(options.range) ~= "table" or
      #options.range ~= dimensions) then
    error("numlua.histogramdd: range must have one {min, max} pair per axis", 2)
  end

  local bins = options.bins
  if bins == nil then bins = 10 end
  local per_axis = {}
  if type(bins) == "number" or type(bins) == "string" then
    for index = 1, dimensions do per_axis[index] = bins end
  elseif torch.is_tensor(bins) then
    for index = 1, dimensions do per_axis[index] = bins end
  elseif type(bins) == "table" and #bins == dimensions then
    per_axis = bins
  else
    error("numlua.histogramdd: bins must be an integer, shared edges, or " ..
      "one entry per axis", 2)
  end

  local edges = {}
  for index = 1, dimensions do
    local bin = per_axis[index]
    local axis_range = options.range and options.range[index] or nil
    if type(bin) == "number" or type(bin) == "string" then
      edges[index] = numlua.histogram_bin_edges(columns[index], {
        bins = bin, range = axis_range,
      })
    else
      if axis_range ~= nil then
        error("numlua.histogramdd: range cannot be combined with explicit " ..
          "bins", 2)
      end
      edges[index] = histogram2d_edges(columns[index], bin, nil,
        "histogramdd")
    end
  end

  local dims = {}
  for index = 1, dimensions do dims[index] = edges[index]:numel() - 1 end
  local function zero_counts(level)
    local values = {}
    for index = 1, dims[level] do
      if level == dimensions then
        values[index] = 0
      else
        values[index] = zero_counts(level + 1)
      end
    end
    return values
  end
  local counts = zero_counts(1)
  local positions = {}
  for index = 1, dimensions do
    positions[index] = numlua.digitize(columns[index], edges[index], true)
  end
  local weights = nil
  if options.weights ~= nil then
    if torch.is_tensor(options.weights) then
      weights = options.weights
    elseif type(options.weights) == "table" then
      local ok, converted = pcall(torch.tensor, options.weights)
      if not ok then
        error("numlua.histogramdd: weights are not numeric: " ..
          tostring(converted), 2)
      end
      weights = converted
    else
      error("numlua.histogramdd: weights must be a tensor, table, or nil", 2)
    end
    weights = weights:reshape(-1)
    if not (weights.is_complex and weights:is_complex()) then
      weights = weights:to("float64")
    end
    if weights:numel() ~= count then
      error("numlua.histogramdd: weights must match the sample count", 2)
    end
  end

  if weights ~= nil and weights.is_complex and weights:is_complex() then
    local real_dtype = weights:dtype() == "complex64" and "float32" or
      "float64"
    local real_w = weights:real():totable()
    local imag_w = weights:imag():totable()
    local counts_real, counts_imag = zero_counts(1), zero_counts(1)
    local total_real, total_imag = 0, 0
    local coordinates = {}
    local function add_pair(node_r, node_i, coords, level, wr, wi)
      local coordinate = coords[level]
      if level == dimensions then
        node_r[coordinate] = node_r[coordinate] + wr
        node_i[coordinate] = node_i[coordinate] + wi
      else
        add_pair(node_r[coordinate], node_i[coordinate], coords, level + 1,
          wr, wi)
      end
    end
    for sample = 1, count do
      local inside = true
      for index = 1, dimensions do
        local coordinate = positions[index]:get(sample) - 1
        coordinates[index] = coordinate
        if coordinate < 1 or coordinate > dims[index] then inside = false end
      end
      if inside then
        local wr, wi = real_w[sample], imag_w[sample]
        add_pair(counts_real, counts_imag, coordinates, 1, wr, wi)
        total_real, total_imag = total_real + wr, total_imag + wi
      end
    end
    if options.density then
      if total_real == 0 and total_imag == 0 then
        error("numlua.histogramdd: density requires a non-zero total weight",
          2)
      end
      local function normalize_pair(node_r, node_i, level, factor)
        for index = 1, dims[level] do
          local width = edges[level]:get(index + 1) -
            edges[level]:get(index)
          if level == dimensions then
            local dr = total_real * factor * width
            local di = total_imag * factor * width
            local denominator = dr * dr + di * di
            local cr, ci = node_r[index], node_i[index]
            node_r[index] = (cr * dr + ci * di) / denominator
            node_i[index] = (ci * dr - cr * di) / denominator
          else
            normalize_pair(node_r[index], node_i[index], level + 1,
              factor * width)
          end
        end
      end
      normalize_pair(counts_real, counts_imag, 1, 1)
    end
    return torch.complex(
      torch.tensor(counts_real, { dtype = real_dtype }),
      torch.tensor(counts_imag, { dtype = real_dtype })), edges
  end

  local total = 0
  local function add(node, coordinates, level, weight)
    local coordinate = coordinates[level]
    if level == dimensions then
      node[coordinate] = node[coordinate] + weight
    else
      add(node[coordinate], coordinates, level + 1, weight)
    end
  end
  local coordinates = {}
  for sample = 1, count do
    local inside = true
    for index = 1, dimensions do
      local coordinate = positions[index]:get(sample) - 1
      coordinates[index] = coordinate
      if coordinate < 1 or coordinate > dims[index] then inside = false end
    end
    if inside then
      local weight = weights ~= nil and weights:get(sample) or 1
      add(counts, coordinates, 1, weight)
      total = total + weight
    end
  end

  if options.density then
    if total == 0 then
      error("numlua.histogramdd: density requires a non-zero total weight", 2)
    end
    local function normalize(node, level, factor)
      for index = 1, dims[level] do
        local width = edges[level]:get(index + 1) - edges[level]:get(index)
        if level == dimensions then
          node[index] = node[index] / (total * factor * width)
        else
          normalize(node[index], level + 1, factor * width)
        end
      end
    end
    normalize(counts, 1, 1)
  end
  return torch.tensor(counts, { dtype = "float64" }), edges
end

local function angle_scale(t, factor, name)
  t = shape_array_like(t, name)
  if not t:is_floating_point() and
      not (t.is_complex and t:is_complex()) then
    t = t:to("float64")
  end
  return t:mul(factor)
end

function numlua.deg2rad(t)
  return angle_scale(t, math.pi / 180, "deg2rad")
end

numlua.radians = numlua.deg2rad

function numlua.rad2deg(t)
  return angle_scale(t, 180 / math.pi, "rad2deg")
end

numlua.degrees = numlua.rad2deg

function numlua.sinc(t)
  t = shape_array_like(t, "sinc")
  local complex = t.is_complex and t:is_complex()
  if not t:is_floating_point() and not complex then t = t:to("float64") end
  local scaled = t:mul(math.pi)
  local ratio = scaled:sin():div(scaled)
  local one
  if complex then
    one = torch.complex(
      torch.ones_like(t:real()),
      torch.zeros_like(t:imag()))
  else
    one = scaled:mul(0):add(1)
  end
  return torch.where(scaled:eq(0), one, ratio)
end

function numlua.heaviside(x1, x2)
  x1 = shape_array_like(x1, "heaviside")
  if numlua._complex_math.is_complex(x1) or
      numlua._complex_math.is_complex(x2) then
    error("numlua.heaviside: complex inputs are not supported", 2)
  end
  local second
  if torch.is_tensor(x2) then
    second = x2
  elseif type(x2) == "table" then
    local ok, converted = pcall(torch.tensor, x2)
    if not ok then
      error("numlua.heaviside: x2 is not numeric: " .. tostring(converted), 2)
    end
    second = converted
  elseif type(x2) == "number" then
    second = x2
  else
    error("numlua.heaviside expects x2 to be a tensor, table, or number", 2)
  end
  local result = numlua.where(x1:eq(0), second, 1)
  result = numlua.where(x1:lt(0), 0, result)
  result = numlua.where(x1:gt(0), 1, result)
  return numlua.where(x1:ne(x1), second, result)
end

function numlua.iqr(t, axis, keepdims)
  t = shape_array_like(t, "iqr")
  if type(axis) ~= "table" then check_axis(axis, "iqr") end
  check_keepdims(keepdims, "iqr")
  local upper = numlua.quantile(t, 0.75, axis, keepdims)
  local lower = numlua.quantile(t, 0.25, axis, keepdims)
  if type(upper) == "number" then
    local dtype = t:is_floating_point() and t:dtype() or "float64"
    return torch.tensor(upper - lower, { dtype = dtype })
  end
  return upper:sub(lower)
end

-- trapezoid integrates along one axis with the trapezoidal rule, following
-- np.trapezoid (formerly np.trapz).  `x` may be a 1-D coordinate vector for
-- the selected axis or an array with the input's shape; when it is omitted,
-- `dx` supplies the uniform spacing.  The default axis is the last one.
local function trapezoid_impl(t, x, dx, axis_value, name)
  t = shape_array_like(t, name)
  local complex = t.is_complex and t:is_complex()
  if not t:is_floating_point() and not complex then t = t:to("float64") end
  check_axis(axis_value, name)
  local ndim = t:dim()
  if ndim == 0 then
    error(string.format("numlua.%s expects at least a 1-D tensor", name), 3)
  end
  local axis = axis_value == nil and ndim
    or (axis_value > 0 and axis_value or ndim + axis_value + 1)
  if axis < 1 or axis > ndim then
    error(string.format(
      "numlua.%s: axis %d is out of range for a %d-D tensor",
      name, axis_value, ndim), 3)
  end
  local size = t:size(axis)
  if size <= 1 then
    -- An empty or single-point integration interval has zero area.
    return t:sum(axis):mul(0)
  end

  local left = t:narrow(axis, 1, size - 1)
  local right = t:narrow(axis, 2, size - 1)
  local average = left:add(right):mul(0.5)

  if x == nil then
    dx = dx == nil and 1 or dx
    if type(dx) ~= "number" then
      error(string.format(
        "numlua.%s: dx must be a number or nil", name), 3)
    end
    return average:mul(dx):sum(axis)
  end

  if not torch.is_tensor(x) then
    if type(x) == "table" then
      x = torch.tensor(x)
    else
      error(string.format(
        "numlua.%s: x must be a tensor, table, or nil", name), 3)
    end
  end
  if x:dim() == 1 then
    if x:size(1) ~= size then
      error(string.format(
        "numlua.%s: x has %d elements but axis %d has size %d",
        name, x:size(1), axis, size), 3)
    end
    local shape = {}
    for i = 1, ndim do shape[i] = 1 end
    shape[axis] = size
    x = x:reshape(shape):expand(t:sizes())
  else
    if x:dim() ~= ndim then
      error(string.format(
        "numlua.%s: x must be 1-D or match the input rank", name), 3)
    end
    for i = 1, ndim do
      if x:size(i) ~= t:size(i) then
        error(string.format(
          "numlua.%s: x shape does not match the input", name), 3)
      end
    end
  end

  local promoted = numlua.result_type(t:dtype(), x:dtype())
  if x:dtype() ~= promoted then x = x:to(promoted) end
  local widths = x:narrow(axis, 2, size - 1):sub(
    x:narrow(axis, 1, size - 1))
  return average:mul(widths):sum(axis)
end

function numlua.trapezoid(t, x, dx, axis)
  return trapezoid_impl(t, x, dx, axis, "trapezoid")
end

-- NumPy kept np.trapz as the historical spelling; expose the same behavior.
function numlua.trapz(t, x, dx, axis)
  return trapezoid_impl(t, x, dx, axis, "trapz")
end

-- unwrap removes phase jumps larger than `discont` along one axis by adding a
-- multiple of `period`, following np.unwrap.  Integer input is promoted to
-- float64; the default period is 2*pi and the default discont is period/2.
function numlua.unwrap(t, discont, axis_value, period)
  t = shape_array_like(t, "unwrap")
  if t.is_complex and t:is_complex() then
    error("numlua.unwrap: complex inputs are not supported", 2)
  end
  check_axis(axis_value, "unwrap")
  period = period == nil and (2 * math.pi) or period
  if type(period) ~= "number" or period ~= period or
      period == math.huge or period == -math.huge or period <= 0 then
    error("numlua.unwrap: period must be a positive finite number", 2)
  end
  discont = discont == nil and (period / 2) or discont
  if type(discont) ~= "number" or discont ~= discont or
      discont == math.huge or discont == -math.huge or discont < 0 then
    error("numlua.unwrap: discont must be a finite non-negative number", 2)
  end

  local original_dtype = t:dtype()
  local preserve_integer = not t:is_floating_point() and
    period % 1 == 0
  if preserve_integer and (original_dtype:match("^uint") or
      original_dtype == "bool") then
    error("numlua.unwrap: unsigned/bool inputs with an integer period are " ..
      "not supported", 2)
  end
  local ndim = t:dim()
  if ndim == 0 then
    error("numlua.unwrap expects at least a 1-D tensor", 2)
  end
  local axis = axis_value == nil and ndim
    or (axis_value > 0 and axis_value or ndim + axis_value + 1)
  if axis < 1 or axis > ndim then
    error(string.format(
      "numlua.unwrap: axis %d is out of range for a %d-D tensor",
      axis_value, ndim), 2)
  end
  local size = t:size(axis)
  if size <= 1 then
    return t:clone()
  end
  if not t:is_floating_point() then
    t = t:to("float64")
  end

  local difference = numlua.diff(t, 1, axis)
  local half = period / 2
  local wrapped = difference:add(half):remainder(period):sub(half)
  -- NumPy keeps positive jumps that land exactly on the half-period boundary.
  local boundary = wrapped:eq(-half):logical_and(difference:gt(0))
  wrapped = wrapped:masked_fill(boundary, 0)
  local correction = wrapped:sub(difference)
  correction = correction:masked_fill(difference:abs():lt(discont), 0)

  local cumulative = numlua.cumsum(correction, axis)
  local result = t:clone()
  result:narrow(axis, 2, size - 1):add_(cumulative)
  if preserve_integer then
    return result:to(original_dtype)
  end
  return result
end

local function interp_vector(value, name, label, preserve_complex)
  local result
  if torch.is_tensor(value) then
    local complex = value.is_complex and value:is_complex()
    if preserve_complex and complex then
      result = value
    else
      result = value:to("float64")
    end
  elseif type(value) == "table" then
    result = torch.tensor(value, { dtype = "float64" })
  else
    error(string.format(
      "numlua.interp: %s must be a 1-D tensor or table, got %s",
      label, type(value)), 2)
  end
  if result:dim() ~= 1 then
    error("numlua.interp: " .. label .. " must be 1-D", 2)
  end
  return result
end

-- interp performs linear interpolation of fp(x) over the increasing xp grid.
-- x may be a scalar or any-rank tensor/table; the result is float64 and keeps
-- x's shape.  Out-of-range values use `left`/`right`, defaulting to fp[1] and
-- fp[-1].
function numlua.interp(x, xp, fp, left, right, period)
  xp = interp_vector(xp, "interp", "xp", false)
  fp = interp_vector(fp, "interp", "fp", true)
  local complex_fp = fp.is_complex and fp:is_complex()
  local count = xp:size(1)
  if count < 2 then
    error("numlua.interp: xp must contain at least two points", 2)
  end
  if fp:size(1) ~= count then
    error(string.format(
      "numlua.interp: xp has %d points but fp has %d",
      count, fp:size(1)), 2)
  end
  if not numlua.diff(xp):gt(0):all():item() then
    error("numlua.interp: xp must be strictly increasing", 2)
  end
  if left ~= nil and type(left) ~= "number" then
    error("numlua.interp: left must be a number or nil", 2)
  end
  if right ~= nil and type(right) ~= "number" then
    error("numlua.interp: right must be a number or nil", 2)
  end
  if period ~= nil and (type(period) ~= "number" or period <= 0) then
    error("numlua.interp: period must be a positive number or nil", 2)
  end
  if period ~= nil and period < xp:get(count) - xp:get(1) then
    error("numlua.interp: period is smaller than the xp span", 2)
  end

  local original_shape
  local flat_x
  if torch.is_tensor(x) then
    original_shape = x:sizes()
    flat_x = x:to("float64"):reshape(-1)
  elseif type(x) == "table" then
    local tensor = torch.tensor(x, { dtype = "float64" })
    original_shape = tensor:sizes()
    flat_x = tensor:reshape(-1)
  elseif type(x) == "number" then
    original_shape = {}
    flat_x = torch.tensor(x, { dtype = "float64" }):reshape(-1)
  else
    error("numlua.interp: x must be a number, tensor, or table, got " ..
      type(x), 2)
  end

  if period ~= nil then
    local first = xp:get(1)
    flat_x = flat_x:sub(first):remainder(period):add(first)
    local last = xp:get(count)
    if last < first + period then
      xp = torch.cat({ xp, torch.tensor({ first + period },
        { dtype = xp:dtype() }) })
      if complex_fp then
        fp = torch.cat({ fp, fp:select(1, 1):reshape({ 1 }) })
      else
        fp = torch.cat({ fp, torch.tensor({ fp:get(1) },
          { dtype = fp:dtype() }) })
      end
      count = count + 1
    end
  end

  local indices = numlua.searchsorted(xp, flat_x, "left")
  local lower = indices:clamp(2, count):sub(1)
  local upper = lower:add(1)
  local x0 = xp:index_select(1, lower)
  local x1 = xp:index_select(1, upper)
  local f0 = fp:index_select(1, lower)
  local f1 = fp:index_select(1, upper)
  local ratio = flat_x:sub(x0):div(x1:sub(x0))
  local values = f0:add(ratio:mul(f1:sub(f0)))
  local function boundary(value, index)
    if value ~= nil then
      if complex_fp then
        local real_dtype = fp:dtype() == "complex64" and "float32" or
          "float64"
        return torch.complex(torch.tensor(value, { dtype = real_dtype }),
          torch.tensor(0, { dtype = real_dtype }))
      end
      return value
    end
    if complex_fp then return fp:select(1, index) end
    return fp:get(index)
  end
  values = values:masked_fill(flat_x:lt(xp:get(1)), boundary(left, 1))
  values = values:masked_fill(flat_x:gt(xp:get(count)),
    boundary(right, count))
  if complex_fp then
    local real_dtype = fp:dtype() == "complex64" and "float32" or "float64"
    local nan = torch.complex(
      torch.tensor(0 / 0, { dtype = real_dtype }),
      torch.tensor(0 / 0, { dtype = real_dtype }))
    values = values:masked_fill(flat_x:ne(flat_x), nan)
  else
    values = values:masked_fill(flat_x:ne(flat_x), 0 / 0)
  end
  return values:reshape(original_shape)
end

local function polynomial_coefficients(value, name)
  if torch.is_tensor(value) then
    if value:dim() ~= 1 then
      error("numlua." .. name .. " expects 1-D coefficients", 2)
    end
    return value
  end
  if type(value) == "table" and numlua._poly1d_mt ~= nil and
      getmetatable(value) == numlua._poly1d_mt then
    return value._c
  end
  if type(value) == "table" then
    local ok, converted = pcall(torch.tensor, value)
    if not ok then
      error("numlua." .. name .. ": coefficients are not numeric: " ..
        tostring(converted), 2)
    end
    if converted:dim() ~= 1 then
      error("numlua." .. name .. " expects 1-D coefficients", 2)
    end
    return converted
  end
  error("numlua." .. name ..
    " expects a 1-D coefficient tensor or table, got " .. type(value), 2)
end

-- polyval evaluates a polynomial with coefficients in descending-degree order
-- using Horner's rule.  The result follows NumPy-style floating promotion.
function numlua.polyval(coefficients, x)
  local p = polynomial_coefficients(coefficients, "polyval")
  if p:numel() == 0 then
    error("numlua.polyval expects at least one coefficient", 2)
  end
  if type(x) == "table" and numlua._poly1d_mt ~= nil and
      getmetatable(x) == numlua._poly1d_mt then
    local result = numlua.poly1d(p:get(1))
    for index = 2, p:numel() do
      result = result * x + p:get(index)
    end
    return result
  end
  local point
  if torch.is_tensor(x) then
    point = x
  elseif type(x) == "table" then
    local ok, converted = pcall(torch.tensor, x)
    if not ok then
      error("numlua.polyval: x is not numeric: " .. tostring(converted), 2)
    end
    point = converted
  elseif type(x) == "number" then
    point = torch.tensor(x)
  else
    error("numlua.polyval expects x to be a tensor, table, or number, got " ..
      type(x), 2)
  end

  local p_complex = p.is_complex and p:is_complex()
  local x_complex = point.is_complex and point:is_complex()
  local dtype
  if p_complex or x_complex then
    dtype = numlua.result_type(p:dtype(), point:dtype())
    if dtype ~= "complex64" and dtype ~= "complex128" then
      dtype = "complex128"
    end
  else
    dtype = (p:dtype() == "float32" and point:dtype() == "float32")
      and "float32" or "float64"
  end
  p = p:to(dtype)
  point = point:to(dtype)
  local result = point:mul(0):add(p:select(1, 1))
  for index = 2, p:numel() do
    result = result:mul(point):add(p:select(1, index))
  end
  return result
end

-- polyfit solves a least-squares polynomial fit and returns coefficients in
-- descending-degree order.  It uses the existing Vandermonde and SVD least
-- squares helpers, so no new solver lives here.
function numlua.polyfit(x, y, degree, rcond, full, weights, covariance)
  local function xvector(value)
    if torch.is_tensor(value) then
      if value:dim() ~= 1 then
        error("numlua.polyfit expects 1-D x and y", 2)
      end
      return value:to("float64")
    elseif type(value) == "table" then
      local ok, converted = pcall(torch.tensor, value, { dtype = "float64" })
      if not ok or converted:dim() ~= 1 then
        error("numlua.polyfit expects numeric 1-D x and y", 2)
      end
      return converted
    end
    error("numlua.polyfit expects 1-D x and y tensors or tables", 2)
  end

  local function yarray(value)
    if torch.is_tensor(value) then
      if value:dim() ~= 1 and value:dim() ~= 2 then
        error("numlua.polyfit expects 1-D or 2-D y", 2)
      end
      if value.is_complex and value:is_complex() then return value end
      return value:to("float64")
    elseif type(value) == "table" then
      local ok, converted = pcall(torch.tensor, value, { dtype = "float64" })
      if not ok or (converted:dim() ~= 1 and converted:dim() ~= 2) then
        error("numlua.polyfit expects numeric 1-D or 2-D y", 2)
      end
      return converted
    end
    error("numlua.polyfit expects 1-D or 2-D y tensors or tables", 2)
  end

  x = xvector(x)
  y = yarray(y)
  if x:numel() ~= y:size(1) then
    error("numlua.polyfit: x and y must have the same length", 2)
  end
  if type(degree) ~= "number" or degree ~= degree or degree % 1 ~= 0 or
      degree < 0 then
    error("numlua.polyfit: degree must be a non-negative integer", 2)
  end
  if x:numel() <= degree then
    error("numlua.polyfit: degree must be smaller than the number of points", 2)
  end
  if full ~= nil and type(full) ~= "boolean" then
    error("numlua.polyfit: full must be a boolean or nil", 2)
  end
  if covariance ~= nil and covariance ~= true and covariance ~= false and
      covariance ~= "unscaled" then
    error("numlua.polyfit: cov must be a boolean, 'unscaled', or nil", 2)
  end
  rcond = rcond or 1e-15
  if type(rcond) ~= "number" or rcond ~= rcond or rcond < 0 then
    error("numlua.polyfit: rcond must be non-negative or nil", 2)
  end

  local design = numlua.vander(x, degree + 1, true)
  local complex_y = y.is_complex and y:is_complex()
  if complex_y then design = design:to("complex128") end
  local target = y
  if weights ~= nil then
    local values
    if torch.is_tensor(weights) then
      values = weights:to("float64")
    else
      local ok
      ok, values = pcall(torch.tensor, weights, { dtype = "float64" })
      if not ok then values = nil end
    end
    if values == nil or values:dim() ~= 1 or
        values:numel() ~= x:numel() then
      error("numlua.polyfit: weights must be 1-D and match x", 2)
    end
    if values:min():item() < 0 then
      error("numlua.polyfit: weights must be non-negative", 2)
    end
    if values:sum():item() <= 0 then
      error("numlua.polyfit: weights must have positive sum", 2)
    end
    local scale = values:sqrt()
    local design_scale = complex_y and scale:to(design:dtype()) or scale
    design = design:mul(design_scale:reshape({ x:numel(), 1 }))
    local target_scale = complex_y and scale:to(y:dtype()) or scale
    if y:dim() == 1 then
      target = y:mul(target_scale)
    else
      target = y:mul(target_scale:reshape({ x:numel(), 1 }))
    end
  end

  local u, singular, vh = linalg.svd(design, false)
  local largest = singular:numel() > 0 and singular:max():item() or 0
  local cutoff = rcond * (largest > 0 and largest or 1)
  local rank = 0
  for index = 1, singular:numel() do
    if singular:get(index) > cutoff then rank = rank + 1 end
  end
  local ascending = linalg.pinv(design, rcond):matmul(target)
  local coefficients = numlua.flip(ascending, 1)
  local residuals = torch.empty({ 0 }, { dtype = "float64" })
  if rank == degree + 1 and x:numel() > degree + 1 then
    local mismatch = design:matmul(ascending):sub(target)
    local difference = complex_y and mismatch:abs():pow(2) or mismatch:pow(2)
    if y:dim() == 1 then
      residuals = difference:sum():reshape({})
    else
      residuals = difference:sum(1):reshape({ y:size(2) })
    end
  end

  if full then
    return coefficients, residuals, torch.tensor(rank, { dtype = "int64" }),
      singular, rcond
  end
  if covariance then
    if rank ~= degree + 1 or x:numel() <= degree + 1 then
      error("numlua.polyfit: covariance requires a full-rank fit with " ..
        "more points than coefficients", 2)
    end
    local normal = design:t():matmul(design)
    local base = numlua.flip(numlua.flip(linalg.inv(normal), 1), 2)
    if y:dim() == 1 then
      local factor = covariance == "unscaled" and 1 or
        residuals:item() / (x:numel() - degree - 1)
      return coefficients, base:mul(factor)
    end
    local columns = y:size(2)
    local expanded = base:unsqueeze(3):expand({ base:size(1),
      base:size(2), columns })
    local factors
    if covariance == "unscaled" then
      factors = torch.ones({ columns }, { dtype = "float64" })
    else
      factors = residuals:div(x:numel() - degree - 1)
    end
    return coefficients, expanded:mul(factors:reshape({ 1, 1, columns }))
  end
  return coefficients
end
local function polynomial_values(value, name)
  local p = polynomial_coefficients(value, name)
  if p:numel() == 0 then
    error("numlua." .. name .. " expects at least one coefficient", 2)
  end
  return p:to("float64"):totable()
end

numlua._poly_util = {}

function numlua._poly_util.is_complex(value)
  return torch.is_tensor(value) and value.is_complex and value:is_complex()
end

function numlua._poly_util.pairs(value, prefix)
  local t
  if torch.is_tensor(value) then
    t = value
  elseif type(value) == "table" then
    local ok, converted = pcall(torch.tensor, value)
    if not ok then
      error(prefix .. ": coefficients are not numeric", 3)
    end
    t = converted
  else
    error(prefix .. ": coefficients must be a 1-D tensor or table", 3)
  end
  if t:dim() ~= 1 then
    error(prefix .. ": coefficients must be 1-D", 3)
  end
  if t:numel() == 0 then
    error(prefix .. ": coefficients must not be empty", 3)
  end
  local complex = t.is_complex and t:is_complex()
  local real = complex and t:real():to("float64"):totable()
    or t:to("float64"):totable()
  local imag = {}
  if complex then
    local values = t:imag():to("float64"):totable()
    for index = 1, #real do imag[index] = values[index] end
  else
    for index = 1, #real do imag[index] = 0 end
  end
  local items = {}
  for index = 1, #real do items[index] = { real[index], imag[index] } end
  return items, complex
end

function numlua._poly_util.line_complex(offset, scale, prefix, kind)
  local function is_complex_scalar(value)
    return torch.is_tensor(value) and value.is_complex and value:is_complex()
      and value:numel() == 1
  end
  if not (is_complex_scalar(offset) or is_complex_scalar(scale)) then
    return nil
  end
  local function parts(value, label)
    if type(value) == "number" then
      if value ~= value or math.abs(value) == math.huge then
        error(prefix .. ": " .. label .. " must be finite", 3)
      end
      return { value, 0 }
    elseif is_complex_scalar(value) then
      local r, i = value:real():item(), value:imag():item()
      if r ~= r or i ~= i or math.abs(r) == math.huge or
          math.abs(i) == math.huge then
        error(prefix .. ": " .. label .. " must be finite", 3)
      end
      return { r, i }
    end
    error(prefix .. ": " .. label .. " must be finite", 3)
  end
  local off, scl = parts(offset, "off"), parts(scale, "scl")
  local result
  if scl[1] == 0 and scl[2] == 0 then
    result = { off }
  elseif kind == "herm" then
    result = { off, { scl[1] / 2, scl[2] / 2 } }
  elseif kind == "lag" then
    result = { { off[1] + scl[1], off[2] + scl[2] },
      { -scl[1], -scl[2] } }
  else
    result = { off, scl }
  end
  return numlua._poly_util.tensor(result, true)
end

function numlua._poly_util.mulx_pairs(kind, c)
  if #c == 1 and numlua._poly_util.is_zero_pair(c[1]) then
    return { { 0, 0 } }
  end
  local result = {}
  for index = 1, #c + 1 do result[index] = { 0, 0 } end
  local function add(slot, value, scale)
    numlua._poly_util.add_scaled(result, slot, value, scale)
  end
  for index = 1, #c do
    local degree = index - 1
    local value = c[index]
    if kind == "cheb" then
      if degree == 0 then add(2, value, 1)
      else add(index + 1, value, 0.5); add(index - 1, value, 0.5) end
    elseif kind == "leg" then
      if degree == 0 then
        add(2, value, 1)
      else
        local denominator = 2 * degree + 1
        add(degree + 2, value, (degree + 1) / denominator)
        add(degree, value, degree / denominator)
      end
    elseif kind == "herm" then
      add(degree + 2, value, 0.5)
      if degree >= 1 then add(degree, value, degree) end
    elseif kind == "herme" then
      add(degree + 2, value, 1)
      if degree >= 1 then add(degree, value, degree) end
    elseif kind == "lag" then
      add(degree + 1, value, 2 * degree + 1)
      add(degree + 2, value, -(degree + 1))
      if degree >= 1 then add(degree, value, -degree) end
    end
  end
  return result
end

function numlua._poly_util.add_scaled(result, slot, pair, scale)
  local target = result[slot]
  target[1] = target[1] + pair[1] * scale
  target[2] = target[2] + pair[2] * scale
end

function numlua._poly_util.scale_all(items, scale)
  for index = 1, #items do
    items[index][1] = items[index][1] * scale
    items[index][2] = items[index][2] * scale
  end
end

function numlua._poly_util.eval_at(val_fn, point, items)
  local tensor = numlua._poly_util.tensor(items, true)
  local result = val_fn(point, tensor)
  return { result:real():item(), result:imag():item() }
end

function numlua._poly_util.binary(left, right, prefix, subtract)
  if not (numlua._poly_util.is_complex(left) or
      numlua._poly_util.is_complex(right)) then
    return nil
  end
  local a = numlua._poly_util.pairs(left, prefix)
  local b = numlua._poly_util.pairs(right, prefix)
  local count = math.max(#a, #b)
  local result = {}
  for index = 1, count do
    local pa = a[index] or { 0, 0 }
    local pb = b[index] or { 0, 0 }
    if subtract then
      result[index] = { pa[1] - pb[1], pa[2] - pb[2] }
    else
      result[index] = { pa[1] + pb[1], pa[2] + pb[2] }
    end
  end
  return numlua._poly_util.tensor(result, true)
end

function numlua._poly_util.trim(value, prefix, tolerance)
  tolerance = tolerance == nil and 0 or tolerance
  if type(tolerance) ~= "number" or tolerance < 0 then
    error(prefix .. ": tol must be non-negative", 2)
  end
  local c = numlua._poly_util.pairs(value, prefix)
  return numlua._poly_util.tensor(
    numlua._poly_util.trim_back(c, tolerance), true)
end

function numlua._poly_util.complex_scalar(value)
  if torch.is_tensor(value) and value.is_complex and value:is_complex() and
      value:numel() == 1 then
    return { value:real():item(), value:imag():item() }, value:dtype()
  end
  return nil
end

function numlua._poly_util.exp_pair(pair)
  local magnitude = math.exp(pair[1])
  return { magnitude * math.cos(pair[2]),
    magnitude * math.sin(pair[2]) }
end

function numlua._poly_util.log_pair(pair)
  local magnitude = math.sqrt(pair[1] * pair[1] + pair[2] * pair[2])
  return { math.log(magnitude), math.atan2(pair[2], pair[1]) }
end

function numlua._poly_util.empty(complex)
  if complex then
    return torch.complex(
      torch.tensor({}, { dtype = "float64" }),
      torch.tensor({}, { dtype = "float64" }))
  end
  return torch.tensor({}, { dtype = "float64" })
end

function numlua._poly_util.tensor(items, complex)
  local real, imag = {}, {}
  for index = 1, #items do
    real[index] = items[index][1]
    imag[index] = items[index][2] or 0
  end
  if complex then
    return torch.complex(
      torch.tensor(real, { dtype = "float64" }),
      torch.tensor(imag, { dtype = "float64" }))
  end
  return torch.tensor(real, { dtype = "float64" })
end

function numlua._poly_util.zero_pair()
  return { 0, 0 }
end

function numlua._poly_util.is_zero_pair(value)
  return value[1] == 0 and value[2] == 0
end

function numlua._poly_util.multiply_pair(left, right)
  return {
    left[1] * right[1] - left[2] * right[2],
    left[1] * right[2] + left[2] * right[1],
  }
end

function numlua._poly_util.divide_pair(left, right)
  local denominator = right[1] * right[1] + right[2] * right[2]
  return {
    (left[1] * right[1] + left[2] * right[2]) / denominator,
    (left[2] * right[1] - left[1] * right[2]) / denominator,
  }
end

function numlua._poly_util.trim_front(items)
  local first = 1
  while first < #items and numlua._poly_util.is_zero_pair(items[first]) do
    first = first + 1
  end
  if first > #items then return { { 0, 0 } } end
  local result = {}
  for index = first, #items do result[#result + 1] = items[index] end
  return result
end

function numlua._poly_util.trim_back(items, tolerance)
  tolerance = tolerance or 0
  local last = #items
  while last > 1 and
      math.sqrt(items[last][1] ^ 2 + items[last][2] ^ 2) <= tolerance do
    last = last - 1
  end
  local result = {}
  for index = 1, last do result[index] = items[index] end
  return result
end

local function trimmed_coefficients(values)
  local first = 1
  while first < #values and values[first] == 0 do first = first + 1 end
  local result = {}
  for index = first, #values do result[#result + 1] = values[index] end
  if #result == 0 then result[1] = 0 end
  return result
end

function numlua.polyadd(left, right)
  local lt = polynomial_coefficients(left, "polyadd")
  local rt = polynomial_coefficients(right, "polyadd")
  if numlua._poly_util.is_complex(lt) or numlua._poly_util.is_complex(rt) then
    local a = numlua._poly_util.pairs(lt, "numlua.polyadd")
    local b = numlua._poly_util.pairs(rt, "numlua.polyadd")
    local count = math.max(#a, #b)
    local result = {}
    for index = 1, count do
      local ai, bi = index - (count - #a), index - (count - #b)
      local pa = ai >= 1 and a[ai] or { 0, 0 }
      local pb = bi >= 1 and b[bi] or { 0, 0 }
      result[index] = { pa[1] + pb[1], pa[2] + pb[2] }
    end
    return numlua._poly_util.tensor(
      numlua._poly_util.trim_front(result), true)
  end
  local a = polynomial_values(left, "polyadd")
  local b = polynomial_values(right, "polyadd")
  local count = math.max(#a, #b)
  local result = {}
  for index = 1, count do
    local ai = index - (count - #a)
    local bi = index - (count - #b)
    result[index] = (ai >= 1 and a[ai] or 0) + (bi >= 1 and b[bi] or 0)
  end
  return torch.tensor(trimmed_coefficients(result), { dtype = "float64" })
end

function numlua.polysub(left, right)
  local lt = polynomial_coefficients(left, "polysub")
  local rt = polynomial_coefficients(right, "polysub")
  if numlua._poly_util.is_complex(lt) or numlua._poly_util.is_complex(rt) then
    local a = numlua._poly_util.pairs(lt, "numlua.polysub")
    local b = numlua._poly_util.pairs(rt, "numlua.polysub")
    local count = math.max(#a, #b)
    local result = {}
    for index = 1, count do
      local ai, bi = index - (count - #a), index - (count - #b)
      local pa = ai >= 1 and a[ai] or { 0, 0 }
      local pb = bi >= 1 and b[bi] or { 0, 0 }
      result[index] = { pa[1] - pb[1], pa[2] - pb[2] }
    end
    return numlua._poly_util.tensor(
      numlua._poly_util.trim_front(result), true)
  end
  local a = polynomial_values(left, "polysub")
  local b = polynomial_values(right, "polysub")
  local count = math.max(#a, #b)
  local result = {}
  for index = 1, count do
    local ai = index - (count - #a)
    local bi = index - (count - #b)
    result[index] = (ai >= 1 and a[ai] or 0) - (bi >= 1 and b[bi] or 0)
  end
  return torch.tensor(trimmed_coefficients(result), { dtype = "float64" })
end

function numlua.polymul(left, right)
  local lt = polynomial_coefficients(left, "polymul")
  local rt = polynomial_coefficients(right, "polymul")
  if numlua._poly_util.is_complex(lt) or numlua._poly_util.is_complex(rt) then
    local a = numlua._poly_util.pairs(lt, "numlua.polymul")
    local b = numlua._poly_util.pairs(rt, "numlua.polymul")
    local result = {}
    for index = 1, #a + #b - 1 do result[index] = { 0, 0 } end
    for i = 1, #a do
      for j = 1, #b do
        local product = numlua._poly_util.multiply_pair(a[i], b[j])
        local slot = result[i + j - 1]
        slot[1], slot[2] = slot[1] + product[1], slot[2] + product[2]
      end
    end
    return numlua._poly_util.tensor(
      numlua._poly_util.trim_front(result), true)
  end
  local a = polynomial_values(left, "polymul")
  local b = polynomial_values(right, "polymul")
  local result = {}
  for index = 1, #a + #b - 1 do result[index] = 0 end
  for i = 1, #a do
    for j = 1, #b do
      result[i + j - 1] = result[i + j - 1] + a[i] * b[j]
    end
  end
  return torch.tensor(trimmed_coefficients(result), { dtype = "float64" })
end

function numlua.polydiv(dividend, divisor)
  local dt = polynomial_coefficients(dividend, "polydiv")
  local vt = polynomial_coefficients(divisor, "polydiv")
  if numlua._poly_util.is_complex(dt) or numlua._poly_util.is_complex(vt) then
    local a = numlua._poly_util.trim_front(
      numlua._poly_util.pairs(dt, "numlua.polydiv"))
    local b = numlua._poly_util.trim_front(
      numlua._poly_util.pairs(vt, "numlua.polydiv"))
    if #b == 1 and numlua._poly_util.is_zero_pair(b[1]) then
      error("numlua.polydiv: divisor must not be zero", 2)
    end
    local quotient, remainder = {}, {}
    for index = 1, #a do remainder[index] = { a[index][1], a[index][2] } end
    local count = math.max(0, #a - #b + 1)
    for index = 1, count do quotient[index] = { 0, 0 } end
    for index = 1, count do
      local coefficient = numlua._poly_util.divide_pair(remainder[index], b[1])
      quotient[index] = coefficient
      for j = 1, #b do
        local product = numlua._poly_util.multiply_pair(coefficient, b[j])
        local slot = remainder[index + j - 1]
        slot[1], slot[2] = slot[1] - product[1], slot[2] - product[2]
      end
    end
    if #quotient == 0 then quotient[1] = { 0, 0 } end
    return numlua._poly_util.tensor(
        numlua._poly_util.trim_front(quotient), true),
      numlua._poly_util.tensor(
        numlua._poly_util.trim_front(remainder), true)
  end
  local a = trimmed_coefficients(polynomial_values(dividend, "polydiv"))
  local b = trimmed_coefficients(polynomial_values(divisor, "polydiv"))
  local zero = true
  for index = 1, #b do
    if b[index] ~= 0 then zero = false break end
  end
  if zero then error("numlua.polydiv: divisor must not be zero", 2) end

  local quotient = {}
  local remainder = {}
  for index = 1, #a do remainder[index] = a[index] end
  local count = math.max(0, #a - #b + 1)
  for index = 1, count do quotient[index] = 0 end
  for index = 1, count do
    local coefficient = remainder[index] / b[1]
    quotient[index] = coefficient
    for j = 1, #b do
      remainder[index + j - 1] = remainder[index + j - 1] - coefficient * b[j]
    end
  end
  if #quotient == 0 then quotient[1] = 0 end
  return torch.tensor(trimmed_coefficients(quotient), { dtype = "float64" }),
    torch.tensor(trimmed_coefficients(remainder), { dtype = "float64" })
end

function numlua.roots(coefficients)
  local ct = polynomial_coefficients(coefficients, "roots")
  local values = numlua._poly_util.pairs(ct, "numlua.roots")
  local first = 1
  while first < #values and numlua._poly_util.is_zero_pair(values[first]) do
    first = first + 1
  end
  if numlua._poly_util.is_zero_pair(values[first]) then
    error("numlua.roots expects a non-zero polynomial", 2)
  end
  local degree = #values - first
  if degree <= 0 then
    return numlua._poly_util.empty(numlua._poly_util.is_complex(ct))
  end
  local a = {}
  for index = 0, degree do
    a[index] = numlua._poly_util.divide_pair(values[first + index],
      values[first])
  end
  local radius = 1
  for index = 1, degree do
    radius = math.max(radius,
      1 + math.sqrt(a[index][1] ^ 2 + a[index][2] ^ 2))
  end
  local function csub(x, y) return { x[1] - y[1], x[2] - y[2] } end
  local function cmul(x, y)
    return { x[1] * y[1] - x[2] * y[2], x[1] * y[2] + x[2] * y[1] }
  end
  local function cdiv(x, y)
    local denom = y[1] * y[1] + y[2] * y[2]
    return {
      (x[1] * y[1] + x[2] * y[2]) / denom,
      (x[2] * y[1] - x[1] * y[2]) / denom,
    }
  end
  local function evaluate(x)
    local result = { a[0][1], a[0][2] }
    for index = 1, degree do
      result = cmul(result, x)
      result[1] = result[1] + a[index][1]
      result[2] = result[2] + a[index][2]
    end
    return result
  end
  local current = {}
  for index = 1, degree do
    local angle = 2 * math.pi * (index - 1) / degree + 0.4
    current[index] = { radius * math.cos(angle), radius * math.sin(angle) }
  end
  for _ = 1, 500 do
    local max_step = 0
    for index = 1, degree do
      local numerator = evaluate(current[index])
      local denominator = { 1, 0 }
      for other = 1, degree do
        if other ~= index then
          denominator = cmul(denominator,
            csub(current[index], current[other]))
        end
      end
      local delta = cdiv(numerator, denominator)
      current[index] = csub(current[index], delta)
      max_step = math.max(max_step, math.sqrt(delta[1] ^ 2 + delta[2] ^ 2))
    end
    if max_step < 1e-12 then break end
  end
  local real_roots, imag_roots = {}, {}
  local complex_result = false
  for index = 1, degree do
    local root = current[index]
    real_roots[index] = root[1]
    imag_roots[index] = root[2]
    if math.abs(root[2]) > 1e-6 * (1 + math.abs(root[1])) then
      complex_result = true
    end
  end
  if complex_result then
    return torch.complex(
      torch.tensor(real_roots, { dtype = "float64" }),
      torch.tensor(imag_roots, { dtype = "float64" }))
  end
  return torch.tensor(real_roots, { dtype = "float64" })
end

function numlua.polyder(coefficients, order)
  local ct = polynomial_coefficients(coefficients, "polyder")
  order = order == nil and 1 or order
  if type(order) ~= "number" or order % 1 ~= 0 or order < 0 then
    error("numlua.polyder: order must be a non-negative integer", 2)
  end
  if numlua._poly_util.is_complex(ct) then
    local values = numlua._poly_util.pairs(ct, "numlua.polyder")
    for _ = 1, order do
      if #values <= 1 then
        values = { { 0, 0 } }
        break
      end
      local next = {}
      for index = 1, #values - 1 do
        local factor = #values - index
        next[index] = { values[index][1] * factor, values[index][2] * factor }
      end
      values = next
    end
    return numlua._poly_util.tensor(
      numlua._poly_util.trim_front(values), true)
  end
  local values = polynomial_values(coefficients, "polyder")
  for _ = 1, order do
    if #values <= 1 then
      values = { 0 }
      break
    end
    local next = {}
    for index = 1, #values - 1 do
      next[index] = values[index] * (#values - index)
    end
    values = next
  end
  return torch.tensor(trimmed_coefficients(values), { dtype = "float64" })
end

function numlua.polyint(coefficients, constant)
  local ct = polynomial_coefficients(coefficients, "polyint")
  constant = constant == nil and 0 or constant
  if type(constant) ~= "number" then
    error("numlua.polyint: constant must be a number or nil", 2)
  end
  if numlua._poly_util.is_complex(ct) then
    local values = numlua._poly_util.pairs(ct, "numlua.polyint")
    local result = {}
    for index = 1, #values do
      local divisor = #values - index + 1
      result[index] = {
        values[index][1] / divisor, values[index][2] / divisor,
      }
    end
    result[#result + 1] = { constant, 0 }
    return numlua._poly_util.tensor(
      numlua._poly_util.trim_front(result), true)
  end
  local values = polynomial_values(coefficients, "polyint")
  local result = {}
  for index = 1, #values do
    result[index] = values[index] / (#values - index + 1)
  end
  result[#result + 1] = constant
  return torch.tensor(trimmed_coefficients(result), { dtype = "float64" })
end

function numlua.poly(roots)
  if torch.is_tensor(roots) then
    if roots:numel() == 0 then
      if numlua._poly_util.is_complex(roots) then
        return torch.complex(
          torch.tensor({ 1 }, { dtype = "float64" }),
          torch.tensor({ 0 }, { dtype = "float64" }))
      end
      return torch.tensor({ 1 }, { dtype = "float64" })
    end
  elseif type(roots) == "table" and #roots == 0 then
    return torch.tensor({ 1 }, { dtype = "float64" })
  end
  local rt = polynomial_coefficients(roots, "poly")
  if numlua._poly_util.is_complex(rt) then
    local values = numlua._poly_util.pairs(rt, "numlua.poly")
    local result = { { 1, 0 } }
    for index = 1, #values do
      local factor = { { 1, 0 }, { -values[index][1], -values[index][2] } }
      local next = {}
      for position = 1, #result + 1 do next[position] = { 0, 0 } end
      for i = 1, #result do
        for j = 1, #factor do
          local product = numlua._poly_util.multiply_pair(
            result[i], factor[j])
          local slot = next[i + j - 1]
          slot[1], slot[2] = slot[1] + product[1], slot[2] + product[2]
        end
      end
      result = next
    end
    return numlua._poly_util.tensor(result, true)
  end
  local values = polynomial_values(roots, "poly")
  local result = { 1 }
  for index = 1, #values do
    local factor = { 1, -values[index] }
    local next = {}
    for position = 1, #result + 1 do next[position] = 0 end
    for i = 1, #result do
      for j = 1, #factor do
        next[i + j - 1] = next[i + j - 1] + result[i] * factor[j]
      end
    end
    result = next
  end
  return torch.tensor(result, { dtype = "float64" })
end

local function set_sequence(value, name)
  if torch.is_tensor(value) then return value:reshape(-1) end
  if type(value) == "table" then
    local ok, converted = pcall(torch.tensor, value)
    if not ok then
      error("numlua." .. name .. ": values are not numeric: " ..
        tostring(converted), 2)
    end
    return converted:reshape(-1)
  end
  error("numlua." .. name .. " expects a tensor or table", 2)
end

local function set_lookup(values)
  local lookup = {}
  for index = 1, #values do lookup[values[index]] = true end
  return lookup
end

local function set_result(values, dtype)
  return torch.tensor(values, { dtype = dtype })
end

numlua._set_util = {}

function numlua._set_util.items(t)
  local real = t:real():reshape(-1):totable()
  local imag = t:imag():reshape(-1):totable()
  local result = {}
  for index = 1, #real do
    result[index] = {
      r = real[index], i = imag[index],
      key = tostring(real[index]) .. "|" .. tostring(imag[index]),
    }
  end
  return result
end

function numlua._set_util.tensor(items, dtype)
  local real_dtype = dtype == "complex64" and "float32" or "float64"
  local real_values, imag_values = {}, {}
  for index = 1, #items do
    real_values[index] = items[index].r
    imag_values[index] = items[index].i
  end
  return torch.complex(
    torch.tensor(real_values, { dtype = real_dtype }),
    torch.tensor(imag_values, { dtype = real_dtype }))
end

function numlua._set_util.promote(left, right)
  local left_complex = left.is_complex and left:is_complex()
  local right_complex = right.is_complex and right:is_complex()
  if not left_complex and not right_complex then return left, right end
  local dtype = numlua.result_type(left:dtype(), right:dtype())
  if dtype ~= "complex64" and dtype ~= "complex128" then
    dtype = "complex128"
  end
  if left:dtype() ~= dtype then left = left:to(dtype) end
  if right:dtype() ~= dtype then right = right:to(dtype) end
  return left, right
end

function numlua._set_util.lookup(items)
  local lookup = {}
  for _, item in ipairs(items) do lookup[item.key] = true end
  return lookup
end

function numlua.intersect1d(left, right, assume_unique, return_indices)
  if assume_unique ~= nil and type(assume_unique) ~= "boolean" then
    error("numlua.intersect1d: assume_unique must be a boolean or nil", 2)
  end
  if return_indices ~= nil and type(return_indices) ~= "boolean" then
    error("numlua.intersect1d: return_indices must be a boolean or nil", 2)
  end
  local raw_a = set_sequence(left, "intersect1d")
  local raw_b = set_sequence(right, "intersect1d")
  local complex_a = raw_a.is_complex and raw_a:is_complex()
  local complex_b = raw_b.is_complex and raw_b:is_complex()
  if complex_a or complex_b then
    raw_a, raw_b = numlua._set_util.promote(raw_a, raw_b)
    local a, b = raw_a, raw_b
    if not assume_unique then
      a, b = numlua.unique(a), numlua.unique(b)
    end
    local lookup = numlua._set_util.lookup(numlua._set_util.items(b))
    local selected = {}
    for _, item in ipairs(numlua._set_util.items(a)) do
      if lookup[item.key] then selected[#selected + 1] = item end
    end
    local values = numlua._set_util.tensor(selected, a:dtype())
    if not return_indices then return values end
    local left_first, right_first = {}, {}
    for index, item in ipairs(numlua._set_util.items(raw_a)) do
      if left_first[item.key] == nil then left_first[item.key] = index end
    end
    for index, item in ipairs(numlua._set_util.items(raw_b)) do
      if right_first[item.key] == nil then right_first[item.key] = index end
    end
    local left_indices, right_indices = {}, {}
    for index, item in ipairs(selected) do
      left_indices[index] = left_first[item.key]
      right_indices[index] = right_first[item.key]
    end
    return values, torch.tensor(left_indices, { dtype = "int64" }),
      torch.tensor(right_indices, { dtype = "int64" })
  end
  local a, b = raw_a, raw_b
  if not assume_unique then
    a, b = numlua.unique(a), numlua.unique(b)
  end
  local lookup = set_lookup(b:totable())
  local result = {}
  for _, value in ipairs(a:totable()) do
    if lookup[value] then result[#result + 1] = value end
  end
  local values = set_result(result, a:dtype())
  if not return_indices then return values end
  local left_first, right_first = {}, {}
  for index, value in ipairs(raw_a:totable()) do
    if left_first[value] == nil then left_first[value] = index end
  end
  for index, value in ipairs(raw_b:totable()) do
    if right_first[value] == nil then right_first[value] = index end
  end
  local left_indices, right_indices = {}, {}
  for index, value in ipairs(result) do
    left_indices[index] = left_first[value]
    right_indices[index] = right_first[value]
  end
  return values, torch.tensor(left_indices, { dtype = "int64" }),
    torch.tensor(right_indices, { dtype = "int64" })
end

function numlua.union1d(left, right)
  local left_t = set_sequence(left, "union1d")
  local right_t = set_sequence(right, "union1d")
  local complex = (left_t.is_complex and left_t:is_complex()) or
    (right_t.is_complex and right_t:is_complex())
  if complex then
    left_t, right_t = numlua._set_util.promote(left_t, right_t)
  end
  local a = numlua.unique(left_t)
  local b = numlua.unique(right_t):to(a:dtype())
  return numlua.unique(torch.cat({ a, b }, 1))
end

function numlua.setdiff1d(left, right, assume_unique, return_indices)
  if assume_unique ~= nil and type(assume_unique) ~= "boolean" then
    error("numlua.setdiff1d: assume_unique must be a boolean or nil", 2)
  end
  if return_indices ~= nil and type(return_indices) ~= "boolean" then
    error("numlua.setdiff1d: return_indices must be a boolean or nil", 2)
  end
  local raw_a = set_sequence(left, "setdiff1d")
  local a = raw_a
  local b = set_sequence(right, "setdiff1d")
  local complex_a = raw_a.is_complex and raw_a:is_complex()
  local complex_b = b.is_complex and b:is_complex()
  if complex_a or complex_b then
    raw_a, b = numlua._set_util.promote(raw_a, b)
    a = raw_a
    if not assume_unique then a, b = numlua.unique(a), numlua.unique(b) end
    local lookup = numlua._set_util.lookup(numlua._set_util.items(b))
    local selected = {}
    for _, item in ipairs(numlua._set_util.items(a)) do
      if not lookup[item.key] then selected[#selected + 1] = item end
    end
    local values = numlua._set_util.tensor(selected, a:dtype())
    if not return_indices then return values end
    local first = {}
    for index, item in ipairs(numlua._set_util.items(raw_a)) do
      if first[item.key] == nil then first[item.key] = index end
    end
    local indices = {}
    for index, item in ipairs(selected) do indices[index] = first[item.key] end
    return values, torch.tensor(indices, { dtype = "int64" })
  end
  if not assume_unique then a, b = numlua.unique(a), numlua.unique(b) end
  b = set_lookup(b:totable())
  local result = {}
  for _, value in ipairs(a:totable()) do
    if not b[value] then result[#result + 1] = value end
  end
  local values = set_result(result, a:dtype())
  if not return_indices then return values end
  local first = {}
  for index, value in ipairs(raw_a:totable()) do
    if first[value] == nil then first[value] = index end
  end
  local indices = {}
  for index, value in ipairs(result) do indices[index] = first[value] end
  return values, torch.tensor(indices, { dtype = "int64" })
end

function numlua.setxor1d(left, right, assume_unique, return_indices)
  if assume_unique ~= nil and type(assume_unique) ~= "boolean" then
    error("numlua.setxor1d: assume_unique must be a boolean or nil", 2)
  end
  if return_indices ~= nil and type(return_indices) ~= "boolean" then
    error("numlua.setxor1d: return_indices must be a boolean or nil", 2)
  end
  local raw_a = set_sequence(left, "setxor1d")
  local raw_b = set_sequence(right, "setxor1d")
  local complex_a = raw_a.is_complex and raw_a:is_complex()
  local complex_b = raw_b.is_complex and raw_b:is_complex()
  if complex_a or complex_b then
    raw_a, raw_b = numlua._set_util.promote(raw_a, raw_b)
    local a, b = raw_a, raw_b
    if not assume_unique then a, b = numlua.unique(a), numlua.unique(b) end
    local a_items, b_items = numlua._set_util.items(a),
      numlua._set_util.items(b)
    local a_lookup = numlua._set_util.lookup(a_items)
    local b_lookup = numlua._set_util.lookup(b_items)
    local selected = {}
    for _, item in ipairs(a_items) do
      if not b_lookup[item.key] then selected[#selected + 1] = item end
    end
    for _, item in ipairs(b_items) do
      if not a_lookup[item.key] then selected[#selected + 1] = item end
    end
    local tensor = numlua._set_util.tensor(selected, a:dtype())
    local values = assume_unique and tensor or numlua.unique(tensor)
    if not return_indices then return values end
    local first = {}
    for index, item in ipairs(numlua._set_util.items(raw_a)) do
      if first[item.key] == nil then first[item.key] = index end
    end
    local raw_a_count = raw_a:numel()
    for index, item in ipairs(numlua._set_util.items(raw_b)) do
      if first[item.key] == nil then first[item.key] = raw_a_count + index end
    end
    local indices = {}
    for index, item in ipairs(numlua._set_util.items(values)) do
      indices[index] = first[item.key]
    end
    return values, torch.tensor(indices, { dtype = "int64" })
  end
  local a, b = raw_a, raw_b
  if not assume_unique then a, b = numlua.unique(a), numlua.unique(b) end
  b = b:to(a:dtype())
  local a_values, b_values = a:totable(), b:totable()
  local a_set, b_set = set_lookup(a_values), set_lookup(b_values)
  local result = {}
  for _, value in ipairs(a_values) do
    if not b_set[value] then result[#result + 1] = value end
  end
  for _, value in ipairs(b_values) do
    if not a_set[value] then result[#result + 1] = value end
  end
  local tensor = torch.tensor(result, { dtype = a:dtype() })
  local values = assume_unique and tensor or numlua.unique(tensor)
  if not return_indices then return values end
  local first = {}
  local a_raw_values, b_raw_values = raw_a:totable(), raw_b:totable()
  for index, value in ipairs(a_raw_values) do
    if first[value] == nil then first[value] = index end
  end
  for index, value in ipairs(b_raw_values) do
    if first[value] == nil then first[value] = #a_raw_values + index end
  end
  local indices = {}
  for index, value in ipairs(values:totable()) do
    indices[index] = first[value]
  end
  return values, torch.tensor(indices, { dtype = "int64" })
end

function numlua.isin(element, test_elements, invert)
  element = shape_array_like(element, "isin")
  if invert ~= nil and type(invert) ~= "boolean" then
    error("numlua.isin: invert must be a boolean or nil", 2)
  end
  local test_tensor = set_sequence(test_elements, "isin")
  if (element.is_complex and element:is_complex()) or
      (test_tensor.is_complex and test_tensor:is_complex()) then
    element, test_tensor = numlua._set_util.promote(element, test_tensor)
    local lookup = numlua._set_util.lookup(
      numlua._set_util.items(numlua.unique(test_tensor)))
    local mask = {}
    for _, item in ipairs(numlua._set_util.items(element)) do
      mask[#mask + 1] = lookup[item.key] == true
    end
    local result = torch.tensor(mask, { dtype = "bool" })
    if invert then result = result:logical_not() end
    return result:reshape(element:sizes())
  end
  local lookup = set_lookup(numlua.unique(test_tensor):totable())
  local mask = {}
  for _, value in ipairs(element:reshape(-1):totable()) do
    mask[#mask + 1] = lookup[value] == true
  end
  local result = torch.tensor(mask, { dtype = "bool" })
  if invert then result = result:logical_not() end
  return result:reshape(element:sizes())
end

function numlua.in1d(element, test_elements, invert)
  return numlua.isin(set_sequence(element, "in1d"), test_elements, invert)
end

function numlua.flatnonzero(t)
  t = shape_array_like(t, "flatnonzero")
  local coords = t:reshape(-1):nonzero()
  if coords:numel() == 0 then return coords:reshape(-1) end
  return coords:narrow(2, 1, 1):squeeze(2)
end

local UNIQUE_OPTIONS = {
  equal_nan = true,
  return_index = true,
  return_inverse = true,
  return_counts = true,
  axis = true,
  sorted = true,
}

local function unique_row_key(value)
  if type(value) == "boolean" then return value and 1 or 0 end
  return value
end

local function unique_row_less(left, right)
  for index = 1, #left do
    local a, b = unique_row_key(left[index]), unique_row_key(right[index])
    if a ~= b then
      if a ~= a then return false end
      if b ~= b then return true end
      return a < b
    end
  end
  return false
end

local function unique_row_equal(left, right, equal_nan)
  for index = 1, #left do
    local a, b = left[index], right[index]
    if a ~= b then
      local a_nan = type(a) == "number" and a ~= a
      local b_nan = type(b) == "number" and b ~= b
      if not (equal_nan and a_nan and b_nan) then return false end
    end
  end
  return true
end

local function unique_axis(t, dim, options)
  local ndim = t:dim()
  local count = t:size(dim)
  local moved = numlua.moveaxis(t, dim, 1)
  local row_size = 1
  for index = 2, ndim do row_size = row_size * moved:size(index) end
  local rows
  if count == 0 then
    rows = torch.empty({ 0, row_size }, { dtype = t:dtype() })
  else
    rows = moved:reshape(count, row_size)
  end

  local row_values = {}
  if t.is_complex and t:is_complex() then
    local real_rows = rows:real()
    local imag_rows = rows:imag()
    for index = 1, count do
      local real_values = real_rows:select(1, index):totable()
      local imag_values = imag_rows:select(1, index):totable()
      local flattened = {}
      for element = 1, #real_values do
        flattened[#flattened + 1] = real_values[element]
        flattened[#flattened + 1] = imag_values[element]
      end
      row_values[index] = flattened
    end
  else
    for index = 1, count do
      row_values[index] = rows:select(1, index):totable()
    end
  end
  local order = {}
  for index = 1, count do order[index] = index end
  if options.sorted ~= false then
    table.sort(order, function(left, right)
      return unique_row_less(row_values[left], row_values[right])
    end)
  end

  local reps, keys, slots, firsts, counts = {}, {}, {}, {}, {}
  for _, original in ipairs(order) do
    local key = row_values[original]
    local slot
    for candidate = 1, #keys do
      if unique_row_equal(keys[candidate], key,
          options.equal_nan == true) then
        slot = candidate
        break
      end
    end
    if slot == nil then
      keys[#keys + 1] = key
      reps[#reps + 1] = original
      slot = #keys
      firsts[slot] = original
      counts[slot] = 0
    end
    slots[original] = slot
    counts[slot] = counts[slot] + 1
    if original < firsts[slot] then firsts[slot] = original end
  end

  local selected = torch.tensor(reps, { dtype = "int64" })
  local values_flat = rows:index_select(1, selected)
  local shape = { #reps }
  for index = 2, ndim do shape[#shape + 1] = moved:size(index) end
  local values = numlua.moveaxis(values_flat:reshape(shape), 1, dim)

  local inverse = {}
  for index = 1, count do inverse[index] = slots[index] end
  local result = { values }
  if options.return_index then
    result[#result + 1] = torch.tensor(firsts, { dtype = "int64" })
  end
  if options.return_inverse then
    result[#result + 1] = torch.tensor(inverse, { dtype = "int64" })
  end
  if options.return_counts then
    result[#result + 1] = torch.tensor(counts, { dtype = "int64" })
  end
  if #result == 1 then return values end
  return unpack(result, 1, #result)
end

-- unique(t[, options]) flattens the input and returns the sorted unique
-- values, optionally followed by first-occurrence indices, the inverse
-- mapping, and counts in NumPy's order.  luatorch supplies the sort/unique
-- kernel; numlua only derives return_index from the inverse mapping.
function numlua.unique(t, options)
  t = shape_array_like(t, "unique")
  if options ~= nil and type(options) ~= "table" then
    error("numlua.unique: options must be a table or nil", 2)
  end
  options = options or {}
  for key in pairs(options) do
    if not UNIQUE_OPTIONS[key] then
      error("numlua.unique: unknown option '" .. tostring(key) .. "'", 2)
    end
  end
  for key in pairs(UNIQUE_OPTIONS) do
    if key ~= "axis" and options[key] ~= nil and
        type(options[key]) ~= "boolean" then
      error("numlua.unique: " .. key .. " must be a boolean or nil", 2)
    end
  end
  if options.axis ~= nil and (type(options.axis) ~= "number" or
      options.axis % 1 ~= 0 or options.axis == 0) then
    error("numlua.unique: axis must be a non-zero integer or nil", 2)
  end
  if options.axis ~= nil then
    local ndim = t:dim()
    if ndim == 0 then
      error("numlua.unique: axis requires at least a 1-D tensor", 2)
    end
    local dim = options.axis > 0 and options.axis
      or ndim + options.axis + 1
    if dim < 1 or dim > ndim then
      error(string.format(
        "numlua.unique: axis %d is out of range for a %d-D tensor",
        options.axis, ndim), 2)
    end
    return unique_axis(t, dim, options)
  end

  local want_index = options.return_index == true
  local want_inverse = options.return_inverse == true
  local want_counts = options.return_counts == true
  local flat = t:reshape({ t:numel() })
  local values, inverse, counts
  if t.is_complex and t:is_complex() then
    local real_values = flat:real():totable()
    local imag_values = flat:imag():totable()
    local equal_nan = options.equal_nan == true
    local function is_nan(value)
      return value ~= value
    end
    local function same(left, right)
      if equal_nan then
        local left_nan = is_nan(real_values[left]) or
          is_nan(imag_values[left])
        local right_nan = is_nan(real_values[right]) or
          is_nan(imag_values[right])
        if left_nan and right_nan then return true end
      end
      return real_values[left] == real_values[right] and
        imag_values[left] == imag_values[right]
    end
    local slots, firsts, count_list, representatives = {}, {}, {}, {}
    for position = 1, #real_values do
      local slot
      for candidate = 1, #representatives do
        if same(representatives[candidate], position) then
          slot = candidate
          break
        end
      end
      if slot == nil then
        representatives[#representatives + 1] = position
        slots[#slots + 1] = #representatives
      else
        slots[#slots + 1] = slot
      end
    end
    for slot = 1, #representatives do
      firsts[slot] = representatives[slot]
      count_list[slot] = 0
    end
    for position = 1, #slots do
      count_list[slots[position]] = count_list[slots[position]] + 1
    end
    local order = {}
    for slot = 1, #representatives do order[slot] = slot end
    if options.sorted ~= false then
      local function compare(left, right)
        local li = representatives[left]
        local ri = representatives[right]
        local lr, li_imag = real_values[li], imag_values[li]
        local rr, ri_imag = real_values[ri], imag_values[ri]
        if lr ~= rr then
          if is_nan(lr) then return false end
          if is_nan(rr) then return true end
          return lr < rr
        end
        if li_imag ~= ri_imag then
          if is_nan(li_imag) then return false end
          if is_nan(ri_imag) then return true end
          return li_imag < ri_imag
        end
        return left < right
      end
      table.sort(order, compare)
    end
    local remap = {}
    for new_slot = 1, #order do remap[order[new_slot]] = new_slot end
    local out_real, out_imag, out_first, out_count = {}, {}, {}, {}
    for new_slot = 1, #order do
      local old_slot = order[new_slot]
      local representative = representatives[old_slot]
      out_real[new_slot] = real_values[representative]
      out_imag[new_slot] = imag_values[representative]
      out_first[new_slot] = firsts[old_slot]
      out_count[new_slot] = count_list[old_slot]
    end
    for position = 1, #slots do slots[position] = remap[slots[position]] end
    local real_dtype = t:dtype() == "complex64" and "float32" or "float64"
    values = torch.complex(
      torch.tensor(out_real, { dtype = real_dtype }),
      torch.tensor(out_imag, { dtype = real_dtype }))
    inverse = torch.tensor(slots, { dtype = "int64" })
    counts = want_counts and
      torch.tensor(out_count, { dtype = "int64" }) or nil
    if want_index then
      local index_tensor = torch.tensor(out_first, { dtype = "int64" })
      if not (want_inverse or want_counts) then
        return values, index_tensor
      end
      local result = { values, index_tensor }
      if want_inverse then result[#result + 1] = inverse end
      if want_counts then result[#result + 1] = counts end
      return unpack(result, 1, #result)
    end
    if want_inverse then
      inverse = inverse:reshape(t:dim() == 0 and { 1 } or t:sizes())
    end
    if not (want_index or want_inverse or want_counts) then return values end
    local result = { values }
    if want_inverse then result[#result + 1] = inverse end
    if want_counts then result[#result + 1] = counts end
    return unpack(result, 1, #result)
  end
  if options.sorted == false then
    local items = flat:totable()
    local keys, slots, firsts, count_list = {}, {}, {}, {}
    for position = 1, #items do
      local item = items[position]
      local slot
      for candidate = 1, #keys do
        local a, b = keys[candidate], item
        if a == b then
          slot = candidate
          break
        end
        if options.equal_nan and type(a) == "number" and a ~= a and
            type(b) == "number" and b ~= b then
          slot = candidate
          break
        end
      end
      if slot == nil then
        keys[#keys + 1] = item
        slot = #keys
        firsts[slot] = position
        count_list[slot] = 0
      end
      slots[position] = slot
      count_list[slot] = count_list[slot] + 1
    end
    values = torch.tensor(keys, { dtype = t:dtype() })
    inverse = torch.tensor(slots, { dtype = "int64" })
    counts = want_counts and
      torch.tensor(count_list, { dtype = "int64" }) or nil
    if want_index then
      local index = torch.tensor(firsts, { dtype = "int64" })
      if not (want_inverse or want_counts) then return values, index end
      local result = { values, index }
      if want_inverse then result[#result + 1] = inverse end
      if want_counts then result[#result + 1] = counts end
      return unpack(result, 1, #result)
    end
    if want_inverse then
      inverse = inverse:reshape(t:dim() == 0 and { 1 } or t:sizes())
    end
    if not (want_index or want_inverse or want_counts) then return values end
    local result = { values }
    if want_inverse then result[#result + 1] = inverse end
    if want_counts then result[#result + 1] = counts end
    return unpack(result, 1, #result)
  end
  values, inverse, counts = flat:unique(
    true, want_index or want_inverse or options.equal_nan, want_counts)
  if options.equal_nan and inverse ~= nil then
    local dtype = t:dtype()
    if dtype == "float16" or dtype == "float32" or dtype == "float64" then
      local value_list = values:reshape(-1):totable()
      local inverse_list = inverse:reshape(-1):totable()
      local first_nan
      for position = 1, #value_list do
        if value_list[position] ~= value_list[position] then
          first_nan = position
          break
        end
      end
      if first_nan ~= nil and first_nan < #value_list then
        local kept, count_list = {}, counts and counts:reshape(-1):totable()
        for position = 1, #value_list do
          if position <= first_nan or value_list[position] == value_list[position]
              then kept[#kept + 1] = value_list[position] end
        end
        if count_list ~= nil then
          local collapsed = {}
          for position = 1, first_nan do collapsed[position] = count_list[position] end
          for position = first_nan + 1, #count_list do
            if value_list[position] ~= value_list[position] then
              collapsed[first_nan] = collapsed[first_nan] + count_list[position]
            else
              collapsed[#collapsed + 1] = count_list[position]
            end
          end
          count_list = collapsed
        end
        for position = 1, #inverse_list do
          if value_list[inverse_list[position]] ~= value_list[inverse_list[position]]
              then inverse_list[position] = first_nan end
        end
        values = torch.tensor(kept, { dtype = dtype })
        if counts ~= nil then counts = torch.tensor(count_list, { dtype = "int64" }) end
        inverse = torch.tensor(inverse_list, { dtype = "int64" })
      end
    end
  end

  local index
  if want_index then
    local first = {}
    local mapping = inverse:reshape(-1):totable()
    for position = 1, #mapping do
      local slot = mapping[position]
      if first[slot] == nil then first[slot] = position end
    end
    index = torch.tensor(first, { dtype = "int64" })
  end
  if want_inverse then
    inverse = inverse:reshape(t:dim() == 0 and { 1 } or t:sizes())
  end

  if not (want_index or want_inverse or want_counts) then
    return values
  end
  local result = { values }
  if want_index then result[#result + 1] = index end
  if want_inverse then result[#result + 1] = inverse end
  if want_counts then result[#result + 1] = counts end
  return unpack(result, 1, #result)
end

function numlua.unique_values(t, axis, equal_nan, sorted)
  t = shape_array_like(t, "unique_values")
  return numlua.unique(t, {
    axis = axis, equal_nan = equal_nan, sorted = sorted,
  })
end

function numlua.unique_counts(t, axis, equal_nan, sorted)
  t = shape_array_like(t, "unique_counts")
  local values, counts = numlua.unique(t, {
    axis = axis, equal_nan = equal_nan, return_counts = true,
    sorted = sorted,
  })
  return values, counts
end

function numlua.unique_inverse(t, axis, equal_nan, sorted)
  t = shape_array_like(t, "unique_inverse")
  local values, inverse = numlua.unique(t, {
    axis = axis, equal_nan = equal_nan, return_inverse = true,
    sorted = sorted,
  })
  return values, inverse
end

function numlua.unique_all(t, axis, equal_nan, sorted)
  t = shape_array_like(t, "unique_all")
  return numlua.unique(t, {
    axis = axis, equal_nan = equal_nan, return_index = true,
    return_inverse = true, return_counts = true, sorted = sorted,
  })
end

function numlua.vecdot(left, right, axis_value)
  left = shape_array_like(left, "vecdot")
  right = shape_array_like(right, "vecdot")
  local promoted = numlua.result_type(left:dtype(), right:dtype())
  if left:dtype() ~= promoted then left = left:to(promoted) end
  if right:dtype() ~= promoted then right = right:to(promoted) end
  local a, b = numlua.broadcast_arrays(left, right)
  if a.is_complex and a:is_complex() then a = a:conj() end
  local dim = axis_value == nil and a:dim() or axis_value
  if dim == 0 then
    error("numlua.vecdot: axis must be non-zero", 2)
  end
  if dim < 0 then dim = a:dim() + dim + 1 end
  if dim < 1 or dim > a:dim() then
    error("numlua.vecdot: axis is out of range", 2)
  end
  return a:mul(b):sum(dim)
end

function numlua.unstack(t, axis_value)
  t = shape_array_like(t, "unstack")
  if t:dim() == 0 then
    error("numlua.unstack expects at least a 1-D tensor", 2)
  end
  local dim = axis_value == nil and 1 or axis_value
  if dim < 0 then dim = t:dim() + dim + 1 end
  if dim < 1 or dim > t:dim() then
    error("numlua.unstack: axis is out of range", 2)
  end
  local result = {}
  for index = 1, t:size(dim) do
    result[index] = t:narrow(dim, index, 1):squeeze(dim)
  end
  return result
end

function numlua.sliding_window_view(t, window_shape, axis_value)
  t = shape_array_like(t, "sliding_window_view")
  local windows = type(window_shape) == "table" and window_shape
    or { window_shape }
  if #windows == 0 then
    error("numlua.sliding_window_view: window shape must not be empty", 2)
  end
  local axes
  if type(axis_value) == "table" then axes = axis_value
  elseif type(axis_value) == "number" then axes = { axis_value }
  elseif axis_value ~= nil then
    error("numlua.sliding_window_view: axis must be a number, table, or nil",
      2)
  end
  if axes == nil then
    axes = {}
    local start_axis = t:dim() - #windows + 1
    if start_axis < 1 then
      error("numlua.sliding_window_view: too many window dimensions", 2)
    end
    for index = 1, #windows do axes[index] = start_axis + index - 1 end
  end
  if #axes ~= #windows then
    error("numlua.sliding_window_view: window and axis lengths differ", 2)
  end
  local normalized, seen = {}, {}
  for index = 1, #axes do
    local axis = axes[index]
    if type(axis) ~= "number" or axis % 1 ~= 0 then
      error("numlua.sliding_window_view: axes must be integers", 2)
    end
    if axis == 0 then
      error("numlua.sliding_window_view: axes are 1-based", 2)
    end
    local dim = axis > 0 and axis or t:dim() + axis + 1
    if dim < 1 or dim > t:dim() then
      error("numlua.sliding_window_view: axis is out of range", 2)
    end
    if seen[dim] then
      error("numlua.sliding_window_view: axes must be unique", 2)
    end
    seen[dim] = true
    normalized[index] = dim
  end
  for index = 1, #windows do
    local value = windows[index]
    if type(value) ~= "number" or value % 1 ~= 0 or value < 1 then
      error("numlua.sliding_window_view: windows must be positive integers",
        2)
    end
    if value > t:size(normalized[index]) then
      error("numlua.sliding_window_view: window exceeds axis length", 2)
    end
  end
  local output_shape, output_size = {}, 1
  local window_axes = {}
  for index = 1, #normalized do window_axes[normalized[index]] = index end
  for dim = 1, t:dim() do
    local index = window_axes[dim]
    output_shape[dim] = index and
      (t:size(dim) - windows[index] + 1) or t:size(dim)
    output_size = output_size * output_shape[dim]
  end
  for index = 1, #windows do output_shape[#output_shape + 1] = windows[index] end
  local result = {}
  local base, offsets = {}, {}
  local function collect_windows(depth)
    if depth > #windows then
      local point = {}
      for dim = 1, t:dim() do point[dim] = base[dim] end
      for index = 1, #windows do
        point[normalized[index]] = base[normalized[index]] + offsets[index]
      end
      result[#result + 1] = t:get(unpack(point))
      return
    end
    for offset = 0, windows[depth] - 1 do
      offsets[depth] = offset
      collect_windows(depth + 1)
    end
  end
  local function collect_spatial(dim)
    if dim > t:dim() then
      collect_windows(1)
      return
    end
    for index = 1, output_shape[dim] do
      base[dim] = index
      collect_spatial(dim + 1)
    end
  end
  collect_spatial(1)
  return torch.tensor(result, { dtype = t:dtype() }):reshape(output_shape)
end

function numlua.broadcast(...)
  local arrays = { ... }
  if #arrays == 0 then
    error("numlua.broadcast expects at least one tensor", 2)
  end
  for index = 1, #arrays do
    local value = arrays[index]
    if not torch.is_tensor(value) then
      if type(value) == "number" or type(value) == "boolean" then
        arrays[index] = torch.tensor(value)
      elseif type(value) == "table" then
        local ok, converted = pcall(torch.tensor, value)
        if not ok then
          error("numlua.broadcast: argument " .. index ..
            " is not numeric", 2)
        end
        arrays[index] = converted
      else
        error("numlua.broadcast: argument " .. index ..
          " must be a tensor, table, or number", 2)
      end
    end
  end
  local sizes = {}
  for index = 1, #arrays do sizes[index] = arrays[index]:sizes() end
  local shape = numlua.broadcast_shapes(unpack(sizes, 1, #sizes))
  local numiter = 1
  for index = 1, #shape do numiter = numiter * shape[index] end
  local broadcasted = { numlua.broadcast_arrays(unpack(arrays, 1, #arrays)) }
  local position = 0
  local function iterator()
    position = position + 1
    if position > numiter then return nil end
    local values = {}
    for index = 1, #broadcasted do
      values[index] = broadcasted[index]:reshape(-1):get(position)
    end
    return values
  end
  local function reset() position = 0 end
  return { shape = shape, ndim = #shape, numiter = numiter,
    iter = iterator, reset = reset }
end

function numlua.nditer(t, options)
  t = shape_array_like(t, "nditer")
  if options ~= nil and type(options) ~= "table" then
    error("numlua.nditer: options must be a table or nil", 2)
  end
  options = options or {}
  local order = options.order or "C"
  if order ~= "C" and order ~= "F" then
    error("numlua.nditer: order must be 'C' or 'F'", 2)
  end
  if options.multi_index ~= nil and
      type(options.multi_index) ~= "boolean" then
    error("numlua.nditer: multi_index must be a boolean or nil", 2)
  end
  local shape = t:sizes()
  local total = t:numel()
  local values, indices = {}, {}
  for position = 1, total do
    local coordinates, remainder = {}, position - 1
    if order == "C" then
      for dim = #shape, 1, -1 do
        coordinates[dim] = remainder % shape[dim] + 1
        remainder = math.floor(remainder / shape[dim])
      end
    else
      for dim = 1, #shape do
        coordinates[dim] = remainder % shape[dim] + 1
        remainder = math.floor(remainder / shape[dim])
      end
    end
    indices[position] = coordinates
    if #shape == 0 then values[position] = t:item()
    else values[position] = t:get(unpack(coordinates)) end
  end
  local position = 0
  local function iterator()
    position = position + 1
    if position > total then return nil end
    if options.multi_index then
      return values[position], indices[position]
    end
    return values[position]
  end
  local function reset() position = 0 end
  return iterator, reset
end

-- nonzero/argwhere use luatorch's C-order coordinate kernel.  luatorch returns
-- a 1-D empty tensor for an empty selection, so normalize that to NumPy's
-- (0, ndim) coordinate shape before splitting or returning it.
local function nonzero_coordinates(t, name)
  t = shape_array_like(t, name)
  if t:dim() == 0 then
    error(string.format(
      "numlua.%s expects at least a 1-D tensor (use numlua.flatnonzero " ..
      "for 0-D input)", name), 3)
  end
  local coords = t:nonzero()
  if coords:numel() == 0 then
    return torch.empty({ 0, t:dim() }, { dtype = "int64" })
  end
  return coords
end

-- nonzero returns one 1-based coordinate tensor per input axis, like NumPy's
-- tuple of index arrays.  The variable number of results follows the input
-- rank; assign one variable per axis or collect the results with a helper.
function numlua.nonzero(t)
  t = shape_array_like(t, "nonzero")
  local coords = nonzero_coordinates(t, "nonzero")
  local result = {}
  for dim = 1, t:dim() do
    result[dim] = coords:narrow(2, dim, 1):squeeze(2)
  end
  return unpack(result, 1, #result)
end

-- argwhere returns an (N, ndim) int64 tensor of 1-based coordinates.
function numlua.argwhere(t)
  return nonzero_coordinates(t, "argwhere")
end

function numlua.percentile(t, q, axis, keepdims, method)
  if type(q) == "table" then
    local scaled = {}
    for i, value in ipairs(q) do
      if type(value) ~= "number" or value < 0 or value > 100 then
        error("numlua.percentile: q entries must be in [0, 100]", 2)
      end
      scaled[i] = value / 100
    end
    return numlua.quantile(t, scaled, axis, keepdims, method)
  end
  if type(q) ~= "number" or q < 0 or q > 100 then
    error("numlua.percentile: q must be in [0, 100]", 2)
  end
  return numlua.quantile(t, q / 100, axis, keepdims, method)
end

local function compress_condition(value)
  if torch.is_tensor(value) then
    if value:dtype() == "bool" then return value end
    return value:ne(0)
  end
  if type(value) == "table" then
    local condition = torch.tensor(value)
    if condition:dtype() == "bool" then return condition end
    return condition:ne(0)
  end
  error("numlua.compress expects a boolean tensor or table, got " ..
    type(value), 2)
end

-- compress(condition, t[, axis]) follows np.compress.  With an axis, the
-- 1-D condition selects slices along that axis; without one it selects from
-- the flattened input.  As in NumPy, a condition shorter than the selected
-- axis is used as a prefix, while a longer one is an error.  The result owns
-- independent storage.
function numlua.compress(condition, t, axis)
  condition = compress_condition(condition)
  if not torch.is_tensor(t) then
    if type(t) == "number" or type(t) == "boolean" then
      t = torch.tensor(t)
    elseif type(t) == "table" then
      local ok, converted = pcall(torch.tensor, t)
      if not ok then
        error("numlua.compress: input is not numeric", 2)
      end
      t = converted
    else
      error("numlua.compress expects a tensor, table, or number", 2)
    end
  end
  if axis == nil then
    local flat_condition = condition:reshape(-1)
    local flat_input = t:reshape(-1)
    if flat_condition:numel() > flat_input:numel() then
      error(string.format(
        "numlua.compress: condition has %d elements but the input has " ..
        "only %d", flat_condition:numel(), flat_input:numel()), 2)
    end
    if flat_condition:numel() < flat_input:numel() then
      flat_input = flat_input:narrow(1, 1, flat_condition:numel())
    end
    return flat_input:masked_select(flat_condition)
  end

  check_axis(axis, "compress")
  if condition:dim() ~= 1 then
    error("numlua.compress with an axis expects a 1-D condition", 2)
  end
  local ndim = t:dim()
  local normalized = axis > 0 and axis or ndim + axis + 1
  if normalized < 1 or normalized > ndim then
    error(string.format(
      "numlua.compress: axis %d is out of range for a %d-D tensor",
      axis, ndim), 2)
  end
  local size = t:size(normalized)
  if condition:numel() > size then
    error(string.format(
      "numlua.compress: condition has %d elements but axis %d has size %d",
      condition:numel(), normalized, size), 2)
  end
  local positions = torch.arange(1, condition:numel() + 1,
    { dtype = "int64" })
  local selected = positions:masked_select(condition)
  return t:index_select(normalized, selected)
end

-- extract is np.extract: flatten both operands and compress the input.
function numlua.extract(condition, t)
  t = shape_array_like(t, "extract")
  return numlua.compress(condition, t)
end

-- trim_zeros removes leading/trailing zero (or false) values from a 1-D
-- tensor.  `trim` is "fb" (default), "bf", "f", or "b".
function numlua.trim_zeros(filt, trim, axis)
  filt = shape_array_like(filt, "trim_zeros")
  trim = trim or "fb"
  if type(trim) ~= "string" then
    error("numlua.trim_zeros: trim must be 'fb', 'bf', 'f', or 'b'", 2)
  end
  trim = trim:lower()
  if trim ~= "fb" and trim ~= "bf" and trim ~= "f" and trim ~= "b" then
    error("numlua.trim_zeros: trim must be 'fb', 'bf', 'f', or 'b'", 2)
  end
  local ndim = filt:dim()
  local selected = {}
  if axis == nil then
    for dim = 1, ndim do selected[dim] = dim end
  elseif type(axis) == "number" then
    if axis ~= axis or axis % 1 ~= 0 or axis == 0 then
      error("numlua.trim_zeros: axis must be a non-zero integer or table", 2)
    end
    local dim = axis < 0 and ndim + axis + 1 or axis
    if dim < 1 or dim > ndim then
      error("numlua.trim_zeros: axis is out of bounds", 2)
    end
    selected[1] = dim
  elseif type(axis) == "table" then
    local seen = {}
    for index = 1, #axis do
      local value = axis[index]
      if type(value) ~= "number" or value ~= value or value % 1 ~= 0 or
          value == 0 then
        error("numlua.trim_zeros: axis entries must be non-zero integers", 2)
      end
      local dim = value < 0 and ndim + value + 1 or value
      if dim < 1 or dim > ndim then
        error("numlua.trim_zeros: axis is out of bounds", 2)
      end
      if seen[dim] then
        error("numlua.trim_zeros: repeated axis", 2)
      end
      seen[dim] = true
      selected[#selected + 1] = dim
    end
  else
    error("numlua.trim_zeros: axis must be a non-zero integer, table, or nil",
      2)
  end
  if ndim == 0 then return filt end
  if #selected == 0 then return filt end

  local mask
  if filt:dtype() == "bool" then
    mask = filt
  else
    mask = filt:ne(0)
  end
  local starts, stops = {}, {}
  local any_nonzero = false
  for dim = 1, ndim do starts[dim] = 1; stops[dim] = filt:size(dim) end
  local bounds_start, bounds_stop = {}, {}
  for dim = 1, ndim do
    local reduced = mask
    for other = 1, ndim do
      if other ~= dim then
        reduced = numlua.any(reduced, other, true)
      end
    end
    local flat = reduced:reshape({ filt:size(dim) }):totable()
    local first, last = nil, nil
    for index = 1, #flat do
      if flat[index] then
        first = first or index
        last = index
      end
    end
    bounds_start[dim] = first
    bounds_stop[dim] = last
    if first ~= nil then any_nonzero = true end
  end
  local selected_set = {}
  for index = 1, #selected do selected_set[selected[index]] = true end
  if not any_nonzero then
    for index = 1, #selected do
      local dim = selected[index]
      starts[dim] = 1
      stops[dim] = 0
    end
  else
    for index = 1, #selected do
      local dim = selected[index]
      local first = bounds_start[dim]
      local last = bounds_stop[dim]
      if first == nil then
        starts[dim] = 1
        stops[dim] = 0
      else
        starts[dim] = trim:find("f", 1, true) and first or 1
        stops[dim] = trim:find("b", 1, true) and last or filt:size(dim)
      end
    end
  end
  local result = filt
  for dim = 1, ndim do
    local length = stops[dim] - starts[dim] + 1
    if length < 0 then length = 0 end
    result = result:narrow(dim, starts[dim], length)
  end
  return result
end

function numlua.argmax(t, axis, keepdims)
  t = shape_array_like(t, "argmax")
  check_axis(axis, "argmax")
  check_keepdims(keepdims, "argmax")
  if t.is_complex and t:is_complex() then
    return numlua._reduce_util.arg_extreme(t, axis, keepdims, true, "argmax")
  end
  return t:argmax(axis, keepdims)
end

function numlua.argmin(t, axis, keepdims)
  t = shape_array_like(t, "argmin")
  check_axis(axis, "argmin")
  check_keepdims(keepdims, "argmin")
  if t.is_complex and t:is_complex() then
    return numlua._reduce_util.arg_extreme(t, axis, keepdims, false, "argmin")
  end
  return t:argmin(axis, keepdims)
end

-- nanargmin/nanargmax ignore NaNs and error on an all-NaN slice, matching
-- NumPy.  Filling with the opposite infinity turns the reduction into the
-- ordinary ATen argmin/argmax after the valid-value check.
local function nan_arg_extremum(t, axis, keepdims, minimum, name)
  t = shape_array_like(t, name)
  check_axis(axis, name)
  check_keepdims(keepdims, name)
  if t.is_complex and t:is_complex() then
    local real_dtype = t:dtype() == "complex64" and "float32" or "float64"
    local missing = numlua.isnan(t)
    local count = missing:logical_not():sum(axis, keepdims)
    if count:eq(0):any():item() then
      error(string.format("numlua.%s: all-NaN slice encountered", name), 2)
    end
    local fill = numlua._reduce_util.complex_fill(
      minimum and math.huge or -math.huge, real_dtype)
    local cleaned = t:masked_fill(missing, fill)
    return minimum and numlua.argmin(cleaned, axis, keepdims)
      or numlua.argmax(cleaned, axis, keepdims)
  end
  if not t:is_floating_point() then
    return minimum and numlua.argmin(t, axis, keepdims)
      or numlua.argmax(t, axis, keepdims)
  end
  local missing = nan_mask(t)
  local count = missing:logical_not():sum(axis, keepdims)
  if count:eq(0):any():item() then
    error(string.format("numlua.%s: all-NaN slice encountered", name), 2)
  end
  local fill = minimum and math.huge or -math.huge
  local cleaned = t:masked_fill(missing, fill)
  return minimum and cleaned:argmin(axis, keepdims)
    or cleaned:argmax(axis, keepdims)
end

function numlua.nanargmin(t, axis, keepdims)
  return nan_arg_extremum(t, axis, keepdims, true, "nanargmin")
end

function numlua.nanargmax(t, axis, keepdims)
  return nan_arg_extremum(t, axis, keepdims, false, "nanargmax")
end

-- ---------------------------------------------------------------------------
-- predicates and selection
-- ---------------------------------------------------------------------------

-- where() accepts scalar or tensor branches and scalar or tensor conditions.
-- Scalar operands become 0-D luatorch tensors so ATen performs all broadcasting.
local function as_condition(value)
  if torch.is_tensor(value) then
    if value:dtype() == "bool" then
      return value
    end
    return value:ne(0)
  end
  if type(value) == "number" then
    return torch.tensor(value):ne(0)
  end
  if type(value) == "boolean" then
    return torch.tensor(value)
  end
  if type(value) == "table" then
    local ok, converted = pcall(torch.tensor, value)
    if not ok then
      error("numlua.where: condition is not numeric", 3)
    end
    return converted:ne(0)
  end
  error(string.format(
    "numlua.where expects a tensor condition, number, or boolean, got %s",
    type(value)), 3)
end

local function as_where_operand(value, name)
  if torch.is_tensor(value) then
    return value
  end
  if type(value) == "number" or type(value) == "boolean" then
    return torch.tensor(value)
  end
  if type(value) == "table" then
    local ok, converted = pcall(torch.tensor, value)
    if not ok then
      error(string.format("numlua.where: %s is not numeric", name), 3)
    end
    return converted
  end
  error(string.format(
    "numlua.where expects a tensor or number for %s, got %s",
    name, type(value)), 3)
end

function numlua.where(condition, x, y)
  if x == nil and y == nil then
    return numlua.nonzero(as_condition(condition))
  end
  if x == nil or y == nil then
    error("numlua.where expects both x and y or neither", 2)
  end
  return torch.where(as_condition(condition),
    as_where_operand(x, "x"), as_where_operand(y, "y"))
end

-- select() mirrors np.select: conditions are tested in order, the first true
-- condition wins, and `default` (0 when omitted) is used where every condition
-- is false.  Conditions and choices accept tensors or Lua scalars, like
-- where(); ATen performs the broadcasting and dtype promotion.
local function select_condition(value, index)
  if torch.is_tensor(value) or type(value) == "number" or
      type(value) == "boolean" or type(value) == "table" then
    return as_condition(value)
  end
  error(string.format(
    "numlua.select: condition %d must be a tensor, number, or boolean, " ..
    "got %s", index, type(value)), 3)
end

local function select_choice(value, index)
  if torch.is_tensor(value) then
    return value
  end
  if type(value) == "number" or type(value) == "boolean" then
    return torch.tensor(value)
  end
  if type(value) == "table" then
    local ok, converted = pcall(torch.tensor, value)
    if not ok then
      error("numlua.select: choice " .. index .. " is not numeric", 3)
    end
    return converted
  end
  error(string.format(
    "numlua.select: choice %d must be a tensor, number, or boolean, got %s",
    index, type(value)), 3)
end

local function select_default(value)
  if value == nil then
    return torch.tensor(0)
  end
  if torch.is_tensor(value) then
    return value
  end
  if type(value) == "number" or type(value) == "boolean" then
    return torch.tensor(value)
  end
  if type(value) == "table" then
    local ok, converted = pcall(torch.tensor, value)
    if not ok then
      error("numlua.select: default is not numeric", 3)
    end
    return converted
  end
  error(string.format(
    "numlua.select: default must be a tensor, number, or boolean, got %s",
    type(value)), 3)
end

function numlua.select(condlist, choicelist, default)
  if type(condlist) ~= "table" or #condlist == 0 then
    error("numlua.select expects a non-empty table of conditions", 2)
  end
  if type(choicelist) ~= "table" or #choicelist == 0 then
    error("numlua.select expects a non-empty table of choices", 2)
  end
  if #condlist ~= #choicelist then
    error(string.format(
      "numlua.select: condition and choice lists must have the same length " ..
      "(got %d conditions and %d choices)", #condlist, #choicelist), 2)
  end

  local conditions, choices = {}, {}
  for index = 1, #condlist do
    conditions[index] = select_condition(condlist[index], index)
    choices[index] = select_choice(choicelist[index], index)
  end
  local result = select_default(default)

  -- Folding from the last condition to the first makes the first matching
  -- condition win, matching np.select instead of the last.
  for index = #conditions, 1, -1 do
    local ok, selected = pcall(torch.where, conditions[index],
      choices[index], result)
    if not ok then
      error("numlua.select: condition " .. index ..
        " and its choice do not broadcast with the result: " ..
        tostring(selected), 3)
    end
    result = selected
  end
  return result
end

-- choose(a, choices) selects choices[a[i]] for an integer index tensor.
function numlua.choose(a, choices, mode)
  local from_lua = not torch.is_tensor(a)
  a = shape_array_like(a, "choose")
  if from_lua and not SEARCH_INDEX_DTYPES[a:dtype()] and
      a:is_floating_point() then
    if not a:eq(a:trunc()):all():item() then
      error("numlua.choose expects an integer index tensor", 2)
    end
    a = a:to("int64")
  end
  if not SEARCH_INDEX_DTYPES[a:dtype()] then
    error("numlua.choose expects an integer index tensor", 2)
  end
  if type(choices) ~= "table" or #choices == 0 then
    error("numlua.choose expects a non-empty choices table", 2)
  end
  mode = mode or "raise"
  if mode ~= "raise" and mode ~= "wrap" and mode ~= "clip" then
    error("numlua.choose: mode must be 'raise', 'wrap', or 'clip'", 2)
  end
  local indices = a
  if mode ~= "raise" and a:numel() > 0 then
    local values = a:reshape(-1):to("int64"):totable()
    for index = 1, #values do
      local value = values[index]
      if mode == "wrap" then
        value = value % #choices
        if value < 0 then value = value + #choices end
      elseif value < 0 then
        value = 0
      elseif value >= #choices then
        value = #choices - 1
      end
      values[index] = value
    end
    indices = torch.tensor(values, { dtype = "int64" }):reshape(a:sizes())
  elseif a:numel() > 0 then
    local lowest, highest = a:min():item(), a:max():item()
    if lowest < 0 or highest >= #choices then
      error(string.format(
        "numlua.choose: index %d is out of range for %d choices",
        lowest < 0 and lowest or highest, #choices), 2)
    end
  end
  local conditions = {}
  for index = 1, #choices do
    conditions[index] = indices:eq(index - 1)
  end
  return numlua.select(conditions, choices, 0)
end

-- piecewise evaluates a function (or uses a constant) per condition and folds
-- the results with select.  A trailing funclist entry is the default.  Extra
-- positional arguments are forwarded to every callback.
function numlua.piecewise(x, condlist, funclist, ...)
  x = shape_array_like(x, "piecewise")
  if type(condlist) ~= "table" or #condlist == 0 then
    error("numlua.piecewise expects a non-empty condition list", 2)
  end
  if type(funclist) ~= "table" or #funclist == 0 then
    error("numlua.piecewise expects a non-empty function/value list", 2)
  end
  if #funclist ~= #condlist and #funclist ~= #condlist + 1 then
    error(string.format(
      "numlua.piecewise: funclist must have %d or %d entries",
      #condlist, #condlist + 1), 2)
  end
  local conditions, choices = {}, {}
  for index = 1, #condlist do
    local condition = condlist[index]
    if type(condition) == "number" or type(condition) == "boolean" then
      condition = torch.tensor(condition)
    end
    if torch.is_tensor(condition) and condition:dim() == 0 then
      condition = condition:expand(x:sizes())
    end
    conditions[index] = condition
    local entry = funclist[index]
    if type(entry) == "function" then
      choices[index] = entry(x, ...)
    else
      choices[index] = entry
    end
  end
  local default
  if #funclist == #condlist + 1 then
    local entry = funclist[#funclist]
    if type(entry) == "function" then
      default = entry(x, ...)
    else
      default = entry
    end
  end
  return numlua.select(conditions, choices, default)
end

local function check_clip_bound(value, name)
  if type(value) == "number" or torch.is_tensor(value) then
    return value
  end
  if type(value) == "table" then
    local ok, converted = pcall(torch.tensor, value)
    if not ok then
      error("numlua.clip: " .. name .. " is not numeric", 3)
    end
    return converted
  end
  error(string.format(
    "numlua.clip: %s must be a number, tensor, or table, got %s",
    name, type(value)), 3)
end

-- clip() uses luatorch's scalar clamp when both bounds are numbers.  Tensor
-- bounds are combined with elementwise maximum/minimum so ATen handles their
-- broadcasting instead of numlua growing a broadcast layer.
function numlua.clip(t, minimum, maximum)
  t = shape_array_like(t, "clip")
  if minimum == nil or maximum == nil then
    error("numlua.clip expects minimum and maximum bounds", 2)
  end
  minimum = check_clip_bound(minimum, "minimum")
  maximum = check_clip_bound(maximum, "maximum")
  local complex_input = t.is_complex and t:is_complex()
  local minimum_t = torch.is_tensor(minimum) and minimum or torch.tensor(minimum)
  local maximum_t = torch.is_tensor(maximum) and maximum or torch.tensor(maximum)
  local complex_bounds = (minimum_t.is_complex and minimum_t:is_complex()) or
    (maximum_t.is_complex and maximum_t:is_complex())
  if complex_input or complex_bounds then
    local dtype = numlua.result_type(t:dtype(), minimum_t:dtype())
    dtype = numlua.result_type(dtype, maximum_t:dtype())
    if dtype ~= "complex64" and dtype ~= "complex128" then
      dtype = "complex128"
    end
    local real_dtype = dtype == "complex64" and "float32" or "float64"
    local base = (t.is_complex and t:is_complex()) and t:to(dtype)
      or numlua._reduce_util.complex_bound(t, t, dtype, real_dtype)
    local lo = numlua._reduce_util.complex_bound(t, minimum, dtype, real_dtype)
    local hi = numlua._reduce_util.complex_bound(t, maximum, dtype, real_dtype)
    local result = numlua._reduce_util.complex_maximum(base, lo)
    return numlua._reduce_util.complex_minimum(result, hi)
  end
  if type(minimum) == "number" and type(maximum) == "number" then
    return t:clamp(minimum, maximum)
  end
  local lo = minimum_t
  local hi = maximum_t
  return t:maximum(lo):minimum(hi)
end

-- IEEE NaN is the only value not equal to itself, so luatorch's comparison
-- kernel already provides isnan without a new native primitive.
function numlua.isnan(t)
  t = shape_array_like(t, "isnan")
  return t:ne(t)
end

-- ---------------------------------------------------------------------------
-- closeness predicates
-- ---------------------------------------------------------------------------

local DEFAULT_RTOL = 1e-5
local DEFAULT_ATOL = 1e-8

local function closeness_operand(value, name, argument)
  if torch.is_tensor(value) then return value end
  if type(value) == "number" or type(value) == "boolean" then
    return torch.tensor(value)
  end
  if type(value) == "table" then
    local mt = getmetatable(value)
    if mt ~= nil and rawget(mt, "__numlua_poly1d") then
      return rawget(value, "_c")
    end
    local ok, converted = pcall(torch.tensor, value)
    if not ok then
      error(string.format("numlua.%s: %s is not numeric", name, argument), 3)
    end
    return converted
  end
  error(string.format(
    "numlua.%s expects tensors or numbers for %s, got %s",
    name, argument, type(value)), 3)
end

local function closeness_tolerance(value, default, label, name)
  if value == nil then return default end
  if type(value) == "number" then
    if value ~= value or value < 0 or value == math.huge then
      error("numlua." .. name .. ": " .. label ..
        " must be a finite non-negative number", 3)
    end
    return value
  end
  local tensor
  if torch.is_tensor(value) then
    tensor = value
  elseif type(value) == "table" then
    local ok, converted = pcall(torch.tensor, value, { dtype = "float64" })
    if not ok then
      error("numlua." .. name .. ": " .. label .. " is not numeric", 3)
    end
    tensor = converted
  else
    error("numlua." .. name .. ": " .. label ..
      " must be a finite non-negative number", 3)
  end
  if tensor:numel() > 0 then
    if not tensor:is_floating_point() then tensor = tensor:to("float64") end
    local minimum, maximum = tensor:min():item(), tensor:max():item()
    if minimum ~= minimum or minimum < 0 or maximum ~= maximum or
        maximum == math.huge then
      error("numlua." .. name .. ": " .. label ..
        " must be finite and non-negative", 3)
    end
  end
  return tensor
end

local function closeness_options(rtol, atol, equal_nan, name)
  rtol = closeness_tolerance(rtol, DEFAULT_RTOL, "rtol", name)
  atol = closeness_tolerance(atol, DEFAULT_ATOL, "atol", name)
  if equal_nan ~= nil and type(equal_nan) ~= "boolean" then
    error("numlua." .. name .. ": equal_nan must be a boolean or nil", 3)
  end
  return rtol, atol, equal_nan == true
end

-- isclose only needs a bool result, so mixed or integral operands are cast
-- through float64 before applying NumPy's formula.  Keeping both operands in
-- their floating dtype preserves float32/float16 precision otherwise.
local function closeness_operands(a, b, name)
  a = closeness_operand(a, name, "a")
  b = closeness_operand(b, name, "b")
  local a_complex = a.is_complex and a:is_complex()
  local b_complex = b.is_complex and b:is_complex()
  if a_complex or b_complex then
    local common = numlua.result_type(a:dtype(), b:dtype())
    if common ~= "complex64" and common ~= "complex128" then
      common = common == "float32" and "complex64" or "complex128"
    end
    if a:dtype() ~= common then a = a:to(common) end
    if b:dtype() ~= common then b = b:to(common) end
    return a, b
  end
  if not a:is_floating_point() or not b:is_floating_point() or
      a:dtype() ~= b:dtype() then
    a, b = a:to("float64"), b:to("float64")
  end
  return a, b
end

-- isclose(a, b[, rtol[, atol[, equal_nan]]]) returns a bool tensor.  The
-- formula is NumPy's array closeness rule, with equal infinities treated as
-- close and finite/infinite pairs never close.  NaN is close only when
-- equal_nan is true.
function numlua.isclose(a, b, rtol, atol, equal_nan)
  local relative, absolute, nan_equal = closeness_options(
    rtol, atol, equal_nan, "isclose")
  a, b = closeness_operands(a, b, "isclose")

  local difference = a:sub(b):abs()
  local tolerance = b:abs():mul(relative):add(absolute)
  local finite = a:isinf():logical_not():logical_and(
    b:isinf():logical_not())
  local close = difference:le(tolerance):logical_and(finite)
  close = close:logical_or(a:eq(b))
  if nan_equal then
    close = close:logical_or(numlua.isnan(a):logical_and(numlua.isnan(b)))
  end
  return close
end

-- allclose returns a Lua boolean, matching np.allclose; it is a scalar
-- predicate rather than a tensor reduction.
function numlua.allclose(a, b, rtol, atol, equal_nan)
  return numlua.isclose(a, b, rtol, atol, equal_nan):all():item() ~= false
end

local function equality_operand(value, name, argument)
  if torch.is_tensor(value) then return value end
  if type(value) == "number" or type(value) == "boolean" then
    return torch.tensor(value)
  end
  if type(value) == "table" then
    local mt = getmetatable(value)
    if mt ~= nil and rawget(mt, "__numlua_poly1d") then
      return rawget(value, "_c")
    end
    local ok, converted = pcall(torch.tensor, value)
    if not ok then
      error(string.format("numlua.%s: %s is not numeric", name, argument), 3)
    end
    return converted
  end
  error(string.format(
    "numlua.%s expects tensors or numbers for %s, got %s",
    name, argument, type(value)), 3)
end

local function check_equal_nan(value, name)
  if value ~= nil and type(value) ~= "boolean" then
    error("numlua." .. name .. ": equal_nan must be a boolean or nil", 3)
  end
  return value == true
end

-- array_equal compares shapes exactly and returns a Lua boolean.  NaN is not
-- equal to itself unless equal_nan is true, matching np.array_equal.
function numlua.array_equal(a, b, equal_nan)
  local nan_equal = check_equal_nan(equal_nan, "array_equal")
  a = equality_operand(a, "array_equal", "a")
  b = equality_operand(b, "array_equal", "b")
  local left, right = a:sizes(), b:sizes()
  if #left ~= #right then return false end
  for i = 1, #left do
    if left[i] ~= right[i] then return false end
  end
  local equal = a:eq(b)
  if nan_equal then
    equal = equal:logical_or(a:ne(a):logical_and(b:ne(b)))
  end
  return equal:all():item() ~= false
end

-- array_equiv allows broadcasting, so a scalar compares equal to a matching
-- array.  Incompatible shapes return false rather than raising, as in NumPy.
function numlua.array_equiv(a, b)
  a = equality_operand(a, "array_equiv", "a")
  b = equality_operand(b, "array_equiv", "b")
  local ok, result = pcall(function()
    return a:eq(b):all():item() ~= false
  end)
  if not ok then return false end
  return result
end

local function logical_reduction(t, axis, keepdims, name)
  t = shape_array_like(t, name)
  if type(axis) == "table" then
    check_keepdims(keepdims, name)
    local axes = numlua._axes_util.normalize(axis, t:dim(), name)
    local result = t
    for index = 1, #axes do
      result = numlua[name](result, axes[index], true)
    end
    if not keepdims then
      result = numlua._axes_util.squeeze_axes(result, axes)
    end
    return result
  end
  check_axis(axis, name)
  check_keepdims(keepdims, name)
  local result = t[name](t, axis, keepdims)
  -- luatorch ignores keepdim for all-axis all()/any(); reshape the 0-D result
  -- to NumPy's all-ones shape.  This is metadata only, not a kernel.
  if axis == nil and keepdims and t:dim() > 0 then
    local shape = {}
    for i = 1, t:dim() do
      shape[i] = 1
    end
    result = result:reshape(shape)
  end
  return result
end

function numlua.any(t, axis, keepdims)
  return logical_reduction(t, axis, keepdims, "any")
end

function numlua.all(t, axis, keepdims)
  return logical_reduction(t, axis, keepdims, "all")
end

-- A boolean nonzero mask summed along the axis is an int64 count; ATen's bool
-- sum reduction supplies the count kernel.
function numlua.count_nonzero(t, axis, keepdims)
  t = shape_array_like(t, "count_nonzero")
  if type(axis) == "table" then
    check_keepdims(keepdims, "count_nonzero")
    local axes = numlua._axes_util.normalize(axis, t:dim(), "count_nonzero")
    local result = t:ne(0)
    for index = 1, #axes do result = result:sum(axes[index], true) end
    if not keepdims then
      result = numlua._axes_util.squeeze_axes(result, axes)
    end
    return result
  end
  check_axis(axis, "count_nonzero")
  check_keepdims(keepdims, "count_nonzero")
  return t:ne(0):sum(axis, keepdims)
end

-- ---------------------------------------------------------------------------
-- linear algebra
-- ---------------------------------------------------------------------------

-- dot follows NumPy's dot semantics: a 1-D inner product for two vectors and
-- the usual last-axis/second-to-last-axis sum-product otherwise.  ATen's
-- matmul already implements exactly those shape rules, including batches.
function numlua.dot(a, b)
  a = shape_array_like(a, "dot")
  b = shape_array_like(b, "dot")
  if a:dim() == 0 or b:dim() == 0 then
    error("numlua.dot expects at least 1-D tensors", 2)
  end
  local promoted = numlua.result_type(a:dtype(), b:dtype())
  if a:dtype() ~= promoted then a = a:to(promoted) end
  if b:dtype() ~= promoted then b = b:to(promoted) end
  return a:matmul(b)
end

local function tensordot_axes(value, ndim, name)
  if type(value) ~= "table" then
    error("numlua." .. name .. ": axes must be a number or {a_axes, b_axes}",
      3)
  end
  local result, seen = {}, {}
  for index = 1, #value do
    local axis = value[index]
    if type(axis) ~= "number" or axis % 1 ~= 0 or axis == 0 then
      error("numlua." .. name .. ": axes must be non-zero integers", 3)
    end
    local normalized = axis > 0 and axis or ndim + axis + 1
    if normalized < 1 or normalized > ndim then
      error(string.format(
        "numlua.%s: axis %d is out of range for a %d-D tensor",
        name, axis, ndim), 3)
    end
    if seen[normalized] then
      error("numlua." .. name .. ": duplicate axis " .. axis, 3)
    end
    seen[normalized] = true
    result[#result + 1] = normalized
  end
  return result
end

local function tensordot_permutation(ndim, contracted)
  local remove, order, free_axes = {}, {}, {}
  for index = 1, #contracted do remove[contracted[index]] = true end
  for index = 1, ndim do
    if not remove[index] then
      order[#order + 1] = index
      free_axes[#free_axes + 1] = index
    end
  end
  local free = #order
  for index = 1, #contracted do order[#order + 1] = contracted[index] end
  return order, free, free_axes
end

-- tensordot contracts the last N axes of a with the first N of b (integer
-- axes), or arbitrary axes supplied as {a_axes, b_axes}.  Free axes retain
-- their original order, matching np.tensordot.
function numlua.tensordot(a, b, axes)
  a = shape_array_like(a, "tensordot")
  b = shape_array_like(b, "tensordot")
  local axes_a, axes_b
  if type(axes) == "number" then
    if axes % 1 ~= 0 or axes < 0 then
      error("numlua.tensordot: axes must be a non-negative integer", 2)
    end
    if axes > math.min(a:dim(), b:dim()) then
      error("numlua.tensordot: too many axes to contract", 2)
    end
    axes_a, axes_b = {}, {}
    for index = 1, axes do
      axes_a[#axes_a + 1] = a:dim() - axes + index
      axes_b[#axes_b + 1] = index
    end
  elseif type(axes) == "table" and #axes == 2 then
    axes_a = tensordot_axes(axes[1], a:dim(), "tensordot")
    axes_b = tensordot_axes(axes[2], b:dim(), "tensordot")
    if #axes_a ~= #axes_b then
      error("numlua.tensordot: axis lists must have the same length", 2)
    end
  else
    error("numlua.tensordot: axes must be a number or {a_axes, b_axes}", 2)
  end
  for index = 1, #axes_a do
    if a:size(axes_a[index]) ~= b:size(axes_b[index]) then
      error(string.format(
        "numlua.tensordot: contracted dimensions differ (%d and %d)",
        a:size(axes_a[index]), b:size(axes_b[index])), 2)
    end
  end
  local promoted = numlua.result_type(a:dtype(), b:dtype())
  if a:dtype() ~= promoted then a = a:to(promoted) end
  if b:dtype() ~= promoted then b = b:to(promoted) end

  local order_a, free_a, free_axes_a = tensordot_permutation(a:dim(), axes_a)
  local order_b, free_b, free_axes_b = tensordot_permutation(b:dim(), axes_b)
  local contracted, free_a_size, free_b_size = 1, 1, 1
  for index = 1, #axes_a do
    contracted = contracted * a:size(axes_a[index])
  end
  for index = 1, free_a do
    free_a_size = free_a_size * a:size(free_axes_a[index])
  end
  for index = 1, free_b do
    free_b_size = free_b_size * b:size(free_axes_b[index])
  end

  local left, right
  if a:dim() == 0 then
    left = a:reshape(1, 1)
  else
    left = a:permute(order_a):reshape(free_a_size, contracted)
  end
  if b:dim() == 0 then
    right = b:reshape(1, 1)
  else
    local order_b_contract = {}
    for index = 1, #axes_b do
      order_b_contract[#order_b_contract + 1] = axes_b[index]
    end
    for index = 1, free_b do
      order_b_contract[#order_b_contract + 1] = free_axes_b[index]
    end
    right = b:permute(order_b_contract):reshape(contracted, free_b_size)
  end
  local product = left:matmul(right)
  local shape = {}
  for index = 1, free_a do
    shape[#shape + 1] = a:size(free_axes_a[index])
  end
  for index = 1, free_b do
    shape[#shape + 1] = b:size(free_axes_b[index])
  end
  if #shape == 0 then return product:reshape({}) end
  return product:reshape(shape)
end

local function einsum_labels(spec, ndim, name)
  if #spec ~= ndim then
    error(string.format(
      "numlua.%s: subscript '%s' does not match a %d-D operand",
      name, spec, ndim), 2)
  end
  local labels, seen = {}, {}
  for index = 1, #spec do
    local label = spec:sub(index, index)
    if not label:match("%a") then
      error("numlua." .. name .. ": subscripts must be letters", 2)
    end
    if seen[label] then
      error("numlua." .. name .. ": repeated subscript '" .. label ..
        "' is not supported", 2)
    end
    seen[label] = true
    labels[index] = label
  end
  return labels
end

local function einsum_set(labels)
  local set = {}
  for index = 1, #labels do set[labels[index]] = true end
  return set
end

local function einsum_reduce(t, labels, output, other)
  local axes = {}
  for index = 1, #labels do
    local label = labels[index]
    if not output[label] and not other[label] then axes[#axes + 1] = index end
  end
  for index = 1, #axes do t = numlua.sum(t, axes[index], true) end
  for index = #axes, 1, -1 do t = t:squeeze(axes[index]) end
  if #axes > 0 then
    local kept = {}
    for index = 1, #labels do
      if output[labels[index]] then kept[#kept + 1] = labels[index] end
    end
    return t, kept
  end
  return t, labels
end

local function einsum_expand(t, labels, all_labels, sizes)
  local positions = {}
  for index = 1, #labels do positions[labels[index]] = index end
  local order, shape, full = {}, {}, {}
  for index = 1, #all_labels do
    local label = all_labels[index]
    full[index] = sizes[label]
    if positions[label] then
      order[#order + 1] = positions[label]
      shape[index] = t:size(positions[label])
    else
      shape[index] = 1
    end
  end
  return t:permute(order):reshape(shape):expand(full)
end

numlua._einsum_util = {}

function numlua._einsum_util.parse_operand(t, spec, name)
  if type(spec) ~= "string" then
    error("numlua." .. name .. ": subscript must be a string", 2)
  end
  local ellipsis_start = spec:find("...", 1, true)
  local before, after
  if ellipsis_start then
    if spec:find("...", ellipsis_start + 3, true) then
      error("numlua." .. name .. ": only one ellipsis is allowed per " ..
        "operand", 2)
    end
    before = spec:sub(1, ellipsis_start - 1)
    after = spec:sub(ellipsis_start + 3)
  else
    before, after = spec, ""
  end
  if not before:match("^%a*$") or not after:match("^%a*$") then
    error("numlua." .. name ..
      ": subscripts must be letters or proper '...' ellipses", 2)
  end
  local explicit = #before + #after
  if explicit > t:dim() or (ellipsis_start == nil and
      explicit ~= t:dim()) then
    error(string.format(
      "numlua.%s: subscript '%s' does not match a %d-D operand",
      name, spec, t:dim()), 2)
  end
  local ellipsis_ndim = t:dim() - explicit
  local ellipsis_shape = {}
  for index = 1, ellipsis_ndim do
    ellipsis_shape[index] = t:size(#before + index)
  end
  return {
    tensor = t,
    before = before,
    after = after,
    ellipsis_ndim = ellipsis_ndim,
    ellipsis_shape = ellipsis_shape,
  }
end

function numlua._einsum_util.broadcast_ellipsis(entries, name)
  local length = 0
  for index = 1, #entries do
    local count = #entries[index].ellipsis_shape
    if count > length then length = count end
  end
  local shape = {}
  for position = 1, length do
    local size = 1
    for index = 1, #entries do
      local entry = entries[index]
      local offset = length - #entry.ellipsis_shape
      if position > offset then
        local local_index = position - offset
        local dimension = entry.ellipsis_shape[local_index]
        if dimension ~= 1 then
          if size ~= 1 and size ~= dimension then
            error("numlua." .. name .. ": operands could not be broadcast " ..
              "together on ellipsis dimensions", 2)
          end
          size = dimension
        end
      end
    end
    shape[position] = size
  end
  return shape
end

function numlua._einsum_util.ellipsis_labels(shape, name)
  local labels = {}
  for index = 1, #shape do labels[index] = "@" .. index end
  return labels
end

function numlua._einsum_util.materialize(entry, broadcast_shape, ellipsis_labels)
  local tensor = entry.tensor
  local ndim = tensor:dim()
  local before_count, after_count = #entry.before, #entry.after
  local current_shape, full_shape = {}, {}
  for index = 1, before_count do
    local size = tensor:size(index)
    current_shape[#current_shape + 1] = size
    full_shape[#full_shape + 1] = size
  end
  local missing = #broadcast_shape - entry.ellipsis_ndim
  for index = 1, missing do current_shape[#current_shape + 1] = 1 end
  for index = 1, entry.ellipsis_ndim do
    current_shape[#current_shape + 1] = tensor:size(before_count + index)
  end
  for index = 1, #broadcast_shape do
    full_shape[#full_shape + 1] = broadcast_shape[index]
  end
  for index = 1, after_count do
    local size = tensor:size(ndim - after_count + index)
    current_shape[#current_shape + 1] = size
    full_shape[#full_shape + 1] = size
  end
  if #ellipsis_labels ~= #broadcast_shape then
    error("numlua.einsum: internal ellipsis label mismatch", 2)
  end
  local reshaped = tensor
  if #current_shape ~= ndim then
    reshaped = tensor:reshape(current_shape)
  end
  local expanded = reshaped
  if #broadcast_shape > 0 then
    expanded = reshaped:expand(full_shape)
  end
  local labels = {}
  for index = 1, #entry.before do
    labels[#labels + 1] = entry.before:sub(index, index)
  end
  for index = 1, #ellipsis_labels do
    labels[#labels + 1] = ellipsis_labels[index]
  end
  for index = 1, #entry.after do
    labels[#labels + 1] = entry.after:sub(index, index)
  end
  return expanded, labels
end

function numlua._einsum_util.prepare_repeated(tensor, labels, name)
  local current_labels = {}
  for index = 1, #labels do current_labels[index] = labels[index] end
  while true do
    local positions = {}
    local repeated_label, first, second
    for index = 1, #current_labels do
      local label = current_labels[index]
      if positions[label] then
        repeated_label, first, second = label, positions[label], index
        break
      end
      positions[label] = index
    end
    if repeated_label == nil then break end
    if tensor:size(first) ~= tensor:size(second) then
      error("numlua." .. name .. ": repeated subscript '" .. repeated_label ..
        "' has inconsistent dimensions", 2)
    end
    tensor = numlua.diagonal(tensor, 0, first, second)
    local updated = {}
    for index = 1, #current_labels do
      if index ~= first and index ~= second then
        updated[#updated + 1] = current_labels[index]
      end
    end
    updated[#updated + 1] = repeated_label
    current_labels = updated
  end
  return tensor, current_labels
end

function numlua._einsum_util.parse_output(spec, ellipsis_labels, name)
  if type(spec) ~= "string" then
    error("numlua." .. name .. ": output subscript must be a string", 2)
  end
  local start = spec:find("...", 1, true)
  local before, after
  if start then
    if spec:find("...", start + 3, true) then
      error("numlua." .. name .. ": only one output ellipsis is allowed", 2)
    end
    before, after = spec:sub(1, start - 1), spec:sub(start + 3)
  else
    before, after = spec, ""
  end
  if not before:match("^%a*$") or not after:match("^%a*$") then
    error("numlua." .. name ..
      ": output subscripts must be letters or proper '...' ellipses", 2)
  end
  local labels, seen = {}, {}
  local function add(label)
    if seen[label] then
      error("numlua." .. name .. ": repeated output subscript '" .. label ..
        "'", 2)
    end
    seen[label] = true
    labels[#labels + 1] = label
  end
  for index = 1, #before do add(before:sub(index, index)) end
  if start then
    for index = 1, #ellipsis_labels do add(ellipsis_labels[index]) end
  end
  for index = 1, #after do add(after:sub(index, index)) end
  return labels
end

function numlua._einsum_util.build_implicit_output(entries, ellipsis_labels, name)
  local counts = {}
  for index = 1, #entries do
    local entry = entries[index]
    local spec = entry.before .. entry.after
    for position = 1, #spec do
      local label = spec:sub(position, position)
      counts[label] = (counts[label] or 0) + 1
    end
  end
  local singles = {}
  for label, count in pairs(counts) do
    if count == 1 then singles[#singles + 1] = label end
  end
  table.sort(singles)
  local output = {}
  for index = 1, #ellipsis_labels do output[#output + 1] = ellipsis_labels[index] end
  for index = 1, #singles do output[#output + 1] = singles[index] end
  return output
end

-- einsum supports one or two operands with letter subscripts, repeated
-- subscripts (diagonal/trace), ellipses, and an explicit `->` output.
function numlua._einsum_util.split_inputs(spec, name)
  local specs = {}
  local start = 1
  while true do
    local found = spec:find(",", start, true)
    if not found then
      specs[#specs + 1] = spec:sub(start)
      break
    end
    specs[#specs + 1] = spec:sub(start, found - 1)
    start = found + 1
  end
  if #specs == 0 then
    error("numlua." .. name .. ": empty input subscript", 2)
  end
  return specs
end

function numlua._einsum_util.contract_pair(a, labels_a, b, labels_b,
    result_labels, name)
  local out_set = {}
  for index = 1, #result_labels do out_set[result_labels[index]] = true end
  local set_a, set_b = {}, {}
  for index = 1, #labels_a do set_a[labels_a[index]] = true end
  for index = 1, #labels_b do set_b[labels_b[index]] = true end
  a, labels_a = einsum_reduce(a, labels_a, out_set, set_b)
  b, labels_b = einsum_reduce(b, labels_b, out_set, set_a)
  set_a, set_b = {}, {}
  for index = 1, #labels_a do set_a[labels_a[index]] = true end
  for index = 1, #labels_b do set_b[labels_b[index]] = true end
  local contract = {}
  for index = 1, #labels_a do
    local label = labels_a[index]
    if set_b[label] and not out_set[label] then
      contract[#contract + 1] = label
    end
  end
  local all_labels = {}
  for index = 1, #result_labels do all_labels[#all_labels + 1] =
    result_labels[index] end
  for index = 1, #contract do all_labels[#all_labels + 1] = contract[index] end
  local sizes = {}
  for index = 1, #labels_a do
    local label = labels_a[index]
    if sizes[label] ~= nil and sizes[label] ~= a:size(index) then
      error("numlua." .. name .. ": inconsistent size for label '" .. label ..
        "'", 2)
    end
    sizes[label] = a:size(index)
  end
  for index = 1, #labels_b do
    local label = labels_b[index]
    if sizes[label] ~= nil and sizes[label] ~= b:size(index) then
      error("numlua." .. name .. ": inconsistent size for label '" .. label ..
        "'", 2)
    end
    sizes[label] = b:size(index)
  end
  for index = 1, #all_labels do
    if sizes[all_labels[index]] == nil then
      error("numlua." .. name .. ": missing size for label '" ..
        all_labels[index] .. "'", 2)
    end
  end
  local expanded_a = einsum_expand(a, labels_a, all_labels, sizes)
  local expanded_b = einsum_expand(b, labels_b, all_labels, sizes)
  local product = expanded_a:mul(expanded_b)
  for index = 1, #contract do
    product = numlua.sum(product, #result_labels + index, true)
  end
  for index = #contract, 1, -1 do
    product = product:squeeze(#result_labels + index)
  end
  if #result_labels == 0 then return product:reshape({}) end
  return product
end

-- einsum supports arbitrary operands with letter subscripts, repeated
-- subscripts (diagonal/trace), ellipses, and explicit or implicit output.
function numlua.einsum(subscripts, ...)
  if type(subscripts) ~= "string" then
    error("numlua.einsum expects a subscript string", 2)
  end
  local util = numlua._einsum_util
  local total = select("#", ...)
  local operands = {}
  for index = 1, total do
    operands[index] = shape_array_like(select(index, ...), "einsum")
  end
  if #operands == 0 then
    error("numlua.einsum expects at least one operand", 2)
  end
  local arrow = subscripts:find("->", 1, true)
  local input_spec, output_spec, explicit_output
  if arrow then
    input_spec = subscripts:sub(1, arrow - 1)
    output_spec = subscripts:sub(arrow + 2)
    explicit_output = true
  else
    input_spec = subscripts
    explicit_output = false
  end
  local specs = util.split_inputs(input_spec, "einsum")
  if #specs ~= #operands then
    error(string.format(
      "numlua.einsum: %d input subscripts but %d operands", #specs,
      #operands), 2)
  end
  local entries = {}
  for index = 1, #operands do
    entries[index] = util.parse_operand(operands[index], specs[index],
      "einsum")
  end
  local ell_shape = util.broadcast_ellipsis(entries, "einsum")
  local ell_labels = util.ellipsis_labels(ell_shape, "einsum")
  local tensors, labels_list = {}, {}
  for index = 1, #entries do
    local tensor, labels = util.materialize(entries[index], ell_shape,
      ell_labels)
    tensor, labels = util.prepare_repeated(tensor, labels, "einsum")
    tensors[index], labels_list[index] = tensor, labels
  end
  local output
  if explicit_output then
    output = util.parse_output(output_spec, ell_labels, "einsum")
  else
    output = util.build_implicit_output(entries, ell_labels, "einsum")
  end
  local out_set = einsum_set(output)
  local present = {}
  for index = 1, #labels_list do
    for label_index = 1, #labels_list[index] do
      present[labels_list[index][label_index]] = true
    end
  end
  for index = 1, #output do
    if not present[output[index]] then
      error("numlua.einsum: output label not present in inputs", 2)
    end
  end
  if #tensors == 1 then
    local reduced, remaining = einsum_reduce(tensors[1], labels_list[1],
      out_set, {})
    local order, positions = {}, {}
    for index = 1, #remaining do positions[remaining[index]] = index end
    for index = 1, #output do order[#order + 1] = positions[output[index]] end
    if #order == 0 then return reduced:reshape({}) end
    return reduced:permute(order)
  end
  while #tensors > 1 do
    local first, second = tensors[1], tensors[2]
    local labels_first, labels_second = labels_list[1], labels_list[2]
    local desired = {}
    local desired_set = {}
    for index = 1, #output do
      if not desired_set[output[index]] then
        desired_set[output[index]] = true
        desired[#desired + 1] = output[index]
      end
    end
    for index = 3, #labels_list do
      for label_index = 1, #labels_list[index] do
        local label = labels_list[index][label_index]
        if not desired_set[label] then
          desired_set[label] = true
          desired[#desired + 1] = label
        end
      end
    end
    -- Keep any label in either operand that is needed later or in output.
    local pair_labels, pair_set = {}, {}
    for _, source in ipairs({ labels_first, labels_second }) do
      for index = 1, #source do
        local label = source[index]
        if desired_set[label] and not pair_set[label] then
          pair_set[label] = true
          pair_labels[#pair_labels + 1] = label
        end
      end
    end
    local promoted = numlua.result_type(first:dtype(), second:dtype())
    if first:dtype() ~= promoted then first = first:to(promoted) end
    if second:dtype() ~= promoted then second = second:to(promoted) end
    local combined = util.contract_pair(first, labels_first, second,
      labels_second, pair_labels, "einsum")
    table.remove(tensors, 1)
    table.remove(tensors, 1)
    table.remove(labels_list, 1)
    table.remove(labels_list, 1)
    table.insert(tensors, 1, combined)
    table.insert(labels_list, 1, pair_labels)
  end
  local result = tensors[1]
  local labels = labels_list[1]
  local order, positions = {}, {}
  for index = 1, #labels do positions[labels[index]] = index end
  for index = 1, #output do
    if positions[output[index]] ~= nil then
      order[#order + 1] = positions[output[index]]
    end
  end
  if #labels == 0 then return result:reshape({}) end
  if #order == #labels then return result:permute(order) end
  return result:permute(order)
end

-- inner sums the product over the last axis of each operand and keeps the
-- leading dimensions, matching np.inner.  The reshape/mul/sum path delegates
-- the arithmetic to ATen and has no separate broadcast layer.
function numlua.inner(a, b)
  a = shape_array_like(a, "inner")
  b = shape_array_like(b, "inner")
  if a:dim() == 0 or b:dim() == 0 then
    error("numlua.inner expects at least 1-D tensors", 2)
  end
  local promoted = numlua.result_type(a:dtype(), b:dtype())
  if a:dtype() ~= promoted then a = a:to(promoted) end
  if b:dtype() ~= promoted then b = b:to(promoted) end
  local length = a:size(a:dim())
  if b:size(b:dim()) ~= length then
    error(string.format(
      "numlua.inner: last-axis sizes differ (%d and %d)",
      length, b:size(b:dim())), 2)
  end
  local a_rows, b_rows = 1, 1
  for i = 1, a:dim() - 1 do a_rows = a_rows * a:size(i) end
  for i = 1, b:dim() - 1 do b_rows = b_rows * b:size(i) end
  local left = a:reshape(a_rows, length)
  local right = b:reshape(b_rows, length)
  local products = left:unsqueeze(2):mul(right:unsqueeze(1)):sum(3)
  local shape = {}
  for i = 1, a:dim() - 1 do
    shape[#shape + 1] = a:size(i)
  end
  for i = 1, b:dim() - 1 do
    shape[#shape + 1] = b:size(i)
  end
  if #shape == 0 then
    return products:reshape({})
  end
  return products:reshape(shape)
end

-- outer flattens both operands in C order and returns their outer product,
-- following np.outer.  luatorch's outer kernel supplies the multiplication.
function numlua.outer(a, b)
  a = shape_array_like(a, "outer")
  b = shape_array_like(b, "outer")
  local promoted = numlua.result_type(a:dtype(), b:dtype())
  if a:dtype() ~= promoted then a = a:to(promoted) end
  if b:dtype() ~= promoted then b = b:to(promoted) end
  return a:reshape(-1):outer(b:reshape(-1))
end

-- cross computes the 3-vector cross product over a 1-based axis, defaulting to
-- the last axis like np.cross.  ATen broadcasts batch dimensions; both inputs
-- must have the same rank and the selected axis must have length 3.
function numlua.cross(a, b, axis)
  a = shape_array_like(a, "cross")
  b = shape_array_like(b, "cross")
  local ndim = a:dim()
  if ndim == 0 or b:dim() ~= ndim then
    error("numlua.cross expects tensors with the same non-zero rank", 2)
  end
  local normalized
  if axis == nil then
    normalized = ndim
  else
    check_axis(axis, "cross")
    normalized = axis > 0 and axis or ndim + axis + 1
    if normalized < 1 or normalized > ndim then
      error(string.format(
        "numlua.cross: axis %d is out of range for a %d-D tensor",
        axis, ndim), 2)
    end
  end
  local length_a, length_b = a:size(normalized), b:size(normalized)
  if length_a ~= length_b or (length_a ~= 2 and length_a ~= 3) then
    error("numlua.cross expects the selected axis to have length 2 or 3", 2)
  end
  local promoted = numlua.result_type(a:dtype(), b:dtype())
  if a:dtype() ~= promoted then a = a:to(promoted) end
  if b:dtype() ~= promoted then b = b:to(promoted) end
  if length_a == 2 then
    local a0, a1 = a:select(normalized, 1), a:select(normalized, 2)
    local b0, b1 = b:select(normalized, 1), b:select(normalized, 2)
    return a0:mul(b1):sub(a1:mul(b0))
  end
  return torch.cross(a, b, normalized)
end

-- matmul delegates to luatorch/ATen, including batched and broadcasted forms.
function numlua.matmul(a, b)
  a = shape_array_like(a, "matmul")
  b = shape_array_like(b, "matmul")
  local promoted = numlua.result_type(a:dtype(), b:dtype())
  if a:dtype() ~= promoted then a = a:to(promoted) end
  if b:dtype() ~= promoted then b = b:to(promoted) end
  return a:matmul(b)
end

-- ---------------------------------------------------------------------------
-- dtype
-- ---------------------------------------------------------------------------

function numlua.dtype(t)
  t = shape_array_like(t, "dtype")
  return t:dtype()
end

local DTYPE_RANK = {
  bool = 1, uint8 = 2, int8 = 3, int16 = 4, int32 = 5, int64 = 6,
  float16 = 7, float32 = 8, float64 = 9, complex64 = 10, complex128 = 11,
}

local function dtype_name(value, name)
  if torch.is_tensor(value) then return value:dtype() end
  if type(value) == "table" then
    local ok, converted = pcall(torch.tensor, value)
    if ok then return converted:dtype() end
  end
  if type(value) == "string" then
    if DTYPE_RANK[value] == nil then
      error("numlua." .. name .. ": unknown dtype '" .. value .. "'", 2)
    end
    return value
  end
  if type(value) == "number" then
    local resolved = torch.dtype_name(value)
    if resolved == nil then
      error("numlua." .. name .. ": unknown dtype id " .. tostring(value), 2)
    end
    return resolved
  end
  error("numlua." .. name .. " expects a dtype name, dtype id, or tensor", 2)
end

local DTYPE_GROUPS = {
  integer = { int8 = true, int16 = true, int32 = true, int64 = true,
    uint8 = true },
  signedinteger = { int8 = true, int16 = true, int32 = true, int64 = true },
  unsignedinteger = { uint8 = true },
  floating = { float16 = true, float32 = true, float64 = true },
  complexfloating = { complex64 = true, complex128 = true },
  inexact = { float16 = true, float32 = true, float64 = true,
    complex64 = true, complex128 = true },
  number = { int8 = true, int16 = true, int32 = true, int64 = true,
    uint8 = true, float16 = true, float32 = true, float64 = true,
    complex64 = true, complex128 = true },
  generic = { bool = true, uint8 = true, int8 = true, int16 = true,
    int32 = true, int64 = true, float16 = true, float32 = true,
    float64 = true, complex64 = true, complex128 = true },
}

function numlua.issubdtype(arg1, arg2)
  local left = dtype_name(arg1, "issubdtype")
  if type(arg2) == "string" and DTYPE_GROUPS[arg2] then
    return DTYPE_GROUPS[arg2][left] == true
  end
  local right = dtype_name(arg2, "issubdtype")
  return left == right
end

numlua.issubclass_ = numlua.issubdtype

local DTYPE_CHARS = {
  int8 = "b", uint8 = "B", int16 = "h", int32 = "i", int64 = "l",
  float16 = "e", float32 = "f", float64 = "d", bool = "?",
  complex64 = "F", complex128 = "D",
}
local CHAR_DTYPES = {
  b = "int8", B = "uint8", h = "int16", i = "int32", l = "int64",
  q = "int64", e = "float16", f = "float32", d = "float64", ["?"] = "bool",
  F = "complex64", D = "complex128",
}

function numlua.typename(rep)
  if type(rep) == "string" and #rep == 1 and CHAR_DTYPES[rep] then
    return CHAR_DTYPES[rep]
  end
  return dtype_name(rep, "typename")
end

function numlua.obj2sctype(rep, default)
  local ok, value = pcall(dtype_name, rep, "obj2sctype")
  if ok then return value end
  if default ~= nil then
    if type(default) ~= "string" then
      error("numlua.obj2sctype: default must be a dtype string or nil", 2)
    end
    return default
  end
  return nil
end

function numlua.sctype2char(rep)
  local name = dtype_name(rep, "sctype2char")
  local char = DTYPE_CHARS[name]
  if char == nil then
    error("numlua.sctype2char: no character for dtype '" .. name .. "'", 2)
  end
  return char
end

function numlua.common_type(...)
  local count = select("#", ...)
  if count == 0 then error("numlua.common_type expects at least one value", 2) end
  local types = {}
  for index = 1, count do
    types[index] = dtype_name((select(index, ...)), "common_type")
  end
  return numlua.result_type(unpack(types, 1, #types))
end

function numlua.issctype(rep)
  if torch.is_tensor(rep) or type(rep) == "table" then return false end
  local ok = pcall(dtype_name, rep, "issctype")
  return ok
end

numlua.issubsctype = numlua.issubdtype

local MAXIMUM_DTYPES = {
  bool = "bool", int8 = "int64", int16 = "int64", int32 = "int64",
  int64 = "int64", uint8 = "uint8", float16 = "float64",
  float32 = "float64", float64 = "float64",
  complex64 = "complex128", complex128 = "complex128",
}


local IINFO_RANGES = {
  int8 = { -128, 127 },
  int16 = { -32768, 32767 },
  int32 = { -2147483648, 2147483647 },
  int64 = { -9223372036854775808, 9223372036854775807 },
  uint8 = { 0, 255 },
}

local FINFO_RANGES = {
  float32 = {
    eps = 2 ^ -23, tiny = 2 ^ -126,
    max = 3.4028234663852886e38,
    machep = -23, negep = -24, minexp = -126, maxexp = 128,
    precision = 6, resolution = 1e-6, nmant = 23,
  },
  float64 = {
    eps = 2 ^ -52, tiny = 2 ^ -1022,
    max = 1.7976931348623157e308,
    machep = -52, negep = -53, minexp = -1022, maxexp = 1024,
    precision = 15, resolution = 1e-15, nmant = 52,
  },
}

function numlua.finfo(dtype)
  local name = dtype_name(dtype, "finfo")
  local range = FINFO_RANGES[name]
  if range == nil then
    error("numlua.finfo: unsupported floating dtype '" .. name .. "'", 2)
  end
  return {
    bits = ITEM_SIZES[name] * 8,
    eps = range.eps,
    tiny = range.tiny,
    max = range.max,
    min = -range.max,
    machep = range.machep,
    negep = range.negep,
    minexp = range.minexp,
    maxexp = range.maxexp,
    precision = range.precision,
    resolution = range.resolution,
    nmant = range.nmant,
  }
end

function numlua.iinfo(dtype)
  local name = dtype_name(dtype, "iinfo")
  local range = IINFO_RANGES[name]
  if range == nil then
    error("numlua.iinfo: unsupported integer dtype '" .. name .. "'", 2)
  end
  return {
    bits = ITEM_SIZES[name] * 8,
    min = range[1],
    max = range[2],
  }
end

function numlua.min_scalar_type(value)
  if torch.is_tensor(value) then value = value:item() end
  if type(value) == "boolean" then return "bool" end
  if type(value) ~= "number" then
    error("numlua.min_scalar_type expects a number, boolean, or scalar tensor",
      2)
  end
  if value ~= value then return "float32" end
  if value == math.huge or value == -math.huge then return "float64" end
  if value % 1 == 0 and math.abs(value) <= 2 ^ 53 then
    if value >= 0 then
      if value <= 255 then return "uint8" end
      if value <= 2147483647 then return "int32" end
      return "int64"
    end
    if value >= -128 then return "int8" end
    if value >= -32768 then return "int16" end
    if value >= -2147483648 then return "int32" end
    return "int64"
  end
  if math.abs(value) <= 3.4028234663852886e38 then return "float32" end
  return "float64"
end

function numlua.maximum_sctype(rep)
  local name = dtype_name(rep, "maximum_sctype")
  local result = MAXIMUM_DTYPES[name]
  if result == nil then
    error("numlua.maximum_sctype: unsupported dtype '" .. name .. "'", 2)
  end
  return result
end

local function typechar_list(typechars, name)
  if type(typechars) == "string" then
    local result = {}
    for index = 1, #typechars do result[index] = typechars:sub(index, index) end
    return result
  end
  if type(typechars) ~= "table" then
    error("numlua." .. name .. ": typechars must be a string or table", 2)
  end
  return typechars
end

function numlua.mintypecode(typechars, typeset, default)
  local chars = typechar_list(typechars, "mintypecode")
  local names = {}
  for index = 1, #chars do
    names[index] = numlua.typename(chars[index])
  end
  local fallback = default or "d"
  fallback = numlua.typename(fallback)
  if #names == 0 then return numlua.sctype2char(fallback) end
  if typeset ~= nil then
    if type(typeset) ~= "string" then
      error("numlua.mintypecode: typeset must be a string or nil", 2)
    end
    for index = 1, #typeset do
      local candidate = numlua.typename(typeset:sub(index, index))
      local compatible = true
      for name_index = 1, #names do
        if not numlua.can_cast(names[name_index], candidate) then
          compatible = false
          break
        end
      end
      if compatible then return numlua.sctype2char(candidate) end
    end
    return numlua.sctype2char(fallback)
  end
  return numlua.sctype2char(numlua.result_type(unpack(names, 1, #names)))
end

function numlua.find_common_type(array_types, scalar_types)
  if array_types ~= nil and type(array_types) ~= "table" then
    error("numlua.find_common_type: array_types must be a table or nil", 2)
  end
  if scalar_types ~= nil and type(scalar_types) ~= "table" then
    error("numlua.find_common_type: scalar_types must be a table or nil", 2)
  end
  local names = {}
  for _, values in ipairs({ array_types or {}, scalar_types or {} }) do
    for index = 1, #values do
      names[#names + 1] = dtype_name(values[index], "find_common_type")
    end
  end
  if #names == 0 then return "float64" end
  return numlua.result_type(unpack(names, 1, #names))
end

-- A deliberately small safe-promotion table for the dtypes the facade
-- exposes.  It is documented in docs/api.md; it is not a claim of complete
-- NumPy type-promotion parity.
function numlua.promote_types(left, right)
  left = dtype_name(left, "promote_types")
  right = dtype_name(right, "promote_types")
  if left == right then return left end
  local function complex_base(name)
    if name == "complex64" then return "float32" end
    if name == "complex128" then return "float64" end
    return nil
  end
  if complex_base(left) ~= nil or complex_base(right) ~= nil then
    local l = complex_base(left) or left
    local r = complex_base(right) or right
    local base = numlua.promote_types(l, r)
    if base == "float32" then return "complex64" end
    return "complex128"
  end
  local function integral(name) return not name:match("float") end
  if (left == "float32" and integral(right) and DTYPE_RANK[right] >= 5) or
      (right == "float32" and integral(left) and DTYPE_RANK[left] >= 5) then
    return "float64"
  end
  local rank = math.max(DTYPE_RANK[left], DTYPE_RANK[right])
  for name, value in pairs(DTYPE_RANK) do
    if value == rank then return name end
  end
  return "float64"
end

function numlua.result_type(...)
  local count = select("#", ...)
  if count == 0 then error("numlua.result_type expects at least one dtype", 2) end
  local result = dtype_name((select(1, ...)), "result_type")
  for index = 2, count do
    result = numlua.promote_types(result, (select(index, ...)))
  end
  return result
end

function numlua.can_cast(from, to, casting)
  from = dtype_name(from, "can_cast")
  to = dtype_name(to, "can_cast")
  casting = casting or "safe"
  if casting ~= "no" and casting ~= "equiv" and casting ~= "safe" and
      casting ~= "same_kind" and casting ~= "unsafe" then
    error("numlua.can_cast: casting must be 'no', 'equiv', 'safe', " ..
      "'same_kind', or 'unsafe'", 2)
  end
  if from == to then return true end
  if casting == "no" or casting == "equiv" then return false end
  if casting == "unsafe" then return true end
  local function kind(name)
    if name == "bool" then return "bool" end
    if name:match("^complex") then return "complex" end
    if name:match("^float") then return "float" end
    return "int"
  end
  if casting == "same_kind" then
    return kind(from) == kind(to)
  end
  local function complex_base(name)
    if name == "complex64" then return "float32" end
    if name == "complex128" then return "float64" end
    return nil
  end
  if from:match("^complex") or to:match("^complex") then
    if from:match("^complex") and not to:match("^complex") then return false end
    local f = complex_base(from) or from
    local t = complex_base(to) or to
    return DTYPE_RANK[f] <= DTYPE_RANK[t]
  end
  if DTYPE_RANK[from] > DTYPE_RANK[to] then return false end
  if from:match("float") and not to:match("float") then return false end
  if from ~= "bool" and to == "bool" then return false end
  return true
end

local INTEGER_INFO = {
  bool = { bits = 1, min = 0, max = 1 },
  int8 = { bits = 8, min = -128, max = 127 },
  uint8 = { bits = 8, min = 0, max = 255 },
  int16 = { bits = 16, min = -32768, max = 32767 },
  int32 = { bits = 32, min = -2147483648, max = 2147483647 },
  int64 = { bits = 64, min = -9223372036854775808,
    max = 9223372036854775807 },
}

function numlua.iinfo(rep)
  local name = dtype_name(rep, "iinfo")
  local info = INTEGER_INFO[name]
  if info == nil then
    error("numlua.iinfo: dtype '" .. name .. "' is not an integer dtype", 2)
  end
  return {
    dtype = name, kind = name == "bool" and "b" or
      (name:sub(1, 1) == "u" and "u" or "i"),
    bits = info.bits, min = info.min, max = info.max,
  }
end

local FLOAT_INFO = {
  float16 = { bits = 16, eps = 2 ^ -10, tiny = 2 ^ -14, max = 65504,
    machep = -10, negep = -11, minexp = -14, maxexp = 16,
    precision = 3, resolution = 1e-3, nmant = 10 },
  float32 = { bits = 32, eps = 2 ^ -23, tiny = 2 ^ -126,
    max = 3.4028234663852886e38,
    machep = -23, negep = -24, minexp = -126, maxexp = 128,
    precision = 6, resolution = 1e-6, nmant = 23 },
  float64 = { bits = 64, eps = 2 ^ -52, tiny = 2 ^ -1022,
    max = 1.7976931348623157e308,
    machep = -52, negep = -53, minexp = -1022, maxexp = 1024,
    precision = 15, resolution = 1e-15, nmant = 52 },
}

function numlua.finfo(rep)
  local name = dtype_name(rep, "finfo")
  local base = name
  if name == "complex64" then base = "float32"
  elseif name == "complex128" then base = "float64" end
  local info = FLOAT_INFO[base]
  if info == nil then
    error("numlua.finfo: dtype '" .. name .. "' is not a floating dtype", 2)
  end
  local complex = name:match("^complex") ~= nil
  return {
    dtype = name, kind = complex and "c" or "f",
    bits = complex and ITEM_SIZES[name] * 8 or info.bits, eps = info.eps,
    tiny = info.tiny, max = info.max, min = -info.max,
    machep = info.machep, negep = info.negep, minexp = info.minexp,
    maxexp = info.maxexp, precision = info.precision,
    resolution = info.resolution, nmant = info.nmant,
  }
end

function numlua.isdtype(rep, kind)
  local name = dtype_name(rep, "isdtype")
  local bits = INTEGER_INFO[name] and INTEGER_INFO[name].bits
  if bits == nil and ITEM_SIZES[name] ~= nil then bits = ITEM_SIZES[name] * 8 end
  local category
  if name == "bool" then category = "bool"
  elseif name:match("^uint") then category = "unsigned integer"
  elseif name:match("^int") then category = "signed integer"
  elseif name:match("^float") then category = "real floating"
  elseif name:match("^complex") then category = "complex floating"
  else category = "unknown" end
  if type(kind) == "table" then
    if kind.kind == nil then
      error("numlua.isdtype: kind table must contain kind", 2)
    end
    if kind.bits ~= nil and kind.bits ~= bits then return false end
    kind = kind.kind
  end
  if type(kind) ~= "string" then
    error("numlua.isdtype: kind must be a string or table", 2)
  end
  if kind == category then return true end
  if kind == "integral" then
    return category == "signed integer" or category == "unsigned integer"
  end
  if kind == "numeric" then
    return category == "signed integer" or category == "unsigned integer" or
      category == "real floating" or category == "complex floating"
  end
  if kind == "real floating" or kind == "complex floating" or
      kind == "unsigned integer" or kind == "signed integer" or
      kind == "bool" then
    return false
  end
  error("numlua.isdtype: unsupported kind '" .. kind .. "'", 2)
end

function numlua.astype(t, dtype, order, casting, copy)
  t = shape_array_like(t, "astype")
  if dtype == nil then
    error("numlua.astype expects a dtype name or dtype id", 2)
  end
  order = order or "K"
  if order ~= "K" and order ~= "A" and order ~= "C" and order ~= "F" then
    error("numlua.astype: order must be 'K', 'A', 'C', or 'F'", 2)
  end
  if order == "F" then
    error("numlua.astype: Fortran order is not supported", 2)
  end
  casting = casting or "unsafe"
  if not numlua.can_cast(t:dtype(), dtype, casting) then
    error("numlua.astype: cannot cast from " .. t:dtype() .. " to " ..
      tostring(dtype) .. " with casting '" .. casting .. "'", 2)
  end
  if copy ~= nil and type(copy) ~= "boolean" then
    error("numlua.astype: copy must be a boolean or nil", 2)
  end
  copy = copy == nil and true or copy
  local target = dtype_name(dtype, "astype")
  local result
  if not copy and target == t:dtype() then
    result = t
  else
    result = t:to(target)
  end
  if order == "C" then result = result:contiguous() end
  return result
end

-- ---------------------------------------------------------------------------
-- NumPy .npy I/O
-- ---------------------------------------------------------------------------

numlua.save = npy.save

local raw_npy_load = npy.load
function numlua.load(source, options)
  if type(source) == "string" then
    if source:sub(-4):lower() == ".npz" then
      return npz.loadz(source, options)
    end
    local handle = io.open(source, "rb")
    if handle ~= nil then
      local magic = handle:read(4)
      handle:close()
      if magic == "PK\003\004" then return npz.loadz(source, options) end
    end
  end
  return raw_npy_load(source, options)
end

numlua.fromfile = npy.fromfile
numlua.tofile = npy.tofile
numlua.savez = npz.savez
numlua.savez_compressed = npz.savez_compressed
numlua.loadz = npz.loadz

-- ---------------------------------------------------------------------------
-- whitespace / CSV text I/O
-- ---------------------------------------------------------------------------

local text_fromstring = text.fromstring

function numlua.fromstring(data, dtype, count, sep, options)
  if sep == nil or sep == "" then
    if options ~= nil and type(options) ~= "table" then
      error("numlua.fromstring: options must be a table or nil", 2)
    end
    if options ~= nil then
      for key in pairs(options) do
        if key ~= "encoding" and key ~= "like" then
          error("numlua.fromstring: unknown option '" .. tostring(key) .. "'",
            2)
        end
      end
      if options.encoding ~= nil and type(options.encoding) ~= "string" then
        error("numlua.fromstring: encoding must be a string or nil", 2)
      end
      if options.like ~= nil and type(options.like) ~= "table" then
        error("numlua.fromstring: like must be a table or nil", 2)
      end
    end
    if type(data) ~= "string" then
      error("numlua.fromstring expects a string", 2)
    end
    if count == nil then count = -1 end
    if type(count) ~= "number" or count % 1 ~= 0 or count < -1 then
      error("numlua.fromstring: count must be an integer >= -1 or nil", 2)
    end
    local binary_count = count
    if count == -1 then binary_count = nil end
    return numlua.frombuffer(data, dtype, binary_count)
  end
  return text_fromstring(data, dtype, count, sep, options)
end
numlua.fromregex = text.fromregex
numlua.loadtxt = text.loadtxt
numlua.savetxt = text.savetxt
numlua.genfromtxt = text.genfromtxt
numlua.ndfromtxt = text.ndfromtxt
numlua.recfromtxt = text.recfromtxt
numlua.recfromcsv = text.recfromcsv

local random_api = {}

local function random_shape(shape, name)
  if shape == nil then return {} end
  if type(shape) == "number" then shape = { shape } end
  if type(shape) ~= "table" then
    error("numlua.random." .. name .. ": size must be a number, table, or nil",
      3)
  end
  local dimensions = {}
  for index = 1, #shape do
    local value = shape[index]
    if type(value) ~= "number" or value % 1 ~= 0 or value < 0 then
      error("numlua.random." .. name ..
        ": dimensions must be non-negative integers", 3)
    end
    dimensions[index] = value
  end
  return dimensions
end

local function random_tensor(shape, generator, dtype)
  local count = 1
  for index = 1, #shape do count = count * shape[index] end
  local values = {}
  for index = 1, count do values[index] = generator() end
  if #shape == 0 then
    return torch.tensor(values[1], { dtype = dtype })
  end
  return torch.tensor(values, { dtype = dtype }):reshape(shape)
end

numlua._rng = { state = 2463534242 }

function numlua._rng.next_u32()
  local value = numlua._rng.state
  value = bit.bxor(value, bit.lshift(value, 13))
  value = bit.bxor(value, bit.rshift(value, 17))
  value = bit.bxor(value, bit.lshift(value, 5))
  if value < 0 then value = value + 4294967296 end
  numlua._rng.state = value
  return value
end

function numlua._rng.seed(seed)
  local value = bit.band(seed, 0xFFFFFFFF)
  if value < 0 then value = value + 4294967296 end
  if value == 0 then value = 2463534242 end
  numlua._rng.state = value
  for _ = 1, 4 do numlua._rng.next_u32() end
end

math.randomseed = function(seed)
  numlua._rng.seed(seed)
end

math.random = function(lower, upper)
  local unit = numlua._rng.next_u32() / 4294967296
  if lower == nil then return unit end
  if upper == nil then
    return math.floor(unit * lower) + 1
  end
  return lower + math.floor(unit * (upper - lower + 1))
end

function random_api.get_state()
  return {
    algorithm = "xorshift32",
    state = numlua._rng.state,
  }
end

function random_api.set_state(state)
  if type(state) ~= "table" then
    error("numlua.random.set_state expects a state table", 2)
  end
  local value = state.state
  if type(value) ~= "number" or value ~= value or value % 1 ~= 0 or
      value < 1 or value > 4294967295 then
    error("numlua.random.set_state: state must be an integer in " ..
      "[1, 4294967295]", 2)
  end
  numlua._rng.state = value
end

function random_api.seed(seed)
  if type(seed) ~= "number" or seed % 1 ~= 0 then
    error("numlua.random.seed expects an integer", 2)
  end
  math.randomseed(seed)
end

function random_api.rand(...)
  local shape = random_shape({ ... }, "rand")
  return random_tensor(shape, math.random, "float64")
end

function random_api.randn(...)
  local shape = random_shape({ ... }, "randn")
  return random_tensor(shape, function()
    local u1 = 1 - math.random()
    local u2 = math.random()
    return math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)
  end, "float64")
end

function random_api.uniform(low, high, size)
  low, high = low or 0, high or 1
  if type(low) ~= "number" or type(high) ~= "number" then
    error("numlua.random.uniform: low and high must be numbers", 2)
  end
  if low > high then
    error("numlua.random.uniform: low must not exceed high", 2)
  end
  local shape = random_shape(size, "uniform")
  return random_tensor(shape, function()
    return low + (high - low) * math.random()
  end, "float64")
end

function random_api.randint(low, high, size)
  if type(low) ~= "number" or low % 1 ~= 0 or
      type(high) ~= "number" or high % 1 ~= 0 then
    error("numlua.random.randint: low and high must be integers", 2)
  end
  if low >= high then
    error("numlua.random.randint: low must be less than high", 2)
  end
  local shape = random_shape(size, "randint")
  return random_tensor(shape, function()
    return math.random(low, high - 1)
  end, "int64")
end

function random_api.normal(loc, scale, size)
  loc, scale = loc or 0, scale or 1
  if type(loc) ~= "number" or type(scale) ~= "number" then
    error("numlua.random.normal: loc and scale must be numbers", 2)
  end
  if scale < 0 then
    error("numlua.random.normal: scale must be non-negative", 2)
  end
  local shape = random_shape(size, "normal")
  return random_tensor(shape, function()
    local u1 = 1 - math.random()
    local u2 = math.random()
    local z = math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)
    return loc + scale * z
  end, "float64")
end

function random_api.binomial(trials, probability, size)
  if type(trials) ~= "number" or trials % 1 ~= 0 or trials < 0 then
    error("numlua.random.binomial: trials must be a non-negative integer", 2)
  end
  if type(probability) ~= "number" or probability < 0 or probability > 1 then
    error("numlua.random.binomial: probability must be in [0, 1]", 2)
  end
  local shape = random_shape(size, "binomial")
  return random_tensor(shape, function()
    local successes = 0
    for _ = 1, trials do
      if math.random() < probability then successes = successes + 1 end
    end
    return successes
  end, "int64")
end

local function random_values(source, name)
  if torch.is_tensor(source) then
    if source:dim() ~= 1 or source:numel() == 0 then
      error("numlua.random." .. name .. " expects a non-empty 1-D source", 3)
    end
    return source
  end
  if type(source) == "table" then
    local ok, value = pcall(torch.tensor, source)
    if not ok or value:dim() ~= 1 or value:numel() == 0 then
      error("numlua.random." .. name .. " expects a non-empty 1-D source", 3)
    end
    return value
  end
  if type(source) == "number" and source % 1 == 0 and source > 0 then
    return torch.arange(1, source + 1, { dtype = "int64" })
  end
  error("numlua.random." .. name ..
    " expects a tensor, table, or positive integer source", 3)
end

function random_api.choice(source, size, replace, probabilities)
  local values = random_values(source, "choice")
  if replace ~= nil and type(replace) ~= "boolean" then
    error("numlua.random.choice: replace must be a boolean or nil", 2)
  end
  replace = replace == nil and true or replace
  local shape = random_shape(size, "choice")
  local count = 1
  for index = 1, #shape do count = count * shape[index] end
  local length = values:numel()
  local weights
  if probabilities ~= nil then
    local converted
    if torch.is_tensor(probabilities) then
      converted = probabilities:to("float64")
    else
      local ok
      ok, converted = pcall(torch.tensor, probabilities, { dtype = "float64" })
      if not ok then converted = nil end
    end
    if converted == nil or converted:dim() ~= 1 or
        converted:numel() ~= length then
      error("numlua.random.choice: probabilities must match the source length",
        2)
    end
    local total = converted:sum():item()
    if total <= 0 then
      error("numlua.random.choice: probabilities must have positive sum", 2)
    end
    weights = {}
    local cumulative = 0
    for index = 1, length do
      cumulative = cumulative + converted:get(index) / total
      weights[index] = cumulative
    end
  end
  if not replace and count > length then
    error("numlua.random.choice: cannot sample without replacement", 2)
  end
  local pool = {}
  for index = 1, length do pool[index] = index end
  if not replace then
    for index = length, 2, -1 do
      local chosen = math.random(index)
      pool[index], pool[chosen] = pool[chosen], pool[index]
    end
  end
  local sampled = {}
  for index = 1, count do
    local position
    if replace then
      if weights then
        local draw = math.random()
        position = length
        for candidate = 1, length do
          if draw <= weights[candidate] then position = candidate break end
        end
      else
        position = math.random(length)
      end
    else
      position = pool[index]
    end
    sampled[index] = values:get(position)
  end
  if #shape == 0 then return torch.tensor(sampled[1], { dtype = values:dtype() }) end
  return torch.tensor(sampled, { dtype = values:dtype() }):reshape(shape)
end

function random_api.shuffle(t, axis)
  if not torch.is_tensor(t) then
    error("numlua.random.shuffle expects a tensor", 2)
  end
  if t:dim() < 1 then
    error("numlua.random.shuffle expects at least a 1-D tensor", 2)
  end
  local dim = 1
  if axis ~= nil then
    if type(axis) ~= "number" or axis ~= axis or axis % 1 ~= 0 or
        axis == 0 then
      error("numlua.random.shuffle: axis must be a non-zero integer or nil", 2)
    end
    local ndim = t:dim()
    dim = axis > 0 and axis or ndim + axis + 1
    if dim < 1 or dim > ndim then
      error("numlua.random.shuffle: axis is out of range", 2)
    end
  end
  local size = t:size(dim)
  if size <= 1 then return t end
  local indices = {}
  for index = 1, size do indices[index] = index end
  for index = size, 2, -1 do
    local chosen = math.random(index)
    indices[index], indices[chosen] = indices[chosen], indices[index]
  end
  local shuffled = t:index_select(dim,
    torch.tensor(indices, { dtype = "int64" }))
  t:copy_(shuffled)
  return t
end

function random_api.permutation(source, axis)
  if type(source) == "number" then
    if source % 1 ~= 0 or source < 0 then
      error("numlua.random.permutation: integer source must be non-negative", 2)
    end
    local values
    if source == 0 then
      values = torch.empty({ 0 }, { dtype = "int64" })
    else
      values = torch.arange(1, source + 1, { dtype = "int64" })
    end
    return random_api.shuffle(values, axis)
  end
  local values
  if torch.is_tensor(source) then
    values = source
  elseif type(source) == "table" then
    local ok, converted = pcall(torch.tensor, source)
    if not ok then
      error("numlua.random.permutation expects numeric input", 3)
    end
    values = converted
  else
    error("numlua.random.permutation expects a tensor, table, or " ..
      "non-negative integer source", 2)
  end
  if values:dim() < 1 then
    error("numlua.random.permutation expects at least a 1-D source", 2)
  end
  return random_api.shuffle(values:clone(), axis)
end

function random_api.standard_normal(size)
  return random_api.normal(0, 1, size)
end

function random_api.random_sample(size)
  local shape = random_shape(size, "random_sample")
  return random_tensor(shape, math.random, "float64")
end

function random_api.exponential(scale, size)
  scale = scale or 1
  if type(scale) ~= "number" or scale <= 0 then
    error("numlua.random.exponential: scale must be positive", 2)
  end
  local shape = random_shape(size, "exponential")
  return random_tensor(shape, function()
    return -scale * math.log(1 - math.random())
  end, "float64")
end

function random_api.poisson(lam, size)
  if type(lam) ~= "number" or lam < 0 then
    error("numlua.random.poisson: lam must be non-negative", 2)
  end
  local shape = random_shape(size, "poisson")
  return random_tensor(shape, function()
    if lam >= 50 then
      -- Normal approximation for large rates; documented limitation.
      local u1 = 1 - math.random()
      local u2 = math.random()
      local z = math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)
      local value = math.floor(lam + math.sqrt(lam) * z + 0.5)
      return value < 0 and 0 or value
    end
    local limit, count, product = math.exp(-lam), 0, 1
    repeat
      count = count + 1
      product = product * math.random()
    until product <= limit
    return count - 1
  end, "int64")
end

function random_api.geometric(probability, size)
  if type(probability) ~= "number" or probability <= 0 or probability > 1 then
    error("numlua.random.geometric: probability must be in (0, 1]", 2)
  end
  local shape = random_shape(size, "geometric")
  return random_tensor(shape, function()
    if probability == 1 then return 1 end
    local draw = 1 - math.random()
    return math.max(1, math.ceil(math.log(draw) /
      math.log(1 - probability)))
  end, "int64")
end

local function normal_value()
  local u1 = 1 - math.random()
  local u2 = math.random()
  return math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)
end

local function gamma_value(shape)
  if shape < 1 then
    return gamma_value(shape + 1) * (1 - math.random()) ^ (1 / shape)
  end
  local d = shape - 1 / 3
  local c = 1 / math.sqrt(9 * d)
  while true do
    local x, v
    repeat
      x = normal_value()
      v = (1 + c * x) ^ 3
    until v > 0
    local u = 1 - math.random()
    if math.log(u) < 0.5 * x * x + d - d * v + d * math.log(v) then
      return d * v
    end
  end
end

function random_api.gamma(shape, scale, size)
  if type(shape) ~= "number" or shape <= 0 then
    error("numlua.random.gamma: shape must be positive", 2)
  end
  scale = scale or 1
  if type(scale) ~= "number" or scale <= 0 then
    error("numlua.random.gamma: scale must be positive", 2)
  end
  local dimensions = random_shape(size, "gamma")
  return random_tensor(dimensions, function()
    return scale * gamma_value(shape)
  end, "float64")
end

function random_api.standard_gamma(shape, size)
  return random_api.gamma(shape, 1, size)
end

function random_api.beta(alpha, beta, size)
  if type(alpha) ~= "number" or alpha <= 0 or
      type(beta) ~= "number" or beta <= 0 then
    error("numlua.random.beta: alpha and beta must be positive", 2)
  end
  local dimensions = random_shape(size, "beta")
  return random_tensor(dimensions, function()
    local first, second = gamma_value(alpha), gamma_value(beta)
    return first / (first + second)
  end, "float64")
end

function random_api.chisquare(df, size)
  if type(df) ~= "number" or df <= 0 then
    error("numlua.random.chisquare: df must be positive", 2)
  end
  local dimensions = random_shape(size, "chisquare")
  return random_tensor(dimensions, function()
    return 2 * gamma_value(df / 2)
  end, "float64")
end

function random_api.standard_exponential(size)
  return random_api.exponential(1, size)
end

function random_api.logistic(loc, scale, size)
  loc, scale = loc or 0, scale or 1
  if type(loc) ~= "number" or type(scale) ~= "number" or scale <= 0 then
    error("numlua.random.logistic: loc must be numeric and scale positive", 2)
  end
  local shape = random_shape(size, "logistic")
  return random_tensor(shape, function()
    local draw = math.max(1e-15, math.min(1 - 1e-15, math.random()))
    return loc + scale * math.log(draw / (1 - draw))
  end, "float64")
end

function random_api.laplace(loc, scale, size)
  loc, scale = loc or 0, scale or 1
  if type(loc) ~= "number" or type(scale) ~= "number" or scale <= 0 then
    error("numlua.random.laplace: loc must be numeric and scale positive", 2)
  end
  local shape = random_shape(size, "laplace")
  return random_tensor(shape, function()
    local draw = math.random() - 0.5
    local tail = math.max(1e-15, 1 - 2 * math.abs(draw))
    return loc - scale * (draw < 0 and -1 or 1) * math.log(tail)
  end, "float64")
end

function random_api.rayleigh(scale, size)
  scale = scale or 1
  if type(scale) ~= "number" or scale <= 0 then
    error("numlua.random.rayleigh: scale must be positive", 2)
  end
  local shape = random_shape(size, "rayleigh")
  return random_tensor(shape, function()
    return scale * math.sqrt(-2 * math.log(1 - math.random()))
  end, "float64")
end

local function probability_vector(values, name)
  local tensor
  if torch.is_tensor(values) then tensor = values:to("float64")
  else
    local ok
    ok, tensor = pcall(torch.tensor, values, { dtype = "float64" })
    if not ok then tensor = nil end
  end
  if tensor == nil or tensor:dim() ~= 1 or tensor:numel() == 0 then
    error("numlua.random." .. name .. ": probabilities must be a 1-D vector", 2)
  end
  local total = tensor:sum():item()
  if total <= 0 then
    error("numlua.random." .. name .. ": probabilities must have positive sum",
      2)
  end
  return tensor, tensor / total, tensor:numel()
end

local function sample_count(shape)
  local count = 1
  for index = 1, #shape do count = count * shape[index] end
  return count
end

function random_api.dirichlet(alpha, size)
  local source, _, length = probability_vector(alpha, "dirichlet")
  for index = 1, length do
    if source:get(index) <= 0 then
      error("numlua.random.dirichlet: alpha entries must be positive", 2)
    end
  end
  local dimensions = random_shape(size, "dirichlet")
  local count = sample_count(dimensions)
  local rows = {}
  for row = 1, count do
    local values, total = {}, 0
    for index = 1, length do
      local value = gamma_value(source:get(index))
      values[index], total = value, total + value
    end
    for index = 1, length do values[index] = values[index] / total end
    rows[row] = values
  end
  local shape = { unpack(dimensions) }
  shape[#shape + 1] = length
  if #dimensions == 0 then return torch.tensor(rows[1], { dtype = "float64" }) end
  return torch.tensor(rows, { dtype = "float64" }):reshape(shape)
end

function random_api.multinomial(trials, probabilities, size)
  if type(trials) ~= "number" or trials % 1 ~= 0 or trials < 0 then
    error("numlua.random.multinomial: trials must be a non-negative integer", 2)
  end
  local source, normalized, length = probability_vector(probabilities,
    "multinomial")
  if source:min():item() < 0 then
    error("numlua.random.multinomial: probabilities must be non-negative", 2)
  end
  local dimensions = random_shape(size, "multinomial")
  local count = sample_count(dimensions)
  local cumulative = {}
  local total = 0
  for index = 1, length do
    total = total + normalized:get(index)
    cumulative[index] = total
  end
  local rows = {}
  for row = 1, count do
    local values = {}
    for index = 1, length do values[index] = 0 end
    for _ = 1, trials do
      local draw = math.random()
      local chosen = length
      for index = 1, length do
        if draw <= cumulative[index] then chosen = index break end
      end
      values[chosen] = values[chosen] + 1
    end
    rows[row] = values
  end
  local shape = { unpack(dimensions) }
  shape[#shape + 1] = length
  if #dimensions == 0 then return torch.tensor(rows[1], { dtype = "int64" }) end
  return torch.tensor(rows, { dtype = "int64" }):reshape(shape)
end

function random_api.pareto(shape, size)
  if type(shape) ~= "number" or shape <= 0 then
    error("numlua.random.pareto: shape must be positive", 2)
  end
  local dimensions = random_shape(size, "pareto")
  return random_tensor(dimensions, function()
    return (1 - math.random()) ^ (-1 / shape)
  end, "float64")
end

function random_api.weibull(shape, size)
  if type(shape) ~= "number" or shape <= 0 then
    error("numlua.random.weibull: shape must be positive", 2)
  end
  local dimensions = random_shape(size, "weibull")
  return random_tensor(dimensions, function()
    return (-math.log(1 - math.random())) ^ (1 / shape)
  end, "float64")
end

function random_api.lognormal(mean, sigma, size)
  mean, sigma = mean or 0, sigma or 1
  if type(mean) ~= "number" or type(sigma) ~= "number" or sigma < 0 then
    error("numlua.random.lognormal: mean must be numeric and sigma " ..
      "non-negative", 2)
  end
  local dimensions = random_shape(size, "lognormal")
  return random_tensor(dimensions, function()
    local u1 = 1 - math.random()
    local u2 = math.random()
    local z = math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)
    return math.exp(mean + sigma * z)
  end, "float64")
end

function random_api.gumbel(loc, scale, size)
  loc, scale = loc or 0, scale or 1
  if type(loc) ~= "number" or type(scale) ~= "number" or scale <= 0 then
    error("numlua.random.gumbel: loc must be numeric and scale positive", 2)
  end
  local dimensions = random_shape(size, "gumbel")
  return random_tensor(dimensions, function()
    local draw = math.max(1e-15, 1 - math.random())
    return loc - scale * math.log(-math.log(draw))
  end, "float64")
end

function random_api.standard_cauchy(size)
  local dimensions = random_shape(size, "standard_cauchy")
  return random_tensor(dimensions, function()
    local draw = math.max(1e-15, math.min(1 - 1e-15, math.random()))
    return math.tan(math.pi * (draw - 0.5))
  end, "float64")
end

local function chisquare_value(df)
  return 2 * gamma_value(df / 2)
end

function random_api.standard_t(df, size)
  if type(df) ~= "number" or df <= 0 then
    error("numlua.random.standard_t: df must be positive", 2)
  end
  local dimensions = random_shape(size, "standard_t")
  return random_tensor(dimensions, function()
    return normal_value() / math.sqrt(chisquare_value(df) / df)
  end, "float64")
end

function random_api.f(dfn, dfd, size)
  if type(dfn) ~= "number" or dfn <= 0 or
      type(dfd) ~= "number" or dfd <= 0 then
    error("numlua.random.f: degrees of freedom must be positive", 2)
  end
  local dimensions = random_shape(size, "f")
  return random_tensor(dimensions, function()
    local numerator = chisquare_value(dfn) / dfn
    local denominator = chisquare_value(dfd) / dfd
    return numerator / denominator
  end, "float64")
end

function random_api.negative_binomial(successes, probability, size)
  if type(successes) ~= "number" or successes % 1 ~= 0 or successes < 0 then
    error("numlua.random.negative_binomial: successes must be a " ..
      "non-negative integer", 2)
  end
  if type(probability) ~= "number" or probability <= 0 or probability > 1 then
    error("numlua.random.negative_binomial: probability must be in (0, 1]",
      2)
  end
  local dimensions = random_shape(size, "negative_binomial")
  return random_tensor(dimensions, function()
    local won, failures = 0, 0
    while won < successes do
      if math.random() < probability then won = won + 1
      else failures = failures + 1 end
    end
    return failures
  end, "int64")
end

function random_api.logseries(probability, size)
  if type(probability) ~= "number" or probability <= 0 or
      probability >= 1 then
    error("numlua.random.logseries: probability must be in (0, 1)", 2)
  end
  local dimensions = random_shape(size, "logseries")
  local normalizer = -1 / math.log(1 - probability)
  return random_tensor(dimensions, function()
    local draw = math.random()
    local k = 1
    local term = normalizer * probability
    local cumulative = term
    while draw > cumulative and k < 1000000 do
      k = k + 1
      term = term * probability * (k - 1) / k
      cumulative = cumulative + term
    end
    return k
  end, "int64")
end

function random_api.multivariate_normal(mean, covariance, size)
  local location
  if torch.is_tensor(mean) then location = mean:to("float64")
  else
    local ok
    ok, location = pcall(torch.tensor, mean, { dtype = "float64" })
    if not ok then location = nil end
  end
  local matrix
  if torch.is_tensor(covariance) then matrix = covariance:to("float64")
  else
    local ok
    ok, matrix = pcall(torch.tensor, covariance, { dtype = "float64" })
    if not ok then matrix = nil end
  end
  if location == nil or location:dim() ~= 1 or location:numel() == 0 then
    error("numlua.random.multivariate_normal: mean must be a non-empty " ..
      "1-D vector", 2)
  end
  local dimension = location:numel()
  if matrix == nil or matrix:dim() ~= 2 or matrix:size(1) ~= dimension or
      matrix:size(2) ~= dimension then
    error("numlua.random.multivariate_normal: covariance must match mean", 2)
  end
  local lower = linalg.cholesky(matrix)
  local dimensions = random_shape(size, "multivariate_normal")
  local count = sample_count(dimensions)
  local samples = random_api.randn(count, dimension)
  samples = samples:matmul(lower:t()):add(location:reshape({ 1, dimension }))
  local shape = { unpack(dimensions) }
  shape[#shape + 1] = dimension
  if #dimensions == 0 then
    return samples:select(1, 1)
  end
  return samples:reshape(shape)
end

function random_api.triangular(left, mode, right, size)
  left, mode, right = left or 0, mode or 0.5, right or 1
  if type(left) ~= "number" or type(mode) ~= "number" or
      type(right) ~= "number" or left > mode or mode > right or
      left >= right then
    error("numlua.random.triangular: require left <= mode <= right and " ..
      "left < right", 2)
  end
  local dimensions = random_shape(size, "triangular")
  return random_tensor(dimensions, function()
    local draw = math.random()
    local split = (mode - left) / (right - left)
    if draw < split then
      return left + math.sqrt(draw * (right - left) * (mode - left))
    end
    return right - math.sqrt((1 - draw) * (right - left) * (right - mode))
  end, "float64")
end

function random_api.hypergeometric(good, bad, samples, size)
  if type(good) ~= "number" or good % 1 ~= 0 or good < 0 or
      type(bad) ~= "number" or bad % 1 ~= 0 or bad < 0 or
      type(samples) ~= "number" or samples % 1 ~= 0 or samples < 0 then
    error("numlua.random.hypergeometric: counts must be non-negative " ..
      "integers", 2)
  end
  local population = good + bad
  if samples > population then
    error("numlua.random.hypergeometric: samples exceed population", 2)
  end
  local dimensions = random_shape(size, "hypergeometric")
  return random_tensor(dimensions, function()
    local pool = {}
    for index = 1, population do pool[index] = index end
    for index = population, population - samples + 1, -1 do
      local chosen = math.random(index)
      pool[index], pool[chosen] = pool[chosen], pool[index]
    end
    local successes = 0
    for index = 1, samples do
      if pool[population - index + 1] <= good then successes = successes + 1 end
    end
    return successes
  end, "int64")
end

function random_api.zipf(shape, size)
  if type(shape) ~= "number" or shape <= 1 then
    error("numlua.random.zipf: shape must be greater than one", 2)
  end
  local dimensions = random_shape(size, "zipf")
  return random_tensor(dimensions, function()
    local b = 2 ^ (shape - 1)
    for _ = 1, 1000000 do
      local u = 1 - math.random()
      local x = math.floor(u ^ (-1 / (shape - 1)))
      if x >= 1 then
        local t = (1 + 1 / x) ^ (shape - 1)
        if math.random() * x <= t then return x end
      end
    end
    return 1
  end, "int64")
end

function random_api.wald(mean, scale, size)
  if type(mean) ~= "number" or mean <= 0 or
      type(scale) ~= "number" or scale <= 0 then
    error("numlua.random.wald: mean and scale must be positive", 2)
  end
  local dimensions = random_shape(size, "wald")
  return random_tensor(dimensions, function()
    local z = normal_value()
    local v = z * z
    local root = math.sqrt(4 * mean * scale * v + mean * mean * v * v)
    local candidate = mean + mean * mean * v / (2 * scale) -
      mean / (2 * scale) * root
    if math.random() < mean / (mean + candidate) then return candidate end
    return mean * mean / candidate
  end, "float64")
end

function random_api.vonmises(mu, kappa, size)
  mu, kappa = mu or 0, kappa or 1
  if type(mu) ~= "number" or type(kappa) ~= "number" or kappa < 0 then
    error("numlua.random.vonmises: mu must be numeric and kappa " ..
      "non-negative", 2)
  end
  local dimensions = random_shape(size, "vonmises")
  return random_tensor(dimensions, function()
    if kappa < 1e-8 then
      return mu + 2 * math.pi * (math.random() - 0.5)
    end
    local a = 1 + math.sqrt(1 + 4 * kappa * kappa)
    local b = (a - math.sqrt(2 * a)) / (2 * kappa)
    local r = (1 + b * b) / (2 * b)
    while true do
      local u1, u2, u3 = math.random(), math.random(), math.random()
      local z = math.cos(math.pi * u1)
      local f = (1 + r * z) / (r + z)
      local c = kappa * (r - f)
      if c * (2 - c) - u2 > 0 or math.log(c / u2) + 1 - c >= 0 then
        local angle = math.acos(f)
        if u3 < 0.5 then angle = -angle end
        return mu + angle
      end
    end
  end, "float64")
end

function random_api.power(shape, size)
  if type(shape) ~= "number" or shape <= 0 then
    error("numlua.random.power: shape must be positive", 2)
  end
  local dimensions = random_shape(size, "power")
  return random_tensor(dimensions, function()
    return math.random() ^ (1 / shape)
  end, "float64")
end

local function poisson_scalar(lam)
  if lam >= 50 then
    local u1 = 1 - math.random()
    local u2 = math.random()
    local z = math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)
    local value = math.floor(lam + math.sqrt(lam) * z + 0.5)
    return value < 0 and 0 or value
  end
  local limit, count, product = math.exp(-lam), 0, 1
  repeat
    count = count + 1
    product = product * math.random()
  until product <= limit
  return count - 1
end

function random_api.noncentral_chisquare(df, noncentrality, size)
  if type(df) ~= "number" or df <= 0 or
      type(noncentrality) ~= "number" or noncentrality < 0 then
    error("numlua.random.noncentral_chisquare: df must be positive and " ..
      "noncentrality non-negative", 2)
  end
  local dimensions = random_shape(size, "noncentral_chisquare")
  return random_tensor(dimensions, function()
    local mixture = poisson_scalar(noncentrality / 2)
    return chisquare_value(df + 2 * mixture)
  end, "float64")
end

function random_api.noncentral_f(dfn, dfd, noncentrality, size)
  if type(dfn) ~= "number" or dfn <= 0 or
      type(dfd) ~= "number" or dfd <= 0 or
      type(noncentrality) ~= "number" or noncentrality < 0 then
    error("numlua.random.noncentral_f: degrees of freedom must be positive " ..
      "and noncentrality non-negative", 2)
  end
  local dimensions = random_shape(size, "noncentral_f")
  return random_tensor(dimensions, function()
    local mixture = poisson_scalar(noncentrality / 2)
    local numerator = chisquare_value(dfn + 2 * mixture) / dfn
    local denominator = chisquare_value(dfd) / dfd
    return numerator / denominator
  end, "float64")
end

function random_api.random_integers(low, high, size)
  if high == nil then
    high, low = low, 0
  end
  if type(low) ~= "number" or low % 1 ~= 0 or
      type(high) ~= "number" or high % 1 ~= 0 or low > high then
    error("numlua.random.random_integers: bounds must be integers with " ..
      "low <= high", 2)
  end
  return random_api.randint(low, high + 1, size)
end

function random_api.tomaxint(size)
  local dimensions = random_shape(size, "tomaxint")
  return random_tensor(dimensions, function()
    return math.random(0, 2147483647)
  end, "int64")
end

random_api.random = random_api.random_sample
random_api.ranf = random_api.random_sample
random_api.sample = random_api.random_sample

function random_api.bytes(length)
  if type(length) ~= "number" or length % 1 ~= 0 or length < 0 then
    error("numlua.random.bytes: length must be a non-negative integer", 2)
  end
  local parts = {}
  for index = 1, length do parts[index] = string.char(math.random(0, 255)) end
  return table.concat(parts)
end

function random_api.multivariate_hypergeometric(colors, samples, size)
  if type(samples) ~= "number" or samples % 1 ~= 0 or samples < 0 then
    error("numlua.random.multivariate_hypergeometric: samples must be a " ..
      "non-negative integer", 2)
  end
  local counts
  if torch.is_tensor(colors) then counts = colors:to("int64")
  else
    local ok
    ok, counts = pcall(torch.tensor, colors, { dtype = "int64" })
    if not ok then counts = nil end
  end
  if counts == nil or counts:dim() ~= 1 or counts:numel() == 0 then
    error("numlua.random.multivariate_hypergeometric: colors must be a " ..
      "non-empty 1-D vector", 2)
  end
  local source = counts:totable()
  local population = 0
  for index = 1, #source do
    if source[index] < 0 then
      error("numlua.random.multivariate_hypergeometric: colors must be " ..
        "non-negative", 2)
    end
    population = population + source[index]
  end
  if samples > population then
    error("numlua.random.multivariate_hypergeometric: samples exceed " ..
      "population", 2)
  end
  local dimensions = random_shape(size, "multivariate_hypergeometric")
  local count = sample_count(dimensions)
  local rows = {}
  for row = 1, count do
    local remaining = {}
    for index = 1, #source do remaining[index] = source[index] end
    local result = {}
    for index = 1, #source do result[index] = 0 end
    for _ = 1, samples do
      local draw = math.random(population)
      local cumulative, chosen = 0, #source
      for index = 1, #source do
        cumulative = cumulative + remaining[index]
        if draw <= cumulative then chosen = index break end
      end
      remaining[chosen] = remaining[chosen] - 1
      result[chosen] = result[chosen] + 1
      population = population - 1
    end
    rows[row] = result
    population = population + samples
  end
  local shape = { unpack(dimensions) }
  shape[#shape + 1] = #source
  if #dimensions == 0 then return torch.tensor(rows[1], { dtype = "int64" }) end
  return torch.tensor(rows, { dtype = "int64" }):reshape(shape)
end

numlua.random = random_api

local function export(module)
  for name, fn in pairs(module) do
    if numlua[name] ~= nil then
      error("duplicate numlua export: " .. name)
    end
    numlua[name] = fn
  end
end

function numlua.lexsort(keys, axis_value)
  if type(keys) ~= "table" or #keys == 0 then
    error("numlua.lexsort expects a non-empty table of keys", 2)
  end
  local vectors = {}
  local shape
  for index = 1, #keys do
    local value = torch.is_tensor(keys[index]) and keys[index]
      or numlua.array(keys[index])
    if value:dim() == 0 then
      error("numlua.lexsort expects keys with at least one dimension", 2)
    end
    local sizes = value:sizes()
    if shape == nil then
      shape = sizes
    else
      if #sizes ~= #shape then
        error("numlua.lexsort expects keys with the same shape", 2)
      end
      for dim = 1, #shape do
        if sizes[dim] ~= shape[dim] then
          error("numlua.lexsort expects keys with the same shape", 2)
        end
      end
    end
    vectors[index] = value
  end
  local ndim = #shape
  local dim = ndim
  if axis_value ~= nil then
    if type(axis_value) ~= "number" or axis_value % 1 ~= 0 or
        axis_value == 0 then
      error("numlua.lexsort: axis must be a non-zero integer or nil", 2)
    end
    dim = axis_value > 0 and axis_value or ndim + axis_value + 1
    if dim < 1 or dim > ndim then
      error("numlua.lexsort: axis is out of range", 2)
    end
  end
  local length = shape[dim]
  local count = 1
  for index = 1, ndim do
    if index ~= dim then count = count * shape[index] end
  end
  if length == 0 then
    return torch.empty(shape, { dtype = "int64" })
  end
  local moved, rows = {}, {}
  for index = 1, #vectors do
    moved[index] = numlua.moveaxis(vectors[index], dim, ndim)
    rows[index] = moved[index]:reshape(count, length)
  end
  local result = {}
  for row = 1, count do
    local values = {}
    for key = 1, #vectors do
      local selected = rows[key]:select(1, row)
      if selected.is_complex and selected:is_complex() then
        values[key] = {
          complex = true,
          real = selected:real():totable(),
          imag = selected:imag():totable(),
        }
      else
        values[key] = { complex = false, real = selected:totable() }
      end
    end
    local indices = {}
    for index = 1, length do indices[index] = index end
    table.sort(indices, function(left, right)
      for key = #values, 1, -1 do
        local entry = values[key]
        if entry.complex then
          local ar, ai = entry.real[left], entry.imag[left]
          local br, bi = entry.real[right], entry.imag[right]
          if ar ~= br then
            if ar ~= ar or br ~= br then
              if ar ~= ar and br ~= br then
                -- NaNs compare equal for tie-breaking.
              elseif ar ~= ar then return false
              else return true end
            else return ar < br end
          elseif ai ~= bi then
            if ai ~= ai or bi ~= bi then
              if ai ~= ai and bi ~= bi then
                -- NaNs compare equal for tie-breaking.
              elseif ai ~= ai then return false
              else return true end
            else return ai < bi end
          end
        else
          local a, b = entry.real[left], entry.real[right]
          if a ~= b then
            if a ~= a or b ~= b then
              if a ~= a and b ~= b then
                -- NaNs compare equal for tie-breaking.
              elseif a ~= a then return false
              else return true end
            else return a < b end
          end
        end
      end
      return left < right
    end)
    result[row] = indices
  end
  local indices = torch.tensor(result, { dtype = "int64" })
    :reshape(moved[1]:sizes())
  return numlua.moveaxis(indices, ndim, dim)
end

export(manipulation)
export(ufunc)

function numlua.positive(t)
  t = shape_array_like(t, "positive")
  return t:clone()
end

numlua.absolute = numlua.abs
numlua.arcsinh = numlua.asinh
numlua.arccosh = numlua.acosh
numlua.arctanh = numlua.atanh
-- Real-only facade: real_if_close is an array-like conversion/identity.
function numlua.real_if_close(t, tol)
  if tol ~= nil and (type(tol) ~= "number" or tol < 0 or tol ~= tol) then
    error("numlua.real_if_close: tol must be a non-negative number or nil", 2)
  end
  t = shape_array_like(t, "real_if_close")
  if not (t.is_complex and t:is_complex()) then return t end
  local threshold = tol == nil and 100 or tol
  if threshold > 1 then
    local eps = t:dtype() == "complex64" and 2 ^ -23 or 2 ^ -52
    threshold = eps * threshold
  end
  if t:imag():abs():lt(threshold):all():item() then
    return t:real()
  end
  return t
end

function numlua.asfarray(t)
  return numlua.astype(shape_array_like(t, "asfarray"), "float64")
end

local function financial_input(value, name)
  if torch.is_tensor(value) then return value:to("float64") end
  if type(value) == "number" or type(value) == "boolean" then
    return torch.tensor(value, { dtype = "float64" })
  end
  if type(value) == "table" then
    local ok, converted = pcall(torch.tensor, value, { dtype = "float64" })
    if not ok then
      error("numlua." .. name .. ": input is not numeric", 2)
    end
    return converted
  end
  error("numlua." .. name .. " expects a tensor, table, or number", 2)
end

local function financial_eval(name, args, callback)
  local inputs = {}
  for index = 1, #args do
    inputs[index] = financial_input(args[index], name)
  end
  local broadcasted = { numlua.broadcast_arrays(unpack(inputs, 1, #inputs)) }
  local shape = broadcasted[1]:sizes()
  local columns = {}
  for index = 1, #broadcasted do
    columns[index] = broadcasted[index]:reshape(-1):totable()
  end
  local result = {}
  for position = 1, broadcasted[1]:numel() do
    local values = {}
    for index = 1, #broadcasted do
      values[index] = columns[index][position]
    end
    result[position] = callback(unpack(values, 1, #values))
  end
  return torch.tensor(result, { dtype = "float64" }):reshape(shape)
end

function numlua.fv(rate, nper, pmt, pv, when)
  when = when == nil and 0 or when
  return financial_eval("fv", { rate, nper, pmt, pv, when },
    function(r, n, payment, present, w)
      if r == 0 then return -(present + payment * n) end
      local q = (1 + r) ^ n
      return -(present * q + payment * (1 + r * w) * (q - 1) / r)
    end)
end

function numlua.pv(rate, nper, pmt, fv_value, when)
  fv_value = fv_value == nil and 0 or fv_value
  when = when == nil and 0 or when
  return financial_eval("pv", { rate, nper, pmt, fv_value, when },
    function(r, n, payment, future, w)
      if r == 0 then return -(future + payment * n) end
      local q = (1 + r) ^ n
      return -(future + payment * (1 + r * w) * (q - 1) / r) / q
    end)
end

function numlua.pmt(rate, nper, pv_value, fv_value, when)
  fv_value = fv_value == nil and 0 or fv_value
  when = when == nil and 0 or when
  return financial_eval("pmt", { rate, nper, pv_value, fv_value, when },
    function(r, n, present, future, w)
      if r == 0 then return -(future + present) / n end
      local q = (1 + r) ^ n
      return -(r * (future + present * q)) / ((1 + r * w) * (q - 1))
    end)
end

function numlua.nper(rate, pmt_value, pv_value, fv_value, when)
  fv_value = fv_value == nil and 0 or fv_value
  when = when == nil and 0 or when
  return financial_eval("nper", { rate, pmt_value, pv_value, fv_value, when },
    function(r, payment, present, future, w)
      if r == 0 then return -(future + present) / payment end
      local z = payment * (1 + r * w) / r
      return math.log((z - future) / (z + present)) / math.log(1 + r)
    end)
end

function numlua.npv(rate, values)
  local rates = financial_input(rate, "npv")
  local cash = financial_input(values, "npv"):reshape(-1)
  local rate_values = rates:reshape(-1):totable()
  local payments = cash:totable()
  local result = {}
  for index = 1, #rate_values do
    local r = rate_values[index]
    local total = 0
    for period = 1, #payments do
      total = total + payments[period] / ((1 + r) ^ (period - 1))
    end
    result[index] = total
  end
  return torch.tensor(result, { dtype = "float64" }):reshape(rates:sizes())
end

function numlua.expand_dims(t, axes)
  t = shape_array_like(t, "expand_dims")
  return expand_axes(t, axes, "expand_dims")
end

function numlua.atleast_nd(t, ndim, copy)
  t = shape_array_like(t, "atleast_nd")
  if type(ndim) ~= "number" or ndim ~= ndim or ndim % 1 ~= 0 or ndim < 0 then
    error("numlua.atleast_nd: ndim must be a non-negative integer", 2)
  end
  if copy ~= nil and type(copy) ~= "boolean" then
    error("numlua.atleast_nd: copy must be a boolean or nil", 2)
  end
  if copy then t = t:clone() end
  if t:dim() < ndim then
    local shape = {}
    for _ = 1, ndim - t:dim() do shape[#shape + 1] = 1 end
    for _, size in ipairs(t:sizes()) do shape[#shape + 1] = size end
    t = t:reshape(shape)
  end
  return t
end

numlua.pi = math.pi
numlua.e = math.exp(1)
numlua.euler_gamma = 0.577215664901532860606512090082402431
numlua.inf = math.huge
numlua.nan = 0 / 0

local function fv_scalar(r, n, payment, present, w)
  if r == 0 then return -(present + payment * n) end
  local q = (1 + r) ^ n
  return -(present * q + payment * (1 + r * w) * (q - 1) / r)
end

local function pmt_scalar(r, n, present, future, w)
  if r == 0 then return -(future + present) / n end
  local q = (1 + r) ^ n
  return -(r * (future + present * q)) / ((1 + r * w) * (q - 1))
end

function numlua.ipmt(rate, per, nper, pv_value, fv_value, when)
  fv_value = fv_value == nil and 0 or fv_value
  when = when == nil and 0 or when
  return financial_eval("ipmt",
    { rate, per, nper, pv_value, fv_value, when },
    function(r, period, n, present, future, w)
      if period < 1 or period > n then
        error("numlua.ipmt: per must be in 1..nper", 2)
      end
      local payment = pmt_scalar(r, n, present, future, w)
      local balance = fv_scalar(r, period - 1, payment, present, w)
      local interest = balance * r
      if w ~= 0 then
        interest = interest / (1 + r)
        if period == 1 then interest = 0 end
      end
      return interest
    end)
end

function numlua.ppmt(rate, per, nper, pv_value, fv_value, when)
  fv_value = fv_value == nil and 0 or fv_value
  when = when == nil and 0 or when
  return financial_eval("ppmt",
    { rate, per, nper, pv_value, fv_value, when },
    function(r, period, n, present, future, w)
      if period < 1 or period > n then
        error("numlua.ppmt: per must be in 1..nper", 2)
      end
      local payment = pmt_scalar(r, n, present, future, w)
      local balance = fv_scalar(r, period - 1, payment, present, w)
      local interest = balance * r
      if w ~= 0 then
        interest = interest / (1 + r)
        if period == 1 then interest = 0 end
      end
      return payment - interest
    end)
end

function numlua.irr(values, guess)
  local cash = financial_input(values, "irr"):reshape(-1):totable()
  if #cash < 2 then
    error("numlua.irr expects at least two cash flows", 2)
  end
  local rate = guess == nil and 0.1 or financial_input(guess, "irr"):item()
  local converged = false
  for _ = 1, 200 do
    local value, derivative = 0, 0
    for index = 1, #cash do
      local denominator = (1 + rate) ^ index
      value = value + cash[index] / denominator
      derivative = derivative - index * cash[index] /
        (denominator * (1 + rate))
    end
    if math.abs(value) < 1e-12 then
      converged = true
      break
    end
    if derivative == 0 then break end
    rate = rate - value / derivative
    if rate <= -1 then break end
  end
  if not converged then
    error("numlua.irr failed to converge", 2)
  end
  return torch.tensor(rate, { dtype = "float64" })
end

function numlua.mirr(values, finance_rate, reinvest_rate)
  local cash = financial_input(values, "mirr"):reshape(-1):totable()
  if #cash < 2 then
    error("numlua.mirr expects at least two cash flows", 2)
  end
  return financial_eval("mirr", { finance_rate, reinvest_rate },
    function(finance, reinvest)
      local positive, negative = 0, 0
      local has_positive, has_negative = false, false
      for index = 1, #cash do
        local value = cash[index]
        if value > 0 then
          has_positive = true
          positive = positive + value / (1 + reinvest) ^ (index - 1)
        elseif value < 0 then
          has_negative = true
          negative = negative + value / (1 + finance) ^ (index - 1)
        end
      end
      if not has_positive or not has_negative or negative == 0 then
        return 0 / 0
      end
      return (math.abs(positive) / math.abs(negative)) ^
        (1 / (#cash - 1)) - 1
    end)
end

function numlua.rate(nper, pmt_value, pv_value, fv_value, when, guess)
  fv_value = fv_value == nil and 0 or fv_value
  when = when == nil and 0 or when
  guess = guess == nil and 0.1 or guess
  return financial_eval("rate",
    { nper, pmt_value, pv_value, fv_value, when, guess },
    function(n, payment, present, future, w, initial)
      local r = initial
      for _ = 1, 200 do
        local value = fv_scalar(r, n, payment, present, w) - future
        if math.abs(value) < 1e-10 then return r end
        local delta = 1e-6
        local derived = (fv_scalar(r + delta, n, payment, present, w) -
          fv_scalar(r - delta, n, payment, present, w)) / (2 * delta)
        if derived == 0 then break end
        r = r - value / derived
        if r <= -1 then r = -0.999999 end
      end
      return 0 / 0
    end)
end

local ufunc_round = numlua.round

function numlua.round(t, decimals)
  if decimals == nil then
    local value = shape_array_like(t, "round")
    if value.is_complex and value:is_complex() then
      return numlua.around(value, 0)
    end
    return ufunc_round(t)
  end
  return numlua.around(t, decimals)
end

numlua.conjugate = numlua.conj
function numlua.fabs(value)
  if numlua._complex_math.is_complex(value) then
    error("numlua.fabs: complex inputs are not supported", 2)
  end
  return numlua.abs(value)
end
numlua.true_divide = numlua.divide
numlua.amax = numlua.max
numlua.amin = numlua.min
numlua.product = numlua.prod
numlua.cumproduct = numlua.cumprod
numlua.round_ = numlua.round
numlua.sometrue = numlua.any
numlua.alltrue = numlua.all
numlua.cumulative_sum = numlua.cumsum
numlua.cumulative_prod = numlua.cumprod
numlua.rank = numlua.ndim
numlua.alen = numlua.size

function numlua.permuted(t, axes)
  return numlua.transpose(t, axes)
end

function numlua.kron(a, b)
  a = shape_array_like(a, "kron")
  b = shape_array_like(b, "kron")
  local rank = math.max(a:dim(), b:dim())
  if rank == 0 then return a:mul(b) end
  local ashape, bshape = {}, {}
  local aoffset, boffset = rank - a:dim(), rank - b:dim()
  for axis = 1, rank do
    local asize = axis <= aoffset and 1 or a:size(axis - aoffset)
    local bsize = axis <= boffset and 1 or b:size(axis - boffset)
    ashape[2 * axis - 1] = asize
    ashape[2 * axis] = 1
    bshape[2 * axis - 1] = 1
    bshape[2 * axis] = bsize
  end
  local result_shape = {}
  for axis = 1, rank do
    result_shape[axis] = ashape[2 * axis - 1] * bshape[2 * axis]
  end
  return a:reshape(ashape):mul(b:reshape(bshape)):reshape(result_shape)
end

function numlua.r_(...)
  local arrays = {}
  for index = 1, select("#", ...) do
    arrays[index] = numlua.atleast_1d((select(index, ...)))
  end
  return numlua.concatenate(arrays, 1)
end

function numlua.c_(...)
  return numlua.column_stack({ ... })
end

function numlua.asarray_chkfinite(value, dtype, order)
  local opts = { dtype = dtype, order = order }
  local result = numlua.asarray(value, opts)
  if result:is_floating_point() and
      not result:isfinite():all():item() then
    error("numlua.asarray_chkfinite: array must not contain infs or NaNs", 2)
  end
  return result
end

function numlua.require(value, dtype, requirements)
  if requirements ~= nil then
    if type(requirements) == "string" then requirements = { requirements } end
    if type(requirements) ~= "table" then
      error("numlua.require: requirements must be a string, table, or nil", 2)
    end
    for _, requirement in ipairs(requirements) do
      if requirement == "F" or requirement == "W" then
        error("numlua.require: Fortran/custom-strided layout is not supported",
          2)
      end
      if requirement ~= "C" and requirement ~= "A" and requirement ~= "O" and
          requirement ~= "E" then
        error("numlua.require: unknown requirement '" ..
          tostring(requirement) .. "'", 2)
      end
    end
  end
  local opts = {}
  if dtype ~= nil then opts.dtype = dtype end
  for _, requirement in ipairs(requirements or {}) do
    if requirement == "C" then opts.order = "C" end
  end
  return numlua.asarray(value, opts)
end

function numlua.s_(...)
  local count = select("#", ...)
  if count > 3 then
    error("numlua.s_: expects 0 to 3 arguments", 2)
  end
  return numlua.slice(...)
end

numlua.index_exp = numlua.s_

numlua.asanyarray = numlua.asarray

local fft_api = {}

local function fft_axes(t, axes, name)
  local ndim = t:dim()
  if axes == nil then
    local result = {}
    for index = 1, ndim do result[index] = index end
    return result
  end
  if type(axes) == "number" then axes = { axes } end
  if type(axes) ~= "table" then
    error("numlua.fft." .. name .. ": axes must be a number, table, or nil", 2)
  end
  local result, seen = {}, {}
  for index = 1, #axes do
    local value = axes[index]
    if type(value) ~= "number" or value ~= value or value % 1 ~= 0 or
        value == 0 then
      error("numlua.fft." .. name .. ": axes must be non-zero integers", 2)
    end
    local dim = value > 0 and value or ndim + value + 1
    if dim < 1 or dim > ndim or seen[dim] then
      error("numlua.fft." .. name .. ": axes must be unique and in range", 2)
    end
    seen[dim] = true
    result[#result + 1] = dim
  end
  return result
end

local function fft_shift(t, axes, inverse, name)
  t = shape_array_like(t, name)
  local selected = fft_axes(t, axes, name)
  local result = t
  for _, dim in ipairs(selected) do
    local shift = math.floor(result:size(dim) / 2)
    if inverse then shift = -shift end
    result = numlua.roll(result, shift, dim)
  end
  return result
end

function fft_api.fftshift(t, axes)
  return fft_shift(t, axes, false, "fftshift")
end

function fft_api.ifftshift(t, axes)
  return fft_shift(t, axes, true, "ifftshift")
end

local function frequency_length(n, d, name)
  if type(n) ~= "number" or n ~= n or n % 1 ~= 0 or n < 1 then
    error("numlua.fft." .. name .. ": n must be a positive integer", 2)
  end
  if type(d) ~= "number" or d ~= d or d <= 0 or d == math.huge then
    error("numlua.fft." .. name .. ": d must be positive and finite", 2)
  end
  return n
end

function fft_api.fftfreq(n, d)
  d = d == nil and 1.0 or d
  frequency_length(n, d, "fftfreq")
  local values = {}
  for index = 1, n do
    local k = index - 1
    local value = k < math.floor((n + 1) / 2) and k or k - n
    values[index] = value / (n * d)
  end
  return torch.tensor(values, { dtype = "float64" })
end

function fft_api.rfftfreq(n, d)
  d = d == nil and 1.0 or d
  frequency_length(n, d, "rfftfreq")
  local values = {}
  for k = 0, math.floor(n / 2) do
    values[#values + 1] = k / (n * d)
  end
  return torch.tensor(values, { dtype = "float64" })
end

function fft_api._input(value, name)
  local t = shape_array_like(value, "fft." .. name)
  if t:dim() < 1 then
    error("numlua.fft." .. name .. " expects at least a 1-D tensor", 2)
  end
  local complex = t.is_complex and t:is_complex()
  if not t:is_floating_point() and not complex then
    t = t:to("float64")
  end
  return t
end

function fft_api._as_complex(result)
  if result.is_complex and result:is_complex() then return result end
  local dim = result:dim()
  if dim >= 1 and result:size(dim) == 2 and
      (result:dtype() == "float32" or result:dtype() == "float64") then
    return torch.complex(result:select(dim, 1), result:select(dim, 2))
  end
  return result
end

function fft_api._check_n(n, name)
  if n ~= nil and (type(n) ~= "number" or n ~= n or n % 1 ~= 0 or
      n < 1) then
    error("numlua.fft." .. name .. ": n must be a positive integer or nil", 2)
  end
end

function fft_api._check_norm(norm, name)
  if norm ~= nil and norm ~= "backward" and norm ~= "ortho" and
      norm ~= "forward" then
    error("numlua.fft." .. name ..
      ": norm must be 'backward', 'ortho', 'forward', or nil", 2)
  end
end

function fft_api._single_axis(t, axis, name)
  if axis == nil then return t:dim() end
  if type(axis) ~= "number" or axis ~= axis or axis % 1 ~= 0 or axis == 0 then
    error("numlua.fft." .. name .. ": axis must be a non-zero integer or nil",
      2)
  end
  local dim = axis > 0 and axis or t:dim() + axis + 1
  if dim < 1 or dim > t:dim() then
    error(string.format(
      "numlua.fft.%s: axis %d is out of range for a %d-D tensor", name,
      axis, t:dim()), 2)
  end
  return dim
end

function fft_api._nd_axes(t, axes, name, count)
  local ndim = t:dim()
  if axes == nil then
    if count ~= nil and ndim < count then
      error(string.format(
        "numlua.fft.%s expects at least %d dimensions", name, count), 2)
    end
    local result = {}
    local start = count and (ndim - count + 1) or 1
    for index = start, ndim do result[#result + 1] = index end
    return result
  end
  if type(axes) ~= "table" then
    error("numlua.fft." .. name .. ": axes must be a table or nil", 2)
  end
  local result = fft_axes(t, axes, name)
  if count ~= nil and #result ~= count then
    error(string.format(
      "numlua.fft.%s expects %d axes, got %d", name, count, #result), 2)
  end
  return result
end

function fft_api._check_s(s, name, axes)
  if s == nil then return end
  if type(s) ~= "table" or #s ~= #axes then
    error("numlua.fft." .. name ..
      ": s must be a table with one size per axis", 2)
  end
  for index = 1, #s do
    local value = s[index]
    if type(value) ~= "number" or value ~= value or value % 1 ~= 0 or
        value < 1 then
      error("numlua.fft." .. name .. ": s entries must be positive integers",
        2)
    end
  end
end

function fft_api.fft(a, n, axis, norm)
  local t = fft_api._input(a, "fft")
  local dim = fft_api._single_axis(t, axis, "fft")
  fft_api._check_n(n, "fft")
  fft_api._check_norm(norm, "fft")
  return fft_api._as_complex(torch.fft.fft(t, n, dim, norm))
end

function fft_api.ifft(a, n, axis, norm)
  local t = fft_api._input(a, "ifft")
  local dim = fft_api._single_axis(t, axis, "ifft")
  fft_api._check_n(n, "ifft")
  fft_api._check_norm(norm, "ifft")
  if not (t.is_complex and t:is_complex()) then
    error("numlua.fft.ifft expects a complex tensor", 2)
  end
  return fft_api._as_complex(torch.fft.ifft(t, n, dim, norm))
end

function fft_api.rfft(a, n, axis, norm)
  local t = fft_api._input(a, "rfft")
  local dim = fft_api._single_axis(t, axis, "rfft")
  fft_api._check_n(n, "rfft")
  fft_api._check_norm(norm, "rfft")
  if t.is_complex and t:is_complex() then
    error("numlua.fft.rfft expects a real tensor", 2)
  end
  return fft_api._as_complex(torch.fft.rfft(t, n, dim, norm))
end

function fft_api.irfft(a, n, axis, norm)
  local t = fft_api._input(a, "irfft")
  local dim = fft_api._single_axis(t, axis, "irfft")
  fft_api._check_n(n, "irfft")
  fft_api._check_norm(norm, "irfft")
  if not (t.is_complex and t:is_complex()) then
    error("numlua.fft.irfft expects a complex tensor", 2)
  end
  return torch.fft.irfft(t, n, dim, norm)
end

function fft_api.fft2(a, s, axes, norm)
  local t = fft_api._input(a, "fft2")
  local selected = fft_api._nd_axes(t, axes, "fft2", 2)
  fft_api._check_s(s, "fft2", selected)
  fft_api._check_norm(norm, "fft2")
  return fft_api._as_complex(torch.fft.fft2(t, s, selected, norm))
end

function fft_api.ifft2(a, s, axes, norm)
  local t = fft_api._input(a, "ifft2")
  local selected = fft_api._nd_axes(t, axes, "ifft2", 2)
  fft_api._check_s(s, "ifft2", selected)
  fft_api._check_norm(norm, "ifft2")
  if not (t.is_complex and t:is_complex()) then
    error("numlua.fft.ifft2 expects a complex tensor", 2)
  end
  return fft_api._as_complex(torch.fft.ifft2(t, s, selected, norm))
end

function fft_api.rfft2(a, s, axes, norm)
  local t = fft_api._input(a, "rfft2")
  local selected = fft_api._nd_axes(t, axes, "rfft2", 2)
  fft_api._check_s(s, "rfft2", selected)
  fft_api._check_norm(norm, "rfft2")
  if t.is_complex and t:is_complex() then
    error("numlua.fft.rfft2 expects a real tensor", 2)
  end
  return fft_api._as_complex(torch.fft.rfft2(t, s, selected, norm))
end

function fft_api.irfft2(a, s, axes, norm)
  local t = fft_api._input(a, "irfft2")
  local selected = fft_api._nd_axes(t, axes, "irfft2", 2)
  fft_api._check_s(s, "irfft2", selected)
  fft_api._check_norm(norm, "irfft2")
  if not (t.is_complex and t:is_complex()) then
    error("numlua.fft.irfft2 expects a complex tensor", 2)
  end
  return torch.fft.irfft2(t, s, selected, norm)
end

function fft_api.fftn(a, s, axes, norm)
  local t = fft_api._input(a, "fftn")
  local selected = fft_api._nd_axes(t, axes, "fftn")
  fft_api._check_s(s, "fftn", selected)
  fft_api._check_norm(norm, "fftn")
  return fft_api._as_complex(torch.fft.fftn(t, s, selected, norm))
end

function fft_api.ifftn(a, s, axes, norm)
  local t = fft_api._input(a, "ifftn")
  local selected = fft_api._nd_axes(t, axes, "ifftn")
  fft_api._check_s(s, "ifftn", selected)
  fft_api._check_norm(norm, "ifftn")
  if not (t.is_complex and t:is_complex()) then
    error("numlua.fft.ifftn expects a complex tensor", 2)
  end
  return fft_api._as_complex(torch.fft.ifftn(t, s, selected, norm))
end

function fft_api.rfftn(a, s, axes, norm)
  local t = fft_api._input(a, "rfftn")
  local selected = fft_api._nd_axes(t, axes, "rfftn")
  fft_api._check_s(s, "rfftn", selected)
  fft_api._check_norm(norm, "rfftn")
  if t.is_complex and t:is_complex() then
    error("numlua.fft.rfftn expects a real tensor", 2)
  end
  return fft_api._as_complex(torch.fft.rfftn(t, s, selected, norm))
end

function fft_api.irfftn(a, s, axes, norm)
  local t = fft_api._input(a, "irfftn")
  local selected = fft_api._nd_axes(t, axes, "irfftn")
  fft_api._check_s(s, "irfftn", selected)
  fft_api._check_norm(norm, "irfftn")
  if not (t.is_complex and t:is_complex()) then
    error("numlua.fft.irfftn expects a complex tensor", 2)
  end
  return torch.fft.irfftn(t, s, selected, norm)
end

function fft_api.hfft(a, n, axis, norm)
  local t = fft_api._input(a, "hfft")
  local dim = fft_api._single_axis(t, axis, "hfft")
  fft_api._check_n(n, "hfft")
  fft_api._check_norm(norm, "hfft")
  if not (t.is_complex and t:is_complex()) then
    error("numlua.fft.hfft expects a complex tensor", 2)
  end
  return torch.fft.hfft(t, n, dim, norm)
end

function fft_api.ihfft(a, n, axis, norm)
  local t = fft_api._input(a, "ihfft")
  local dim = fft_api._single_axis(t, axis, "ihfft")
  fft_api._check_n(n, "ihfft")
  fft_api._check_norm(norm, "ihfft")
  if t.is_complex and t:is_complex() then
    error("numlua.fft.ihfft expects a real tensor", 2)
  end
  return fft_api._as_complex(torch.fft.ihfft(t, n, dim, norm))
end

function numlua.as_strided(t, sizes, strides, storage_offset)
  local name = "numlua.lib.stride_tricks.as_strided"
  t = shape_array_like(t, "as_strided")
  if type(sizes) ~= "table" then
    error(name .. ": sizes must be a table", 2)
  end
  if type(strides) ~= "table" then
    error(name .. ": strides must be a table", 2)
  end
  if #sizes ~= #strides then
    error(name .. ": sizes and strides must have the same length", 2)
  end
  for index = 1, #sizes do
    local size, stride = sizes[index], strides[index]
    if type(size) ~= "number" or size ~= size or size < 0 or
        size % 1 ~= 0 then
      error(name .. ": sizes must be non-negative integers", 2)
    end
    if type(stride) ~= "number" or stride ~= stride or stride % 1 ~= 0 then
      error(name .. ": strides must be integers", 2)
    end
  end
  if storage_offset ~= nil and (type(storage_offset) ~= "number" or
      storage_offset ~= storage_offset or storage_offset % 1 ~= 0) then
    error(name .. ": storage_offset must be an integer or nil", 2)
  end
  return t:as_strided(sizes, strides, storage_offset)
end

local cheb_api = {}

local function cheb_values(value, name)
  local prefix = "numlua.polynomial.chebyshev." .. name
  if torch.is_tensor(value) then
    if value:dim() ~= 1 then
      error(prefix .. ": coefficients must be 1-D", 2)
    end
    if value:numel() == 0 then
      error(prefix .. ": coefficients must not be empty", 2)
    end
    return value:to("float64"):totable()
  end
  if type(value) ~= "table" then
    error(prefix .. ": coefficients must be a 1-D tensor or table", 2)
  end
  local ok, converted = pcall(torch.tensor, value, { dtype = "float64" })
  if not ok then
    error(prefix .. ": coefficients are not numeric", 2)
  end
  if converted:dim() ~= 1 then
    error(prefix .. ": coefficients must be 1-D", 2)
  end
  if converted:numel() == 0 then
    error(prefix .. ": coefficients must not be empty", 2)
  end
  return converted:totable()
end

local function cheb_point(value, name)
  if torch.is_tensor(value) then
    if value.is_complex and value:is_complex() then return value end
    return numlua.astype(value, "float64")
  end
  if type(value) == "number" then
    return torch.tensor(value, { dtype = "float64" })
  end
  if type(value) == "table" then
    local ok, converted = pcall(torch.tensor, value, { dtype = "float64" })
    if ok then return converted end
  end
  return numlua.astype(shape_array_like(value, name), "float64")
end

local function cheb_coefficient_array(value, name)
  local prefix = "numlua.polynomial.chebyshev." .. name
  local converted
  if torch.is_tensor(value) then
    converted = value
  elseif type(value) == "table" then
    local ok, result = pcall(torch.tensor, value, { dtype = "float64" })
    if not ok then
      error(prefix .. ": coefficients are not numeric", 2)
    end
    converted = result
  elseif type(value) == "number" then
    converted = torch.tensor(value, { dtype = "float64" })
  else
    error(prefix .. ": coefficients must be a tensor, table, or number", 2)
  end
  if converted:dim() == 0 then converted = converted:reshape({ 1 }) end
  if converted:numel() == 0 then
    error(prefix .. ": coefficients must not be empty", 2)
  end
  for axis = 1, converted:dim() do
    if converted:size(axis) == 0 then
      error(prefix .. ": coefficients must not be empty", 2)
    end
  end
  if converted.is_complex and converted:is_complex() then return converted end
  return converted:to("float64")
end

function cheb_api.chebval(x, coefficients, tensor)
  local c = cheb_coefficient_array(coefficients, "chebval")
  if tensor ~= nil and type(tensor) ~= "boolean" then
    error("numlua.polynomial.chebyshev.chebval: tensor must be a boolean " ..
      "or nil", 2)
  end
  if tensor == nil then tensor = true end
  local point = cheb_point(x, "chebval")
  local c_complex = c.is_complex and c:is_complex()
  local x_complex = point.is_complex and point:is_complex()
  local dtype = (c_complex or x_complex) and "complex128" or "float64"
  c = c:to(dtype)
  point = point:to(dtype)
  local two_x = point:mul(2)
  if c:dim() == 1 then
    local b1 = torch.zeros_like(point)
    local b2 = torch.zeros_like(point)
    for index = c:size(1), 1, -1 do
      local value = two_x:mul(b1):sub(b2):add(c:select(1, index))
      b2, b1 = b1, value
    end
    return b1:sub(point:mul(b2))
  end
  local work = c
  if tensor and point:dim() > 0 then
    local shape = {}
    for axis = 1, c:dim() do shape[axis] = c:size(axis) end
    for axis = 1, point:dim() do shape[#shape + 1] = 1 end
    work = c:reshape(shape)
  end
  local base = work:select(1, 1)
  local b1 = torch.zeros_like(base)
  local b2 = torch.zeros_like(base)
  for index = work:size(1), 1, -1 do
    local coefficient = work:select(1, index)
    local value = two_x:mul(b1):sub(b2):add(coefficient)
    b2, b1 = b1, value
  end
  return b1:sub(point:mul(b2))
end

local function cheb_eval_scalar(coefficients, x)
  local b1, b2 = 0, 0
  for index = #coefficients, 1, -1 do
    local value = 2 * x * b1 - b2 + coefficients[index]
    b2, b1 = b1, value
  end
  return b1 - x * b2
end

local function cheb_integrate_once(coefficients)
  local result = {}
  for index = 1, #coefficients + 1 do result[index] = 0 end
  for index = 1, #coefficients do
    local degree = index - 1
    local value = coefficients[index]
    if degree == 0 then
      result[2] = result[2] + value
    elseif degree == 1 then
      result[3] = result[3] + value / 4
      result[1] = result[1] + value / 4
    else
      result[degree + 2] = result[degree + 2] +
        value / (2 * (degree + 1))
      result[degree] = result[degree] -
        value / (2 * (degree - 1))
    end
  end
  return result
end

function cheb_api.chebint(coefficients, m, k, lbnd, scl)
  if numlua._poly_util.is_complex(coefficients) then
    local prefix = "numlua.polynomial.chebyshev.chebint"
    local c = numlua._poly_util.pairs(coefficients, prefix)
    m = m == nil and 1 or m
    if type(m) ~= "number" or m ~= m or m % 1 ~= 0 or m < 0 then
      error(prefix .. ": m must be a non-negative integer", 2)
    end
    local constants = {}
    if type(k) == "table" then
      for index = 1, m do constants[index] = k[index] or 0 end
    elseif k ~= nil then
      if type(k) ~= "number" then
        error(prefix .. ": k must be a number, table, or nil", 2)
      end
      for index = 1, m do constants[index] = k end
    else
      for index = 1, m do constants[index] = 0 end
    end
    for index = 1, m do
      if type(constants[index]) ~= "number" then
        error(prefix .. ": k entries must be numbers", 2)
      end
    end
    lbnd = lbnd == nil and 0 or lbnd
    if type(lbnd) ~= "number" then
      error(prefix .. ": lbnd must be a number", 2)
    end
    scl = scl == nil and 1 or scl
    if type(scl) ~= "number" then
      error(prefix .. ": scl must be a number", 2)
    end
    for step = 1, m do
      local result = {}
      for index = 1, #c + 1 do result[index] = { 0, 0 } end
      for index = 1, #c do
        local degree = index - 1
        local value = c[index]
        if degree == 0 then
          numlua._poly_util.add_scaled(result, 2, value, 1)
        elseif degree == 1 then
          numlua._poly_util.add_scaled(result, 3, value, 0.25)
          numlua._poly_util.add_scaled(result, 1, value, 0.25)
        else
          numlua._poly_util.add_scaled(result, degree + 2, value,
            1 / (2 * (degree + 1)))
          numlua._poly_util.add_scaled(result, degree, value,
            -1 / (2 * (degree - 1)))
        end
      end
      c = result
      numlua._poly_util.scale_all(c, scl)
      local current = numlua._poly_util.eval_at(cheb_api.chebval, lbnd, c)
      c[1][1] = c[1][1] + constants[step] - current[1]
      c[1][2] = c[1][2] - current[2]
    end
    return numlua._poly_util.tensor(c, true)
  end
  local c = cheb_values(coefficients, "chebint")
  m = m == nil and 1 or m
  if type(m) ~= "number" or m ~= m or m % 1 ~= 0 or m < 0 then
    error("numlua.polynomial.chebyshev.chebint: m must be a non-negative " ..
      "integer", 2)
  end
  local constants = {}
  if type(k) == "table" then
    for index = 1, m do constants[index] = k[index] or 0 end
  elseif k ~= nil then
    if type(k) ~= "number" then
      error("numlua.polynomial.chebyshev.chebint: k must be a number, " ..
        "table, or nil", 2)
    end
    for index = 1, m do constants[index] = k end
  else
    for index = 1, m do constants[index] = 0 end
  end
  lbnd = lbnd == nil and 0 or lbnd
  if type(lbnd) ~= "number" then
    error("numlua.polynomial.chebyshev.chebint: lbnd must be a number", 2)
  end
  scl = scl == nil and 1 or scl
  if type(scl) ~= "number" then
    error("numlua.polynomial.chebyshev.chebint: scl must be a number", 2)
  end
  for step = 1, m do
    c = cheb_integrate_once(c)
    for index = 1, #c do c[index] = c[index] * scl end
    local target = constants[step]
    local current = cheb_eval_scalar(c, lbnd)
    c[1] = c[1] + (target - current)
  end
  return torch.tensor(c, { dtype = "float64" })
end

local function cheb_trim_values(coefficients, tolerance)
  tolerance = tolerance or 0
  local last = #coefficients
  while last > 1 and math.abs(coefficients[last]) <= tolerance do
    last = last - 1
  end
  local result = {}
  for index = 1, last do result[index] = coefficients[index] end
  return result
end

function cheb_api.chebtrim(coefficients, tol)
  if numlua._poly_util.is_complex(coefficients) then
    return numlua._poly_util.trim(coefficients, "numlua.polynomial.chebyshev.chebtrim", tol)
  end
  local c = cheb_values(coefficients, "chebtrim")
  tol = tol == nil and 0 or tol
  if type(tol) ~= "number" or tol < 0 then
    error("numlua.polynomial.chebyshev.chebtrim: tol must be non-negative", 2)
  end
  return torch.tensor(cheb_trim_values(c, tol), { dtype = "float64" })
end

local function cheb_mul_lists(a, b)
  local result = {}
  for index = 1, #a + #b - 1 do result[index] = 0 end
  for i = 1, #a do
    for j = 1, #b do
      local term = a[i] * b[j] / 2
      result[i + j - 1] = result[i + j - 1] + term
      local distance = math.abs(i - j) + 1
      result[distance] = result[distance] + term
    end
  end
  return result
end

function cheb_api.chebdiv(left, right)
  if numlua._poly_util.is_complex(left) or numlua._poly_util.is_complex(right) then
    local prefix = "numlua.polynomial.chebyshev.chebdiv"
    local a = numlua._poly_util.trim_back(
      numlua._poly_util.pairs(left, prefix), 1e-14)
    local b = numlua._poly_util.trim_back(
      numlua._poly_util.pairs(right, prefix), 1e-14)
    local max_abs = 0
    for index = 1, #b do
      max_abs = math.max(max_abs,
        math.sqrt(b[index][1] ^ 2 + b[index][2] ^ 2))
    end
    if max_abs == 0 then error(prefix .. ": division by zero", 2) end
    if #b == 1 then
      local quotient = {}
      for index = 1, #a do
        quotient[index] = numlua._poly_util.divide_pair(a[index], b[1])
      end
      return numlua._poly_util.tensor(quotient, true),
        numlua._poly_util.tensor({ { 0, 0 } }, true)
    end
    local function mul_lists(x, y)
      local out = {}
      for index = 1, #x + #y - 1 do out[index] = { 0, 0 } end
      for i = 1, #x do
        for j = 1, #y do
          local term = numlua._poly_util.multiply_pair(x[i], y[j])
          numlua._poly_util.add_scaled(out, i + j - 1, term, 0.5)
          numlua._poly_util.add_scaled(out, math.abs(i - j) + 1, term, 0.5)
        end
      end
      return out
    end
    local numerator = {}
    for index = 1, #a do numerator[index] = { a[index][1], a[index][2] } end
    local quotient = {}
    for index = 1, math.max(1, #a - #b + 1) do quotient[index] = { 0, 0 } end
    while #numerator >= #b do
      numerator = numlua._poly_util.trim_back(numerator, 1e-12)
      if #numerator < #b then break end
      local m, n = #numerator - 1, #b - 1
      local qdeg = m - n
      local factor = numlua._poly_util.divide_pair(numerator[#numerator], b[#b])
      local scalar = qdeg == 0 and 1 or 2
      factor = { factor[1] * scalar, factor[2] * scalar }
      local qslot = quotient[qdeg + 1]
      qslot[1], qslot[2] = qslot[1] + factor[1], qslot[2] + factor[2]
      local term = {}
      for index = 1, qdeg + 1 do term[index] = { 0, 0 } end
      term[qdeg + 1] = factor
      local product = mul_lists(term, b)
      for index = 1, #product do
        if numerator[index] == nil then numerator[index] = { 0, 0 } end
        numerator[index][1] = numerator[index][1] - product[index][1]
        numerator[index][2] = numerator[index][2] - product[index][2]
      end
      numerator = numlua._poly_util.trim_back(numerator, 1e-12)
    end
    local remainder = numlua._poly_util.trim_back(numerator, 1e-12)
    quotient = numlua._poly_util.trim_back(quotient, 1e-12)
    return numlua._poly_util.tensor(quotient, true),
      numlua._poly_util.tensor(remainder, true)
  end
  local a = cheb_trim_values(cheb_values(left, "chebdiv"), 1e-14)
  local b = cheb_trim_values(cheb_values(right, "chebdiv"), 1e-14)
  local max_abs = 0
  for index = 1, #b do
    max_abs = math.max(max_abs, math.abs(b[index]))
  end
  if max_abs == 0 then
    error("numlua.polynomial.chebyshev.chebdiv: division by zero", 2)
  end
  if #b == 1 then
    local quotient = {}
    for index = 1, #a do quotient[index] = a[index] / b[1] end
    return torch.tensor(quotient, { dtype = "float64" }),
      torch.tensor({ 0 }, { dtype = "float64" })
  end
  local numerator = a
  local quotient = {}
  for index = 1, math.max(1, #a - #b + 1) do quotient[index] = 0 end
  while #numerator >= #b do
    numerator = cheb_trim_values(numerator, 1e-12)
    if #numerator < #b then break end
    local m, n = #numerator - 1, #b - 1
    local qdeg = m - n
    local factor = (qdeg == 0 and 1 or 2) *
      numerator[#numerator] / b[#b]
    quotient[qdeg + 1] = quotient[qdeg + 1] + factor
    local term = {}
    for index = 1, qdeg + 1 do term[index] = 0 end
    term[qdeg + 1] = factor
    local product = cheb_mul_lists(term, b)
    for index = 1, #product do
      numerator[index] = (numerator[index] or 0) - product[index]
    end
    numerator = cheb_trim_values(numerator, 1e-12)
  end
  local remainder = cheb_trim_values(numerator, 1e-12)
  quotient = cheb_trim_values(quotient, 1e-12)
  return torch.tensor(quotient, { dtype = "float64" }),
    torch.tensor(remainder, { dtype = "float64" })
end

function cheb_api.chebpow(coefficients, power, maxpower)
  if numlua._poly_util.is_complex(coefficients) then
    local prefix = "numlua.polynomial.chebyshev.chebpow"
    local c = numlua._poly_util.pairs(coefficients, prefix)
    if type(power) ~= "number" or power ~= power or power % 1 ~= 0 or
        power < 0 then
      error(prefix .. ": power must be a non-negative integer", 2)
    end
    if maxpower == nil then maxpower = 16 end
    if type(maxpower) ~= "number" or maxpower ~= maxpower or
        maxpower % 1 ~= 0 or maxpower < 0 then
      error(prefix .. ": maxpower must be a non-negative integer or nil", 2)
    end
    if power > maxpower then error(prefix .. ": power is too large", 2) end
    local result = numlua._poly_util.tensor({ { 1, 0 } }, true)
    local base = numlua._poly_util.tensor(c, true)
    for _ = 1, power do result = cheb_api.chebmul(result, base) end
    return result
  end
  local c = cheb_values(coefficients, "chebpow")
  if type(power) ~= "number" or power ~= power or power % 1 ~= 0 or
      power < 0 then
    error("numlua.polynomial.chebyshev.chebpow: power must be a " ..
      "non-negative integer", 2)
  end
  if maxpower == nil then maxpower = 16 end
  if type(maxpower) ~= "number" or maxpower ~= maxpower or
      maxpower % 1 ~= 0 or maxpower < 0 then
    error("numlua.polynomial.chebyshev.chebpow: maxpower must be a " ..
      "non-negative integer or nil", 2)
  end
  if power > maxpower then
    error("numlua.polynomial.chebyshev.chebpow: power is too large", 2)
  end
  local result = { 1 }
  for _ = 1, power do result = cheb_mul_lists(result, c) end
  return torch.tensor(result, { dtype = "float64" })
end

function cheb_api.chebvander(x, degree)
  if type(degree) ~= "number" or degree ~= degree or degree % 1 ~= 0 or
      degree < 0 then
    error("numlua.polynomial.chebyshev.chebvander: deg must be a " ..
      "non-negative integer", 2)
  end
  local point = cheb_point(x, "chebvander")
  local scalar = point:dim() == 0
  if scalar then point = point:reshape({ 1 }) end
  local columns = { torch.ones_like(point) }
  if degree >= 1 then columns[2] = point:clone() end
  for index = 2, degree do
    columns[index + 1] = point:mul(columns[index]):mul(2):sub(columns[index - 1])
  end
  local matrix = numlua.stack(columns, point:dim() + 1)
  if scalar then return matrix:reshape({ degree + 1 }) end
  return matrix
end

function cheb_api.chebadd(left, right)
  local complex_result = numlua._poly_util.binary(left, right, "numlua.polynomial.chebyshev.chebadd", false)
  if complex_result ~= nil then return complex_result end
  local a = cheb_values(left, "chebadd")
  local b = cheb_values(right, "chebadd")
  local count = math.max(#a, #b)
  local result = {}
  for index = 1, count do
    result[index] = (a[index] or 0) + (b[index] or 0)
  end
  return torch.tensor(result, { dtype = "float64" })
end

function cheb_api.chebsub(left, right)
  local complex_result = numlua._poly_util.binary(left, right, "numlua.polynomial.chebyshev.chebsub", true)
  if complex_result ~= nil then return complex_result end
  local a = cheb_values(left, "chebsub")
  local b = cheb_values(right, "chebsub")
  local count = math.max(#a, #b)
  local result = {}
  for index = 1, count do
    result[index] = (a[index] or 0) - (b[index] or 0)
  end
  return torch.tensor(result, { dtype = "float64" })
end

function cheb_api.chebmul(left, right)
  if numlua._poly_util.is_complex(left) or numlua._poly_util.is_complex(right) then
    local prefix = "numlua.polynomial.chebyshev.chebmul"
    local a = numlua._poly_util.pairs(left, prefix)
    local b = numlua._poly_util.pairs(right, prefix)
    local result = {}
    for index = 1, #a + #b - 1 do result[index] = { 0, 0 } end
    for i = 1, #a do
      for j = 1, #b do
        local term = numlua._poly_util.multiply_pair(a[i], b[j])
        numlua._poly_util.add_scaled(result, i + j - 1, term, 0.5)
        numlua._poly_util.add_scaled(result, math.abs(i - j) + 1, term, 0.5)
      end
    end
    return numlua._poly_util.tensor(result, true)
  end
  local a = cheb_values(left, "chebmul")
  local b = cheb_values(right, "chebmul")
  local result = {}
  for index = 1, #a + #b - 1 do result[index] = 0 end
  for i = 1, #a do
    for j = 1, #b do
      local term = a[i] * b[j] / 2
      result[i + j - 1] = result[i + j - 1] + term
      local distance = math.abs(i - j) + 1
      result[distance] = result[distance] + term
    end
  end
  return torch.tensor(result, { dtype = "float64" })
end

local function cheb_derivative(c)
  if #c <= 1 then return { 0 } end
  local result = {}
  for index = 1, #c - 1 do result[index] = 0 end
  for index = 2, #c do
    local degree = index - 1
    local value = c[index]
    if degree == 1 then
      result[1] = result[1] + value
    elseif degree % 2 == 1 then
      result[1] = result[1] + degree * value
      for target = 2, degree - 1, 2 do
        result[target + 1] = result[target + 1] + 2 * degree * value
      end
    else
      for target = 1, degree - 1, 2 do
        result[target + 1] = result[target + 1] + 2 * degree * value
      end
    end
  end
  return result
end

function cheb_api.chebder(coefficients, m, scl)
  if numlua._poly_util.is_complex(coefficients) then
    local prefix = "numlua.polynomial.chebyshev.chebder"
    local c = numlua._poly_util.pairs(coefficients, prefix)
    m = m == nil and 1 or m
    if type(m) ~= "number" or m ~= m or m % 1 ~= 0 or m < 0 then
      error(prefix .. ": m must be a non-negative integer", 2)
    end
    scl = scl == nil and 1 or scl
    if type(scl) ~= "number" then
      error(prefix .. ": scl must be a number", 2)
    end
    local function derivative(values)
      if #values <= 1 then return { { 0, 0 } } end
      local result = {}
      for index = 1, #values - 1 do result[index] = { 0, 0 } end
      for index = 2, #values do
        local degree = index - 1
        local value = values[index]
        if degree == 1 then
          numlua._poly_util.add_scaled(result, 1, value, 1)
        elseif degree % 2 == 1 then
          numlua._poly_util.add_scaled(result, 1, value, degree)
          for target = 2, degree - 1, 2 do
            numlua._poly_util.add_scaled(result, target + 1, value,
              2 * degree)
          end
        else
          for target = 1, degree - 1, 2 do
            numlua._poly_util.add_scaled(result, target + 1, value,
              2 * degree)
          end
        end
      end
      return result
    end
    for _ = 1, m do c = derivative(c) end
    numlua._poly_util.scale_all(c, scl)
    return numlua._poly_util.tensor(c, true)
  end
  local c = cheb_values(coefficients, "chebder")
  m = m == nil and 1 or m
  if type(m) ~= "number" or m ~= m or m % 1 ~= 0 or m < 0 then
    error("numlua.polynomial.chebyshev.chebder: m must be a non-negative " ..
      "integer", 2)
  end
  scl = scl == nil and 1 or scl
  if type(scl) ~= "number" then
    error("numlua.polynomial.chebyshev.chebder: scl must be a number", 2)
  end
  for _ = 1, m do c = cheb_derivative(c) end
  for index = 1, #c do c[index] = c[index] * scl end
  return torch.tensor(c, { dtype = "float64" })
end

local function cheb_coefficient_tensor(value, name, dims)
  local prefix = "numlua.polynomial.chebyshev." .. name
  local converted
  if torch.is_tensor(value) then
    converted = value
  elseif type(value) == "table" then
    local ok, result = pcall(torch.tensor, value, { dtype = "float64" })
    if not ok then
      error(prefix .. ": coefficients are not numeric", 2)
    end
    converted = result
  elseif type(value) == "number" then
    converted = torch.tensor(value, { dtype = "float64" })
  else
    error(prefix .. ": coefficients must be a tensor, table, or number", 2)
  end
  if converted:dim() > dims then
    error(prefix .. ": coefficients must have at most " .. dims ..
      " dimensions", 2)
  end
  if converted:numel() == 0 then
    error(prefix .. ": coefficients must not be empty", 2)
  end
  for axis = 1, converted:dim() do
    if converted:size(axis) == 0 then
      error(prefix .. ": coefficients must not be empty", 2)
    end
  end
  if converted:dim() < dims then
    local shape = {}
    for axis = 1, converted:dim() do shape[axis] = converted:size(axis) end
    for axis = converted:dim() + 1, dims do shape[axis] = 1 end
    converted = converted:reshape(shape)
  end
  return converted:to("float64")
end

local function cheb_prepare_points(left, right, name)
  left = cheb_point(left, name)
  right = cheb_point(right, name)
  left, right = numlua.broadcast_arrays(left, right)
  return left, right
end

function cheb_api.chebval2d(x, y, coefficients)
  local c = cheb_coefficient_tensor(coefficients, "chebval2d", 2)
  local xb, yb = cheb_prepare_points(x, y, "chebval2d")
  local scalar = xb:dim() == 0
  local flat_x = scalar and xb:reshape({ 1 }) or xb:reshape({ xb:numel() })
  local flat_y = scalar and yb:reshape({ 1 }) or yb:reshape({ yb:numel() })
  local vx = cheb_api.chebvander(flat_x, c:size(1) - 1)
  local vy = cheb_api.chebvander(flat_y, c:size(2) - 1)
  local result = torch.zeros_like(vx:select(2, 1))
  for i = 1, c:size(1) do
    local column_x = vx:select(2, i)
    for j = 1, c:size(2) do
      local coefficient = c:get(i, j)
      if coefficient ~= 0 then
        result = result:add(column_x:mul(vy:select(2, j)):mul(coefficient))
      end
    end
  end
  if scalar then return result:select(1, 1) end
  return result:reshape(xb:sizes())
end

function cheb_api.chebval3d(x, y, z, coefficients)
  local c = cheb_coefficient_tensor(coefficients, "chebval3d", 3)
  local xb = cheb_point(x, "chebval3d")
  local yb = cheb_point(y, "chebval3d")
  local zb = cheb_point(z, "chebval3d")
  xb, yb = numlua.broadcast_arrays(xb, yb)
  xb, zb = numlua.broadcast_arrays(xb, zb)
  local scalar = xb:dim() == 0
  local flat_x = scalar and xb:reshape({ 1 }) or xb:reshape({ xb:numel() })
  local flat_y = scalar and yb:reshape({ 1 }) or yb:reshape({ yb:numel() })
  local flat_z = scalar and zb:reshape({ 1 }) or zb:reshape({ zb:numel() })
  local vx = cheb_api.chebvander(flat_x, c:size(1) - 1)
  local vy = cheb_api.chebvander(flat_y, c:size(2) - 1)
  local vz = cheb_api.chebvander(flat_z, c:size(3) - 1)
  local result = torch.zeros_like(vx:select(2, 1))
  for i = 1, c:size(1) do
    local column_x = vx:select(2, i)
    for j = 1, c:size(2) do
      local partial = column_x:mul(vy:select(2, j))
      for k = 1, c:size(3) do
        local coefficient = c:get(i, j, k)
        if coefficient ~= 0 then
          result = result:add(partial:mul(vz:select(2, k)):mul(coefficient))
        end
      end
    end
  end
  if scalar then return result:select(1, 1) end
  return result:reshape(xb:sizes())
end

local function cheb_grid_axis(value, name)
  local axis = cheb_point(value, name)
  if axis:dim() == 0 then axis = axis:reshape({ 1 }) end
  if axis:dim() ~= 1 then
    error("numlua.polynomial.chebyshev." .. name ..
      ": grid axes must be 1-D", 2)
  end
  return axis
end

function cheb_api.chebgrid2d(x, y, coefficients)
  local c = cheb_coefficient_tensor(coefficients, "chebgrid2d", 2)
  local ax = cheb_grid_axis(x, "chebgrid2d")
  local ay = cheb_grid_axis(y, "chebgrid2d")
  local vx = cheb_api.chebvander(ax, c:size(1) - 1)
  local vy = cheb_api.chebvander(ay, c:size(2) - 1)
  local result = torch.zeros({ ax:size(1), ay:size(1) },
    { dtype = "float64" })
  for i = 1, c:size(1) do
    local column_x = vx:select(2, i):reshape({ ax:size(1), 1 })
    for j = 1, c:size(2) do
      local coefficient = c:get(i, j)
      if coefficient ~= 0 then
        local column_y = vy:select(2, j):reshape({ 1, ay:size(1) })
        result = result:add(column_x:mul(column_y):mul(coefficient))
      end
    end
  end
  return result
end

function cheb_api.chebgrid3d(x, y, z, coefficients)
  local c = cheb_coefficient_tensor(coefficients, "chebgrid3d", 3)
  local ax = cheb_grid_axis(x, "chebgrid3d")
  local ay = cheb_grid_axis(y, "chebgrid3d")
  local az = cheb_grid_axis(z, "chebgrid3d")
  local vx = cheb_api.chebvander(ax, c:size(1) - 1)
  local vy = cheb_api.chebvander(ay, c:size(2) - 1)
  local vz = cheb_api.chebvander(az, c:size(3) - 1)
  local result = torch.zeros({ ax:size(1), ay:size(1), az:size(1) },
    { dtype = "float64" })
  for i = 1, c:size(1) do
    local column_x = vx:select(2, i):reshape({ ax:size(1), 1, 1 })
    for j = 1, c:size(2) do
      local partial = column_x:mul(
        vy:select(2, j):reshape({ 1, ay:size(1), 1 }))
      for k = 1, c:size(3) do
        local coefficient = c:get(i, j, k)
        if coefficient ~= 0 then
          local column_z = vz:select(2, k):reshape({ 1, 1, az:size(1) })
          result = result:add(partial:mul(column_z):mul(coefficient))
        end
      end
    end
  end
  return result
end

function cheb_api.chebfit(x, y, degree, options)
  if type(degree) ~= "number" or degree ~= degree or degree % 1 ~= 0 or
      degree < 0 then
    error("numlua.polynomial.chebyshev.chebfit: deg must be a " ..
      "non-negative integer", 2)
  end
  if options ~= nil and type(options) ~= "table" then
    error("numlua.polynomial.chebyshev.chebfit: options must be a table " ..
      "or nil", 2)
  end
  options = options or {}
  for key in pairs(options) do
    if key ~= "w" and key ~= "rcond" and key ~= "full" then
      error("numlua.polynomial.chebyshev.chebfit: unknown option '" ..
        tostring(key) .. "'", 2)
    end
  end
  local point = cheb_point(x, "chebfit")
  if point:dim() ~= 1 then
    error("numlua.polynomial.chebyshev.chebfit: x must be 1-D", 2)
  end
  local values = cheb_point(y, "chebfit")
  if values:dim() ~= 1 and values:dim() ~= 2 then
    error("numlua.polynomial.chebyshev.chebfit: y must be 1-D or 2-D", 2)
  end
  if values:size(1) ~= point:size(1) then
    error("numlua.polynomial.chebyshev.chebfit: x and y lengths differ", 2)
  end
  local matrix = cheb_api.chebvander(point, degree)
  if options.w ~= nil then
    local weights = cheb_point(options.w, "chebfit")
    if weights:dim() ~= 1 or weights:size(1) ~= point:size(1) then
      error("numlua.polynomial.chebyshev.chebfit: w must be 1-D with the " ..
        "same length as x", 2)
    end
    matrix = matrix:mul(weights:reshape({ point:size(1), 1 }))
    if values:dim() == 1 then
      values = values:mul(weights)
    else
      values = values:mul(weights:reshape({ point:size(1), 1 }))
    end
  end
  return numlua._polyfit_solve(matrix, values, options)
end

local function cheb_to_power_coefficients(c)
  local result = {}
  local previous_previous = { 1 }
  local previous = { 0, 1 }
  for index = 1, #c do
    local degree = index - 1
    local term
    if degree == 0 then
      term = { 1 }
    elseif degree == 1 then
      term = { 0, 1 }
    else
      term = {}
      for position = 1, #previous + 1 do term[position] = 0 end
      for position = 1, #previous do
        term[position + 1] = term[position + 1] + 2 * previous[position]
      end
      for position = 1, #previous_previous do
        term[position] = term[position] - previous_previous[position]
      end
      previous_previous, previous = previous, term
    end
    for position = 1, #term do
      result[position] = (result[position] or 0) + c[index] * term[position]
    end
  end
  return result
end

function cheb_api.chebroots(coefficients)
  local ascending = cheb_api.cheb2poly(coefficients)
  if ascending:numel() < 2 then
    return numlua._poly_util.empty(
      numlua._poly_util.is_complex(ascending))
  end
  return numlua.roots(numlua.flip(ascending, 1))
end

function cheb_api.chebweight(x)
  local point = cheb_point(x, "chebweight")
  return torch.ones_like(point):div(
    torch.ones_like(point):sub(point:mul(point)):sqrt())
end

function cheb_api.chebgauss(degree)
  if type(degree) ~= "number" or degree ~= degree or degree % 1 ~= 0 or
      degree < 1 then
    error("numlua.polynomial.chebyshev.chebgauss: deg must be a positive " ..
      "integer", 2)
  end
  local nodes, weights = {}, {}
  local weight = math.pi / degree
  for index = 1, degree do
    nodes[index] = math.cos((2 * index - 1) * math.pi / (2 * degree))
    weights[index] = weight
  end
  return torch.tensor(nodes, { dtype = "float64" }),
    torch.tensor(weights, { dtype = "float64" })
end

function cheb_api.chebinterpolate(func, degree, args)
  if type(func) ~= "function" then
    error("numlua.polynomial.chebyshev.chebinterpolate expects a function",
      2)
  end
  if type(degree) ~= "number" or degree ~= degree or degree % 1 ~= 0 or
      degree < 0 then
    error("numlua.polynomial.chebyshev.chebinterpolate: deg must be a " ..
      "non-negative integer", 2)
  end
  local order = degree + 1
  local x = cheb_api.chebpts1(order)
  local values
  if args == nil then
    values = func(x)
  elseif type(args) == "table" then
    values = func(x, unpack(args))
  else
    values = func(x, args)
  end
  values = cheb_point(values, "chebinterpolate")
  if values:numel() ~= order then
    error("numlua.polynomial.chebyshev.chebinterpolate: function must " ..
      "return one value per point", 2)
  end
  values = values:reshape({ order })
  local complex_values = values.is_complex and values:is_complex()
  local matrix = cheb_api.chebvander(x, degree)
  if complex_values then matrix = matrix:to("complex128") end
  local coefficients = matrix:transpose(1, 2):matmul(values)
  if complex_values then
    local first = coefficients:select(1, 1):div(order):reshape({ 1 })
    if order == 1 then return first end
    local rest = coefficients:narrow(1, 2, order - 1):div(0.5 * order)
    return torch.cat({ first, rest }, 1)
  end
  coefficients = coefficients:clone()
  coefficients:set(1, coefficients:get(1) / order)
  for index = 2, order do
    coefficients:set(index, coefficients:get(index) / (0.5 * order))
  end
  return coefficients
end

local function cheb_mulx_values(c)
  if #c == 1 and c[1] == 0 then return { 0 } end
  local result = {}
  for index = 1, #c + 1 do result[index] = 0 end
  for index = 1, #c do
    local degree = index - 1
    if degree == 0 then
      result[2] = result[2] + c[index]
    else
      result[index + 1] = result[index + 1] + c[index] / 2
      result[index - 1] = result[index - 1] + c[index] / 2
    end
  end
  return result
end

function cheb_api.chebmulx(coefficients)
  if numlua._poly_util.is_complex(coefficients) then
    local c = numlua._poly_util.pairs(coefficients,
      "numlua.polynomial.chebyshev.chebmulx")
    if #c == 1 and numlua._poly_util.is_zero_pair(c[1]) then
      return numlua._poly_util.tensor({ { 0, 0 } }, true)
    end
    local result = {}
    for index = 1, #c + 1 do result[index] = { 0, 0 } end
    for index = 1, #c do
      local degree = index - 1
      local coefficient = c[index]
      local function add(slot, scale)
        local target = result[slot]
        target[1] = target[1] + coefficient[1] * scale
        target[2] = target[2] + coefficient[2] * scale
      end
      if degree == 0 then add(2, 1) else add(index + 1, 0.5); add(index - 1, 0.5) end
    end
    return numlua._poly_util.tensor(result, true)
  end
  local c = cheb_values(coefficients, "chebmulx")
  return torch.tensor(cheb_mulx_values(c), { dtype = "float64" })
end

function cheb_api.chebline(offset, scale)
  local complex_line = numlua._poly_util.line_complex(
    offset, scale, "numlua.polynomial.chebyshev.chebline", "same")
  if complex_line ~= nil then return complex_line end
  if type(offset) ~= "number" or offset ~= offset or offset == math.huge or
      offset == -math.huge then
    error("numlua.polynomial.chebyshev.chebline: off must be finite", 2)
  end
  if type(scale) ~= "number" or scale ~= scale or scale == math.huge or
      scale == -math.huge then
    error("numlua.polynomial.chebyshev.chebline: scl must be finite", 2)
  end
  if scale == 0 then
    return torch.tensor({ offset }, { dtype = "float64" })
  end
  return torch.tensor({ offset, scale }, { dtype = "float64" })
end

function cheb_api.chebpts1(npts)
  if type(npts) ~= "number" or npts ~= npts or npts % 1 ~= 0 or npts < 1 then
    error("numlua.polynomial.chebyshev.chebpts1: npts must be a positive " ..
      "integer", 2)
  end
  local points = {}
  if npts == 1 then
    points[1] = 0
  else
    for index = 1, npts do
      local angle = (2 * index - npts - 1) * math.pi / (2 * npts)
      points[index] = math.sin(angle)
    end
  end
  return torch.tensor(points, { dtype = "float64" })
end

function cheb_api.chebpts2(npts)
  if type(npts) ~= "number" or npts ~= npts or npts % 1 ~= 0 or npts < 1 then
    error("numlua.polynomial.chebyshev.chebpts2: npts must be an integer " ..
      ">= 2", 2)
  end
  if npts < 2 then
    error("numlua.polynomial.chebyshev.chebpts2: npts must be >= 2", 2)
  end
  local points = {}
  for index = 0, npts - 1 do
    local angle = -math.pi + math.pi * index / (npts - 1)
    if 2 * index == npts - 1 then
      points[index + 1] = 0
    else
      points[index + 1] = math.cos(angle)
    end
  end
  return torch.tensor(points, { dtype = "float64" })
end

function cheb_api.chebcompanion(coefficients)
  if numlua._poly_util.is_complex(coefficients) then
    local prefix = "numlua.polynomial.chebyshev.chebcompanion"
    local c = numlua._poly_util.trim_back(
      numlua._poly_util.pairs(coefficients, prefix), 0)
    if #c < 2 then
      error(prefix .. ": series must have maximum degree of at least 1", 2)
    end
    if #c == 2 then
      if numlua._poly_util.is_zero_pair(c[2]) then
        error(prefix .. ": division by zero", 2)
      end
      local q = numlua._poly_util.divide_pair(c[1], c[2])
      return torch.complex(
        torch.tensor({ { -q[1] } }, { dtype = "float64" }),
        torch.tensor({ { -q[2] } }, { dtype = "float64" }))
    end
    local n = #c - 1
    local real_matrix, imag_matrix = {}, {}
    for row = 1, n do
      real_matrix[row], imag_matrix[row] = {}, {}
      for column = 1, n do
        real_matrix[row][column], imag_matrix[row][column] = 0, 0
      end
    end
    local root_half = math.sqrt(0.5)
    for offset = 1, n - 1 do
      local value = offset == 1 and root_half or 0.5
      real_matrix[offset][offset + 1] = value
      real_matrix[offset + 1][offset] = value
    end
    local scl = { 1 }
    for index = 2, n do scl[index] = root_half end
    if numlua._poly_util.is_zero_pair(c[n + 1]) then
      error(prefix .. ": division by zero", 2)
    end
    for row = 1, n do
      local q = numlua._poly_util.divide_pair(c[row], c[n + 1])
      local factor = (scl[row] / scl[n]) * 0.5
      real_matrix[row][n] = real_matrix[row][n] - q[1] * factor
      imag_matrix[row][n] = imag_matrix[row][n] - q[2] * factor
    end
    return torch.complex(
      torch.tensor(real_matrix, { dtype = "float64" }),
      torch.tensor(imag_matrix, { dtype = "float64" }))
  end
  local c = cheb_trim_values(cheb_values(coefficients, "chebcompanion"), 0)
  if #c < 2 then
    error("numlua.polynomial.chebyshev.chebcompanion: series must have " ..
      "maximum degree of at least 1", 2)
  end
  if #c == 2 then
    if c[2] == 0 then
      error("numlua.polynomial.chebyshev.chebcompanion: division by zero", 2)
    end
    return torch.tensor({ { -c[1] / c[2] } }, { dtype = "float64" })
  end
  local n = #c - 1
  local matrix = {}
  for row = 1, n do
    matrix[row] = {}
    for column = 1, n do matrix[row][column] = 0 end
  end
  local root_half = math.sqrt(0.5)
  for offset = 1, n - 1 do
    local value = offset == 1 and root_half or 0.5
    matrix[offset][offset + 1] = value
    matrix[offset + 1][offset] = value
  end
  local scl = { 1 }
  for index = 2, n do scl[index] = root_half end
  local denominator = c[n + 1]
  if denominator == 0 then
    error("numlua.polynomial.chebyshev.chebcompanion: division by zero", 2)
  end
  for row = 1, n do
    matrix[row][n] = matrix[row][n] -
      (c[row] / denominator) * (scl[row] / scl[n]) * 0.5
  end
  return torch.tensor(matrix, { dtype = "float64" })
end

function cheb_api.chebvalnd(points, coefficients)
  if type(points) ~= "table" or #points == 0 then
    error("numlua.polynomial.chebyshev.chebvalnd expects a non-empty " ..
      "table of points", 2)
  end
  local dimensions = #points
  local c = cheb_coefficient_tensor(coefficients, "chebvalnd", dimensions)
  local converted, shape = {}, nil
  local all_scalar = true
  for index = 1, dimensions do
    local point = cheb_point(points[index], "chebvalnd")
    if point:dim() == 0 then
      point = point:reshape({ 1 })
    else
      all_scalar = false
    end
    if shape == nil then
      shape = point:sizes()
    else
      if point:dim() ~= #shape then
        error("numlua.polynomial.chebyshev.chebvalnd: points must have " ..
          "the same shape", 2)
      end
      for axis = 1, #shape do
        if point:size(axis) ~= shape[axis] then
          error("numlua.polynomial.chebyshev.chebvalnd: points must have " ..
            "the same shape", 2)
        end
      end
    end
    converted[index] = point
  end
  local count = 1
  for axis = 1, #shape do count = count * shape[axis] end
  local vanders = {}
  for index = 1, dimensions do
    local flat = converted[index]:reshape({ count })
    vanders[index] = cheb_api.chebvander(flat, c:size(index) - 1)
  end
  local result = torch.zeros_like(vanders[1]:select(2, 1))
  local indices = {}
  local function visit(axis, weight)
    if axis > dimensions then
      local coefficient = c:get(unpack(indices, 1, dimensions))
      if coefficient ~= 0 then
        result = result:add(weight:mul(coefficient))
      end
      return
    end
    local vand = vanders[axis]
    for index = 1, c:size(axis) do
      indices[axis] = index
      visit(axis + 1, weight:mul(vand:select(2, index)))
    end
  end
  visit(1, torch.ones_like(vanders[1]:select(2, 1)))
  if all_scalar then return result:select(1, 1) end
  return result:reshape(shape)
end

local function cheb_vander_nd(points, degrees, name)
  local prefix = "numlua.polynomial.chebyshev." .. name
  if type(degrees) ~= "table" or #degrees ~= #points then
    error(prefix .. ": deg must be a table with " .. #points .. " entries",
      2)
  end
  local converted_points = {}
  local shape
  local flat_points = {}
  for index = 1, #points do
    local point = cheb_point(points[index], name)
    if point:dim() == 0 then point = point:reshape({ 1 }) end
    if shape == nil then
      shape = point:sizes()
    elseif point:dim() ~= #shape then
      error(prefix .. ": points must have the same shape", 2)
    else
      for axis = 1, #shape do
        if point:size(axis) ~= shape[axis] then
          error(prefix .. ": points must have the same shape", 2)
        end
      end
    end
    local degree = degrees[index]
    if type(degree) ~= "number" or degree ~= degree or degree % 1 ~= 0 or
        degree < 0 then
      error(prefix .. ": deg entries must be non-negative integers", 2)
    end
    converted_points[index] = point
    flat_points[index] = point
  end
  local count = 1
  for axis = 1, #shape do count = count * shape[axis] end
  local vanders = {}
  for index = 1, #points do
    local flat = flat_points[index]:reshape({ count })
    local v = cheb_api.chebvander(flat, degrees[index])
    vanders[index] = v:reshape({ count, degrees[index] + 1 })
  end
  local columns = {}
  if #points == 2 then
    for i = 1, degrees[1] + 1 do
      local column_i = vanders[1]:select(2, i)
      for j = 1, degrees[2] + 1 do
        columns[#columns + 1] = column_i:mul(vanders[2]:select(2, j))
      end
    end
  else
    for i = 1, degrees[1] + 1 do
      local column_i = vanders[1]:select(2, i)
      for j = 1, degrees[2] + 1 do
        local partial = column_i:mul(vanders[2]:select(2, j))
        for k = 1, degrees[3] + 1 do
          columns[#columns + 1] = partial:mul(vanders[3]:select(2, k))
        end
      end
    end
  end
  local order = #columns
  local matrix = numlua.stack(columns, 2):reshape({ count, order })
  local output_shape = {}
  for axis = 1, #shape do output_shape[axis] = shape[axis] end
  output_shape[#output_shape + 1] = order
  return matrix:reshape(output_shape)
end

function cheb_api.chebvander2d(x, y, degrees)
  return cheb_vander_nd({ x, y }, degrees, "chebvander2d")
end

function cheb_api.chebvander3d(x, y, z, degrees)
  return cheb_vander_nd({ x, y, z }, degrees, "chebvander3d")
end

function cheb_api.cheb2poly(coefficients)
  if numlua._poly_util.is_complex(coefficients) then
    local prefix = "numlua.polynomial.chebyshev.cheb2poly"
    local c = numlua._poly_util.trim_back(
      numlua._poly_util.pairs(coefficients, prefix), 0)
    local previous_previous, previous = { 1 }, { 0, 1 }
    local result = {}
    for index = 1, #c do
      local degree = index - 1
      local polynomial
      if degree == 0 then polynomial = { 1 }
      elseif degree == 1 then polynomial = { 0, 1 }
      else
        polynomial = {}
        for position = 1, #previous + 1 do polynomial[position] = 0 end
        for position = 1, #previous do
          polynomial[position + 1] = polynomial[position + 1] +
            2 * previous[position]
        end
        for position = 1, #previous_previous do
          polynomial[position] = polynomial[position] -
            previous_previous[position]
        end
        previous_previous, previous = previous, polynomial
      end
      for position = 1, #polynomial do
        if result[position] == nil then result[position] = { 0, 0 } end
        numlua._poly_util.add_scaled(result, position, c[index],
          polynomial[position])
      end
    end
    return numlua._poly_util.tensor(result, true)
  end
  local c = cheb_trim_values(cheb_values(coefficients, "cheb2poly"), 0)
  local values = {}
  for index = 1, #c do values[index] = c[index] end
  return torch.tensor(cheb_to_power_coefficients(values),
    { dtype = "float64" })
end

function cheb_api.poly2cheb(coefficients)
  if numlua._poly_util.is_complex(coefficients) then
    local prefix = "numlua.polynomial.chebyshev.poly2cheb"
    local c = numlua._poly_util.trim_back(
      numlua._poly_util.pairs(coefficients, prefix), 0)
    local result = { { 0, 0 } }
    for index = #c, 1, -1 do
      result = numlua._poly_util.mulx_pairs("cheb", result)
      result[1] = {
        result[1][1] + c[index][1], result[1][2] + c[index][2],
      }
    end
    return numlua._poly_util.tensor(
      numlua._poly_util.trim_back(result, 1e-14), true)
  end
  local c = cheb_trim_values(cheb_values(coefficients, "poly2cheb"), 0)
  local result = { 0 }
  for index = #c, 1, -1 do
    result = cheb_mulx_values(result)
    result[1] = result[1] + c[index]
  end
  return torch.tensor(cheb_trim_values(result, 1e-14),
    { dtype = "float64" })
end

function cheb_api.chebfromroots(roots)
  if numlua._poly_util.is_complex(roots) then
    if roots:dim() ~= 1 then
      error("numlua.polynomial.chebyshev.chebfromroots: roots must be 1-D", 2)
    end
    local ascending = roots:numel() == 0
      and torch.complex(torch.tensor({ 1 }, { dtype = "float64" }),
        torch.tensor({ 0 }, { dtype = "float64" }))
      or numlua.flip(numlua.poly(roots), 1)
    return cheb_api.poly2cheb(ascending)
  end
  local values
  if torch.is_tensor(roots) then
    if roots:dim() ~= 1 then
      error("numlua.polynomial.chebyshev.chebfromroots: roots must be 1-D",
        2)
    end
    values = roots:to("float64"):totable()
  elseif type(roots) == "table" then
    local ok, converted = pcall(torch.tensor, roots, { dtype = "float64" })
    if not ok then
      error("numlua.polynomial.chebyshev.chebfromroots: roots are not " ..
        "numeric", 2)
    end
    if converted:dim() ~= 1 then
      error("numlua.polynomial.chebyshev.chebfromroots: roots must be 1-D",
        2)
    end
    values = converted:totable()
  else
    error("numlua.polynomial.chebyshev.chebfromroots: roots must be a " ..
      "1-D tensor or table", 2)
  end
  local result = { 1 }
  for index = 1, #values do
    result = cheb_mul_lists(result, { -values[index], 1 })
  end
  return torch.tensor(cheb_trim_values(result, 1e-14),
    { dtype = "float64" })
end

cheb_api.chebdomain = torch.tensor({ -1, 1 }, { dtype = "float64" })
cheb_api.chebzero = torch.tensor({ 0 }, { dtype = "float64" })
cheb_api.chebone = torch.tensor({ 1 }, { dtype = "float64" })
cheb_api.chebx = torch.tensor({ 0, 1 }, { dtype = "float64" })

local leg_api = {}

local function leg_values(value, name)
  local prefix = "numlua.polynomial.legendre." .. name
  if torch.is_tensor(value) then
    if value:dim() ~= 1 then
      error(prefix .. ": coefficients must be 1-D", 2)
    end
    if value:numel() == 0 then
      error(prefix .. ": coefficients must not be empty", 2)
    end
    return value:to("float64"):totable()
  end
  if type(value) ~= "table" then
    error(prefix .. ": coefficients must be a 1-D tensor or table", 2)
  end
  local ok, converted = pcall(torch.tensor, value, { dtype = "float64" })
  if not ok then
    error(prefix .. ": coefficients are not numeric", 2)
  end
  if converted:dim() ~= 1 then
    error(prefix .. ": coefficients must be 1-D", 2)
  end
  if converted:numel() == 0 then
    error(prefix .. ": coefficients must not be empty", 2)
  end
  return converted:totable()
end

function leg_api.legval(x, coefficients, tensor)
  local prefix = "numlua.polynomial.legendre.legval"
  local c
  if torch.is_tensor(coefficients) then
    c = coefficients
  elseif type(coefficients) == "table" then
    local ok, converted = pcall(torch.tensor, coefficients,
      { dtype = "float64" })
    if not ok then
      error(prefix .. ": coefficients are not numeric", 2)
    end
    c = converted
  elseif type(coefficients) == "number" then
    c = torch.tensor(coefficients, { dtype = "float64" })
  else
    error(prefix .. ": coefficients must be a tensor, table, or number", 2)
  end
  if c:dim() == 0 then c = c:reshape({ 1 }) end
  if c:numel() == 0 then
    error(prefix .. ": coefficients must not be empty", 2)
  end
  for axis = 1, c:dim() do
    if c:size(axis) == 0 then
      error(prefix .. ": coefficients must not be empty", 2)
    end
  end
  if tensor ~= nil and type(tensor) ~= "boolean" then
    error(prefix .. ": tensor must be a boolean or nil", 2)
  end
  if tensor == nil then tensor = true end
  local point = cheb_point(x, "legval")
  local c_complex = c.is_complex and c:is_complex()
  local x_complex = point.is_complex and point:is_complex()
  local dtype = (c_complex or x_complex) and "complex128" or "float64"
  c = c:to(dtype)
  point = point:to(dtype)
  if c:dim() == 1 then
    local p0 = torch.ones_like(point)
    local result = p0:mul(c:select(1, 1))
    if c:size(1) >= 2 then
      local p1 = point:clone()
      result = result:add(p1:mul(c:select(1, 2)))
      for degree = 1, c:size(1) - 2 do
        local next = point:mul(p1):mul(2 * degree + 1)
          :sub(p0:mul(degree)):div(degree + 1)
        result = result:add(next:mul(c:select(1, degree + 2)))
        p0, p1 = p1, next
      end
    end
    return result
  end
  local degree_count = c:size(1)
  if tensor and point:dim() > 0 then
    local coefficient_shape = {}
    for axis = 2, c:dim() do
      coefficient_shape[#coefficient_shape + 1] = c:size(axis)
    end
    local point_shape = point:sizes()
    local work_shape = {}
    for axis = 1, c:dim() do work_shape[axis] = c:size(axis) end
    for axis = 1, point:dim() do work_shape[#work_shape + 1] = 1 end
    local work = c:reshape(work_shape)
    local full_shape = {}
    for axis = 1, #coefficient_shape do
      full_shape[axis] = coefficient_shape[axis]
    end
    for axis = 1, #point_shape do
      full_shape[#full_shape + 1] = point_shape[axis]
    end
    local ones_full = torch.ones(full_shape, { dtype = dtype })
    local expanded_shape = {}
    for axis = 1, #coefficient_shape do expanded_shape[axis] = 1 end
    for axis = 1, #point_shape do
      expanded_shape[#expanded_shape + 1] = point_shape[axis]
    end
    local x_full = ones_full:mul(point:reshape(expanded_shape))
    local result = work:select(1, 1):mul(ones_full)
    if degree_count >= 2 then
      local p0, p1 = ones_full, x_full
      result = result:add(work:select(1, 2):mul(p1))
      for degree = 1, degree_count - 2 do
        local next = x_full:mul(p1):mul(2 * degree + 1)
          :sub(p0:mul(degree)):div(degree + 1)
        result = result:add(work:select(1, degree + 2):mul(next))
        p0, p1 = p1, next
      end
    end
    return result
  end
  local point_ones = torch.ones_like(point)
  local result = c:select(1, 1):mul(point_ones)
  if degree_count >= 2 then
    local p0 = point_ones
    local p1 = point
    result = result:add(c:select(1, 2):mul(p1))
    for degree = 1, degree_count - 2 do
      local next = point:mul(p1):mul(2 * degree + 1)
        :sub(p0:mul(degree)):div(degree + 1)
      result = result:add(c:select(1, degree + 2):mul(next))
      p0, p1 = p1, next
    end
  end
  return result
end

function leg_api.legadd(left, right)
  local complex_result = numlua._poly_util.binary(left, right, "numlua.polynomial.legendre.legadd", false)
  if complex_result ~= nil then return complex_result end
  local a = leg_values(left, "legadd")
  local b = leg_values(right, "legadd")
  local count = math.max(#a, #b)
  local result = {}
  for index = 1, count do
    result[index] = (a[index] or 0) + (b[index] or 0)
  end
  return torch.tensor(result, { dtype = "float64" })
end

function leg_api.legsub(left, right)
  local complex_result = numlua._poly_util.binary(left, right, "numlua.polynomial.legendre.legsub", true)
  if complex_result ~= nil then return complex_result end
  local a = leg_values(left, "legsub")
  local b = leg_values(right, "legsub")
  local count = math.max(#a, #b)
  local result = {}
  for index = 1, count do
    result[index] = (a[index] or 0) - (b[index] or 0)
  end
  return torch.tensor(result, { dtype = "float64" })
end

local function leg_mulx_values(c)
  if #c == 1 and c[1] == 0 then return { 0 } end
  local result = {}
  for index = 1, #c + 1 do result[index] = 0 end
  for index = 1, #c do
    local degree = index - 1
    local coefficient = c[index]
    if degree == 0 then
      result[2] = result[2] + coefficient
    else
      local denominator = 2 * degree + 1
      result[degree + 2] = result[degree + 2] +
        coefficient * (degree + 1) / denominator
      result[degree] = result[degree] +
        coefficient * degree / denominator
    end
  end
  return result
end

function leg_api.legmulx(coefficients)
  if numlua._poly_util.is_complex(coefficients) then
    local c = numlua._poly_util.pairs(coefficients,
      "numlua.polynomial.legendre.legmulx")
    if #c == 1 and numlua._poly_util.is_zero_pair(c[1]) then
      return numlua._poly_util.tensor({ { 0, 0 } }, true)
    end
    local result = {}
    for index = 1, #c + 1 do result[index] = { 0, 0 } end
    for index = 1, #c do
      local degree = index - 1
      local coefficient = c[index]
      local function add(slot, scale)
        local target = result[slot]
        target[1] = target[1] + coefficient[1] * scale
        target[2] = target[2] + coefficient[2] * scale
      end
      if degree == 0 then
        add(2, 1)
      else
        local denominator = 2 * degree + 1
        add(degree + 2, (degree + 1) / denominator)
        add(degree, degree / denominator)
      end
    end
    return numlua._poly_util.tensor(result, true)
  end
  local c = leg_values(coefficients, "legmulx")
  return torch.tensor(leg_mulx_values(c), { dtype = "float64" })
end

local function leg_trim_values(c, tolerance)
  tolerance = tolerance or 0
  local last = #c
  while last > 1 and math.abs(c[last]) <= tolerance do last = last - 1 end
  local result = {}
  for index = 1, last do result[index] = c[index] end
  return result
end

function leg_api.legvander(x, degree)
  if type(degree) ~= "number" or degree ~= degree or degree % 1 ~= 0 or
      degree < 0 then
    error("numlua.polynomial.legendre.legvander: deg must be a " ..
      "non-negative integer", 2)
  end
  local point = cheb_point(x, "legvander")
  local scalar = point:dim() == 0
  if scalar then point = point:reshape({ 1 }) end
  local columns = { torch.ones_like(point) }
  if degree >= 1 then columns[2] = point:clone() end
  for index = 1, degree - 1 do
    local next = point:mul(columns[index + 1]):mul(2 * index + 1)
      :sub(columns[index]:mul(index)):div(index + 1)
    columns[index + 2] = next
  end
  local matrix = numlua.stack(columns, point:dim() + 1)
  if scalar then return matrix:reshape({ degree + 1 }) end
  return matrix
end

function leg_api.legweight(x)
  local point = cheb_point(x, "legweight")
  return torch.ones_like(point)
end

function leg_api.leggauss(degree)
  if type(degree) ~= "number" or degree ~= degree or degree % 1 ~= 0 or
      degree < 1 then
    error("numlua.polynomial.legendre.leggauss: deg must be a positive " ..
      "integer", 2)
  end
  local function evaluate(n, x)
    local previous, current = 1, x
    if n == 1 then return current, previous end
    for index = 2, n do
      local next = ((2 * index - 1) * x * current -
        (index - 1) * previous) / index
      previous, current = current, next
    end
    return current, previous
  end
  local nodes, weights = {}, {}
  local half = (degree + 1) / 2
  for index = 1, math.floor((degree + 1) / 2) do
    local x = math.cos(math.pi * (index - 0.25) / (degree + 0.5))
    for _ = 1, 100 do
      local pn, pnm1 = evaluate(degree, x)
      local derivative = degree * (x * pn - pnm1) / (x * x - 1)
      local delta = pn / derivative
      x = x - delta
      if math.abs(delta) < 1e-15 then break end
    end
    local pn, pnm1 = evaluate(degree, x)
    local derivative = degree * (x * pn - pnm1) / (x * x - 1)
    local weight = 2 / ((1 - x * x) * derivative * derivative)
    nodes[index] = -x
    weights[index] = weight
    local mirror = degree - index + 1
    if mirror ~= index then
      nodes[mirror] = x
      weights[mirror] = weight
    end
  end
  return torch.tensor(nodes, { dtype = "float64" }),
    torch.tensor(weights, { dtype = "float64" })
end

function leg_api.legfit(x, y, degree, options)
  if type(degree) ~= "number" or degree ~= degree or degree % 1 ~= 0 or
      degree < 0 then
    error("numlua.polynomial.legendre.legfit: deg must be a " ..
      "non-negative integer", 2)
  end
  if options ~= nil and type(options) ~= "table" then
    error("numlua.polynomial.legendre.legfit: options must be a table " ..
      "or nil", 2)
  end
  options = options or {}
  for key in pairs(options) do
    if key ~= "w" and key ~= "rcond" and key ~= "full" then
      error("numlua.polynomial.legendre.legfit: unknown option '" ..
        tostring(key) .. "'", 2)
    end
  end
  local point = cheb_point(x, "legfit")
  if point:dim() ~= 1 then
    error("numlua.polynomial.legendre.legfit: x must be 1-D", 2)
  end
  local values = cheb_point(y, "legfit")
  if values:dim() ~= 1 and values:dim() ~= 2 then
    error("numlua.polynomial.legendre.legfit: y must be 1-D or 2-D", 2)
  end
  if values:size(1) ~= point:size(1) then
    error("numlua.polynomial.legendre.legfit: x and y lengths differ", 2)
  end
  local matrix = leg_api.legvander(point, degree)
  if options.w ~= nil then
    local weights = cheb_point(options.w, "legfit")
    if weights:dim() ~= 1 or weights:size(1) ~= point:size(1) then
      error("numlua.polynomial.legendre.legfit: w must be 1-D with the " ..
        "same length as x", 2)
    end
    matrix = matrix:mul(weights:reshape({ point:size(1), 1 }))
    if values:dim() == 1 then
      values = values:mul(weights)
    else
      values = values:mul(weights:reshape({ point:size(1), 1 }))
    end
  end
  return numlua._polyfit_solve(matrix, values, options)
end

function leg_api.poly2leg(coefficients)
  if numlua._poly_util.is_complex(coefficients) then
    local prefix = "numlua.polynomial.legendre.poly2leg"
    local c = numlua._poly_util.trim_back(
      numlua._poly_util.pairs(coefficients, prefix), 0)
    local result = { { 0, 0 } }
    for index = #c, 1, -1 do
      result = numlua._poly_util.mulx_pairs("leg", result)
      result[1] = {
        result[1][1] + c[index][1], result[1][2] + c[index][2],
      }
    end
    return numlua._poly_util.tensor(
      numlua._poly_util.trim_back(result, 1e-14), true)
  end
  local c = leg_trim_values(leg_values(coefficients, "poly2leg"), 0)
  local result = { 0 }
  for index = #c, 1, -1 do
    result = leg_mulx_values(result)
    result[1] = result[1] + c[index]
  end
  return torch.tensor(leg_trim_values(result, 1e-14),
    { dtype = "float64" })
end

function leg_api.leg2poly(coefficients)
  if numlua._poly_util.is_complex(coefficients) then
    local prefix = "numlua.polynomial.legendre.leg2poly"
    local c = numlua._poly_util.trim_back(
      numlua._poly_util.pairs(coefficients, prefix), 0)
    local previous_previous, previous = { 1 }, { 0, 1 }
    local result = {}
    for index = 1, #c do
      local degree = index - 1
      local polynomial
      if degree == 0 then polynomial = { 1 }
      elseif degree == 1 then polynomial = { 0, 1 }
      else
        polynomial = {}
        for position = 1, #previous + 1 do polynomial[position] = 0 end
        for position = 1, #previous do
          polynomial[position + 1] = polynomial[position + 1] +
            (2 * degree - 1) * previous[position] / degree
        end
        for position = 1, #previous_previous do
          polynomial[position] = polynomial[position] -
            (degree - 1) * previous_previous[position] / degree
        end
        previous_previous, previous = previous, polynomial
      end
      for position = 1, #polynomial do
        if result[position] == nil then result[position] = { 0, 0 } end
        numlua._poly_util.add_scaled(result, position, c[index],
          polynomial[position])
      end
    end
    return numlua._poly_util.tensor(result, true)
  end
  local c = leg_trim_values(leg_values(coefficients, "leg2poly"), 0)
  local previous_previous = { 1 }
  local previous = { 0, 1 }
  local result = {}
  for index = 1, #c do
    local degree = index - 1
    local polynomial
    if degree == 0 then
      polynomial = { 1 }
    elseif degree == 1 then
      polynomial = { 0, 1 }
    else
      polynomial = {}
      for position = 1, #previous + 1 do polynomial[position] = 0 end
      for position = 1, #previous do
        polynomial[position + 1] = polynomial[position + 1] +
          (2 * degree - 1) * previous[position] / degree
      end
      for position = 1, #previous_previous do
        polynomial[position] = polynomial[position] -
          (degree - 1) * previous_previous[position] / degree
      end
      previous_previous, previous = previous, polynomial
    end
    for position = 1, #polynomial do
      result[position] = (result[position] or 0) + c[index] * polynomial[position]
    end
  end
  return torch.tensor(result, { dtype = "float64" })
end

do
function leg_api.legfromroots(roots)
  if numlua._poly_util.is_complex(roots) then
    if roots:dim() ~= 1 then
      error("numlua.polynomial.legendre.legfromroots: roots must be 1-D", 2)
    end
    local ascending = roots:numel() == 0
      and torch.complex(torch.tensor({ 1 }, { dtype = "float64" }),
        torch.tensor({ 0 }, { dtype = "float64" }))
      or numlua.flip(numlua.poly(roots), 1)
    return leg_api.poly2leg(ascending)
  end
  local values
  if torch.is_tensor(roots) then
    if roots:dim() ~= 1 then
      error("numlua.polynomial.legendre.legfromroots: roots must be 1-D",
        2)
    end
    values = roots:to("float64"):totable()
  elseif type(roots) == "table" then
    local ok, converted = pcall(torch.tensor, roots, { dtype = "float64" })
    if not ok then
      error("numlua.polynomial.legendre.legfromroots: roots are not numeric",
        2)
    end
    if converted:dim() ~= 1 then
      error("numlua.polynomial.legendre.legfromroots: roots must be 1-D",
        2)
    end
    values = converted:totable()
  else
    error("numlua.polynomial.legendre.legfromroots: roots must be a " ..
      "1-D tensor or table", 2)
  end
  local polynomial = { 1 }
  for index = 1, #values do
    local factor = { -values[index], 1 }
    local product = {}
    for position = 1, #polynomial + 1 do product[position] = 0 end
    for i = 1, #polynomial do
      for j = 1, #factor do
        product[i + j - 1] = product[i + j - 1] +
          polynomial[i] * factor[j]
      end
    end
    polynomial = product
  end
  return leg_api.poly2leg(polynomial)
end

function leg_api.legroots(coefficients)
  local ascending = leg_api.leg2poly(coefficients)
  if ascending:numel() < 2 then
    return numlua._poly_util.empty(
      numlua._poly_util.is_complex(ascending))
  end
  return numlua.roots(numlua.flip(ascending, 1))
end

function leg_api.legcompanion(coefficients)
  if numlua._poly_util.is_complex(coefficients) then
    local prefix = "numlua.polynomial.legendre.legcompanion"
    local c = numlua._poly_util.trim_back(
      numlua._poly_util.pairs(coefficients, prefix), 0)
    if #c < 2 then
      error(prefix .. ": series must have maximum degree of at least 1", 2)
    end
    if #c == 2 then
      if numlua._poly_util.is_zero_pair(c[2]) then
        error(prefix .. ": division by zero", 2)
      end
      local q = numlua._poly_util.divide_pair(c[1], c[2])
      return torch.complex(
        torch.tensor({ { -q[1] } }, { dtype = "float64" }),
        torch.tensor({ { -q[2] } }, { dtype = "float64" }))
    end
    local n = #c - 1
    local real_matrix, imag_matrix = {}, {}
    for row = 1, n do
      real_matrix[row], imag_matrix[row] = {}, {}
      for column = 1, n do
        real_matrix[row][column], imag_matrix[row][column] = 0, 0
      end
    end
    local scl = {}
    for index = 1, n do scl[index] = 1 / math.sqrt(2 * index - 1) end
    for offset = 1, n - 1 do
      local value = offset * scl[offset] * scl[offset + 1]
      real_matrix[offset][offset + 1] = value
      real_matrix[offset + 1][offset] = value
    end
    if numlua._poly_util.is_zero_pair(c[n + 1]) then
      error(prefix .. ": division by zero", 2)
    end
    local scale = n / (2 * n - 1)
    for row = 1, n do
      local q = numlua._poly_util.divide_pair(c[row], c[n + 1])
      local factor = (scl[row] / scl[n]) * scale
      real_matrix[row][n] = real_matrix[row][n] - q[1] * factor
      imag_matrix[row][n] = imag_matrix[row][n] - q[2] * factor
    end
    return torch.complex(
      torch.tensor(real_matrix, { dtype = "float64" }),
      torch.tensor(imag_matrix, { dtype = "float64" }))
  end
  local c = leg_trim_values(leg_values(coefficients, "legcompanion"), 0)
  if #c < 2 then
    error("numlua.polynomial.legendre.legcompanion: series must have " ..
      "maximum degree of at least 1", 2)
  end
  if #c == 2 then
    if c[2] == 0 then
      error("numlua.polynomial.legendre.legcompanion: division by zero", 2)
    end
    return torch.tensor({ { -c[1] / c[2] } }, { dtype = "float64" })
  end
  local n = #c - 1
  local matrix = {}
  for row = 1, n do
    matrix[row] = {}
    for column = 1, n do matrix[row][column] = 0 end
  end
  local scl = {}
  for index = 1, n do scl[index] = 1 / math.sqrt(2 * index - 1) end
  for offset = 1, n - 1 do
    local value = offset * scl[offset] * scl[offset + 1]
    matrix[offset][offset + 1] = value
    matrix[offset + 1][offset] = value
  end
  local denominator = c[n + 1]
  if denominator == 0 then
    error("numlua.polynomial.legendre.legcompanion: division by zero", 2)
  end
  local scale = n / (2 * n - 1)
  for row = 1, n do
    matrix[row][n] = matrix[row][n] -
      (c[row] / denominator) * (scl[row] / scl[n]) * scale
  end
  return torch.tensor(matrix, { dtype = "float64" })
end

local function leg_coefficient_tensor(value, name, dims)
  local prefix = "numlua.polynomial.legendre." .. name
  local converted
  if torch.is_tensor(value) then
    converted = value
  elseif type(value) == "table" then
    local ok, result = pcall(torch.tensor, value, { dtype = "float64" })
    if not ok then
      error(prefix .. ": coefficients are not numeric", 2)
    end
    converted = result
  elseif type(value) == "number" then
    converted = torch.tensor(value, { dtype = "float64" })
  else
    error(prefix .. ": coefficients must be a tensor, table, or number", 2)
  end
  if converted:dim() > dims then
    error(prefix .. ": coefficients must have at most " .. dims ..
      " dimensions", 2)
  end
  if converted:numel() == 0 then
    error(prefix .. ": coefficients must not be empty", 2)
  end
  for axis = 1, converted:dim() do
    if converted:size(axis) == 0 then
      error(prefix .. ": coefficients must not be empty", 2)
    end
  end
  if converted:dim() < dims then
    local shape = {}
    for axis = 1, converted:dim() do shape[axis] = converted:size(axis) end
    for axis = converted:dim() + 1, dims do shape[axis] = 1 end
    converted = converted:reshape(shape)
  end
  return converted:to("float64")
end

local function leg_prepare_points(left, right, name)
  left = cheb_point(left, name)
  right = cheb_point(right, name)
  left, right = numlua.broadcast_arrays(left, right)
  return left, right
end

function leg_api.legval2d(x, y, coefficients)
  local c = leg_coefficient_tensor(coefficients, "legval2d", 2)
  local xb, yb = leg_prepare_points(x, y, "legval2d")
  local scalar = xb:dim() == 0
  local flat_x = scalar and xb:reshape({ 1 }) or xb:reshape({ xb:numel() })
  local flat_y = scalar and yb:reshape({ 1 }) or yb:reshape({ yb:numel() })
  local vx = leg_api.legvander(flat_x, c:size(1) - 1)
  local vy = leg_api.legvander(flat_y, c:size(2) - 1)
  local result = torch.zeros_like(vx:select(2, 1))
  for i = 1, c:size(1) do
    local column_x = vx:select(2, i)
    for j = 1, c:size(2) do
      local coefficient = c:get(i, j)
      if coefficient ~= 0 then
        result = result:add(column_x:mul(vy:select(2, j)):mul(coefficient))
      end
    end
  end
  if scalar then return result:select(1, 1) end
  return result:reshape(xb:sizes())
end

function leg_api.legval3d(x, y, z, coefficients)
  local c = leg_coefficient_tensor(coefficients, "legval3d", 3)
  local xb = cheb_point(x, "legval3d")
  local yb = cheb_point(y, "legval3d")
  local zb = cheb_point(z, "legval3d")
  xb, yb = numlua.broadcast_arrays(xb, yb)
  xb, zb = numlua.broadcast_arrays(xb, zb)
  local scalar = xb:dim() == 0
  local flat_x = scalar and xb:reshape({ 1 }) or xb:reshape({ xb:numel() })
  local flat_y = scalar and yb:reshape({ 1 }) or yb:reshape({ yb:numel() })
  local flat_z = scalar and zb:reshape({ 1 }) or zb:reshape({ zb:numel() })
  local vx = leg_api.legvander(flat_x, c:size(1) - 1)
  local vy = leg_api.legvander(flat_y, c:size(2) - 1)
  local vz = leg_api.legvander(flat_z, c:size(3) - 1)
  local result = torch.zeros_like(vx:select(2, 1))
  for i = 1, c:size(1) do
    local column_x = vx:select(2, i)
    for j = 1, c:size(2) do
      local partial = column_x:mul(vy:select(2, j))
      for k = 1, c:size(3) do
        local coefficient = c:get(i, j, k)
        if coefficient ~= 0 then
          result = result:add(partial:mul(vz:select(2, k)):mul(coefficient))
        end
      end
    end
  end
  if scalar then return result:select(1, 1) end
  return result:reshape(xb:sizes())
end

end

do
local function leg_coefficient_tensor(value, name, dims)
  local prefix = "numlua.polynomial.legendre." .. name
  local converted
  if torch.is_tensor(value) then
    converted = value
  elseif type(value) == "table" then
    local ok, result = pcall(torch.tensor, value, { dtype = "float64" })
    if not ok then
      error(prefix .. ": coefficients are not numeric", 2)
    end
    converted = result
  elseif type(value) == "number" then
    converted = torch.tensor(value, { dtype = "float64" })
  else
    error(prefix .. ": coefficients must be a tensor, table, or number", 2)
  end
  if converted:dim() > dims then
    error(prefix .. ": coefficients must have at most " .. dims ..
      " dimensions", 2)
  end
  if converted:numel() == 0 then
    error(prefix .. ": coefficients must not be empty", 2)
  end
  for axis = 1, converted:dim() do
    if converted:size(axis) == 0 then
      error(prefix .. ": coefficients must not be empty", 2)
    end
  end
  if converted:dim() < dims then
    local shape = {}
    for axis = 1, converted:dim() do shape[axis] = converted:size(axis) end
    for axis = converted:dim() + 1, dims do shape[axis] = 1 end
    converted = converted:reshape(shape)
  end
  return converted:to("float64")
end

function leg_api.legvalnd(points, coefficients)
  if type(points) ~= "table" or #points == 0 then
    error("numlua.polynomial.legendre.legvalnd expects a non-empty " ..
      "table of points", 2)
  end
  local dimensions = #points
  local c = leg_coefficient_tensor(coefficients, "legvalnd", dimensions)
  local converted, shape = {}, nil
  local all_scalar = true
  for index = 1, dimensions do
    local point = cheb_point(points[index], "legvalnd")
    if point:dim() == 0 then
      point = point:reshape({ 1 })
    else
      all_scalar = false
    end
    if shape == nil then
      shape = point:sizes()
    else
      if point:dim() ~= #shape then
        error("numlua.polynomial.legendre.legvalnd: points must have " ..
          "the same shape", 2)
      end
      for axis = 1, #shape do
        if point:size(axis) ~= shape[axis] then
          error("numlua.polynomial.legendre.legvalnd: points must have " ..
            "the same shape", 2)
        end
      end
    end
    converted[index] = point
  end
  local count = 1
  for axis = 1, #shape do count = count * shape[axis] end
  local vanders = {}
  for index = 1, dimensions do
    local flat = converted[index]:reshape({ count })
    vanders[index] = leg_api.legvander(flat, c:size(index) - 1)
  end
  local result = torch.zeros_like(vanders[1]:select(2, 1))
  local indices = {}
  local function visit(axis, weight)
    if axis > dimensions then
      local coefficient = c:get(unpack(indices, 1, dimensions))
      if coefficient ~= 0 then
        result = result:add(weight:mul(coefficient))
      end
      return
    end
    local vand = vanders[axis]
    for index = 1, c:size(axis) do
      indices[axis] = index
      visit(axis + 1, weight:mul(vand:select(2, index)))
    end
  end
  visit(1, torch.ones_like(vanders[1]:select(2, 1)))
  if all_scalar then return result:select(1, 1) end
  return result:reshape(shape)
end

local function leg_vander_nd(points, degrees, name)
  local prefix = "numlua.polynomial.legendre." .. name
  if type(degrees) ~= "table" or #degrees ~= #points then
    error(prefix .. ": deg must be a table with " .. #points .. " entries",
      2)
  end
  local converted_points = {}
  local shape
  for index = 1, #points do
    local point = cheb_point(points[index], name)
    if point:dim() == 0 then point = point:reshape({ 1 }) end
    if shape == nil then
      shape = point:sizes()
    else
      if point:dim() ~= #shape then
        error(prefix .. ": points must have the same shape", 2)
      end
      for axis = 1, #shape do
        if point:size(axis) ~= shape[axis] then
          error(prefix .. ": points must have the same shape", 2)
        end
      end
    end
    local degree = degrees[index]
    if type(degree) ~= "number" or degree ~= degree or degree % 1 ~= 0 or
        degree < 0 then
      error(prefix .. ": deg entries must be non-negative integers", 2)
    end
    converted_points[index] = point
  end
  local count = 1
  for axis = 1, #shape do count = count * shape[axis] end
  local vanders = {}
  for index = 1, #points do
    local flat = converted_points[index]:reshape({ count })
    local v = leg_api.legvander(flat, degrees[index])
    vanders[index] = v:reshape({ count, degrees[index] + 1 })
  end
  local columns = {}
  if #points == 2 then
    for i = 1, degrees[1] + 1 do
      local column_i = vanders[1]:select(2, i)
      for j = 1, degrees[2] + 1 do
        columns[#columns + 1] = column_i:mul(vanders[2]:select(2, j))
      end
    end
  else
    for i = 1, degrees[1] + 1 do
      local column_i = vanders[1]:select(2, i)
      for j = 1, degrees[2] + 1 do
        local partial = column_i:mul(vanders[2]:select(2, j))
        for k = 1, degrees[3] + 1 do
          columns[#columns + 1] = partial:mul(vanders[3]:select(2, k))
        end
      end
    end
  end
  local order = #columns
  local matrix = numlua.stack(columns, 2):reshape({ count, order })
  local output_shape = {}
  for axis = 1, #shape do output_shape[axis] = shape[axis] end
  output_shape[#output_shape + 1] = order
  return matrix:reshape(output_shape)
end

function leg_api.legvander2d(x, y, degrees)
  return leg_vander_nd({ x, y }, degrees, "legvander2d")
end

function leg_api.legvander3d(x, y, z, degrees)
  return leg_vander_nd({ x, y, z }, degrees, "legvander3d")
end

local function leg_grid_axis(value, name)
  local axis = cheb_point(value, name)
  if axis:dim() == 0 then axis = axis:reshape({ 1 }) end
  if axis:dim() ~= 1 then
    error("numlua.polynomial.legendre." .. name ..
      ": grid axes must be 1-D", 2)
  end
  return axis
end

function leg_api.leggrid2d(x, y, coefficients)
  local c = leg_coefficient_tensor(coefficients, "leggrid2d", 2)
  local ax = leg_grid_axis(x, "leggrid2d")
  local ay = leg_grid_axis(y, "leggrid2d")
  local vx = leg_api.legvander(ax, c:size(1) - 1)
  local vy = leg_api.legvander(ay, c:size(2) - 1)
  local result = torch.zeros({ ax:size(1), ay:size(1) },
    { dtype = "float64" })
  for i = 1, c:size(1) do
    local column_x = vx:select(2, i):reshape({ ax:size(1), 1 })
    for j = 1, c:size(2) do
      local coefficient = c:get(i, j)
      if coefficient ~= 0 then
        local column_y = vy:select(2, j):reshape({ 1, ay:size(1) })
        result = result:add(column_x:mul(column_y):mul(coefficient))
      end
    end
  end
  return result
end

function leg_api.leggrid3d(x, y, z, coefficients)
  local c = leg_coefficient_tensor(coefficients, "leggrid3d", 3)
  local ax = leg_grid_axis(x, "leggrid3d")
  local ay = leg_grid_axis(y, "leggrid3d")
  local az = leg_grid_axis(z, "leggrid3d")
  local vx = leg_api.legvander(ax, c:size(1) - 1)
  local vy = leg_api.legvander(ay, c:size(2) - 1)
  local vz = leg_api.legvander(az, c:size(3) - 1)
  local result = torch.zeros({ ax:size(1), ay:size(1), az:size(1) },
    { dtype = "float64" })
  for i = 1, c:size(1) do
    local column_x = vx:select(2, i):reshape({ ax:size(1), 1, 1 })
    for j = 1, c:size(2) do
      local partial = column_x:mul(
        vy:select(2, j):reshape({ 1, ay:size(1), 1 }))
      for k = 1, c:size(3) do
        local coefficient = c:get(i, j, k)
        if coefficient ~= 0 then
          local column_z = vz:select(2, k):reshape({ 1, 1, az:size(1) })
          result = result:add(partial:mul(column_z):mul(coefficient))
        end
      end
    end
  end
  return result
end
end

local function leg_eval_scalar(coefficients, x)
  local p0, result = 1, coefficients[1]
  if #coefficients >= 2 then
    local p1 = x
    result = result + coefficients[2] * p1
    for degree = 1, #coefficients - 2 do
      local next = ((2 * degree + 1) * x * p1 - degree * p0) /
        (degree + 1)
      result = result + coefficients[degree + 2] * next
      p0, p1 = p1, next
    end
  end
  return result
end

function leg_api.legder(coefficients, m, scl)
  if numlua._poly_util.is_complex(coefficients) then
    local prefix = "numlua.polynomial.legendre.legder"
    local c = numlua._poly_util.pairs(coefficients, prefix)
    m = m == nil and 1 or m
    if type(m) ~= "number" or m ~= m or m % 1 ~= 0 or m < 0 then
      error(prefix .. ": m must be a non-negative integer", 2)
    end
    scl = scl == nil and 1 or scl
    if type(scl) ~= "number" then
      error(prefix .. ": scl must be a number", 2)
    end
    for _ = 1, m do
      if #c <= 1 then
        c = { { 0, 0 } }
      else
        local result = {}
        for index = 1, #c - 1 do result[index] = { 0, 0 } end
        for index = 2, #c do
          local degree = index - 1
          local coefficient = c[index]
          for target = degree - 1, 0, -2 do
            numlua._poly_util.add_scaled(result, target + 1, coefficient,
              2 * target + 1)
          end
        end
        c = result
      end
      numlua._poly_util.scale_all(c, scl)
    end
    return numlua._poly_util.tensor(c, true)
  end
  local c = leg_values(coefficients, "legder")
  m = m == nil and 1 or m
  if type(m) ~= "number" or m ~= m or m % 1 ~= 0 or m < 0 then
    error("numlua.polynomial.legendre.legder: m must be a non-negative " ..
      "integer", 2)
  end
  scl = scl == nil and 1 or scl
  if type(scl) ~= "number" then
    error("numlua.polynomial.legendre.legder: scl must be a number", 2)
  end
  for _ = 1, m do
    if #c <= 1 then
      c = { 0 }
    else
      local result = {}
      for index = 1, #c - 1 do result[index] = 0 end
      for index = 2, #c do
        local degree = index - 1
        local coefficient = c[index]
        for target = degree - 1, 0, -2 do
          result[target + 1] = result[target + 1] +
            coefficient * (2 * target + 1)
        end
      end
      c = result
    end
    for index = 1, #c do c[index] = c[index] * scl end
  end
  return torch.tensor(c, { dtype = "float64" })
end

local function leg_integrate_once(coefficients)
  local result = {}
  for index = 1, #coefficients + 1 do result[index] = 0 end
  for index = 1, #coefficients do
    local degree = index - 1
    local coefficient = coefficients[index]
    if degree == 0 then
      result[2] = result[2] + coefficient
    else
      local denominator = 2 * degree + 1
      result[degree + 2] = result[degree + 2] + coefficient / denominator
      result[degree] = result[degree] - coefficient / denominator
    end
  end
  return result
end

function leg_api.legint(coefficients, m, k, lbnd, scl)
  if numlua._poly_util.is_complex(coefficients) then
    local prefix = "numlua.polynomial.legendre.legint"
    local c = numlua._poly_util.pairs(coefficients, prefix)
    m = m == nil and 1 or m
    if type(m) ~= "number" or m ~= m or m % 1 ~= 0 or m < 0 then
      error(prefix .. ": m must be a non-negative integer", 2)
    end
    local constants = {}
    if type(k) == "table" then
      for index = 1, m do constants[index] = k[index] or 0 end
    elseif k ~= nil then
      if type(k) ~= "number" then
        error(prefix .. ": k must be a number, table, or nil", 2)
      end
      for index = 1, m do constants[index] = k end
    else
      for index = 1, m do constants[index] = 0 end
    end
    for index = 1, m do
      if type(constants[index]) ~= "number" then
        error(prefix .. ": k entries must be numbers", 2)
      end
    end
    lbnd = lbnd == nil and 0 or lbnd
    if type(lbnd) ~= "number" then
      error(prefix .. ": lbnd must be a number", 2)
    end
    scl = scl == nil and 1 or scl
    if type(scl) ~= "number" then
      error(prefix .. ": scl must be a number", 2)
    end
    for step = 1, m do
      local result = {}
      for index = 1, #c + 1 do result[index] = { 0, 0 } end
      for index = 1, #c do
        local degree = index - 1
        local coefficient = c[index]
        if degree == 0 then
          numlua._poly_util.add_scaled(result, 2, coefficient, 1)
        else
          local denominator = 2 * degree + 1
          numlua._poly_util.add_scaled(result, degree + 2, coefficient,
            1 / denominator)
          numlua._poly_util.add_scaled(result, degree, coefficient,
            -1 / denominator)
        end
      end
      c = result
      numlua._poly_util.scale_all(c, scl)
      local current = numlua._poly_util.eval_at(leg_api.legval, lbnd, c)
      c[1][1] = c[1][1] + constants[step] - current[1]
      c[1][2] = c[1][2] - current[2]
    end
    return numlua._poly_util.tensor(c, true)
  end
  local c = leg_values(coefficients, "legint")
  m = m == nil and 1 or m
  if type(m) ~= "number" or m ~= m or m % 1 ~= 0 or m < 0 then
    error("numlua.polynomial.legendre.legint: m must be a non-negative " ..
      "integer", 2)
  end
  local constants = {}
  if type(k) == "table" then
    for index = 1, m do constants[index] = k[index] or 0 end
  elseif k ~= nil then
    if type(k) ~= "number" then
      error("numlua.polynomial.legendre.legint: k must be a number, " ..
        "table, or nil", 2)
    end
    for index = 1, m do constants[index] = k end
  else
    for index = 1, m do constants[index] = 0 end
  end
  lbnd = lbnd == nil and 0 or lbnd
  if type(lbnd) ~= "number" then
    error("numlua.polynomial.legendre.legint: lbnd must be a number", 2)
  end
  scl = scl == nil and 1 or scl
  if type(scl) ~= "number" then
    error("numlua.polynomial.legendre.legint: scl must be a number", 2)
  end
  for step = 1, m do
    c = leg_integrate_once(c)
    for index = 1, #c do c[index] = c[index] * scl end
    local target = constants[step]
    local current = leg_eval_scalar(c, lbnd)
    c[1] = c[1] + (target - current)
  end
  return torch.tensor(c, { dtype = "float64" })
end

function leg_api.legline(offset, scale)
  local complex_line = numlua._poly_util.line_complex(
    offset, scale, "numlua.polynomial.legendre.legline", "same")
  if complex_line ~= nil then return complex_line end
  if type(offset) ~= "number" or offset ~= offset or offset == math.huge or
      offset == -math.huge then
    error("numlua.polynomial.legendre.legline: off must be finite", 2)
  end
  if type(scale) ~= "number" or scale ~= scale or scale == math.huge or
      scale == -math.huge then
    error("numlua.polynomial.legendre.legline: scl must be finite", 2)
  end
  if scale == 0 then
    return torch.tensor({ offset }, { dtype = "float64" })
  end
  return torch.tensor({ offset, scale }, { dtype = "float64" })
end

function leg_api.legtrim(coefficients, tol)
  if numlua._poly_util.is_complex(coefficients) then
    return numlua._poly_util.trim(coefficients, "numlua.polynomial.legendre.legtrim", tol)
  end
  local c = leg_values(coefficients, "legtrim")
  tol = tol == nil and 0 or tol
  if type(tol) ~= "number" or tol < 0 then
    error("numlua.polynomial.legendre.legtrim: tol must be non-negative", 2)
  end
  return torch.tensor(leg_trim_values(c, tol), { dtype = "float64" })
end

function leg_api.legmul(left, right)
  if numlua._poly_util.is_complex(left) or numlua._poly_util.is_complex(right) then
    local prefix = "numlua.polynomial.legendre.mul"
    local a = leg_api.leg2poly(left)
    local b = leg_api.leg2poly(right)
    if not (a.is_complex and a:is_complex()) then a = a:to("complex128") end
    if not (b.is_complex and b:is_complex()) then b = b:to("complex128") end
    local pa = numlua._poly_util.pairs(a, prefix)
    local pb = numlua._poly_util.pairs(b, prefix)
    local result = {}
    for index = 1, #pa + #pb - 1 do result[index] = { 0, 0 } end
    for i = 1, #pa do
      for j = 1, #pb do
        local product = numlua._poly_util.multiply_pair(pa[i], pb[j])
        numlua._poly_util.add_scaled(result, i + j - 1, product, 1)
      end
    end
    return leg_api.poly2leg(numlua._poly_util.tensor(result, true))
  end
  local a = leg_api.leg2poly(left):totable()
  local b = leg_api.leg2poly(right):totable()
  local result = {}
  for index = 1, #a + #b - 1 do result[index] = 0 end
  for i = 1, #a do
    for j = 1, #b do
      result[i + j - 1] = result[i + j - 1] + a[i] * b[j]
    end
  end
  return leg_api.poly2leg(result)
end

function leg_api.legdiv(left, right)
  if numlua._poly_util.is_complex(left) or numlua._poly_util.is_complex(right) then
    local prefix = "numlua.polynomial.legendre.div"
    local a = leg_api.leg2poly(left)
    local b = leg_api.leg2poly(right)
    if not (a.is_complex and a:is_complex()) then a = a:to("complex128") end
    if not (b.is_complex and b:is_complex()) then b = b:to("complex128") end
    local pb = numlua._poly_util.pairs(b, prefix)
    local nonzero = false
    for index = 1, #pb do
      if not numlua._poly_util.is_zero_pair(pb[index]) then
        nonzero = true
        break
      end
    end
    if not nonzero then error(prefix .. ": division by zero", 2) end
    local quotient, remainder = numlua.polydiv(
      numlua.flip(a, 1), numlua.flip(b, 1))
    return leg_api.poly2leg(numlua.flip(quotient, 1)),
      leg_api.poly2leg(numlua.flip(remainder, 1))
  end
  local a = leg_api.leg2poly(left):totable()
  local b = leg_api.leg2poly(right):totable()
  local nonzero = false
  for index = 1, #b do
    if b[index] ~= 0 then nonzero = true break end
  end
  if not nonzero then
    error("numlua.polynomial.legendre.legdiv: division by zero", 2)
  end
  local function reversed(values)
    local result = {}
    for index = #values, 1, -1 do result[#result + 1] = values[index] end
    return result
  end
  local quotient, remainder = numlua.polydiv(reversed(a), reversed(b))
  return leg_api.poly2leg(reversed(quotient:totable())),
    leg_api.poly2leg(reversed(remainder:totable()))
end

function leg_api.legpow(coefficients, power, maxpower)
  if numlua._poly_util.is_complex(coefficients) then
    local prefix = "numlua.polynomial.legendre.pow"
    local _ = numlua._poly_util.pairs(coefficients, prefix)
    if type(power) ~= "number" or power ~= power or power % 1 ~= 0 or
        power < 0 then
      error(prefix .. ": power must be a non-negative integer", 2)
    end
    if maxpower == nil then maxpower = 16 end
    if type(maxpower) ~= "number" or maxpower ~= maxpower or
        maxpower % 1 ~= 0 or maxpower < 0 then
      error(prefix .. ": maxpower must be a non-negative integer or nil", 2)
    end
    if power > maxpower then error(prefix .. ": power is too large", 2) end
    local result = numlua._poly_util.tensor({ { 1, 0 } }, true)
    local base = coefficients:to("complex128")
    for _ = 1, power do result = leg_api.legmul(result, base) end
    return result
  end
  local c = leg_values(coefficients, "legpow")
  if type(power) ~= "number" or power ~= power or power % 1 ~= 0 or
      power < 0 then
    error("numlua.polynomial.legendre.legpow: power must be a " ..
      "non-negative integer", 2)
  end
  if maxpower == nil then maxpower = 16 end
  if type(maxpower) ~= "number" or maxpower ~= maxpower or
      maxpower % 1 ~= 0 or maxpower < 0 then
    error("numlua.polynomial.legendre.legpow: maxpower must be a " ..
      "non-negative integer or nil", 2)
  end
  if power > maxpower then
    error("numlua.polynomial.legendre.legpow: power is too large", 2)
  end
  local result = torch.tensor({ 1 }, { dtype = "float64" })
  local base = torch.tensor(c, { dtype = "float64" })
  for _ = 1, power do result = leg_api.legmul(result, base) end
  return result
end

leg_api.legdomain = torch.tensor({ -1, 1 }, { dtype = "float64" })
leg_api.legzero = torch.tensor({ 0 }, { dtype = "float64" })
leg_api.legone = torch.tensor({ 1 }, { dtype = "float64" })
leg_api.legx = torch.tensor({ 0, 1 }, { dtype = "float64" })

numlua.polynomial = numlua.polynomial or {}
numlua.polynomial.hermite = {}

function numlua.polynomial.hermite.hermval(x, coefficients, tensor)
  local prefix = "numlua.polynomial.hermite.hermval"
  local c
  if torch.is_tensor(coefficients) then
    c = coefficients
  elseif type(coefficients) == "table" then
    local ok, converted = pcall(torch.tensor, coefficients,
      { dtype = "float64" })
    if not ok then
      error(prefix .. ": coefficients are not numeric", 2)
    end
    c = converted
  elseif type(coefficients) == "number" then
    c = torch.tensor(coefficients, { dtype = "float64" })
  else
    error(prefix .. ": coefficients must be a tensor, table, or number", 2)
  end
  if c:dim() == 0 then c = c:reshape({ 1 }) end
  if c:numel() == 0 then
    error(prefix .. ": coefficients must not be empty", 2)
  end
  for axis = 1, c:dim() do
    if c:size(axis) == 0 then
      error(prefix .. ": coefficients must not be empty", 2)
    end
  end
  if tensor ~= nil and type(tensor) ~= "boolean" then
    error(prefix .. ": tensor must be a boolean or nil", 2)
  end
  if tensor == nil then tensor = true end
  local point = cheb_point(x, "hermval")
  local c_complex = c.is_complex and c:is_complex()
  local x_complex = point.is_complex and point:is_complex()
  local dtype = (c_complex or x_complex) and "complex128" or "float64"
  c = c:to(dtype)
  point = point:to(dtype)
  if c:dim() == 1 then
    local p0 = torch.ones_like(point)
    local result = p0:mul(c:select(1, 1))
    if c:size(1) >= 2 then
      local p1 = point:mul(2)
      result = result:add(p1:mul(c:select(1, 2)))
      for degree = 1, c:size(1) - 2 do
        local next = point:mul(p1):mul(2):sub(p0:mul(2 * degree))
        result = result:add(next:mul(c:select(1, degree + 2)))
        p0, p1 = p1, next
      end
    end
    return result
  end
  local degree_count = c:size(1)
  if tensor and point:dim() > 0 then
    local coefficient_shape = {}
    for axis = 2, c:dim() do
      coefficient_shape[#coefficient_shape + 1] = c:size(axis)
    end
    local point_shape = point:sizes()
    local work_shape = {}
    for axis = 1, c:dim() do work_shape[axis] = c:size(axis) end
    for axis = 1, point:dim() do work_shape[#work_shape + 1] = 1 end
    local work = c:reshape(work_shape)
    local full_shape = {}
    for axis = 1, #coefficient_shape do
      full_shape[axis] = coefficient_shape[axis]
    end
    for axis = 1, #point_shape do
      full_shape[#full_shape + 1] = point_shape[axis]
    end
    local ones_full = torch.ones(full_shape, { dtype = dtype })
    local expanded_shape = {}
    for axis = 1, #coefficient_shape do expanded_shape[axis] = 1 end
    for axis = 1, #point_shape do
      expanded_shape[#expanded_shape + 1] = point_shape[axis]
    end
    local x_full = ones_full:mul(point:reshape(expanded_shape))
    local result = work:select(1, 1):mul(ones_full)
    if degree_count >= 2 then
      local p0, p1 = ones_full, x_full:mul(2)
      result = result:add(work:select(1, 2):mul(p1))
      for degree = 1, degree_count - 2 do
        local next = x_full:mul(p1):mul(2):sub(p0:mul(2 * degree))
        result = result:add(work:select(1, degree + 2):mul(next))
        p0, p1 = p1, next
      end
    end
    return result
  end
  local point_ones = torch.ones_like(point)
  local result = c:select(1, 1):mul(point_ones)
  if degree_count >= 2 then
    local p0 = point_ones
    local p1 = point:mul(2)
    result = result:add(c:select(1, 2):mul(p1))
    for degree = 1, degree_count - 2 do
      local next = point:mul(p1):mul(2):sub(p0:mul(2 * degree))
      result = result:add(c:select(1, degree + 2):mul(next))
      p0, p1 = p1, next
    end
  end
  return result
end

function numlua.polynomial.hermite.hermadd(left, right)
  local complex_result = numlua._poly_util.binary(left, right, "numlua.polynomial.hermite.hermadd", false)
  if complex_result ~= nil then return complex_result end
  local prefix = "numlua.polynomial.hermite.hermadd"
  local function values(value)
    if torch.is_tensor(value) then
      if value:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
      if value:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
      return value:to("float64"):totable()
    end
    if type(value) ~= "table" then
      error(prefix .. ": coefficients must be a 1-D tensor or table", 2)
    end
    local ok, converted = pcall(torch.tensor, value, { dtype = "float64" })
    if not ok then error(prefix .. ": coefficients are not numeric", 2) end
    if converted:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
    if converted:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
    return converted:totable()
  end
  local a, b = values(left), values(right)
  local count = math.max(#a, #b)
  local result = {}
  for index = 1, count do
    result[index] = (a[index] or 0) + (b[index] or 0)
  end
  return torch.tensor(result, { dtype = "float64" })
end

function numlua.polynomial.hermite.hermsub(left, right)
  local complex_result = numlua._poly_util.binary(left, right, "numlua.polynomial.hermite.hermsub", true)
  if complex_result ~= nil then return complex_result end
  local prefix = "numlua.polynomial.hermite.hermsub"
  local function values(value)
    if torch.is_tensor(value) then
      if value:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
      if value:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
      return value:to("float64"):totable()
    end
    if type(value) ~= "table" then
      error(prefix .. ": coefficients must be a 1-D tensor or table", 2)
    end
    local ok, converted = pcall(torch.tensor, value, { dtype = "float64" })
    if not ok then error(prefix .. ": coefficients are not numeric", 2) end
    if converted:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
    if converted:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
    return converted:totable()
  end
  local a, b = values(left), values(right)
  local count = math.max(#a, #b)
  local result = {}
  for index = 1, count do
    result[index] = (a[index] or 0) - (b[index] or 0)
  end
  return torch.tensor(result, { dtype = "float64" })
end

function numlua.polynomial.hermite.hermmulx(coefficients)
  local complex_result = numlua._poly_util.is_complex(coefficients)
  if complex_result then
    local prefix = "numlua.polynomial.hermite.hermmulx"
    local c = numlua._poly_util.pairs(coefficients, prefix)
    if #c == 1 and numlua._poly_util.is_zero_pair(c[1]) then
      return numlua._poly_util.tensor({ { 0, 0 } }, true)
    end
    local result = {}
    for index = 1, #c + 1 do result[index] = { 0, 0 } end
    for index = 1, #c do
      local degree = index - 1
      local coefficient = c[index]
      local target = result[degree + 2]
      target[1] = target[1] + coefficient[1] / 2
      target[2] = target[2] + coefficient[2] / 2
      if degree >= 1 then
        local lower = result[degree]
        lower[1] = lower[1] + coefficient[1] * degree
        lower[2] = lower[2] + coefficient[2] * degree
      end
    end
    return numlua._poly_util.tensor(result, true)
  end
  local prefix = "numlua.polynomial.hermite.hermmulx"
  local function values(value)
    if torch.is_tensor(value) then
      if value:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
      if value:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
      return value:to("float64"):totable()
    end
    if type(value) ~= "table" then
      error(prefix .. ": coefficients must be a 1-D tensor or table", 2)
    end
    local ok, converted = pcall(torch.tensor, value, { dtype = "float64" })
    if not ok then error(prefix .. ": coefficients are not numeric", 2) end
    if converted:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
    if converted:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
    return converted:totable()
  end
  local c = values(coefficients)
  if #c == 1 and c[1] == 0 then
    return torch.tensor({ 0 }, { dtype = "float64" })
  end
  local result = {}
  for index = 1, #c + 1 do result[index] = 0 end
  for index = 1, #c do
    local degree = index - 1
    local coefficient = c[index]
    result[degree + 2] = result[degree + 2] + coefficient / 2
    if degree >= 1 then
      result[degree] = result[degree] + coefficient * degree
    end
  end
  return torch.tensor(result, { dtype = "float64" })
end

function numlua.polynomial.hermite.hermvander(x, degree)
  if type(degree) ~= "number" or degree ~= degree or degree % 1 ~= 0 or
      degree < 0 then
    error("numlua.polynomial.hermite.hermvander: deg must be a " ..
      "non-negative integer", 2)
  end
  local point = cheb_point(x, "hermvander")
  local scalar = point:dim() == 0
  if scalar then point = point:reshape({ 1 }) end
  local columns = { torch.ones_like(point) }
  if degree >= 1 then columns[2] = point:mul(2) end
  for index = 1, degree - 1 do
    local next = point:mul(columns[index + 1]):mul(2)
      :sub(columns[index]:mul(2 * index))
    columns[index + 2] = next
  end
  local matrix = numlua.stack(columns, point:dim() + 1)
  if scalar then return matrix:reshape({ degree + 1 }) end
  return matrix
end

function numlua.polynomial.hermite.hermder(coefficients, m, scl)
  if numlua._poly_util.is_complex(coefficients) then
    local prefix = "numlua.polynomial.hermite.hermder"
    local c = numlua._poly_util.pairs(coefficients, prefix)
    m = m == nil and 1 or m
    if type(m) ~= "number" or m ~= m or m % 1 ~= 0 or m < 0 then
      error(prefix .. ": m must be a non-negative integer", 2)
    end
    scl = scl == nil and 1 or scl
    if type(scl) ~= "number" then
      error(prefix .. ": scl must be a number", 2)
    end
    for _ = 1, m do
      if #c <= 1 then
        c = { { 0, 0 } }
      else
        local result = {}
        for index = 1, #c - 1 do result[index] = { 0, 0 } end
        for index = 2, #c do
          local degree = index - 1
          numlua._poly_util.add_scaled(result, index - 1, c[index],
            2 * degree)
        end
        c = result
      end
      numlua._poly_util.scale_all(c, scl)
    end
    return numlua._poly_util.tensor(c, true)
  end
  local prefix = "numlua.polynomial.hermite.hermder"
  local function values(value)
    if torch.is_tensor(value) then
      if value:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
      if value:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
      return value:to("float64"):totable()
    end
    if type(value) ~= "table" then
      error(prefix .. ": coefficients must be a 1-D tensor or table", 2)
    end
    local ok, converted = pcall(torch.tensor, value, { dtype = "float64" })
    if not ok then error(prefix .. ": coefficients are not numeric", 2) end
    if converted:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
    if converted:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
    return converted:totable()
  end
  local c = values(coefficients)
  m = m == nil and 1 or m
  if type(m) ~= "number" or m ~= m or m % 1 ~= 0 or m < 0 then
    error(prefix .. ": m must be a non-negative integer", 2)
  end
  scl = scl == nil and 1 or scl
  if type(scl) ~= "number" then
    error(prefix .. ": scl must be a number", 2)
  end
  for _ = 1, m do
    if #c <= 1 then
      c = { 0 }
    else
      local result = {}
      for index = 1, #c - 1 do result[index] = 0 end
      for index = 2, #c do
        local degree = index - 1
        result[index - 1] = result[index - 1] + c[index] * 2 * degree
      end
      c = result
    end
    for index = 1, #c do c[index] = c[index] * scl end
  end
  return torch.tensor(c, { dtype = "float64" })
end

function numlua.polynomial.hermite.hermint(coefficients, m, k, lbnd, scl)
  if numlua._poly_util.is_complex(coefficients) then
    local prefix = "numlua.polynomial.hermite.hermint"
    local c = numlua._poly_util.pairs(coefficients, prefix)
    m = m == nil and 1 or m
    if type(m) ~= "number" or m ~= m or m % 1 ~= 0 or m < 0 then
      error(prefix .. ": m must be a non-negative integer", 2)
    end
    local constants = {}
    if type(k) == "table" then
      for index = 1, m do constants[index] = k[index] or 0 end
    elseif k ~= nil then
      if type(k) ~= "number" then
        error(prefix .. ": k must be a number, table, or nil", 2)
      end
      for index = 1, m do constants[index] = k end
    else
      for index = 1, m do constants[index] = 0 end
    end
    for index = 1, m do
      if type(constants[index]) ~= "number" then
        error(prefix .. ": k entries must be numbers", 2)
      end
    end
    lbnd = lbnd == nil and 0 or lbnd
    if type(lbnd) ~= "number" then
      error(prefix .. ": lbnd must be a number", 2)
    end
    scl = scl == nil and 1 or scl
    if type(scl) ~= "number" then
      error(prefix .. ": scl must be a number", 2)
    end
    for step = 1, m do
      local result = {}
      for index = 1, #c + 1 do result[index] = { 0, 0 } end
      for index = 1, #c do
        local degree = index - 1
        numlua._poly_util.add_scaled(result, degree + 2, c[index],
          1 / (2 * (degree + 1)))
      end
      c = result
      numlua._poly_util.scale_all(c, scl)
      local current = numlua._poly_util.eval_at(
        numlua.polynomial.hermite.hermval, lbnd, c)
      c[1][1] = c[1][1] + constants[step] - current[1]
      c[1][2] = c[1][2] - current[2]
    end
    return numlua._poly_util.tensor(c, true)
  end
  local prefix = "numlua.polynomial.hermite.hermint"
  local function values(value)
    if torch.is_tensor(value) then
      if value:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
      if value:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
      return value:to("float64"):totable()
    end
    if type(value) ~= "table" then
      error(prefix .. ": coefficients must be a 1-D tensor or table", 2)
    end
    local ok, converted = pcall(torch.tensor, value, { dtype = "float64" })
    if not ok then error(prefix .. ": coefficients are not numeric", 2) end
    if converted:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
    if converted:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
    return converted:totable()
  end
  local function evaluate(c, x)
    local p0, result = 1, c[1]
    if #c >= 2 then
      local p1 = 2 * x
      result = result + c[2] * p1
      for degree = 1, #c - 2 do
        local next = 2 * x * p1 - 2 * degree * p0
        result = result + c[degree + 2] * next
        p0, p1 = p1, next
      end
    end
    return result
  end
  local c = values(coefficients)
  m = m == nil and 1 or m
  if type(m) ~= "number" or m ~= m or m % 1 ~= 0 or m < 0 then
    error(prefix .. ": m must be a non-negative integer", 2)
  end
  local constants = {}
  if type(k) == "table" then
    for index = 1, m do constants[index] = k[index] or 0 end
  elseif k ~= nil then
    if type(k) ~= "number" then
      error(prefix .. ": k must be a number, table, or nil", 2)
    end
    for index = 1, m do constants[index] = k end
  else
    for index = 1, m do constants[index] = 0 end
  end
  lbnd = lbnd == nil and 0 or lbnd
  if type(lbnd) ~= "number" then
    error(prefix .. ": lbnd must be a number", 2)
  end
  scl = scl == nil and 1 or scl
  if type(scl) ~= "number" then
    error(prefix .. ": scl must be a number", 2)
  end
  for step = 1, m do
    local result = {}
    for index = 1, #c + 1 do result[index] = 0 end
    for index = 1, #c do
      local degree = index - 1
      result[degree + 2] = result[degree + 2] +
        c[index] / (2 * (degree + 1))
    end
    c = result
    for index = 1, #c do c[index] = c[index] * scl end
    local target = constants[step]
    local current = evaluate(c, lbnd)
    c[1] = c[1] + (target - current)
  end
  return torch.tensor(c, { dtype = "float64" })
end

function numlua.polynomial.hermite.hermline(offset, scale)
  local complex_line = numlua._poly_util.line_complex(
    offset, scale, "numlua.polynomial.hermite.hermline", "herm")
  if complex_line ~= nil then return complex_line end
  if type(offset) ~= "number" or offset ~= offset or offset == math.huge or
      offset == -math.huge then
    error("numlua.polynomial.hermite.hermline: off must be finite", 2)
  end
  if type(scale) ~= "number" or scale ~= scale or scale == math.huge or
      scale == -math.huge then
    error("numlua.polynomial.hermite.hermline: scl must be finite", 2)
  end
  if scale == 0 then
    return torch.tensor({ offset }, { dtype = "float64" })
  end
  return torch.tensor({ offset, scale / 2 }, { dtype = "float64" })
end

function numlua.polynomial.hermite.hermtrim(coefficients, tol)
  if numlua._poly_util.is_complex(coefficients) then
    return numlua._poly_util.trim(coefficients, "numlua.polynomial.hermite.hermtrim", tol)
  end
  local prefix = "numlua.polynomial.hermite.hermtrim"
  local c
  if torch.is_tensor(coefficients) then
    if coefficients:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
    if coefficients:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
    c = coefficients:to("float64"):totable()
  elseif type(coefficients) == "table" then
    local ok, converted = pcall(torch.tensor, coefficients, { dtype = "float64" })
    if not ok then error(prefix .. ": coefficients are not numeric", 2) end
    if converted:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
    if converted:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
    c = converted:totable()
  else
    error(prefix .. ": coefficients must be a 1-D tensor or table", 2)
  end
  tol = tol == nil and 0 or tol
  if type(tol) ~= "number" or tol < 0 then
    error(prefix .. ": tol must be non-negative", 2)
  end
  local last = #c
  while last > 1 and math.abs(c[last]) <= tol do last = last - 1 end
  local result = {}
  for index = 1, last do result[index] = c[index] end
  return torch.tensor(result, { dtype = "float64" })
end

numlua.polynomial.hermite.hermdomain = torch.tensor({ -1, 1 }, { dtype = "float64" })
numlua.polynomial.hermite.hermzero = torch.tensor({ 0 }, { dtype = "float64" })
numlua.polynomial.hermite.hermone = torch.tensor({ 1 }, { dtype = "float64" })
numlua.polynomial.hermite.hermx = torch.tensor({ 0, 0.5 }, { dtype = "float64" })

function numlua.polynomial.hermite.poly2herm(coefficients)
  if numlua._poly_util.is_complex(coefficients) then
    local prefix = "numlua.polynomial.hermite.poly2herm"
    local c = numlua._poly_util.trim_back(
      numlua._poly_util.pairs(coefficients, prefix), 0)
    local result = { { 0, 0 } }
    for index = #c, 1, -1 do
      result = numlua._poly_util.mulx_pairs("herm", result)
      result[1] = {
        result[1][1] + c[index][1], result[1][2] + c[index][2],
      }
    end
    local trimmed = numlua._poly_util.trim_back(result, 1e-14)
    if #trimmed == 0 then error(prefix .. ": empty result", 2) end
    return numlua._poly_util.tensor(trimmed, true)
  end
  local prefix = "numlua.polynomial.hermite.poly2herm"
  local c = numlua.polynomial.hermite.hermtrim(coefficients, 0):totable()
  local result = { 0 }
  for index = #c, 1, -1 do
    result = numlua.polynomial.hermite.hermmulx(result):totable()
    result[1] = result[1] + c[index]
  end
  local trimmed = numlua.polynomial.hermite.hermtrim(result, 1e-14)
  if trimmed:numel() == 0 then error(prefix .. ": empty result", 2) end
  return trimmed
end

function numlua.polynomial.hermite.herm2poly(coefficients)
  if numlua._poly_util.is_complex(coefficients) then
    local prefix = "numlua.polynomial.hermite.herm2poly"
    local c = numlua._poly_util.trim_back(
      numlua._poly_util.pairs(coefficients, prefix), 0)
    local previous_previous, previous = { 1 }, { 0, 2 }
    local result = {}
    for index = 1, #c do
      local degree = index - 1
      local polynomial
      if degree == 0 then polynomial = { 1 }
      elseif degree == 1 then polynomial = { 0, 2 }
      else
        polynomial = {}
        for position = 1, #previous + 1 do polynomial[position] = 0 end
        for position = 1, #previous do
          polynomial[position + 1] = polynomial[position + 1] +
            2 * previous[position]
        end
        for position = 1, #previous_previous do
          polynomial[position] = polynomial[position] -
            2 * (degree - 1) * previous_previous[position]
        end
        previous_previous, previous = previous, polynomial
      end
      for position = 1, #polynomial do
        if result[position] == nil then result[position] = { 0, 0 } end
        numlua._poly_util.add_scaled(result, position, c[index],
          polynomial[position])
      end
    end
    return numlua._poly_util.tensor(result, true)
  end
  local c = numlua.polynomial.hermite.hermtrim(coefficients, 0):totable()
  local previous_previous = { 1 }
  local previous = { 0, 2 }
  local result = {}
  for index = 1, #c do
    local degree = index - 1
    local polynomial
    if degree == 0 then
      polynomial = { 1 }
    elseif degree == 1 then
      polynomial = { 0, 2 }
    else
      polynomial = {}
      for position = 1, #previous + 1 do polynomial[position] = 0 end
      for position = 1, #previous do
        polynomial[position + 1] = polynomial[position + 1] +
          2 * previous[position]
      end
      for position = 1, #previous_previous do
        polynomial[position] = polynomial[position] -
          2 * (degree - 1) * previous_previous[position]
      end
      previous_previous, previous = previous, polynomial
    end
    for position = 1, #polynomial do
      result[position] = (result[position] or 0) + c[index] * polynomial[position]
    end
  end
  return torch.tensor(result, { dtype = "float64" })
end

function numlua.polynomial.hermite.hermmul(left, right)
  if numlua._poly_util.is_complex(left) or numlua._poly_util.is_complex(right) then
    local prefix = "numlua.polynomial.hermite.mul"
    local a = numlua.polynomial.hermite.herm2poly(left)
    local b = numlua.polynomial.hermite.herm2poly(right)
    if not (a.is_complex and a:is_complex()) then a = a:to("complex128") end
    if not (b.is_complex and b:is_complex()) then b = b:to("complex128") end
    local pa = numlua._poly_util.pairs(a, prefix)
    local pb = numlua._poly_util.pairs(b, prefix)
    local result = {}
    for index = 1, #pa + #pb - 1 do result[index] = { 0, 0 } end
    for i = 1, #pa do
      for j = 1, #pb do
        local product = numlua._poly_util.multiply_pair(pa[i], pb[j])
        numlua._poly_util.add_scaled(result, i + j - 1, product, 1)
      end
    end
    return numlua.polynomial.hermite.poly2herm(numlua._poly_util.tensor(result, true))
  end
  local a = numlua.polynomial.hermite.herm2poly(left):totable()
  local b = numlua.polynomial.hermite.herm2poly(right):totable()
  local result = {}
  for index = 1, #a + #b - 1 do result[index] = 0 end
  for i = 1, #a do
    for j = 1, #b do
      result[i + j - 1] = result[i + j - 1] + a[i] * b[j]
    end
  end
  return numlua.polynomial.hermite.poly2herm(result)
end

function numlua.polynomial.hermite.hermdiv(left, right)
  if numlua._poly_util.is_complex(left) or numlua._poly_util.is_complex(right) then
    local prefix = "numlua.polynomial.hermite.div"
    local a = numlua.polynomial.hermite.herm2poly(left)
    local b = numlua.polynomial.hermite.herm2poly(right)
    if not (a.is_complex and a:is_complex()) then a = a:to("complex128") end
    if not (b.is_complex and b:is_complex()) then b = b:to("complex128") end
    local pb = numlua._poly_util.pairs(b, prefix)
    local nonzero = false
    for index = 1, #pb do
      if not numlua._poly_util.is_zero_pair(pb[index]) then
        nonzero = true
        break
      end
    end
    if not nonzero then error(prefix .. ": division by zero", 2) end
    local quotient, remainder = numlua.polydiv(
      numlua.flip(a, 1), numlua.flip(b, 1))
    return numlua.polynomial.hermite.poly2herm(numlua.flip(quotient, 1)),
      numlua.polynomial.hermite.poly2herm(numlua.flip(remainder, 1))
  end
  local a = numlua.polynomial.hermite.herm2poly(left):totable()
  local b = numlua.polynomial.hermite.herm2poly(right):totable()
  local nonzero = false
  for index = 1, #b do
    if b[index] ~= 0 then nonzero = true break end
  end
  if not nonzero then
    error("numlua.polynomial.hermite.hermdiv: division by zero", 2)
  end
  local function reversed(values)
    local result = {}
    for index = #values, 1, -1 do result[#result + 1] = values[index] end
    return result
  end
  local quotient, remainder = numlua.polydiv(reversed(a), reversed(b))
  return numlua.polynomial.hermite.poly2herm(reversed(quotient:totable())),
    numlua.polynomial.hermite.poly2herm(reversed(remainder:totable()))
end

function numlua.polynomial.hermite.hermpow(coefficients, power, maxpower)
  if numlua._poly_util.is_complex(coefficients) then
    local prefix = "numlua.polynomial.hermite.pow"
    local _ = numlua._poly_util.pairs(coefficients, prefix)
    if type(power) ~= "number" or power ~= power or power % 1 ~= 0 or
        power < 0 then
      error(prefix .. ": power must be a non-negative integer", 2)
    end
    if maxpower == nil then maxpower = 16 end
    if type(maxpower) ~= "number" or maxpower ~= maxpower or
        maxpower % 1 ~= 0 or maxpower < 0 then
      error(prefix .. ": maxpower must be a non-negative integer or nil", 2)
    end
    if power > maxpower then error(prefix .. ": power is too large", 2) end
    local result = numlua._poly_util.tensor({ { 1, 0 } }, true)
    local base = coefficients:to("complex128")
    for _ = 1, power do result = numlua.polynomial.hermite.hermmul(result, base) end
    return result
  end
  local c = numlua.polynomial.hermite.hermtrim(coefficients, 0):totable()
  if type(power) ~= "number" or power ~= power or power % 1 ~= 0 or
      power < 0 then
    error("numlua.polynomial.hermite.hermpow: power must be a " ..
      "non-negative integer", 2)
  end
  if maxpower == nil then maxpower = 16 end
  if type(maxpower) ~= "number" or maxpower ~= maxpower or
      maxpower % 1 ~= 0 or maxpower < 0 then
    error("numlua.polynomial.hermite.hermpow: maxpower must be a " ..
      "non-negative integer or nil", 2)
  end
  if power > maxpower then
    error("numlua.polynomial.hermite.hermpow: power is too large", 2)
  end
  local result = torch.tensor({ 1 }, { dtype = "float64" })
  local base = torch.tensor(c, { dtype = "float64" })
  for _ = 1, power do
    result = numlua.polynomial.hermite.hermmul(result, base)
  end
  return result
end

function numlua.polynomial.hermite.hermfromroots(roots)
  if numlua._poly_util.is_complex(roots) then
    if roots:dim() ~= 1 then
      error("numlua.polynomial.hermite.hermfromroots: roots must be 1-D", 2)
    end
    local ascending = roots:numel() == 0
      and torch.complex(torch.tensor({ 1 }, { dtype = "float64" }),
        torch.tensor({ 0 }, { dtype = "float64" }))
      or numlua.flip(numlua.poly(roots), 1)
    return numlua.polynomial.hermite.poly2herm(ascending)
  end
  local values
  if torch.is_tensor(roots) then
    if roots:dim() ~= 1 then
      error("numlua.polynomial.hermite.hermfromroots: roots must be 1-D",
        2)
    end
    values = roots:to("float64"):totable()
  elseif type(roots) == "table" then
    local ok, converted = pcall(torch.tensor, roots, { dtype = "float64" })
    if not ok then
      error("numlua.polynomial.hermite.hermfromroots: roots are not numeric",
        2)
    end
    if converted:dim() ~= 1 then
      error("numlua.polynomial.hermite.hermfromroots: roots must be 1-D",
        2)
    end
    values = converted:totable()
  else
    error("numlua.polynomial.hermite.hermfromroots: roots must be a " ..
      "1-D tensor or table", 2)
  end
  local polynomial = { 1 }
  for index = 1, #values do
    local factor = { -values[index], 1 }
    local product = {}
    for position = 1, #polynomial + 1 do product[position] = 0 end
    for i = 1, #polynomial do
      for j = 1, #factor do
        product[i + j - 1] = product[i + j - 1] +
          polynomial[i] * factor[j]
      end
    end
    polynomial = product
  end
  return numlua.polynomial.hermite.poly2herm(polynomial)
end

function numlua.polynomial.hermite.hermroots(coefficients)
  local ascending = numlua.polynomial.hermite.herm2poly(coefficients)
  if ascending:numel() < 2 then
    return numlua._poly_util.empty(
      numlua._poly_util.is_complex(ascending))
  end
  return numlua.roots(numlua.flip(ascending, 1))
end

function numlua.polynomial.hermite.hermcompanion(coefficients)
  if numlua._poly_util.is_complex(coefficients) then
    local prefix = "numlua.polynomial.hermite.hermcompanion"
    local c = numlua._poly_util.trim_back(
      numlua._poly_util.pairs(coefficients, prefix), 0)
    if #c < 2 then
      error(prefix .. ": series must have maximum degree of at least 1", 2)
    end
    if #c == 2 then
      if numlua._poly_util.is_zero_pair(c[2]) then
        error(prefix .. ": division by zero", 2)
      end
      local q = numlua._poly_util.divide_pair(c[1], c[2])
      return torch.complex(
        torch.tensor({ { -0.5 * q[1] } }, { dtype = "float64" }),
        torch.tensor({ { -0.5 * q[2] } }, { dtype = "float64" }))
    end
    local n = #c - 1
    local real_matrix, imag_matrix = {}, {}
    for row = 1, n do
      real_matrix[row], imag_matrix[row] = {}, {}
      for column = 1, n do
        real_matrix[row][column], imag_matrix[row][column] = 0, 0
      end
    end
    for offset = 1, n - 1 do
      local value = math.sqrt(0.5 * offset)
      real_matrix[offset][offset + 1] = value
      real_matrix[offset + 1][offset] = value
    end
    local arr = { 1 }
    for k = n - 1, 1, -1 do arr[#arr + 1] = 1 / math.sqrt(2 * k) end
    for index = 2, #arr do arr[index] = arr[index] * arr[index - 1] end
    local scl = {}
    for index = 1, n do scl[index] = arr[n - index + 1] end
    if numlua._poly_util.is_zero_pair(c[n + 1]) then
      error(prefix .. ": division by zero", 2)
    end
    for row = 1, n do
      local q = numlua._poly_util.divide_pair(c[row], c[n + 1])
      local factor = -scl[row] * 0.5
      real_matrix[row][n] = real_matrix[row][n] + q[1] * factor
      imag_matrix[row][n] = imag_matrix[row][n] + q[2] * factor
    end
    return torch.complex(
      torch.tensor(real_matrix, { dtype = "float64" }),
      torch.tensor(imag_matrix, { dtype = "float64" }))
  end
  local c = numlua.polynomial.hermite.hermtrim(coefficients, 0):totable()
  if #c < 2 then
    error("numlua.polynomial.hermite.hermcompanion: series must have " ..
      "maximum degree of at least 1", 2)
  end
  if #c == 2 then
    if c[2] == 0 then
      error("numlua.polynomial.hermite.hermcompanion: division by zero", 2)
    end
    return torch.tensor({ { -0.5 * c[1] / c[2] } },
      { dtype = "float64" })
  end
  local n = #c - 1
  local matrix = {}
  for row = 1, n do
    matrix[row] = {}
    for column = 1, n do matrix[row][column] = 0 end
  end
  for offset = 1, n - 1 do
    local value = math.sqrt(0.5 * offset)
    matrix[offset][offset + 1] = value
    matrix[offset + 1][offset] = value
  end
  local arr = { 1 }
  for k = n - 1, 1, -1 do
    arr[#arr + 1] = 1 / math.sqrt(2 * k)
  end
  for index = 2, #arr do arr[index] = arr[index] * arr[index - 1] end
  local scl = {}
  for index = 1, n do scl[index] = arr[n - index + 1] end
  local denominator = c[n + 1]
  if denominator == 0 then
    error("numlua.polynomial.hermite.hermcompanion: division by zero", 2)
  end
  for row = 1, n do
    matrix[row][n] = matrix[row][n] -
      scl[row] * c[row] / (2 * denominator)
  end
  return torch.tensor(matrix, { dtype = "float64" })
end

function numlua.polynomial.hermite.hermval2d(x, y, coefficients)
  local prefix = "numlua.polynomial.hermite.hermval2d"
  local function coefficient_tensor(value)
    local converted
    if torch.is_tensor(value) then
      converted = value
    elseif type(value) == "table" then
      local ok, result = pcall(torch.tensor, value, { dtype = "float64" })
      if not ok then error(prefix .. ": coefficients are not numeric", 2) end
      converted = result
    elseif type(value) == "number" then
      converted = torch.tensor(value, { dtype = "float64" })
    else
      error(prefix .. ": coefficients must be a tensor, table, or number", 2)
    end
    if converted:dim() > 2 then
      error(prefix .. ": coefficients must have at most 2 dimensions", 2)
    end
    if converted:numel() == 0 then
      error(prefix .. ": coefficients must not be empty", 2)
    end
    for axis = 1, converted:dim() do
      if converted:size(axis) == 0 then
        error(prefix .. ": coefficients must not be empty", 2)
      end
    end
    if converted:dim() < 2 then
      local shape = {}
      for axis = 1, converted:dim() do shape[axis] = converted:size(axis) end
      for axis = converted:dim() + 1, 2 do shape[axis] = 1 end
      converted = converted:reshape(shape)
    end
    return converted:to("float64")
  end
  local c = coefficient_tensor(coefficients)
  local xb = cheb_point(x, "hermval2d")
  local yb = cheb_point(y, "hermval2d")
  xb, yb = numlua.broadcast_arrays(xb, yb)
  local scalar = xb:dim() == 0
  local flat_x = scalar and xb:reshape({ 1 }) or xb:reshape({ xb:numel() })
  local flat_y = scalar and yb:reshape({ 1 }) or yb:reshape({ yb:numel() })
  local vx = numlua.polynomial.hermite.hermvander(flat_x, c:size(1) - 1)
  local vy = numlua.polynomial.hermite.hermvander(flat_y, c:size(2) - 1)
  local result = torch.zeros_like(vx:select(2, 1))
  for i = 1, c:size(1) do
    local column_x = vx:select(2, i)
    for j = 1, c:size(2) do
      local coefficient = c:get(i, j)
      if coefficient ~= 0 then
        result = result:add(column_x:mul(vy:select(2, j)):mul(coefficient))
      end
    end
  end
  if scalar then return result:select(1, 1) end
  return result:reshape(xb:sizes())
end

function numlua.polynomial.hermite.hermval3d(x, y, z, coefficients)
  local prefix = "numlua.polynomial.hermite.hermval3d"
  local function coefficient_tensor(value)
    local converted
    if torch.is_tensor(value) then
      converted = value
    elseif type(value) == "table" then
      local ok, result = pcall(torch.tensor, value, { dtype = "float64" })
      if not ok then error(prefix .. ": coefficients are not numeric", 2) end
      converted = result
    elseif type(value) == "number" then
      converted = torch.tensor(value, { dtype = "float64" })
    else
      error(prefix .. ": coefficients must be a tensor, table, or number", 2)
    end
    if converted:dim() > 3 then
      error(prefix .. ": coefficients must have at most 3 dimensions", 2)
    end
    if converted:numel() == 0 then
      error(prefix .. ": coefficients must not be empty", 2)
    end
    for axis = 1, converted:dim() do
      if converted:size(axis) == 0 then
        error(prefix .. ": coefficients must not be empty", 2)
      end
    end
    if converted:dim() < 3 then
      local shape = {}
      for axis = 1, converted:dim() do shape[axis] = converted:size(axis) end
      for axis = converted:dim() + 1, 3 do shape[axis] = 1 end
      converted = converted:reshape(shape)
    end
    return converted:to("float64")
  end
  local c = coefficient_tensor(coefficients)
  local xb = cheb_point(x, "hermval3d")
  local yb = cheb_point(y, "hermval3d")
  local zb = cheb_point(z, "hermval3d")
  xb, yb = numlua.broadcast_arrays(xb, yb)
  xb, zb = numlua.broadcast_arrays(xb, zb)
  local scalar = xb:dim() == 0
  local flat_x = scalar and xb:reshape({ 1 }) or xb:reshape({ xb:numel() })
  local flat_y = scalar and yb:reshape({ 1 }) or yb:reshape({ yb:numel() })
  local flat_z = scalar and zb:reshape({ 1 }) or zb:reshape({ zb:numel() })
  local vx = numlua.polynomial.hermite.hermvander(flat_x, c:size(1) - 1)
  local vy = numlua.polynomial.hermite.hermvander(flat_y, c:size(2) - 1)
  local vz = numlua.polynomial.hermite.hermvander(flat_z, c:size(3) - 1)
  local result = torch.zeros_like(vx:select(2, 1))
  for i = 1, c:size(1) do
    local column_x = vx:select(2, i)
    for j = 1, c:size(2) do
      local partial = column_x:mul(vy:select(2, j))
      for k = 1, c:size(3) do
        local coefficient = c:get(i, j, k)
        if coefficient ~= 0 then
          result = result:add(partial:mul(vz:select(2, k)):mul(coefficient))
        end
      end
    end
  end
  if scalar then return result:select(1, 1) end
  return result:reshape(xb:sizes())
end

function numlua.polynomial.hermite.hermvalnd(points, coefficients)
  local prefix = "numlua.polynomial.hermite.hermvalnd"
  local function coefficient_tensor(value, dimensions)
    local converted
    if torch.is_tensor(value) then
      converted = value
    elseif type(value) == "table" then
      local ok, result = pcall(torch.tensor, value, { dtype = "float64" })
      if not ok then error(prefix .. ": coefficients are not numeric", 2) end
      converted = result
    elseif type(value) == "number" then
      converted = torch.tensor(value, { dtype = "float64" })
    else
      error(prefix .. ": coefficients must be a tensor, table, or number", 2)
    end
    if converted:dim() > dimensions then
      error(prefix .. ": coefficients must have at most " .. dimensions ..
        " dimensions", 2)
    end
    if converted:numel() == 0 then
      error(prefix .. ": coefficients must not be empty", 2)
    end
    for axis = 1, converted:dim() do
      if converted:size(axis) == 0 then
        error(prefix .. ": coefficients must not be empty", 2)
      end
    end
    if converted:dim() < dimensions then
      local shape = {}
      for axis = 1, converted:dim() do shape[axis] = converted:size(axis) end
      for axis = converted:dim() + 1, dimensions do shape[axis] = 1 end
      converted = converted:reshape(shape)
    end
    return converted:to("float64")
  end
  if type(points) ~= "table" or #points == 0 then
    error(prefix .. " expects a non-empty table of points", 2)
  end
  local dimensions = #points
  local c = coefficient_tensor(coefficients, dimensions)
  local converted, shape = {}, nil
  local all_scalar = true
  for index = 1, dimensions do
    local point = cheb_point(points[index], "hermvalnd")
    if point:dim() == 0 then
      point = point:reshape({ 1 })
    else
      all_scalar = false
    end
    if shape == nil then
      shape = point:sizes()
    else
      if point:dim() ~= #shape then
        error(prefix .. ": points must have the same shape", 2)
      end
      for axis = 1, #shape do
        if point:size(axis) ~= shape[axis] then
          error(prefix .. ": points must have the same shape", 2)
        end
      end
    end
    converted[index] = point
  end
  local count = 1
  for axis = 1, #shape do count = count * shape[axis] end
  local vanders = {}
  for index = 1, dimensions do
    local flat = converted[index]:reshape({ count })
    vanders[index] = numlua.polynomial.hermite.hermvander(flat,
      c:size(index) - 1)
  end
  local result = torch.zeros_like(vanders[1]:select(2, 1))
  local indices = {}
  local function visit(axis, weight)
    if axis > dimensions then
      local coefficient = c:get(unpack(indices, 1, dimensions))
      if coefficient ~= 0 then result = result:add(weight:mul(coefficient)) end
      return
    end
    local vand = vanders[axis]
    for index = 1, c:size(axis) do
      indices[axis] = index
      visit(axis + 1, weight:mul(vand:select(2, index)))
    end
  end
  visit(1, torch.ones_like(vanders[1]:select(2, 1)))
  if all_scalar then return result:select(1, 1) end
  return result:reshape(shape)
end

function numlua.polynomial.hermite.hermvander2d(x, y, degrees)
  local prefix = "numlua.polynomial.hermite.hermvander2d"
  if type(degrees) ~= "table" or #degrees ~= 2 then
    error(prefix .. ": deg must be a table with 2 entries", 2)
  end
  for index = 1, 2 do
    local degree = degrees[index]
    if type(degree) ~= "number" or degree ~= degree or degree % 1 ~= 0 or
        degree < 0 then
      error(prefix .. ": deg entries must be non-negative integers", 2)
    end
  end
  local xb = cheb_point(x, "hermvander2d")
  local yb = cheb_point(y, "hermvander2d")
  if xb:dim() == 0 then xb = xb:reshape({ 1 }) end
  if yb:dim() == 0 then yb = yb:reshape({ 1 }) end
  if xb:dim() ~= yb:dim() then
    error(prefix .. ": points must have the same shape", 2)
  end
  for axis = 1, xb:dim() do
    if xb:size(axis) ~= yb:size(axis) then
      error(prefix .. ": points must have the same shape", 2)
    end
  end
  local shape = xb:sizes()
  local count = xb:numel()
  local vx = numlua.polynomial.hermite.hermvander(xb:reshape({ count }),
    degrees[1]):reshape({ count, degrees[1] + 1 })
  local vy = numlua.polynomial.hermite.hermvander(yb:reshape({ count }),
    degrees[2]):reshape({ count, degrees[2] + 1 })
  local columns = {}
  for i = 1, degrees[1] + 1 do
    local column_x = vx:select(2, i)
    for j = 1, degrees[2] + 1 do
      columns[#columns + 1] = column_x:mul(vy:select(2, j))
    end
  end
  local order = #columns
  local matrix = numlua.stack(columns, 2):reshape({ count, order })
  local output_shape = {}
  for axis = 1, #shape do output_shape[axis] = shape[axis] end
  output_shape[#output_shape + 1] = order
  return matrix:reshape(output_shape)
end

function numlua.polynomial.hermite.hermvander3d(x, y, z, degrees)
  local prefix = "numlua.polynomial.hermite.hermvander3d"
  if type(degrees) ~= "table" or #degrees ~= 3 then
    error(prefix .. ": deg must be a table with 3 entries", 2)
  end
  for index = 1, 3 do
    local degree = degrees[index]
    if type(degree) ~= "number" or degree ~= degree or degree % 1 ~= 0 or
        degree < 0 then
      error(prefix .. ": deg entries must be non-negative integers", 2)
    end
  end
  local xb = cheb_point(x, "hermvander3d")
  local yb = cheb_point(y, "hermvander3d")
  local zb = cheb_point(z, "hermvander3d")
  if xb:dim() == 0 then xb = xb:reshape({ 1 }) end
  if yb:dim() == 0 then yb = yb:reshape({ 1 }) end
  if zb:dim() == 0 then zb = zb:reshape({ 1 }) end
  if xb:dim() ~= yb:dim() or xb:dim() ~= zb:dim() then
    error(prefix .. ": points must have the same shape", 2)
  end
  for axis = 1, xb:dim() do
    if xb:size(axis) ~= yb:size(axis) or xb:size(axis) ~= zb:size(axis) then
      error(prefix .. ": points must have the same shape", 2)
    end
  end
  local shape = xb:sizes()
  local count = xb:numel()
  local vx = numlua.polynomial.hermite.hermvander(xb:reshape({ count }),
    degrees[1]):reshape({ count, degrees[1] + 1 })
  local vy = numlua.polynomial.hermite.hermvander(yb:reshape({ count }),
    degrees[2]):reshape({ count, degrees[2] + 1 })
  local vz = numlua.polynomial.hermite.hermvander(zb:reshape({ count }),
    degrees[3]):reshape({ count, degrees[3] + 1 })
  local columns = {}
  for i = 1, degrees[1] + 1 do
    local column_x = vx:select(2, i)
    for j = 1, degrees[2] + 1 do
      local partial = column_x:mul(vy:select(2, j))
      for k = 1, degrees[3] + 1 do
        columns[#columns + 1] = partial:mul(vz:select(2, k))
      end
    end
  end
  local order = #columns
  local matrix = numlua.stack(columns, 2):reshape({ count, order })
  local output_shape = {}
  for axis = 1, #shape do output_shape[axis] = shape[axis] end
  output_shape[#output_shape + 1] = order
  return matrix:reshape(output_shape)
end

function numlua.polynomial.hermite.hermgrid2d(x, y, coefficients)
  local prefix = "numlua.polynomial.hermite.hermgrid2d"
  local function coefficient_tensor(value)
    local converted
    if torch.is_tensor(value) then
      converted = value
    elseif type(value) == "table" then
      local ok, result = pcall(torch.tensor, value, { dtype = "float64" })
      if not ok then error(prefix .. ": coefficients are not numeric", 2) end
      converted = result
    elseif type(value) == "number" then
      converted = torch.tensor(value, { dtype = "float64" })
    else
      error(prefix .. ": coefficients must be a tensor, table, or number", 2)
    end
    if converted:dim() > 2 then
      error(prefix .. ": coefficients must have at most 2 dimensions", 2)
    end
    if converted:numel() == 0 then
      error(prefix .. ": coefficients must not be empty", 2)
    end
    for axis = 1, converted:dim() do
      if converted:size(axis) == 0 then
        error(prefix .. ": coefficients must not be empty", 2)
      end
    end
    if converted:dim() < 2 then
      local shape = {}
      for axis = 1, converted:dim() do shape[axis] = converted:size(axis) end
      for axis = converted:dim() + 1, 2 do shape[axis] = 1 end
      converted = converted:reshape(shape)
    end
    return converted:to("float64")
  end
  local function grid_axis(value)
    local axis = cheb_point(value, "hermgrid2d")
    if axis:dim() == 0 then axis = axis:reshape({ 1 }) end
    if axis:dim() ~= 1 then
      error(prefix .. ": grid axes must be 1-D", 2)
    end
    return axis
  end
  local c = coefficient_tensor(coefficients)
  local ax, ay = grid_axis(x), grid_axis(y)
  local vx = numlua.polynomial.hermite.hermvander(ax, c:size(1) - 1)
  local vy = numlua.polynomial.hermite.hermvander(ay, c:size(2) - 1)
  local result = torch.zeros({ ax:size(1), ay:size(1) },
    { dtype = "float64" })
  for i = 1, c:size(1) do
    local column_x = vx:select(2, i):reshape({ ax:size(1), 1 })
    for j = 1, c:size(2) do
      local coefficient = c:get(i, j)
      if coefficient ~= 0 then
        local column_y = vy:select(2, j):reshape({ 1, ay:size(1) })
        result = result:add(column_x:mul(column_y):mul(coefficient))
      end
    end
  end
  return result
end

function numlua.polynomial.hermite.hermgrid3d(x, y, z, coefficients)
  local prefix = "numlua.polynomial.hermite.hermgrid3d"
  local function coefficient_tensor(value)
    local converted
    if torch.is_tensor(value) then
      converted = value
    elseif type(value) == "table" then
      local ok, result = pcall(torch.tensor, value, { dtype = "float64" })
      if not ok then error(prefix .. ": coefficients are not numeric", 2) end
      converted = result
    elseif type(value) == "number" then
      converted = torch.tensor(value, { dtype = "float64" })
    else
      error(prefix .. ": coefficients must be a tensor, table, or number", 2)
    end
    if converted:dim() > 3 then
      error(prefix .. ": coefficients must have at most 3 dimensions", 2)
    end
    if converted:numel() == 0 then
      error(prefix .. ": coefficients must not be empty", 2)
    end
    for axis = 1, converted:dim() do
      if converted:size(axis) == 0 then
        error(prefix .. ": coefficients must not be empty", 2)
      end
    end
    if converted:dim() < 3 then
      local shape = {}
      for axis = 1, converted:dim() do shape[axis] = converted:size(axis) end
      for axis = converted:dim() + 1, 3 do shape[axis] = 1 end
      converted = converted:reshape(shape)
    end
    return converted:to("float64")
  end
  local function grid_axis(value)
    local axis = cheb_point(value, "hermgrid3d")
    if axis:dim() == 0 then axis = axis:reshape({ 1 }) end
    if axis:dim() ~= 1 then
      error(prefix .. ": grid axes must be 1-D", 2)
    end
    return axis
  end
  local c = coefficient_tensor(coefficients)
  local ax, ay, az = grid_axis(x), grid_axis(y), grid_axis(z)
  local vx = numlua.polynomial.hermite.hermvander(ax, c:size(1) - 1)
  local vy = numlua.polynomial.hermite.hermvander(ay, c:size(2) - 1)
  local vz = numlua.polynomial.hermite.hermvander(az, c:size(3) - 1)
  local result = torch.zeros({ ax:size(1), ay:size(1), az:size(1) },
    { dtype = "float64" })
  for i = 1, c:size(1) do
    local column_x = vx:select(2, i):reshape({ ax:size(1), 1, 1 })
    for j = 1, c:size(2) do
      local partial = column_x:mul(
        vy:select(2, j):reshape({ 1, ay:size(1), 1 }))
      for k = 1, c:size(3) do
        local coefficient = c:get(i, j, k)
        if coefficient ~= 0 then
          local column_z = vz:select(2, k):reshape({ 1, 1, az:size(1) })
          result = result:add(partial:mul(column_z):mul(coefficient))
        end
      end
    end
  end
  return result
end

function numlua.polynomial.hermite.hermweight(x)
  local point = cheb_point(x, "hermweight")
  return torch.zeros_like(point):sub(point:mul(point)):exp()
end

function numlua.polynomial.hermite.hermgauss(degree)
  if type(degree) ~= "number" or degree ~= degree or degree % 1 ~= 0 or
      degree < 1 then
    error("numlua.polynomial.hermite.hermgauss: deg must be a positive " ..
      "integer", 2)
  end
  if degree == 1 then
    return torch.tensor({ 0 }, { dtype = "float64" }),
      torch.tensor({ math.sqrt(math.pi) }, { dtype = "float64" })
  end
  local matrix = {}
  for row = 1, degree do
    matrix[row] = {}
    for column = 1, degree do matrix[row][column] = 0 end
  end
  for index = 1, degree - 1 do
    local value = math.sqrt(index / 2)
    matrix[index][index + 1] = value
    matrix[index + 1][index] = value
  end
  local tensor_matrix = torch.tensor(matrix, { dtype = "float64" })
  local values, vectors = numlua.linalg.eigh(tensor_matrix)
  local weights = {}
  local root_pi = math.sqrt(math.pi)
  for index = 1, degree do
    local component = vectors:get(1, index)
    weights[index] = root_pi * component * component
  end
  return values:to("float64"), torch.tensor(weights, { dtype = "float64" })
end

function numlua.polynomial.hermite.hermfit(x, y, degree, options)
  if type(degree) ~= "number" or degree ~= degree or degree % 1 ~= 0 or
      degree < 0 then
    error("numlua.polynomial.hermite.hermfit: deg must be a " ..
      "non-negative integer", 2)
  end
  if options ~= nil and type(options) ~= "table" then
    error("numlua.polynomial.hermite.hermfit: options must be a table " ..
      "or nil", 2)
  end
  options = options or {}
  for key in pairs(options) do
    if key ~= "w" and key ~= "rcond" and key ~= "full" then
      error("numlua.polynomial.hermite.hermfit: unknown option '" ..
        tostring(key) .. "'", 2)
    end
  end
  local point = cheb_point(x, "hermfit")
  if point:dim() ~= 1 then
    error("numlua.polynomial.hermite.hermfit: x must be 1-D", 2)
  end
  local values = cheb_point(y, "hermfit")
  if values:dim() ~= 1 and values:dim() ~= 2 then
    error("numlua.polynomial.hermite.hermfit: y must be 1-D or 2-D", 2)
  end
  if values:size(1) ~= point:size(1) then
    error("numlua.polynomial.hermite.hermfit: x and y lengths differ", 2)
  end
  local matrix = numlua.polynomial.hermite.hermvander(point, degree)
  if options.w ~= nil then
    local weights = cheb_point(options.w, "hermfit")
    if weights:dim() ~= 1 or weights:size(1) ~= point:size(1) then
      error("numlua.polynomial.hermite.hermfit: w must be 1-D with the " ..
        "same length as x", 2)
    end
    matrix = matrix:mul(weights:reshape({ point:size(1), 1 }))
    if values:dim() == 1 then
      values = values:mul(weights)
    else
      values = values:mul(weights:reshape({ point:size(1), 1 }))
    end
  end
  return numlua._polyfit_solve(matrix, values, options)
end

numlua.polynomial = numlua.polynomial or {}
numlua.polynomial.laguerre = {}

function numlua.polynomial.laguerre.lagval(x, coefficients, tensor)
  local prefix = "numlua.polynomial.laguerre.lagval"
  local c
  if torch.is_tensor(coefficients) then
    c = coefficients
  elseif type(coefficients) == "table" then
    local ok, converted = pcall(torch.tensor, coefficients,
      { dtype = "float64" })
    if not ok then
      error(prefix .. ": coefficients are not numeric", 2)
    end
    c = converted
  elseif type(coefficients) == "number" then
    c = torch.tensor(coefficients, { dtype = "float64" })
  else
    error(prefix .. ": coefficients must be a tensor, table, or number", 2)
  end
  if c:dim() == 0 then c = c:reshape({ 1 }) end
  if c:numel() == 0 then
    error(prefix .. ": coefficients must not be empty", 2)
  end
  for axis = 1, c:dim() do
    if c:size(axis) == 0 then
      error(prefix .. ": coefficients must not be empty", 2)
    end
  end
  if tensor ~= nil and type(tensor) ~= "boolean" then
    error(prefix .. ": tensor must be a boolean or nil", 2)
  end
  if tensor == nil then tensor = true end
  local point = cheb_point(x, "lagval")
  local c_complex = c.is_complex and c:is_complex()
  local x_complex = point.is_complex and point:is_complex()
  local dtype = (c_complex or x_complex) and "complex128" or "float64"
  c = c:to(dtype)
  point = point:to(dtype)
  if c:dim() == 1 then
    local p0 = torch.ones_like(point)
    local result = p0:mul(c:select(1, 1))
    if c:size(1) >= 2 then
      local p1 = p0:sub(point)
      result = result:add(p1:mul(c:select(1, 2)))
      for degree = 1, c:size(1) - 2 do
        local next = p1:mul(2 * degree + 1):sub(point:mul(p1))
          :sub(p0:mul(degree)):div(degree + 1)
        result = result:add(next:mul(c:select(1, degree + 2)))
        p0, p1 = p1, next
      end
    end
    return result
  end
  local degree_count = c:size(1)
  if tensor and point:dim() > 0 then
    local coefficient_shape = {}
    for axis = 2, c:dim() do
      coefficient_shape[#coefficient_shape + 1] = c:size(axis)
    end
    local point_shape = point:sizes()
    local work_shape = {}
    for axis = 1, c:dim() do work_shape[axis] = c:size(axis) end
    for axis = 1, point:dim() do work_shape[#work_shape + 1] = 1 end
    local work = c:reshape(work_shape)
    local full_shape = {}
    for axis = 1, #coefficient_shape do
      full_shape[axis] = coefficient_shape[axis]
    end
    for axis = 1, #point_shape do
      full_shape[#full_shape + 1] = point_shape[axis]
    end
    local ones_full = torch.ones(full_shape, { dtype = dtype })
    local expanded_shape = {}
    for axis = 1, #coefficient_shape do expanded_shape[axis] = 1 end
    for axis = 1, #point_shape do
      expanded_shape[#expanded_shape + 1] = point_shape[axis]
    end
    local x_full = ones_full:mul(point:reshape(expanded_shape))
    local result = work:select(1, 1):mul(ones_full)
    if degree_count >= 2 then
      local p0 = ones_full
      local p1 = ones_full:sub(x_full)
      result = result:add(work:select(1, 2):mul(p1))
      for degree = 1, degree_count - 2 do
        local next = p1:mul(2 * degree + 1):sub(x_full:mul(p1))
          :sub(p0:mul(degree)):div(degree + 1)
        result = result:add(work:select(1, degree + 2):mul(next))
        p0, p1 = p1, next
      end
    end
    return result
  end
  local point_ones = torch.ones_like(point)
  local result = c:select(1, 1):mul(point_ones)
  if degree_count >= 2 then
    local p0 = point_ones
    local p1 = point_ones:sub(point)
    result = result:add(c:select(1, 2):mul(p1))
    for degree = 1, degree_count - 2 do
      local next = p1:mul(2 * degree + 1):sub(point:mul(p1))
        :sub(p0:mul(degree)):div(degree + 1)
      result = result:add(c:select(1, degree + 2):mul(next))
      p0, p1 = p1, next
    end
  end
  return result
end

function numlua.polynomial.laguerre.lagadd(left, right)
  local complex_result = numlua._poly_util.binary(left, right, "numlua.polynomial.laguerre.lagadd", false)
  if complex_result ~= nil then return complex_result end
  local prefix = "numlua.polynomial.laguerre.lagadd"
  local function values(value)
    if torch.is_tensor(value) then
      if value:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
      if value:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
      return value:to("float64"):totable()
    end
    if type(value) ~= "table" then
      error(prefix .. ": coefficients must be a 1-D tensor or table", 2)
    end
    local ok, converted = pcall(torch.tensor, value, { dtype = "float64" })
    if not ok then error(prefix .. ": coefficients are not numeric", 2) end
    if converted:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
    if converted:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
    return converted:totable()
  end
  local a, b = values(left), values(right)
  local count = math.max(#a, #b)
  local result = {}
  for index = 1, count do
    result[index] = (a[index] or 0) + (b[index] or 0)
  end
  return torch.tensor(result, { dtype = "float64" })
end

function numlua.polynomial.laguerre.lagsub(left, right)
  local complex_result = numlua._poly_util.binary(left, right, "numlua.polynomial.laguerre.lagsub", true)
  if complex_result ~= nil then return complex_result end
  local prefix = "numlua.polynomial.laguerre.lagsub"
  local function values(value)
    if torch.is_tensor(value) then
      if value:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
      if value:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
      return value:to("float64"):totable()
    end
    if type(value) ~= "table" then
      error(prefix .. ": coefficients must be a 1-D tensor or table", 2)
    end
    local ok, converted = pcall(torch.tensor, value, { dtype = "float64" })
    if not ok then error(prefix .. ": coefficients are not numeric", 2) end
    if converted:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
    if converted:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
    return converted:totable()
  end
  local a, b = values(left), values(right)
  local count = math.max(#a, #b)
  local result = {}
  for index = 1, count do
    result[index] = (a[index] or 0) - (b[index] or 0)
  end
  return torch.tensor(result, { dtype = "float64" })
end

function numlua.polynomial.laguerre.lagmulx(coefficients)
  if numlua._poly_util.is_complex(coefficients) then
    local prefix = "numlua.polynomial.laguerre.lagmulx"
    local c = numlua._poly_util.pairs(coefficients, prefix)
    if #c == 1 and numlua._poly_util.is_zero_pair(c[1]) then
      return numlua._poly_util.tensor({ { 0, 0 } }, true)
    end
    local result = {}
    for index = 1, #c + 1 do result[index] = { 0, 0 } end
    for index = 1, #c do
      local degree = index - 1
      local coefficient = c[index]
      local same = result[degree + 1]
      same[1] = same[1] + coefficient[1] * (2 * degree + 1)
      same[2] = same[2] + coefficient[2] * (2 * degree + 1)
      local higher = result[degree + 2]
      higher[1] = higher[1] - coefficient[1] * (degree + 1)
      higher[2] = higher[2] - coefficient[2] * (degree + 1)
      if degree >= 1 then
        local lower = result[degree]
        lower[1] = lower[1] - coefficient[1] * degree
        lower[2] = lower[2] - coefficient[2] * degree
      end
    end
    return numlua._poly_util.tensor(result, true)
  end
  local prefix = "numlua.polynomial.laguerre.lagmulx"
  local c
  if torch.is_tensor(coefficients) then
    if coefficients:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
    if coefficients:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
    c = coefficients:to("float64"):totable()
  elseif type(coefficients) == "table" then
    local ok, converted = pcall(torch.tensor, coefficients, { dtype = "float64" })
    if not ok then error(prefix .. ": coefficients are not numeric", 2) end
    if converted:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
    if converted:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
    c = converted:totable()
  else
    error(prefix .. ": coefficients must be a 1-D tensor or table", 2)
  end
  if #c == 1 and c[1] == 0 then
    return torch.tensor({ 0 }, { dtype = "float64" })
  end
  local result = {}
  for index = 1, #c + 1 do result[index] = 0 end
  for index = 1, #c do
    local degree = index - 1
    local coefficient = c[index]
    result[degree + 1] = result[degree + 1] +
      coefficient * (2 * degree + 1)
    result[degree + 2] = result[degree + 2] -
      coefficient * (degree + 1)
    if degree >= 1 then
      result[degree] = result[degree] - coefficient * degree
    end
  end
  return torch.tensor(result, { dtype = "float64" })
end

function numlua.polynomial.laguerre.lagvander(x, degree)
  if type(degree) ~= "number" or degree ~= degree or degree % 1 ~= 0 or
      degree < 0 then
    error("numlua.polynomial.laguerre.lagvander: deg must be a " ..
      "non-negative integer", 2)
  end
  local point = cheb_point(x, "lagvander")
  local scalar = point:dim() == 0
  if scalar then point = point:reshape({ 1 }) end
  local ones = torch.ones_like(point)
  local columns = { ones }
  if degree >= 1 then columns[2] = ones:sub(point) end
  for index = 1, degree - 1 do
    local next = columns[index + 1]:mul(2 * index + 1)
      :sub(point:mul(columns[index + 1]))
      :sub(columns[index]:mul(index)):div(index + 1)
    columns[index + 2] = next
  end
  local matrix = numlua.stack(columns, point:dim() + 1)
  if scalar then return matrix:reshape({ degree + 1 }) end
  return matrix
end

function numlua.polynomial.laguerre.lagtrim(coefficients, tol)
  if numlua._poly_util.is_complex(coefficients) then
    return numlua._poly_util.trim(coefficients, "numlua.polynomial.laguerre.lagtrim", tol)
  end
  local prefix = "numlua.polynomial.laguerre.lagtrim"
  local c
  if torch.is_tensor(coefficients) then
    if coefficients:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
    if coefficients:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
    c = coefficients:to("float64"):totable()
  elseif type(coefficients) == "table" then
    local ok, converted = pcall(torch.tensor, coefficients, { dtype = "float64" })
    if not ok then error(prefix .. ": coefficients are not numeric", 2) end
    if converted:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
    if converted:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
    c = converted:totable()
  else
    error(prefix .. ": coefficients must be a 1-D tensor or table", 2)
  end
  tol = tol == nil and 0 or tol
  if type(tol) ~= "number" or tol < 0 then
    error(prefix .. ": tol must be non-negative", 2)
  end
  local last = #c
  while last > 1 and math.abs(c[last]) <= tol do last = last - 1 end
  local result = {}
  for index = 1, last do result[index] = c[index] end
  return torch.tensor(result, { dtype = "float64" })
end

function numlua.polynomial.laguerre.lagder(coefficients, m, scl)
  if numlua._poly_util.is_complex(coefficients) then
    local prefix = "numlua.polynomial.laguerre.lagder"
    local c = numlua._poly_util.trim_back(
      numlua._poly_util.pairs(coefficients, prefix), 0)
    m = m == nil and 1 or m
    if type(m) ~= "number" or m ~= m or m % 1 ~= 0 or m < 0 then
      error(prefix .. ": m must be a non-negative integer", 2)
    end
    scl = scl == nil and 1 or scl
    if type(scl) ~= "number" then
      error(prefix .. ": scl must be a number", 2)
    end
    for _ = 1, m do
      if #c <= 1 then
        c = { { 0, 0 } }
      else
        local result = {}
        for index = 1, #c - 1 do result[index] = { 0, 0 } end
        for index = 2, #c do
          local coefficient = c[index]
          for target = 1, index - 1 do
            numlua._poly_util.add_scaled(result, target, coefficient, -1)
          end
        end
        c = result
      end
      numlua._poly_util.scale_all(c, scl)
    end
    return numlua._poly_util.tensor(c, true)
  end
  local prefix = "numlua.polynomial.laguerre.lagder"
  local c = numlua.polynomial.laguerre.lagtrim(coefficients, 0):totable()
  m = m == nil and 1 or m
  if type(m) ~= "number" or m ~= m or m % 1 ~= 0 or m < 0 then
    error(prefix .. ": m must be a non-negative integer", 2)
  end
  scl = scl == nil and 1 or scl
  if type(scl) ~= "number" then error(prefix .. ": scl must be a number", 2) end
  for _ = 1, m do
    if #c <= 1 then
      c = { 0 }
    else
      local result = {}
      for index = 1, #c - 1 do result[index] = 0 end
      for index = 2, #c do
        local coefficient = c[index]
        for target = 1, index - 1 do
          result[target] = result[target] - coefficient
        end
      end
      c = result
    end
    for index = 1, #c do c[index] = c[index] * scl end
  end
  return torch.tensor(c, { dtype = "float64" })
end

function numlua.polynomial.laguerre.lagint(coefficients, m, k, lbnd, scl)
  if numlua._poly_util.is_complex(coefficients) then
    local prefix = "numlua.polynomial.laguerre.lagint"
    local c = numlua._poly_util.trim_back(
      numlua._poly_util.pairs(coefficients, prefix), 0)
    m = m == nil and 1 or m
    if type(m) ~= "number" or m ~= m or m % 1 ~= 0 or m < 0 then
      error(prefix .. ": m must be a non-negative integer", 2)
    end
    local constants = {}
    if type(k) == "table" then
      for index = 1, m do constants[index] = k[index] or 0 end
    elseif k ~= nil then
      if type(k) ~= "number" then
        error(prefix .. ": k must be a number, table, or nil", 2)
      end
      for index = 1, m do constants[index] = k end
    else
      for index = 1, m do constants[index] = 0 end
    end
    for index = 1, m do
      if type(constants[index]) ~= "number" then
        error(prefix .. ": k entries must be numbers", 2)
      end
    end
    lbnd = lbnd == nil and 0 or lbnd
    if type(lbnd) ~= "number" then
      error(prefix .. ": lbnd must be a number", 2)
    end
    scl = scl == nil and 1 or scl
    if type(scl) ~= "number" then
      error(prefix .. ": scl must be a number", 2)
    end
    for step = 1, m do
      local length = #c
      local result = {}
      for index = 1, length + 1 do result[index] = { 0, 0 } end
      local suffix = { 0, 0 }
      for degree = length - 1, 0, -1 do
        local value = {
          -c[degree + 1][1] - suffix[1],
          -c[degree + 1][2] - suffix[2],
        }
        result[degree + 2] = value
        suffix = { suffix[1] + value[1], suffix[2] + value[2] }
      end
      c = result
      numlua._poly_util.scale_all(c, scl)
      local current = numlua._poly_util.eval_at(
        numlua.polynomial.laguerre.lagval, lbnd, c)
      c[1][1] = c[1][1] + constants[step] - current[1]
      c[1][2] = c[1][2] - current[2]
    end
    return numlua._poly_util.tensor(c, true)
  end
  local prefix = "numlua.polynomial.laguerre.lagint"
  local function evaluate(c, x)
    local p0, result = 1, c[1]
    if #c >= 2 then
      local p1 = 1 - x
      result = result + c[2] * p1
      for degree = 1, #c - 2 do
        local next = (2 * degree + 1 - x) * p1 - degree * p0
        next = next / (degree + 1)
        result = result + c[degree + 2] * next
        p0, p1 = p1, next
      end
    end
    return result
  end
  local c = numlua.polynomial.laguerre.lagtrim(coefficients, 0):totable()
  m = m == nil and 1 or m
  if type(m) ~= "number" or m ~= m or m % 1 ~= 0 or m < 0 then
    error(prefix .. ": m must be a non-negative integer", 2)
  end
  local constants = {}
  if type(k) == "table" then
    for index = 1, m do constants[index] = k[index] or 0 end
  elseif k ~= nil then
    if type(k) ~= "number" then
      error(prefix .. ": k must be a number, table, or nil", 2)
    end
    for index = 1, m do constants[index] = k end
  else
    for index = 1, m do constants[index] = 0 end
  end
  lbnd = lbnd == nil and 0 or lbnd
  if type(lbnd) ~= "number" then error(prefix .. ": lbnd must be a number", 2) end
  scl = scl == nil and 1 or scl
  if type(scl) ~= "number" then error(prefix .. ": scl must be a number", 2) end
  for step = 1, m do
    local length = #c
    local result = {}
    for index = 1, length + 1 do result[index] = 0 end
    local suffix = 0
    for degree = length - 1, 0, -1 do
      local value = -c[degree + 1] - suffix
      result[degree + 2] = value
      suffix = suffix + value
    end
    c = result
    for index = 1, #c do c[index] = c[index] * scl end
    local target = constants[step]
    local current = evaluate(c, lbnd)
    c[1] = c[1] + (target - current)
  end
  return torch.tensor(c, { dtype = "float64" })
end

function numlua.polynomial.laguerre.lagline(offset, scale)
  local complex_line = numlua._poly_util.line_complex(
    offset, scale, "numlua.polynomial.laguerre.lagline", "lag")
  if complex_line ~= nil then return complex_line end
  if type(offset) ~= "number" or offset ~= offset or offset == math.huge or
      offset == -math.huge then
    error("numlua.polynomial.laguerre.lagline: off must be finite", 2)
  end
  if type(scale) ~= "number" or scale ~= scale or scale == math.huge or
      scale == -math.huge then
    error("numlua.polynomial.laguerre.lagline: scl must be finite", 2)
  end
  if scale == 0 then
    return torch.tensor({ offset }, { dtype = "float64" })
  end
  return torch.tensor({ offset + scale, -scale }, { dtype = "float64" })
end

numlua.polynomial.laguerre.lagdomain = torch.tensor({ 0, 1 }, { dtype = "float64" })
numlua.polynomial.laguerre.lagzero = torch.tensor({ 0 }, { dtype = "float64" })
numlua.polynomial.laguerre.lagone = torch.tensor({ 1 }, { dtype = "float64" })
numlua.polynomial.laguerre.lagx = torch.tensor({ 1, -1 }, { dtype = "float64" })

function numlua.polynomial.laguerre.poly2lag(coefficients)
  if numlua._poly_util.is_complex(coefficients) then
    local prefix = "numlua.polynomial.laguerre.poly2lag"
    local c = numlua._poly_util.trim_back(
      numlua._poly_util.pairs(coefficients, prefix), 0)
    local result = { { 0, 0 } }
    for index = #c, 1, -1 do
      result = numlua._poly_util.mulx_pairs("lag", result)
      result[1] = {
        result[1][1] + c[index][1], result[1][2] + c[index][2],
      }
    end
    return numlua._poly_util.tensor(
      numlua._poly_util.trim_back(result, 1e-14), true)
  end
  local c = numlua.polynomial.laguerre.lagtrim(coefficients, 0):totable()
  local result = { 0 }
  for index = #c, 1, -1 do
    result = numlua.polynomial.laguerre.lagmulx(result):totable()
    result[1] = result[1] + c[index]
  end
  return numlua.polynomial.laguerre.lagtrim(result, 1e-14)
end

function numlua.polynomial.laguerre.lag2poly(coefficients)
  if numlua._poly_util.is_complex(coefficients) then
    local prefix = "numlua.polynomial.laguerre.lag2poly"
    local c = numlua._poly_util.trim_back(
      numlua._poly_util.pairs(coefficients, prefix), 0)
    local previous_previous, previous = { 1 }, { 1, -1 }
    local result = {}
    for index = 1, #c do
      local degree = index - 1
      local polynomial
      if degree == 0 then polynomial = { 1 }
      elseif degree == 1 then polynomial = { 1, -1 }
      else
        polynomial = {}
        for position = 1, #previous + 1 do polynomial[position] = 0 end
        for position = 1, #previous do
          polynomial[position] = polynomial[position] +
            (2 * degree - 1) * previous[position] / degree
          polynomial[position + 1] = polynomial[position + 1] -
            previous[position] / degree
        end
        for position = 1, #previous_previous do
          polynomial[position] = polynomial[position] -
            (degree - 1) * previous_previous[position] / degree
        end
        previous_previous, previous = previous, polynomial
      end
      for position = 1, #polynomial do
        if result[position] == nil then result[position] = { 0, 0 } end
        numlua._poly_util.add_scaled(result, position, c[index],
          polynomial[position])
      end
    end
    return numlua._poly_util.tensor(result, true)
  end
  local c = numlua.polynomial.laguerre.lagtrim(coefficients, 0):totable()
  local previous_previous = { 1 }
  local previous = { 1, -1 }
  local result = {}
  for index = 1, #c do
    local degree = index - 1
    local polynomial
    if degree == 0 then
      polynomial = { 1 }
    elseif degree == 1 then
      polynomial = { 1, -1 }
    else
      polynomial = {}
      for position = 1, #previous + 1 do polynomial[position] = 0 end
      for position = 1, #previous do
        polynomial[position] = polynomial[position] +
          (2 * degree - 1) * previous[position] / degree
        polynomial[position + 1] = polynomial[position + 1] -
          previous[position] / degree
      end
      for position = 1, #previous_previous do
        polynomial[position] = polynomial[position] -
          (degree - 1) * previous_previous[position] / degree
      end
      previous_previous, previous = previous, polynomial
    end
    for position = 1, #polynomial do
      result[position] = (result[position] or 0) + c[index] * polynomial[position]
    end
  end
  return torch.tensor(result, { dtype = "float64" })
end

function numlua.polynomial.laguerre.lagmul(left, right)
  if numlua._poly_util.is_complex(left) or numlua._poly_util.is_complex(right) then
    local prefix = "numlua.polynomial.laguerre.mul"
    local a = numlua.polynomial.laguerre.lag2poly(left)
    local b = numlua.polynomial.laguerre.lag2poly(right)
    if not (a.is_complex and a:is_complex()) then a = a:to("complex128") end
    if not (b.is_complex and b:is_complex()) then b = b:to("complex128") end
    local pa = numlua._poly_util.pairs(a, prefix)
    local pb = numlua._poly_util.pairs(b, prefix)
    local result = {}
    for index = 1, #pa + #pb - 1 do result[index] = { 0, 0 } end
    for i = 1, #pa do
      for j = 1, #pb do
        local product = numlua._poly_util.multiply_pair(pa[i], pb[j])
        numlua._poly_util.add_scaled(result, i + j - 1, product, 1)
      end
    end
    return numlua.polynomial.laguerre.poly2lag(numlua._poly_util.tensor(result, true))
  end
  local a = numlua.polynomial.laguerre.lag2poly(left):totable()
  local b = numlua.polynomial.laguerre.lag2poly(right):totable()
  local result = {}
  for index = 1, #a + #b - 1 do result[index] = 0 end
  for i = 1, #a do
    for j = 1, #b do
      result[i + j - 1] = result[i + j - 1] + a[i] * b[j]
    end
  end
  return numlua.polynomial.laguerre.poly2lag(result)
end

function numlua.polynomial.laguerre.lagdiv(left, right)
  if numlua._poly_util.is_complex(left) or numlua._poly_util.is_complex(right) then
    local prefix = "numlua.polynomial.laguerre.div"
    local a = numlua.polynomial.laguerre.lag2poly(left)
    local b = numlua.polynomial.laguerre.lag2poly(right)
    if not (a.is_complex and a:is_complex()) then a = a:to("complex128") end
    if not (b.is_complex and b:is_complex()) then b = b:to("complex128") end
    local pb = numlua._poly_util.pairs(b, prefix)
    local nonzero = false
    for index = 1, #pb do
      if not numlua._poly_util.is_zero_pair(pb[index]) then
        nonzero = true
        break
      end
    end
    if not nonzero then error(prefix .. ": division by zero", 2) end
    local quotient, remainder = numlua.polydiv(
      numlua.flip(a, 1), numlua.flip(b, 1))
    return numlua.polynomial.laguerre.poly2lag(numlua.flip(quotient, 1)),
      numlua.polynomial.laguerre.poly2lag(numlua.flip(remainder, 1))
  end
  local a = numlua.polynomial.laguerre.lag2poly(left):totable()
  local b = numlua.polynomial.laguerre.lag2poly(right):totable()
  local nonzero = false
  for index = 1, #b do
    if b[index] ~= 0 then nonzero = true break end
  end
  if not nonzero then
    error("numlua.polynomial.laguerre.lagdiv: division by zero", 2)
  end
  local function reversed(values)
    local result = {}
    for index = #values, 1, -1 do result[#result + 1] = values[index] end
    return result
  end
  local quotient, remainder = numlua.polydiv(reversed(a), reversed(b))
  return numlua.polynomial.laguerre.poly2lag(reversed(quotient:totable())),
    numlua.polynomial.laguerre.poly2lag(reversed(remainder:totable()))
end

function numlua.polynomial.laguerre.lagpow(coefficients, power, maxpower)
  if numlua._poly_util.is_complex(coefficients) then
    local prefix = "numlua.polynomial.laguerre.pow"
    local _ = numlua._poly_util.pairs(coefficients, prefix)
    if type(power) ~= "number" or power ~= power or power % 1 ~= 0 or
        power < 0 then
      error(prefix .. ": power must be a non-negative integer", 2)
    end
    if maxpower == nil then maxpower = 16 end
    if type(maxpower) ~= "number" or maxpower ~= maxpower or
        maxpower % 1 ~= 0 or maxpower < 0 then
      error(prefix .. ": maxpower must be a non-negative integer or nil", 2)
    end
    if power > maxpower then error(prefix .. ": power is too large", 2) end
    local result = numlua._poly_util.tensor({ { 1, 0 } }, true)
    local base = coefficients:to("complex128")
    for _ = 1, power do result = numlua.polynomial.laguerre.lagmul(result, base) end
    return result
  end
  local c = numlua.polynomial.laguerre.lagtrim(coefficients, 0):totable()
  if type(power) ~= "number" or power ~= power or power % 1 ~= 0 or
      power < 0 then
    error("numlua.polynomial.laguerre.lagpow: power must be a " ..
      "non-negative integer", 2)
  end
  if maxpower == nil then maxpower = 16 end
  if type(maxpower) ~= "number" or maxpower ~= maxpower or
      maxpower % 1 ~= 0 or maxpower < 0 then
    error("numlua.polynomial.laguerre.lagpow: maxpower must be a " ..
      "non-negative integer or nil", 2)
  end
  if power > maxpower then
    error("numlua.polynomial.laguerre.lagpow: power is too large", 2)
  end
  local result = torch.tensor({ 1 }, { dtype = "float64" })
  local base = torch.tensor(c, { dtype = "float64" })
  for _ = 1, power do
    result = numlua.polynomial.laguerre.lagmul(result, base)
  end
  return result
end

function numlua.polynomial.laguerre.lagfromroots(roots)
  if numlua._poly_util.is_complex(roots) then
    if roots:dim() ~= 1 then
      error("numlua.polynomial.laguerre.lagfromroots: roots must be 1-D", 2)
    end
    local ascending = roots:numel() == 0
      and torch.complex(torch.tensor({ 1 }, { dtype = "float64" }),
        torch.tensor({ 0 }, { dtype = "float64" }))
      or numlua.flip(numlua.poly(roots), 1)
    return numlua.polynomial.laguerre.poly2lag(ascending)
  end
  local values
  if torch.is_tensor(roots) then
    if roots:dim() ~= 1 then
      error("numlua.polynomial.laguerre.lagfromroots: roots must be 1-D",
        2)
    end
    values = roots:to("float64"):totable()
  elseif type(roots) == "table" then
    local ok, converted = pcall(torch.tensor, roots, { dtype = "float64" })
    if not ok then
      error("numlua.polynomial.laguerre.lagfromroots: roots are not numeric",
        2)
    end
    if converted:dim() ~= 1 then
      error("numlua.polynomial.laguerre.lagfromroots: roots must be 1-D",
        2)
    end
    values = converted:totable()
  else
    error("numlua.polynomial.laguerre.lagfromroots: roots must be a " ..
      "1-D tensor or table", 2)
  end
  local polynomial = { 1 }
  for index = 1, #values do
    local factor = { -values[index], 1 }
    local product = {}
    for position = 1, #polynomial + 1 do product[position] = 0 end
    for i = 1, #polynomial do
      for j = 1, #factor do
        product[i + j - 1] = product[i + j - 1] +
          polynomial[i] * factor[j]
      end
    end
    polynomial = product
  end
  return numlua.polynomial.laguerre.poly2lag(polynomial)
end

function numlua.polynomial.laguerre.lagroots(coefficients)
  local ascending = numlua.polynomial.laguerre.lag2poly(coefficients)
  if ascending:numel() < 2 then
    return numlua._poly_util.empty(
      numlua._poly_util.is_complex(ascending))
  end
  return numlua.roots(numlua.flip(ascending, 1))
end

function numlua.polynomial.laguerre.lagcompanion(coefficients)
  if numlua._poly_util.is_complex(coefficients) then
    local prefix = "numlua.polynomial.laguerre.lagcompanion"
    local c = numlua._poly_util.trim_back(
      numlua._poly_util.pairs(coefficients, prefix), 0)
    if #c < 2 then
      error(prefix .. ": series must have maximum degree of at least 1", 2)
    end
    if #c == 2 then
      if numlua._poly_util.is_zero_pair(c[2]) then
        error(prefix .. ": division by zero", 2)
      end
      local q = numlua._poly_util.divide_pair(c[1], c[2])
      return torch.complex(
        torch.tensor({ { 1 + q[1] } }, { dtype = "float64" }),
        torch.tensor({ { q[2] } }, { dtype = "float64" }))
    end
    local n = #c - 1
    local real_matrix, imag_matrix = {}, {}
    for row = 1, n do
      real_matrix[row], imag_matrix[row] = {}, {}
      for column = 1, n do
        real_matrix[row][column], imag_matrix[row][column] = 0, 0
      end
    end
    for index = 0, n - 1 do
      real_matrix[index + 1][index + 1] = 2 * index + 1
    end
    for offset = 1, n - 1 do
      real_matrix[offset][offset + 1] = -offset
      real_matrix[offset + 1][offset] = -offset
    end
    if numlua._poly_util.is_zero_pair(c[n + 1]) then
      error(prefix .. ": division by zero", 2)
    end
    for row = 1, n do
      local q = numlua._poly_util.divide_pair(c[row], c[n + 1])
      real_matrix[row][n] = real_matrix[row][n] + q[1] * n
      imag_matrix[row][n] = imag_matrix[row][n] + q[2] * n
    end
    return torch.complex(
      torch.tensor(real_matrix, { dtype = "float64" }),
      torch.tensor(imag_matrix, { dtype = "float64" }))
  end
  local c = numlua.polynomial.laguerre.lagtrim(coefficients, 0):totable()
  if #c < 2 then
    error("numlua.polynomial.laguerre.lagcompanion: series must have " ..
      "maximum degree of at least 1", 2)
  end
  if #c == 2 then
    if c[2] == 0 then
      error("numlua.polynomial.laguerre.lagcompanion: division by zero", 2)
    end
    return torch.tensor({ { 1 + c[1] / c[2] } }, { dtype = "float64" })
  end
  local n = #c - 1
  local matrix = {}
  for row = 1, n do
    matrix[row] = {}
    for column = 1, n do matrix[row][column] = 0 end
  end
  for index = 0, n - 1 do
    matrix[index + 1][index + 1] = 2 * index + 1
  end
  for offset = 1, n - 1 do
    matrix[offset][offset + 1] = -offset
    matrix[offset + 1][offset] = -offset
  end
  local denominator = c[n + 1]
  if denominator == 0 then
    error("numlua.polynomial.laguerre.lagcompanion: division by zero", 2)
  end
  for row = 1, n do
    matrix[row][n] = matrix[row][n] + (c[row] / denominator) * n
  end
  return torch.tensor(matrix, { dtype = "float64" })
end

function numlua.polynomial.laguerre.lagval2d(x, y, coefficients)
  local prefix = "numlua.polynomial.laguerre.lagval2d"
  local function coefficient_tensor(value)
    local converted
    if torch.is_tensor(value) then
      converted = value
    elseif type(value) == "table" then
      local ok, result = pcall(torch.tensor, value, { dtype = "float64" })
      if not ok then error(prefix .. ": coefficients are not numeric", 2) end
      converted = result
    elseif type(value) == "number" then
      converted = torch.tensor(value, { dtype = "float64" })
    else
      error(prefix .. ": coefficients must be a tensor, table, or number", 2)
    end
    if converted:dim() > 2 then
      error(prefix .. ": coefficients must have at most 2 dimensions", 2)
    end
    if converted:numel() == 0 then
      error(prefix .. ": coefficients must not be empty", 2)
    end
    for axis = 1, converted:dim() do
      if converted:size(axis) == 0 then
        error(prefix .. ": coefficients must not be empty", 2)
      end
    end
    if converted:dim() < 2 then
      local shape = {}
      for axis = 1, converted:dim() do shape[axis] = converted:size(axis) end
      for axis = converted:dim() + 1, 2 do shape[axis] = 1 end
      converted = converted:reshape(shape)
    end
    return converted:to("float64")
  end
  local c = coefficient_tensor(coefficients)
  local xb = cheb_point(x, "lagval2d")
  local yb = cheb_point(y, "lagval2d")
  xb, yb = numlua.broadcast_arrays(xb, yb)
  local scalar = xb:dim() == 0
  local flat_x = scalar and xb:reshape({ 1 }) or xb:reshape({ xb:numel() })
  local flat_y = scalar and yb:reshape({ 1 }) or yb:reshape({ yb:numel() })
  local vx = numlua.polynomial.laguerre.lagvander(flat_x, c:size(1) - 1)
  local vy = numlua.polynomial.laguerre.lagvander(flat_y, c:size(2) - 1)
  local result = torch.zeros_like(vx:select(2, 1))
  for i = 1, c:size(1) do
    local column_x = vx:select(2, i)
    for j = 1, c:size(2) do
      local coefficient = c:get(i, j)
      if coefficient ~= 0 then
        result = result:add(column_x:mul(vy:select(2, j)):mul(coefficient))
      end
    end
  end
  if scalar then return result:select(1, 1) end
  return result:reshape(xb:sizes())
end

function numlua.polynomial.laguerre.lagval3d(x, y, z, coefficients)
  local prefix = "numlua.polynomial.laguerre.lagval3d"
  local function coefficient_tensor(value)
    local converted
    if torch.is_tensor(value) then
      converted = value
    elseif type(value) == "table" then
      local ok, result = pcall(torch.tensor, value, { dtype = "float64" })
      if not ok then error(prefix .. ": coefficients are not numeric", 2) end
      converted = result
    elseif type(value) == "number" then
      converted = torch.tensor(value, { dtype = "float64" })
    else
      error(prefix .. ": coefficients must be a tensor, table, or number", 2)
    end
    if converted:dim() > 3 then
      error(prefix .. ": coefficients must have at most 3 dimensions", 2)
    end
    if converted:numel() == 0 then
      error(prefix .. ": coefficients must not be empty", 2)
    end
    for axis = 1, converted:dim() do
      if converted:size(axis) == 0 then
        error(prefix .. ": coefficients must not be empty", 2)
      end
    end
    if converted:dim() < 3 then
      local shape = {}
      for axis = 1, converted:dim() do shape[axis] = converted:size(axis) end
      for axis = converted:dim() + 1, 3 do shape[axis] = 1 end
      converted = converted:reshape(shape)
    end
    return converted:to("float64")
  end
  local c = coefficient_tensor(coefficients)
  local xb = cheb_point(x, "lagval3d")
  local yb = cheb_point(y, "lagval3d")
  local zb = cheb_point(z, "lagval3d")
  xb, yb = numlua.broadcast_arrays(xb, yb)
  xb, zb = numlua.broadcast_arrays(xb, zb)
  local scalar = xb:dim() == 0
  local flat_x = scalar and xb:reshape({ 1 }) or xb:reshape({ xb:numel() })
  local flat_y = scalar and yb:reshape({ 1 }) or yb:reshape({ yb:numel() })
  local flat_z = scalar and zb:reshape({ 1 }) or zb:reshape({ zb:numel() })
  local vx = numlua.polynomial.laguerre.lagvander(flat_x, c:size(1) - 1)
  local vy = numlua.polynomial.laguerre.lagvander(flat_y, c:size(2) - 1)
  local vz = numlua.polynomial.laguerre.lagvander(flat_z, c:size(3) - 1)
  local result = torch.zeros_like(vx:select(2, 1))
  for i = 1, c:size(1) do
    local column_x = vx:select(2, i)
    for j = 1, c:size(2) do
      local partial = column_x:mul(vy:select(2, j))
      for k = 1, c:size(3) do
        local coefficient = c:get(i, j, k)
        if coefficient ~= 0 then
          result = result:add(partial:mul(vz:select(2, k)):mul(coefficient))
        end
      end
    end
  end
  if scalar then return result:select(1, 1) end
  return result:reshape(xb:sizes())
end

function numlua.polynomial.laguerre.lagvalnd(points, coefficients)
  local prefix = "numlua.polynomial.laguerre.lagvalnd"
  local function coefficient_tensor(value, dimensions)
    local converted
    if torch.is_tensor(value) then
      converted = value
    elseif type(value) == "table" then
      local ok, result = pcall(torch.tensor, value, { dtype = "float64" })
      if not ok then error(prefix .. ": coefficients are not numeric", 2) end
      converted = result
    elseif type(value) == "number" then
      converted = torch.tensor(value, { dtype = "float64" })
    else
      error(prefix .. ": coefficients must be a tensor, table, or number", 2)
    end
    if converted:dim() > dimensions then
      error(prefix .. ": coefficients must have at most " .. dimensions ..
        " dimensions", 2)
    end
    if converted:numel() == 0 then
      error(prefix .. ": coefficients must not be empty", 2)
    end
    for axis = 1, converted:dim() do
      if converted:size(axis) == 0 then
        error(prefix .. ": coefficients must not be empty", 2)
      end
    end
    if converted:dim() < dimensions then
      local shape = {}
      for axis = 1, converted:dim() do shape[axis] = converted:size(axis) end
      for axis = converted:dim() + 1, dimensions do shape[axis] = 1 end
      converted = converted:reshape(shape)
    end
    return converted:to("float64")
  end
  if type(points) ~= "table" or #points == 0 then
    error(prefix .. " expects a non-empty table of points", 2)
  end
  local dimensions = #points
  local c = coefficient_tensor(coefficients, dimensions)
  local converted, shape = {}, nil
  local all_scalar = true
  for index = 1, dimensions do
    local point = cheb_point(points[index], "lagvalnd")
    if point:dim() == 0 then
      point = point:reshape({ 1 })
    else
      all_scalar = false
    end
    if shape == nil then
      shape = point:sizes()
    else
      if point:dim() ~= #shape then
        error(prefix .. ": points must have the same shape", 2)
      end
      for axis = 1, #shape do
        if point:size(axis) ~= shape[axis] then
          error(prefix .. ": points must have the same shape", 2)
        end
      end
    end
    converted[index] = point
  end
  local count = 1
  for axis = 1, #shape do count = count * shape[axis] end
  local vanders = {}
  for index = 1, dimensions do
    local flat = converted[index]:reshape({ count })
    vanders[index] = numlua.polynomial.laguerre.lagvander(flat,
      c:size(index) - 1)
  end
  local result = torch.zeros_like(vanders[1]:select(2, 1))
  local indices = {}
  local function visit(axis, weight)
    if axis > dimensions then
      local coefficient = c:get(unpack(indices, 1, dimensions))
      if coefficient ~= 0 then result = result:add(weight:mul(coefficient)) end
      return
    end
    local vand = vanders[axis]
    for index = 1, c:size(axis) do
      indices[axis] = index
      visit(axis + 1, weight:mul(vand:select(2, index)))
    end
  end
  visit(1, torch.ones_like(vanders[1]:select(2, 1)))
  if all_scalar then return result:select(1, 1) end
  return result:reshape(shape)
end

function numlua.polynomial.laguerre.lagvander2d(x, y, degrees)
  local prefix = "numlua.polynomial.laguerre.lagvander2d"
  if type(degrees) ~= "table" or #degrees ~= 2 then
    error(prefix .. ": deg must be a table with 2 entries", 2)
  end
  for index = 1, 2 do
    local degree = degrees[index]
    if type(degree) ~= "number" or degree ~= degree or degree % 1 ~= 0 or
        degree < 0 then
      error(prefix .. ": deg entries must be non-negative integers", 2)
    end
  end
  local xb = cheb_point(x, "lagvander2d")
  local yb = cheb_point(y, "lagvander2d")
  if xb:dim() == 0 then xb = xb:reshape({ 1 }) end
  if yb:dim() == 0 then yb = yb:reshape({ 1 }) end
  if xb:dim() ~= yb:dim() then
    error(prefix .. ": points must have the same shape", 2)
  end
  for axis = 1, xb:dim() do
    if xb:size(axis) ~= yb:size(axis) then
      error(prefix .. ": points must have the same shape", 2)
    end
  end
  local shape = xb:sizes()
  local count = xb:numel()
  local vx = numlua.polynomial.laguerre.lagvander(xb:reshape({ count }),
    degrees[1]):reshape({ count, degrees[1] + 1 })
  local vy = numlua.polynomial.laguerre.lagvander(yb:reshape({ count }),
    degrees[2]):reshape({ count, degrees[2] + 1 })
  local columns = {}
  for i = 1, degrees[1] + 1 do
    local column_x = vx:select(2, i)
    for j = 1, degrees[2] + 1 do
      columns[#columns + 1] = column_x:mul(vy:select(2, j))
    end
  end
  local order = #columns
  local matrix = numlua.stack(columns, 2):reshape({ count, order })
  local output_shape = {}
  for axis = 1, #shape do output_shape[axis] = shape[axis] end
  output_shape[#output_shape + 1] = order
  return matrix:reshape(output_shape)
end

function numlua.polynomial.laguerre.lagvander3d(x, y, z, degrees)
  local prefix = "numlua.polynomial.laguerre.lagvander3d"
  if type(degrees) ~= "table" or #degrees ~= 3 then
    error(prefix .. ": deg must be a table with 3 entries", 2)
  end
  for index = 1, 3 do
    local degree = degrees[index]
    if type(degree) ~= "number" or degree ~= degree or degree % 1 ~= 0 or
        degree < 0 then
      error(prefix .. ": deg entries must be non-negative integers", 2)
    end
  end
  local xb = cheb_point(x, "lagvander3d")
  local yb = cheb_point(y, "lagvander3d")
  local zb = cheb_point(z, "lagvander3d")
  if xb:dim() == 0 then xb = xb:reshape({ 1 }) end
  if yb:dim() == 0 then yb = yb:reshape({ 1 }) end
  if zb:dim() == 0 then zb = zb:reshape({ 1 }) end
  if xb:dim() ~= yb:dim() or xb:dim() ~= zb:dim() then
    error(prefix .. ": points must have the same shape", 2)
  end
  for axis = 1, xb:dim() do
    if xb:size(axis) ~= yb:size(axis) or xb:size(axis) ~= zb:size(axis) then
      error(prefix .. ": points must have the same shape", 2)
    end
  end
  local shape = xb:sizes()
  local count = xb:numel()
  local vx = numlua.polynomial.laguerre.lagvander(xb:reshape({ count }),
    degrees[1]):reshape({ count, degrees[1] + 1 })
  local vy = numlua.polynomial.laguerre.lagvander(yb:reshape({ count }),
    degrees[2]):reshape({ count, degrees[2] + 1 })
  local vz = numlua.polynomial.laguerre.lagvander(zb:reshape({ count }),
    degrees[3]):reshape({ count, degrees[3] + 1 })
  local columns = {}
  for i = 1, degrees[1] + 1 do
    local column_x = vx:select(2, i)
    for j = 1, degrees[2] + 1 do
      local partial = column_x:mul(vy:select(2, j))
      for k = 1, degrees[3] + 1 do
        columns[#columns + 1] = partial:mul(vz:select(2, k))
      end
    end
  end
  local order = #columns
  local matrix = numlua.stack(columns, 2):reshape({ count, order })
  local output_shape = {}
  for axis = 1, #shape do output_shape[axis] = shape[axis] end
  output_shape[#output_shape + 1] = order
  return matrix:reshape(output_shape)
end

function numlua.polynomial.laguerre.laggrid2d(x, y, coefficients)
  local prefix = "numlua.polynomial.laguerre.laggrid2d"
  local function coefficient_tensor(value)
    local converted
    if torch.is_tensor(value) then
      converted = value
    elseif type(value) == "table" then
      local ok, result = pcall(torch.tensor, value, { dtype = "float64" })
      if not ok then error(prefix .. ": coefficients are not numeric", 2) end
      converted = result
    elseif type(value) == "number" then
      converted = torch.tensor(value, { dtype = "float64" })
    else
      error(prefix .. ": coefficients must be a tensor, table, or number", 2)
    end
    if converted:dim() > 2 then
      error(prefix .. ": coefficients must have at most 2 dimensions", 2)
    end
    if converted:numel() == 0 then
      error(prefix .. ": coefficients must not be empty", 2)
    end
    for axis = 1, converted:dim() do
      if converted:size(axis) == 0 then
        error(prefix .. ": coefficients must not be empty", 2)
      end
    end
    if converted:dim() < 2 then
      local shape = {}
      for axis = 1, converted:dim() do shape[axis] = converted:size(axis) end
      for axis = converted:dim() + 1, 2 do shape[axis] = 1 end
      converted = converted:reshape(shape)
    end
    return converted:to("float64")
  end
  local function grid_axis(value)
    local axis = cheb_point(value, "laggrid2d")
    if axis:dim() == 0 then axis = axis:reshape({ 1 }) end
    if axis:dim() ~= 1 then
      error(prefix .. ": grid axes must be 1-D", 2)
    end
    return axis
  end
  local c = coefficient_tensor(coefficients)
  local ax, ay = grid_axis(x), grid_axis(y)
  local vx = numlua.polynomial.laguerre.lagvander(ax, c:size(1) - 1)
  local vy = numlua.polynomial.laguerre.lagvander(ay, c:size(2) - 1)
  local result = torch.zeros({ ax:size(1), ay:size(1) },
    { dtype = "float64" })
  for i = 1, c:size(1) do
    local column_x = vx:select(2, i):reshape({ ax:size(1), 1 })
    for j = 1, c:size(2) do
      local coefficient = c:get(i, j)
      if coefficient ~= 0 then
        local column_y = vy:select(2, j):reshape({ 1, ay:size(1) })
        result = result:add(column_x:mul(column_y):mul(coefficient))
      end
    end
  end
  return result
end

function numlua.polynomial.laguerre.laggrid3d(x, y, z, coefficients)
  local prefix = "numlua.polynomial.laguerre.laggrid3d"
  local function coefficient_tensor(value)
    local converted
    if torch.is_tensor(value) then
      converted = value
    elseif type(value) == "table" then
      local ok, result = pcall(torch.tensor, value, { dtype = "float64" })
      if not ok then error(prefix .. ": coefficients are not numeric", 2) end
      converted = result
    elseif type(value) == "number" then
      converted = torch.tensor(value, { dtype = "float64" })
    else
      error(prefix .. ": coefficients must be a tensor, table, or number", 2)
    end
    if converted:dim() > 3 then
      error(prefix .. ": coefficients must have at most 3 dimensions", 2)
    end
    if converted:numel() == 0 then
      error(prefix .. ": coefficients must not be empty", 2)
    end
    for axis = 1, converted:dim() do
      if converted:size(axis) == 0 then
        error(prefix .. ": coefficients must not be empty", 2)
      end
    end
    if converted:dim() < 3 then
      local shape = {}
      for axis = 1, converted:dim() do shape[axis] = converted:size(axis) end
      for axis = converted:dim() + 1, 3 do shape[axis] = 1 end
      converted = converted:reshape(shape)
    end
    return converted:to("float64")
  end
  local function grid_axis(value)
    local axis = cheb_point(value, "laggrid3d")
    if axis:dim() == 0 then axis = axis:reshape({ 1 }) end
    if axis:dim() ~= 1 then
      error(prefix .. ": grid axes must be 1-D", 2)
    end
    return axis
  end
  local c = coefficient_tensor(coefficients)
  local ax, ay, az = grid_axis(x), grid_axis(y), grid_axis(z)
  local vx = numlua.polynomial.laguerre.lagvander(ax, c:size(1) - 1)
  local vy = numlua.polynomial.laguerre.lagvander(ay, c:size(2) - 1)
  local vz = numlua.polynomial.laguerre.lagvander(az, c:size(3) - 1)
  local result = torch.zeros({ ax:size(1), ay:size(1), az:size(1) },
    { dtype = "float64" })
  for i = 1, c:size(1) do
    local column_x = vx:select(2, i):reshape({ ax:size(1), 1, 1 })
    for j = 1, c:size(2) do
      local partial = column_x:mul(
        vy:select(2, j):reshape({ 1, ay:size(1), 1 }))
      for k = 1, c:size(3) do
        local coefficient = c:get(i, j, k)
        if coefficient ~= 0 then
          local column_z = vz:select(2, k):reshape({ 1, 1, az:size(1) })
          result = result:add(partial:mul(column_z):mul(coefficient))
        end
      end
    end
  end
  return result
end

function numlua.polynomial.laguerre.lagweight(x)
  local point = cheb_point(x, "lagweight")
  return point:neg():exp()
end

function numlua.polynomial.laguerre.laggauss(degree)
  if type(degree) ~= "number" or degree ~= degree or degree % 1 ~= 0 or
      degree < 1 then
    error("numlua.polynomial.laguerre.laggauss: deg must be a positive " ..
      "integer", 2)
  end
  if degree == 1 then
    return torch.tensor({ 1 }, { dtype = "float64" }),
      torch.tensor({ 1 }, { dtype = "float64" })
  end
  local matrix = {}
  for row = 1, degree do
    matrix[row] = {}
    for column = 1, degree do matrix[row][column] = 0 end
  end
  for index = 0, degree - 1 do
    matrix[index + 1][index + 1] = 2 * index + 1
  end
  for index = 1, degree - 1 do
    matrix[index][index + 1] = -index
    matrix[index + 1][index] = -index
  end
  local tensor_matrix = torch.tensor(matrix, { dtype = "float64" })
  local values, vectors = numlua.linalg.eigh(tensor_matrix)
  local weights = {}
  for index = 1, degree do
    local component = vectors:get(1, index)
    weights[index] = component * component
  end
  return values:to("float64"), torch.tensor(weights, { dtype = "float64" })
end

function numlua.polynomial.laguerre.lagfit(x, y, degree, options)
  if type(degree) ~= "number" or degree ~= degree or degree % 1 ~= 0 or
      degree < 0 then
    error("numlua.polynomial.laguerre.lagfit: deg must be a " ..
      "non-negative integer", 2)
  end
  if options ~= nil and type(options) ~= "table" then
    error("numlua.polynomial.laguerre.lagfit: options must be a table " ..
      "or nil", 2)
  end
  options = options or {}
  for key in pairs(options) do
    if key ~= "w" and key ~= "rcond" and key ~= "full" then
      error("numlua.polynomial.laguerre.lagfit: unknown option '" ..
        tostring(key) .. "'", 2)
    end
  end
  local point = cheb_point(x, "lagfit")
  if point:dim() ~= 1 then
    error("numlua.polynomial.laguerre.lagfit: x must be 1-D", 2)
  end
  local values = cheb_point(y, "lagfit")
  if values:dim() ~= 1 and values:dim() ~= 2 then
    error("numlua.polynomial.laguerre.lagfit: y must be 1-D or 2-D", 2)
  end
  if values:size(1) ~= point:size(1) then
    error("numlua.polynomial.laguerre.lagfit: x and y lengths differ", 2)
  end
  local matrix = numlua.polynomial.laguerre.lagvander(point, degree)
  if options.w ~= nil then
    local weights = cheb_point(options.w, "lagfit")
    if weights:dim() ~= 1 or weights:size(1) ~= point:size(1) then
      error("numlua.polynomial.laguerre.lagfit: w must be 1-D with the " ..
        "same length as x", 2)
    end
    matrix = matrix:mul(weights:reshape({ point:size(1), 1 }))
    if values:dim() == 1 then
      values = values:mul(weights)
    else
      values = values:mul(weights:reshape({ point:size(1), 1 }))
    end
  end
  return numlua._polyfit_solve(matrix, values, options)
end

numlua.polynomial = numlua.polynomial or {}
numlua.polynomial.hermite_e = {}

function numlua.polynomial.hermite_e.hermeval(x, coefficients, tensor)
  local prefix = "numlua.polynomial.hermite_e.hermeval"
  local c
  if torch.is_tensor(coefficients) then
    c = coefficients
  elseif type(coefficients) == "table" then
    local ok, converted = pcall(torch.tensor, coefficients,
      { dtype = "float64" })
    if not ok then
      error(prefix .. ": coefficients are not numeric", 2)
    end
    c = converted
  elseif type(coefficients) == "number" then
    c = torch.tensor(coefficients, { dtype = "float64" })
  else
    error(prefix .. ": coefficients must be a tensor, table, or number", 2)
  end
  if c:dim() == 0 then c = c:reshape({ 1 }) end
  if c:numel() == 0 then
    error(prefix .. ": coefficients must not be empty", 2)
  end
  for axis = 1, c:dim() do
    if c:size(axis) == 0 then
      error(prefix .. ": coefficients must not be empty", 2)
    end
  end
  if tensor ~= nil and type(tensor) ~= "boolean" then
    error(prefix .. ": tensor must be a boolean or nil", 2)
  end
  if tensor == nil then tensor = true end
  local point = cheb_point(x, "hermeval")
  local c_complex = c.is_complex and c:is_complex()
  local x_complex = point.is_complex and point:is_complex()
  local dtype = (c_complex or x_complex) and "complex128" or "float64"
  c = c:to(dtype)
  point = point:to(dtype)
  if c:dim() == 1 then
    local p0 = torch.ones_like(point)
    local result = p0:mul(c:select(1, 1))
    if c:size(1) >= 2 then
      local p1 = point:clone()
      result = result:add(p1:mul(c:select(1, 2)))
      for degree = 1, c:size(1) - 2 do
        local next = point:mul(p1):sub(p0:mul(degree))
        result = result:add(next:mul(c:select(1, degree + 2)))
        p0, p1 = p1, next
      end
    end
    return result
  end
  local degree_count = c:size(1)
  if tensor and point:dim() > 0 then
    local coefficient_shape = {}
    for axis = 2, c:dim() do
      coefficient_shape[#coefficient_shape + 1] = c:size(axis)
    end
    local point_shape = point:sizes()
    local work_shape = {}
    for axis = 1, c:dim() do work_shape[axis] = c:size(axis) end
    for axis = 1, point:dim() do work_shape[#work_shape + 1] = 1 end
    local work = c:reshape(work_shape)
    local full_shape = {}
    for axis = 1, #coefficient_shape do
      full_shape[axis] = coefficient_shape[axis]
    end
    for axis = 1, #point_shape do
      full_shape[#full_shape + 1] = point_shape[axis]
    end
    local ones_full = torch.ones(full_shape, { dtype = dtype })
    local expanded_shape = {}
    for axis = 1, #coefficient_shape do expanded_shape[axis] = 1 end
    for axis = 1, #point_shape do
      expanded_shape[#expanded_shape + 1] = point_shape[axis]
    end
    local x_full = ones_full:mul(point:reshape(expanded_shape))
    local result = work:select(1, 1):mul(ones_full)
    if degree_count >= 2 then
      local p0, p1 = ones_full, x_full
      result = result:add(work:select(1, 2):mul(p1))
      for degree = 1, degree_count - 2 do
        local next = x_full:mul(p1):sub(p0:mul(degree))
        result = result:add(work:select(1, degree + 2):mul(next))
        p0, p1 = p1, next
      end
    end
    return result
  end
  local point_ones = torch.ones_like(point)
  local result = c:select(1, 1):mul(point_ones)
  if degree_count >= 2 then
    local p0 = point_ones
    local p1 = point
    result = result:add(c:select(1, 2):mul(p1))
    for degree = 1, degree_count - 2 do
      local next = point:mul(p1):sub(p0:mul(degree))
      result = result:add(c:select(1, degree + 2):mul(next))
      p0, p1 = p1, next
    end
  end
  return result
end

function numlua.polynomial.hermite_e.hermeadd(left, right)
  local complex_result = numlua._poly_util.binary(left, right, "numlua.polynomial.hermite_e.hermeadd", false)
  if complex_result ~= nil then return complex_result end
  local prefix = "numlua.polynomial.hermite_e.hermeadd"
  local function values(value)
    if torch.is_tensor(value) then
      if value:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
      if value:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
      return value:to("float64"):totable()
    end
    if type(value) ~= "table" then
      error(prefix .. ": coefficients must be a 1-D tensor or table", 2)
    end
    local ok, converted = pcall(torch.tensor, value, { dtype = "float64" })
    if not ok then error(prefix .. ": coefficients are not numeric", 2) end
    if converted:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
    if converted:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
    return converted:totable()
  end
  local a, b = values(left), values(right)
  local count = math.max(#a, #b)
  local result = {}
  for index = 1, count do
    result[index] = (a[index] or 0) + (b[index] or 0)
  end
  return torch.tensor(result, { dtype = "float64" })
end

function numlua.polynomial.hermite_e.hermesub(left, right)
  local complex_result = numlua._poly_util.binary(left, right, "numlua.polynomial.hermite_e.hermesub", true)
  if complex_result ~= nil then return complex_result end
  local prefix = "numlua.polynomial.hermite_e.hermesub"
  local function values(value)
    if torch.is_tensor(value) then
      if value:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
      if value:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
      return value:to("float64"):totable()
    end
    if type(value) ~= "table" then
      error(prefix .. ": coefficients must be a 1-D tensor or table", 2)
    end
    local ok, converted = pcall(torch.tensor, value, { dtype = "float64" })
    if not ok then error(prefix .. ": coefficients are not numeric", 2) end
    if converted:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
    if converted:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
    return converted:totable()
  end
  local a, b = values(left), values(right)
  local count = math.max(#a, #b)
  local result = {}
  for index = 1, count do
    result[index] = (a[index] or 0) - (b[index] or 0)
  end
  return torch.tensor(result, { dtype = "float64" })
end

function numlua.polynomial.hermite_e.hermemulx(coefficients)
  if numlua._poly_util.is_complex(coefficients) then
    local prefix = "numlua.polynomial.hermite_e.hermemulx"
    local c = numlua._poly_util.pairs(coefficients, prefix)
    if #c == 1 and numlua._poly_util.is_zero_pair(c[1]) then
      return numlua._poly_util.tensor({ { 0, 0 } }, true)
    end
    local result = {}
    for index = 1, #c + 1 do result[index] = { 0, 0 } end
    for index = 1, #c do
      local degree = index - 1
      local coefficient = c[index]
      local target = result[degree + 2]
      target[1] = target[1] + coefficient[1]
      target[2] = target[2] + coefficient[2]
      if degree >= 1 then
        local lower = result[degree]
        lower[1] = lower[1] + coefficient[1] * degree
        lower[2] = lower[2] + coefficient[2] * degree
      end
    end
    return numlua._poly_util.tensor(result, true)
  end
  local prefix = "numlua.polynomial.hermite_e.hermemulx"
  local c
  if torch.is_tensor(coefficients) then
    if coefficients:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
    if coefficients:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
    c = coefficients:to("float64"):totable()
  elseif type(coefficients) == "table" then
    local ok, converted = pcall(torch.tensor, coefficients, { dtype = "float64" })
    if not ok then error(prefix .. ": coefficients are not numeric", 2) end
    if converted:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
    if converted:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
    c = converted:totable()
  else
    error(prefix .. ": coefficients must be a 1-D tensor or table", 2)
  end
  if #c == 1 and c[1] == 0 then
    return torch.tensor({ 0 }, { dtype = "float64" })
  end
  local result = {}
  for index = 1, #c + 1 do result[index] = 0 end
  for index = 1, #c do
    local degree = index - 1
    local coefficient = c[index]
    result[degree + 2] = result[degree + 2] + coefficient
    if degree >= 1 then
      result[degree] = result[degree] + coefficient * degree
    end
  end
  return torch.tensor(result, { dtype = "float64" })
end

function numlua.polynomial.hermite_e.hermevander(x, degree)
  if type(degree) ~= "number" or degree ~= degree or degree % 1 ~= 0 or
      degree < 0 then
    error("numlua.polynomial.hermite_e.hermevander: deg must be a " ..
      "non-negative integer", 2)
  end
  local point = cheb_point(x, "hermevander")
  local scalar = point:dim() == 0
  if scalar then point = point:reshape({ 1 }) end
  local columns = { torch.ones_like(point) }
  if degree >= 1 then columns[2] = point:clone() end
  for index = 1, degree - 1 do
    local next = point:mul(columns[index + 1])
      :sub(columns[index]:mul(index))
    columns[index + 2] = next
  end
  local matrix = numlua.stack(columns, point:dim() + 1)
  if scalar then return matrix:reshape({ degree + 1 }) end
  return matrix
end

function numlua.polynomial.hermite_e.hermetrim(coefficients, tol)
  if numlua._poly_util.is_complex(coefficients) then
    return numlua._poly_util.trim(coefficients, "numlua.polynomial.hermite_e.hermetrim", tol)
  end
  local prefix = "numlua.polynomial.hermite_e.hermetrim"
  local c
  if torch.is_tensor(coefficients) then
    if coefficients:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
    if coefficients:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
    c = coefficients:to("float64"):totable()
  elseif type(coefficients) == "table" then
    local ok, converted = pcall(torch.tensor, coefficients, { dtype = "float64" })
    if not ok then error(prefix .. ": coefficients are not numeric", 2) end
    if converted:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
    if converted:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
    c = converted:totable()
  else
    error(prefix .. ": coefficients must be a 1-D tensor or table", 2)
  end
  tol = tol == nil and 0 or tol
  if type(tol) ~= "number" or tol < 0 then
    error(prefix .. ": tol must be non-negative", 2)
  end
  local last = #c
  while last > 1 and math.abs(c[last]) <= tol do last = last - 1 end
  local result = {}
  for index = 1, last do result[index] = c[index] end
  return torch.tensor(result, { dtype = "float64" })
end

function numlua.polynomial.hermite_e.hermeder(coefficients, m, scl)
  if numlua._poly_util.is_complex(coefficients) then
    local prefix = "numlua.polynomial.hermite_e.hermeder"
    local c = numlua._poly_util.trim_back(
      numlua._poly_util.pairs(coefficients, prefix), 0)
    m = m == nil and 1 or m
    if type(m) ~= "number" or m ~= m or m % 1 ~= 0 or m < 0 then
      error(prefix .. ": m must be a non-negative integer", 2)
    end
    scl = scl == nil and 1 or scl
    if type(scl) ~= "number" then
      error(prefix .. ": scl must be a number", 2)
    end
    for _ = 1, m do
      if #c <= 1 then
        c = { { 0, 0 } }
      else
        local result = {}
        for index = 1, #c - 1 do result[index] = { 0, 0 } end
        for index = 2, #c do
          local degree = index - 1
          numlua._poly_util.add_scaled(result, index - 1, c[index], degree)
        end
        c = result
      end
      numlua._poly_util.scale_all(c, scl)
    end
    return numlua._poly_util.tensor(c, true)
  end
  local prefix = "numlua.polynomial.hermite_e.hermeder"
  local c = numlua.polynomial.hermite_e.hermetrim(coefficients, 0):totable()
  m = m == nil and 1 or m
  if type(m) ~= "number" or m ~= m or m % 1 ~= 0 or m < 0 then
    error(prefix .. ": m must be a non-negative integer", 2)
  end
  scl = scl == nil and 1 or scl
  if type(scl) ~= "number" then error(prefix .. ": scl must be a number", 2) end
  for _ = 1, m do
    if #c <= 1 then
      c = { 0 }
    else
      local result = {}
      for index = 1, #c - 1 do result[index] = 0 end
      for index = 2, #c do
        local degree = index - 1
        result[index - 1] = result[index - 1] + c[index] * degree
      end
      c = result
    end
    for index = 1, #c do c[index] = c[index] * scl end
  end
  return torch.tensor(c, { dtype = "float64" })
end

function numlua.polynomial.hermite_e.hermeint(coefficients, m, k, lbnd, scl)
  if numlua._poly_util.is_complex(coefficients) then
    local prefix = "numlua.polynomial.hermite_e.hermeint"
    local c = numlua._poly_util.trim_back(
      numlua._poly_util.pairs(coefficients, prefix), 0)
    m = m == nil and 1 or m
    if type(m) ~= "number" or m ~= m or m % 1 ~= 0 or m < 0 then
      error(prefix .. ": m must be a non-negative integer", 2)
    end
    local constants = {}
    if type(k) == "table" then
      for index = 1, m do constants[index] = k[index] or 0 end
    elseif k ~= nil then
      if type(k) ~= "number" then
        error(prefix .. ": k must be a number, table, or nil", 2)
      end
      for index = 1, m do constants[index] = k end
    else
      for index = 1, m do constants[index] = 0 end
    end
    for index = 1, m do
      if type(constants[index]) ~= "number" then
        error(prefix .. ": k entries must be numbers", 2)
      end
    end
    lbnd = lbnd == nil and 0 or lbnd
    if type(lbnd) ~= "number" then
      error(prefix .. ": lbnd must be a number", 2)
    end
    scl = scl == nil and 1 or scl
    if type(scl) ~= "number" then
      error(prefix .. ": scl must be a number", 2)
    end
    for step = 1, m do
      local result = {}
      for index = 1, #c + 1 do result[index] = { 0, 0 } end
      for index = 1, #c do
        local degree = index - 1
        numlua._poly_util.add_scaled(result, degree + 2, c[index],
          1 / (degree + 1))
      end
      c = result
      numlua._poly_util.scale_all(c, scl)
      local current = numlua._poly_util.eval_at(
        numlua.polynomial.hermite_e.hermeval, lbnd, c)
      c[1][1] = c[1][1] + constants[step] - current[1]
      c[1][2] = c[1][2] - current[2]
    end
    return numlua._poly_util.tensor(c, true)
  end
  local prefix = "numlua.polynomial.hermite_e.hermeint"
  local function evaluate(c, x)
    local p0, result = 1, c[1]
    if #c >= 2 then
      local p1 = x
      result = result + c[2] * p1
      for degree = 1, #c - 2 do
        local next = x * p1 - degree * p0
        result = result + c[degree + 2] * next
        p0, p1 = p1, next
      end
    end
    return result
  end
  local c = numlua.polynomial.hermite_e.hermetrim(coefficients, 0):totable()
  m = m == nil and 1 or m
  if type(m) ~= "number" or m ~= m or m % 1 ~= 0 or m < 0 then
    error(prefix .. ": m must be a non-negative integer", 2)
  end
  local constants = {}
  if type(k) == "table" then
    for index = 1, m do constants[index] = k[index] or 0 end
  elseif k ~= nil then
    if type(k) ~= "number" then
      error(prefix .. ": k must be a number, table, or nil", 2)
    end
    for index = 1, m do constants[index] = k end
  else
    for index = 1, m do constants[index] = 0 end
  end
  lbnd = lbnd == nil and 0 or lbnd
  if type(lbnd) ~= "number" then error(prefix .. ": lbnd must be a number", 2) end
  scl = scl == nil and 1 or scl
  if type(scl) ~= "number" then error(prefix .. ": scl must be a number", 2) end
  for step = 1, m do
    local result = {}
    for index = 1, #c + 1 do result[index] = 0 end
    for index = 1, #c do
      local degree = index - 1
      result[degree + 2] = result[degree + 2] +
        c[index] / (degree + 1)
    end
    c = result
    for index = 1, #c do c[index] = c[index] * scl end
    local target = constants[step]
    local current = evaluate(c, lbnd)
    c[1] = c[1] + (target - current)
  end
  return torch.tensor(c, { dtype = "float64" })
end

function numlua.polynomial.hermite_e.hermeline(offset, scale)
  local complex_line = numlua._poly_util.line_complex(
    offset, scale, "numlua.polynomial.hermite_e.hermeline", "same")
  if complex_line ~= nil then return complex_line end
  if type(offset) ~= "number" or offset ~= offset or offset == math.huge or
      offset == -math.huge then
    error("numlua.polynomial.hermite_e.hermeline: off must be finite", 2)
  end
  if type(scale) ~= "number" or scale ~= scale or scale == math.huge or
      scale == -math.huge then
    error("numlua.polynomial.hermite_e.hermeline: scl must be finite", 2)
  end
  if scale == 0 then
    return torch.tensor({ offset }, { dtype = "float64" })
  end
  return torch.tensor({ offset, scale }, { dtype = "float64" })
end

numlua.polynomial.hermite_e.hermedomain = torch.tensor({ -1, 1 }, { dtype = "float64" })
numlua.polynomial.hermite_e.hermezero = torch.tensor({ 0 }, { dtype = "float64" })
numlua.polynomial.hermite_e.hermeone = torch.tensor({ 1 }, { dtype = "float64" })
numlua.polynomial.hermite_e.hermex = torch.tensor({ 0, 1 }, { dtype = "float64" })

function numlua.polynomial.hermite_e.poly2herme(coefficients)
  if numlua._poly_util.is_complex(coefficients) then
    local prefix = "numlua.polynomial.hermite_e.poly2herme"
    local c = numlua._poly_util.trim_back(
      numlua._poly_util.pairs(coefficients, prefix), 0)
    local result = { { 0, 0 } }
    for index = #c, 1, -1 do
      result = numlua._poly_util.mulx_pairs("herme", result)
      result[1] = {
        result[1][1] + c[index][1], result[1][2] + c[index][2],
      }
    end
    return numlua._poly_util.tensor(
      numlua._poly_util.trim_back(result, 1e-14), true)
  end
  local c = numlua.polynomial.hermite_e.hermetrim(coefficients, 0):totable()
  local result = { 0 }
  for index = #c, 1, -1 do
    result = numlua.polynomial.hermite_e.hermemulx(result):totable()
    result[1] = result[1] + c[index]
  end
  return numlua.polynomial.hermite_e.hermetrim(result, 1e-14)
end

function numlua.polynomial.hermite_e.herme2poly(coefficients)
  if numlua._poly_util.is_complex(coefficients) then
    local prefix = "numlua.polynomial.hermite_e.herme2poly"
    local c = numlua._poly_util.trim_back(
      numlua._poly_util.pairs(coefficients, prefix), 0)
    local previous_previous, previous = { 1 }, { 0, 1 }
    local result = {}
    for index = 1, #c do
      local degree = index - 1
      local polynomial
      if degree == 0 then polynomial = { 1 }
      elseif degree == 1 then polynomial = { 0, 1 }
      else
        polynomial = {}
        for position = 1, #previous + 1 do polynomial[position] = 0 end
        for position = 1, #previous do
          polynomial[position + 1] = polynomial[position + 1] +
            previous[position]
        end
        for position = 1, #previous_previous do
          polynomial[position] = polynomial[position] -
            (degree - 1) * previous_previous[position]
        end
        previous_previous, previous = previous, polynomial
      end
      for position = 1, #polynomial do
        if result[position] == nil then result[position] = { 0, 0 } end
        numlua._poly_util.add_scaled(result, position, c[index],
          polynomial[position])
      end
    end
    return numlua._poly_util.tensor(result, true)
  end
  local c = numlua.polynomial.hermite_e.hermetrim(coefficients, 0):totable()
  local previous_previous = { 1 }
  local previous = { 0, 1 }
  local result = {}
  for index = 1, #c do
    local degree = index - 1
    local polynomial
    if degree == 0 then
      polynomial = { 1 }
    elseif degree == 1 then
      polynomial = { 0, 1 }
    else
      polynomial = {}
      for position = 1, #previous + 1 do polynomial[position] = 0 end
      for position = 1, #previous do
        polynomial[position + 1] = polynomial[position + 1] + previous[position]
      end
      for position = 1, #previous_previous do
        polynomial[position] = polynomial[position] -
          (degree - 1) * previous_previous[position]
      end
      previous_previous, previous = previous, polynomial
    end
    for position = 1, #polynomial do
      result[position] = (result[position] or 0) + c[index] * polynomial[position]
    end
  end
  return torch.tensor(result, { dtype = "float64" })
end

function numlua.polynomial.hermite_e.hermemul(left, right)
  if numlua._poly_util.is_complex(left) or numlua._poly_util.is_complex(right) then
    local prefix = "numlua.polynomial.hermite_e.mul"
    local a = numlua.polynomial.hermite_e.herme2poly(left)
    local b = numlua.polynomial.hermite_e.herme2poly(right)
    if not (a.is_complex and a:is_complex()) then a = a:to("complex128") end
    if not (b.is_complex and b:is_complex()) then b = b:to("complex128") end
    local pa = numlua._poly_util.pairs(a, prefix)
    local pb = numlua._poly_util.pairs(b, prefix)
    local result = {}
    for index = 1, #pa + #pb - 1 do result[index] = { 0, 0 } end
    for i = 1, #pa do
      for j = 1, #pb do
        local product = numlua._poly_util.multiply_pair(pa[i], pb[j])
        numlua._poly_util.add_scaled(result, i + j - 1, product, 1)
      end
    end
    return numlua.polynomial.hermite_e.poly2herme(numlua._poly_util.tensor(result, true))
  end
  local a = numlua.polynomial.hermite_e.herme2poly(left):totable()
  local b = numlua.polynomial.hermite_e.herme2poly(right):totable()
  local result = {}
  for index = 1, #a + #b - 1 do result[index] = 0 end
  for i = 1, #a do
    for j = 1, #b do
      result[i + j - 1] = result[i + j - 1] + a[i] * b[j]
    end
  end
  return numlua.polynomial.hermite_e.poly2herme(result)
end

function numlua.polynomial.hermite_e.hermediv(left, right)
  if numlua._poly_util.is_complex(left) or numlua._poly_util.is_complex(right) then
    local prefix = "numlua.polynomial.hermite_e.div"
    local a = numlua.polynomial.hermite_e.herme2poly(left)
    local b = numlua.polynomial.hermite_e.herme2poly(right)
    if not (a.is_complex and a:is_complex()) then a = a:to("complex128") end
    if not (b.is_complex and b:is_complex()) then b = b:to("complex128") end
    local pb = numlua._poly_util.pairs(b, prefix)
    local nonzero = false
    for index = 1, #pb do
      if not numlua._poly_util.is_zero_pair(pb[index]) then
        nonzero = true
        break
      end
    end
    if not nonzero then error(prefix .. ": division by zero", 2) end
    local quotient, remainder = numlua.polydiv(
      numlua.flip(a, 1), numlua.flip(b, 1))
    return numlua.polynomial.hermite_e.poly2herme(numlua.flip(quotient, 1)),
      numlua.polynomial.hermite_e.poly2herme(numlua.flip(remainder, 1))
  end
  local a = numlua.polynomial.hermite_e.herme2poly(left):totable()
  local b = numlua.polynomial.hermite_e.herme2poly(right):totable()
  local nonzero = false
  for index = 1, #b do
    if b[index] ~= 0 then nonzero = true break end
  end
  if not nonzero then
    error("numlua.polynomial.hermite_e.hermediv: division by zero", 2)
  end
  local function reversed(values)
    local result = {}
    for index = #values, 1, -1 do result[#result + 1] = values[index] end
    return result
  end
  local quotient, remainder = numlua.polydiv(reversed(a), reversed(b))
  return numlua.polynomial.hermite_e.poly2herme(reversed(quotient:totable())),
    numlua.polynomial.hermite_e.poly2herme(reversed(remainder:totable()))
end

function numlua.polynomial.hermite_e.hermepow(coefficients, power, maxpower)
  if numlua._poly_util.is_complex(coefficients) then
    local prefix = "numlua.polynomial.hermite_e.pow"
    local _ = numlua._poly_util.pairs(coefficients, prefix)
    if type(power) ~= "number" or power ~= power or power % 1 ~= 0 or
        power < 0 then
      error(prefix .. ": power must be a non-negative integer", 2)
    end
    if maxpower == nil then maxpower = 16 end
    if type(maxpower) ~= "number" or maxpower ~= maxpower or
        maxpower % 1 ~= 0 or maxpower < 0 then
      error(prefix .. ": maxpower must be a non-negative integer or nil", 2)
    end
    if power > maxpower then error(prefix .. ": power is too large", 2) end
    local result = numlua._poly_util.tensor({ { 1, 0 } }, true)
    local base = coefficients:to("complex128")
    for _ = 1, power do result = numlua.polynomial.hermite_e.hermemul(result, base) end
    return result
  end
  local c = numlua.polynomial.hermite_e.hermetrim(coefficients, 0):totable()
  if type(power) ~= "number" or power ~= power or power % 1 ~= 0 or
      power < 0 then
    error("numlua.polynomial.hermite_e.hermepow: power must be a " ..
      "non-negative integer", 2)
  end
  if maxpower == nil then maxpower = 16 end
  if type(maxpower) ~= "number" or maxpower ~= maxpower or
      maxpower % 1 ~= 0 or maxpower < 0 then
    error("numlua.polynomial.hermite_e.hermepow: maxpower must be a " ..
      "non-negative integer or nil", 2)
  end
  if power > maxpower then
    error("numlua.polynomial.hermite_e.hermepow: power is too large", 2)
  end
  local result = torch.tensor({ 1 }, { dtype = "float64" })
  local base = torch.tensor(c, { dtype = "float64" })
  for _ = 1, power do
    result = numlua.polynomial.hermite_e.hermemul(result, base)
  end
  return result
end

function numlua.polynomial.hermite_e.hermefromroots(roots)
  if numlua._poly_util.is_complex(roots) then
    if roots:dim() ~= 1 then
      error("numlua.polynomial.hermite_e.hermefromroots: roots must be 1-D", 2)
    end
    local ascending = roots:numel() == 0
      and torch.complex(torch.tensor({ 1 }, { dtype = "float64" }),
        torch.tensor({ 0 }, { dtype = "float64" }))
      or numlua.flip(numlua.poly(roots), 1)
    return numlua.polynomial.hermite_e.poly2herme(ascending)
  end
  local values
  if torch.is_tensor(roots) then
    if roots:dim() ~= 1 then
      error("numlua.polynomial.hermite_e.hermefromroots: roots must be 1-D",
        2)
    end
    values = roots:to("float64"):totable()
  elseif type(roots) == "table" then
    local ok, converted = pcall(torch.tensor, roots, { dtype = "float64" })
    if not ok then
      error("numlua.polynomial.hermite_e.hermefromroots: roots are not " ..
        "numeric", 2)
    end
    if converted:dim() ~= 1 then
      error("numlua.polynomial.hermite_e.hermefromroots: roots must be 1-D",
        2)
    end
    values = converted:totable()
  else
    error("numlua.polynomial.hermite_e.hermefromroots: roots must be a " ..
      "1-D tensor or table", 2)
  end
  local polynomial = { 1 }
  for index = 1, #values do
    local factor = { -values[index], 1 }
    local product = {}
    for position = 1, #polynomial + 1 do product[position] = 0 end
    for i = 1, #polynomial do
      for j = 1, #factor do
        product[i + j - 1] = product[i + j - 1] +
          polynomial[i] * factor[j]
      end
    end
    polynomial = product
  end
  return numlua.polynomial.hermite_e.poly2herme(polynomial)
end

function numlua.polynomial.hermite_e.hermeroots(coefficients)
  local ascending = numlua.polynomial.hermite_e.herme2poly(coefficients)
  if ascending:numel() < 2 then
    return numlua._poly_util.empty(
      numlua._poly_util.is_complex(ascending))
  end
  return numlua.roots(numlua.flip(ascending, 1))
end

function numlua.polynomial.hermite_e.hermecompanion(coefficients)
  if numlua._poly_util.is_complex(coefficients) then
    local prefix = "numlua.polynomial.hermite_e.hermecompanion"
    local c = numlua._poly_util.trim_back(
      numlua._poly_util.pairs(coefficients, prefix), 0)
    if #c < 2 then
      error(prefix .. ": series must have maximum degree of at least 1", 2)
    end
    if #c == 2 then
      if numlua._poly_util.is_zero_pair(c[2]) then
        error(prefix .. ": division by zero", 2)
      end
      local q = numlua._poly_util.divide_pair(c[1], c[2])
      return torch.complex(
        torch.tensor({ { -q[1] } }, { dtype = "float64" }),
        torch.tensor({ { -q[2] } }, { dtype = "float64" }))
    end
    local n = #c - 1
    local real_matrix, imag_matrix = {}, {}
    for row = 1, n do
      real_matrix[row], imag_matrix[row] = {}, {}
      for column = 1, n do
        real_matrix[row][column], imag_matrix[row][column] = 0, 0
      end
    end
    for offset = 1, n - 1 do
      local value = math.sqrt(offset)
      real_matrix[offset][offset + 1] = value
      real_matrix[offset + 1][offset] = value
    end
    local arr = { 1 }
    for k = n - 1, 1, -1 do arr[#arr + 1] = 1 / math.sqrt(k) end
    for index = 2, #arr do arr[index] = arr[index] * arr[index - 1] end
    local scl = {}
    for index = 1, n do scl[index] = arr[n - index + 1] end
    if numlua._poly_util.is_zero_pair(c[n + 1]) then
      error(prefix .. ": division by zero", 2)
    end
    for row = 1, n do
      local q = numlua._poly_util.divide_pair(c[row], c[n + 1])
      real_matrix[row][n] = real_matrix[row][n] - scl[row] * q[1]
      imag_matrix[row][n] = imag_matrix[row][n] - scl[row] * q[2]
    end
    return torch.complex(
      torch.tensor(real_matrix, { dtype = "float64" }),
      torch.tensor(imag_matrix, { dtype = "float64" }))
  end
  local c = numlua.polynomial.hermite_e.hermetrim(coefficients, 0):totable()
  if #c < 2 then
    error("numlua.polynomial.hermite_e.hermecompanion: series must have " ..
      "maximum degree of at least 1", 2)
  end
  if #c == 2 then
    if c[2] == 0 then
      error("numlua.polynomial.hermite_e.hermecompanion: division by zero",
        2)
    end
    return torch.tensor({ { -c[1] / c[2] } }, { dtype = "float64" })
  end
  local n = #c - 1
  local matrix = {}
  for row = 1, n do
    matrix[row] = {}
    for column = 1, n do matrix[row][column] = 0 end
  end
  for offset = 1, n - 1 do
    local value = math.sqrt(offset)
    matrix[offset][offset + 1] = value
    matrix[offset + 1][offset] = value
  end
  local arr = { 1 }
  for k = n - 1, 1, -1 do
    arr[#arr + 1] = 1 / math.sqrt(k)
  end
  for index = 2, #arr do arr[index] = arr[index] * arr[index - 1] end
  local scl = {}
  for index = 1, n do scl[index] = arr[n - index + 1] end
  local denominator = c[n + 1]
  if denominator == 0 then
    error("numlua.polynomial.hermite_e.hermecompanion: division by zero", 2)
  end
  for row = 1, n do
    matrix[row][n] = matrix[row][n] - scl[row] * c[row] / denominator
  end
  return torch.tensor(matrix, { dtype = "float64" })
end

function numlua.polynomial.hermite_e.hermeval2d(x, y, coefficients)
  local prefix = "numlua.polynomial.hermite_e.hermeval2d"
  local function coefficient_tensor(value)
    local converted
    if torch.is_tensor(value) then
      converted = value
    elseif type(value) == "table" then
      local ok, result = pcall(torch.tensor, value, { dtype = "float64" })
      if not ok then error(prefix .. ": coefficients are not numeric", 2) end
      converted = result
    elseif type(value) == "number" then
      converted = torch.tensor(value, { dtype = "float64" })
    else
      error(prefix .. ": coefficients must be a tensor, table, or number", 2)
    end
    if converted:dim() > 2 then
      error(prefix .. ": coefficients must have at most 2 dimensions", 2)
    end
    if converted:numel() == 0 then
      error(prefix .. ": coefficients must not be empty", 2)
    end
    for axis = 1, converted:dim() do
      if converted:size(axis) == 0 then
        error(prefix .. ": coefficients must not be empty", 2)
      end
    end
    if converted:dim() < 2 then
      local shape = {}
      for axis = 1, converted:dim() do shape[axis] = converted:size(axis) end
      for axis = converted:dim() + 1, 2 do shape[axis] = 1 end
      converted = converted:reshape(shape)
    end
    return converted:to("float64")
  end
  local c = coefficient_tensor(coefficients)
  local xb = cheb_point(x, "hermeval2d")
  local yb = cheb_point(y, "hermeval2d")
  xb, yb = numlua.broadcast_arrays(xb, yb)
  local scalar = xb:dim() == 0
  local flat_x = scalar and xb:reshape({ 1 }) or xb:reshape({ xb:numel() })
  local flat_y = scalar and yb:reshape({ 1 }) or yb:reshape({ yb:numel() })
  local vx = numlua.polynomial.hermite_e.hermevander(flat_x, c:size(1) - 1)
  local vy = numlua.polynomial.hermite_e.hermevander(flat_y, c:size(2) - 1)
  local result = torch.zeros_like(vx:select(2, 1))
  for i = 1, c:size(1) do
    local column_x = vx:select(2, i)
    for j = 1, c:size(2) do
      local coefficient = c:get(i, j)
      if coefficient ~= 0 then
        result = result:add(column_x:mul(vy:select(2, j)):mul(coefficient))
      end
    end
  end
  if scalar then return result:select(1, 1) end
  return result:reshape(xb:sizes())
end

function numlua.polynomial.hermite_e.hermeval3d(x, y, z, coefficients)
  local prefix = "numlua.polynomial.hermite_e.hermeval3d"
  local function coefficient_tensor(value)
    local converted
    if torch.is_tensor(value) then
      converted = value
    elseif type(value) == "table" then
      local ok, result = pcall(torch.tensor, value, { dtype = "float64" })
      if not ok then error(prefix .. ": coefficients are not numeric", 2) end
      converted = result
    elseif type(value) == "number" then
      converted = torch.tensor(value, { dtype = "float64" })
    else
      error(prefix .. ": coefficients must be a tensor, table, or number", 2)
    end
    if converted:dim() > 3 then
      error(prefix .. ": coefficients must have at most 3 dimensions", 2)
    end
    if converted:numel() == 0 then
      error(prefix .. ": coefficients must not be empty", 2)
    end
    for axis = 1, converted:dim() do
      if converted:size(axis) == 0 then
        error(prefix .. ": coefficients must not be empty", 2)
      end
    end
    if converted:dim() < 3 then
      local shape = {}
      for axis = 1, converted:dim() do shape[axis] = converted:size(axis) end
      for axis = converted:dim() + 1, 3 do shape[axis] = 1 end
      converted = converted:reshape(shape)
    end
    return converted:to("float64")
  end
  local c = coefficient_tensor(coefficients)
  local xb = cheb_point(x, "hermeval3d")
  local yb = cheb_point(y, "hermeval3d")
  local zb = cheb_point(z, "hermeval3d")
  xb, yb = numlua.broadcast_arrays(xb, yb)
  xb, zb = numlua.broadcast_arrays(xb, zb)
  local scalar = xb:dim() == 0
  local flat_x = scalar and xb:reshape({ 1 }) or xb:reshape({ xb:numel() })
  local flat_y = scalar and yb:reshape({ 1 }) or yb:reshape({ yb:numel() })
  local flat_z = scalar and zb:reshape({ 1 }) or zb:reshape({ zb:numel() })
  local vx = numlua.polynomial.hermite_e.hermevander(flat_x, c:size(1) - 1)
  local vy = numlua.polynomial.hermite_e.hermevander(flat_y, c:size(2) - 1)
  local vz = numlua.polynomial.hermite_e.hermevander(flat_z, c:size(3) - 1)
  local result = torch.zeros_like(vx:select(2, 1))
  for i = 1, c:size(1) do
    local column_x = vx:select(2, i)
    for j = 1, c:size(2) do
      local partial = column_x:mul(vy:select(2, j))
      for k = 1, c:size(3) do
        local coefficient = c:get(i, j, k)
        if coefficient ~= 0 then
          result = result:add(partial:mul(vz:select(2, k)):mul(coefficient))
        end
      end
    end
  end
  if scalar then return result:select(1, 1) end
  return result:reshape(xb:sizes())
end

function numlua.polynomial.hermite_e.hermevalnd(points, coefficients)
  local prefix = "numlua.polynomial.hermite_e.hermevalnd"
  local function coefficient_tensor(value, dimensions)
    local converted
    if torch.is_tensor(value) then
      converted = value
    elseif type(value) == "table" then
      local ok, result = pcall(torch.tensor, value, { dtype = "float64" })
      if not ok then error(prefix .. ": coefficients are not numeric", 2) end
      converted = result
    elseif type(value) == "number" then
      converted = torch.tensor(value, { dtype = "float64" })
    else
      error(prefix .. ": coefficients must be a tensor, table, or number", 2)
    end
    if converted:dim() > dimensions then
      error(prefix .. ": coefficients must have at most " .. dimensions ..
        " dimensions", 2)
    end
    if converted:numel() == 0 then
      error(prefix .. ": coefficients must not be empty", 2)
    end
    for axis = 1, converted:dim() do
      if converted:size(axis) == 0 then
        error(prefix .. ": coefficients must not be empty", 2)
      end
    end
    if converted:dim() < dimensions then
      local shape = {}
      for axis = 1, converted:dim() do shape[axis] = converted:size(axis) end
      for axis = converted:dim() + 1, dimensions do shape[axis] = 1 end
      converted = converted:reshape(shape)
    end
    return converted:to("float64")
  end
  if type(points) ~= "table" or #points == 0 then
    error(prefix .. " expects a non-empty table of points", 2)
  end
  local dimensions = #points
  local c = coefficient_tensor(coefficients, dimensions)
  local converted, shape = {}, nil
  local all_scalar = true
  for index = 1, dimensions do
    local point = cheb_point(points[index], "hermevalnd")
    if point:dim() == 0 then
      point = point:reshape({ 1 })
    else
      all_scalar = false
    end
    if shape == nil then
      shape = point:sizes()
    else
      if point:dim() ~= #shape then
        error(prefix .. ": points must have the same shape", 2)
      end
      for axis = 1, #shape do
        if point:size(axis) ~= shape[axis] then
          error(prefix .. ": points must have the same shape", 2)
        end
      end
    end
    converted[index] = point
  end
  local count = 1
  for axis = 1, #shape do count = count * shape[axis] end
  local vanders = {}
  for index = 1, dimensions do
    local flat = converted[index]:reshape({ count })
    vanders[index] = numlua.polynomial.hermite_e.hermevander(flat,
      c:size(index) - 1)
  end
  local result = torch.zeros_like(vanders[1]:select(2, 1))
  local indices = {}
  local function visit(axis, weight)
    if axis > dimensions then
      local coefficient = c:get(unpack(indices, 1, dimensions))
      if coefficient ~= 0 then result = result:add(weight:mul(coefficient)) end
      return
    end
    local vand = vanders[axis]
    for index = 1, c:size(axis) do
      indices[axis] = index
      visit(axis + 1, weight:mul(vand:select(2, index)))
    end
  end
  visit(1, torch.ones_like(vanders[1]:select(2, 1)))
  if all_scalar then return result:select(1, 1) end
  return result:reshape(shape)
end

function numlua.polynomial.hermite_e.hermevander2d(x, y, degrees)
  local prefix = "numlua.polynomial.hermite_e.hermevander2d"
  if type(degrees) ~= "table" or #degrees ~= 2 then
    error(prefix .. ": deg must be a table with 2 entries", 2)
  end
  for index = 1, 2 do
    local degree = degrees[index]
    if type(degree) ~= "number" or degree ~= degree or degree % 1 ~= 0 or
        degree < 0 then
      error(prefix .. ": deg entries must be non-negative integers", 2)
    end
  end
  local xb = cheb_point(x, "hermevander2d")
  local yb = cheb_point(y, "hermevander2d")
  if xb:dim() == 0 then xb = xb:reshape({ 1 }) end
  if yb:dim() == 0 then yb = yb:reshape({ 1 }) end
  if xb:dim() ~= yb:dim() then
    error(prefix .. ": points must have the same shape", 2)
  end
  for axis = 1, xb:dim() do
    if xb:size(axis) ~= yb:size(axis) then
      error(prefix .. ": points must have the same shape", 2)
    end
  end
  local shape = xb:sizes()
  local count = xb:numel()
  local vx = numlua.polynomial.hermite_e.hermevander(xb:reshape({ count }),
    degrees[1]):reshape({ count, degrees[1] + 1 })
  local vy = numlua.polynomial.hermite_e.hermevander(yb:reshape({ count }),
    degrees[2]):reshape({ count, degrees[2] + 1 })
  local columns = {}
  for i = 1, degrees[1] + 1 do
    local column_x = vx:select(2, i)
    for j = 1, degrees[2] + 1 do
      columns[#columns + 1] = column_x:mul(vy:select(2, j))
    end
  end
  local order = #columns
  local matrix = numlua.stack(columns, 2):reshape({ count, order })
  local output_shape = {}
  for axis = 1, #shape do output_shape[axis] = shape[axis] end
  output_shape[#output_shape + 1] = order
  return matrix:reshape(output_shape)
end

function numlua.polynomial.hermite_e.hermevander3d(x, y, z, degrees)
  local prefix = "numlua.polynomial.hermite_e.hermevander3d"
  if type(degrees) ~= "table" or #degrees ~= 3 then
    error(prefix .. ": deg must be a table with 3 entries", 2)
  end
  for index = 1, 3 do
    local degree = degrees[index]
    if type(degree) ~= "number" or degree ~= degree or degree % 1 ~= 0 or
        degree < 0 then
      error(prefix .. ": deg entries must be non-negative integers", 2)
    end
  end
  local xb = cheb_point(x, "hermevander3d")
  local yb = cheb_point(y, "hermevander3d")
  local zb = cheb_point(z, "hermevander3d")
  if xb:dim() == 0 then xb = xb:reshape({ 1 }) end
  if yb:dim() == 0 then yb = yb:reshape({ 1 }) end
  if zb:dim() == 0 then zb = zb:reshape({ 1 }) end
  if xb:dim() ~= yb:dim() or xb:dim() ~= zb:dim() then
    error(prefix .. ": points must have the same shape", 2)
  end
  for axis = 1, xb:dim() do
    if xb:size(axis) ~= yb:size(axis) or xb:size(axis) ~= zb:size(axis) then
      error(prefix .. ": points must have the same shape", 2)
    end
  end
  local shape = xb:sizes()
  local count = xb:numel()
  local vx = numlua.polynomial.hermite_e.hermevander(xb:reshape({ count }),
    degrees[1]):reshape({ count, degrees[1] + 1 })
  local vy = numlua.polynomial.hermite_e.hermevander(yb:reshape({ count }),
    degrees[2]):reshape({ count, degrees[2] + 1 })
  local vz = numlua.polynomial.hermite_e.hermevander(zb:reshape({ count }),
    degrees[3]):reshape({ count, degrees[3] + 1 })
  local columns = {}
  for i = 1, degrees[1] + 1 do
    local column_x = vx:select(2, i)
    for j = 1, degrees[2] + 1 do
      local partial = column_x:mul(vy:select(2, j))
      for k = 1, degrees[3] + 1 do
        columns[#columns + 1] = partial:mul(vz:select(2, k))
      end
    end
  end
  local order = #columns
  local matrix = numlua.stack(columns, 2):reshape({ count, order })
  local output_shape = {}
  for axis = 1, #shape do output_shape[axis] = shape[axis] end
  output_shape[#output_shape + 1] = order
  return matrix:reshape(output_shape)
end

function numlua.polynomial.hermite_e.hermegrid2d(x, y, coefficients)
  local prefix = "numlua.polynomial.hermite_e.hermegrid2d"
  local function coefficient_tensor(value)
    local converted
    if torch.is_tensor(value) then
      converted = value
    elseif type(value) == "table" then
      local ok, result = pcall(torch.tensor, value, { dtype = "float64" })
      if not ok then error(prefix .. ": coefficients are not numeric", 2) end
      converted = result
    elseif type(value) == "number" then
      converted = torch.tensor(value, { dtype = "float64" })
    else
      error(prefix .. ": coefficients must be a tensor, table, or number", 2)
    end
    if converted:dim() > 2 then
      error(prefix .. ": coefficients must have at most 2 dimensions", 2)
    end
    if converted:numel() == 0 then
      error(prefix .. ": coefficients must not be empty", 2)
    end
    for axis = 1, converted:dim() do
      if converted:size(axis) == 0 then
        error(prefix .. ": coefficients must not be empty", 2)
      end
    end
    if converted:dim() < 2 then
      local shape = {}
      for axis = 1, converted:dim() do shape[axis] = converted:size(axis) end
      for axis = converted:dim() + 1, 2 do shape[axis] = 1 end
      converted = converted:reshape(shape)
    end
    return converted:to("float64")
  end
  local function grid_axis(value)
    local axis = cheb_point(value, "hermegrid2d")
    if axis:dim() == 0 then axis = axis:reshape({ 1 }) end
    if axis:dim() ~= 1 then
      error(prefix .. ": grid axes must be 1-D", 2)
    end
    return axis
  end
  local c = coefficient_tensor(coefficients)
  local ax, ay = grid_axis(x), grid_axis(y)
  local vx = numlua.polynomial.hermite_e.hermevander(ax, c:size(1) - 1)
  local vy = numlua.polynomial.hermite_e.hermevander(ay, c:size(2) - 1)
  local result = torch.zeros({ ax:size(1), ay:size(1) },
    { dtype = "float64" })
  for i = 1, c:size(1) do
    local column_x = vx:select(2, i):reshape({ ax:size(1), 1 })
    for j = 1, c:size(2) do
      local coefficient = c:get(i, j)
      if coefficient ~= 0 then
        local column_y = vy:select(2, j):reshape({ 1, ay:size(1) })
        result = result:add(column_x:mul(column_y):mul(coefficient))
      end
    end
  end
  return result
end

function numlua.polynomial.hermite_e.hermegrid3d(x, y, z, coefficients)
  local prefix = "numlua.polynomial.hermite_e.hermegrid3d"
  local function coefficient_tensor(value)
    local converted
    if torch.is_tensor(value) then
      converted = value
    elseif type(value) == "table" then
      local ok, result = pcall(torch.tensor, value, { dtype = "float64" })
      if not ok then error(prefix .. ": coefficients are not numeric", 2) end
      converted = result
    elseif type(value) == "number" then
      converted = torch.tensor(value, { dtype = "float64" })
    else
      error(prefix .. ": coefficients must be a tensor, table, or number", 2)
    end
    if converted:dim() > 3 then
      error(prefix .. ": coefficients must have at most 3 dimensions", 2)
    end
    if converted:numel() == 0 then
      error(prefix .. ": coefficients must not be empty", 2)
    end
    for axis = 1, converted:dim() do
      if converted:size(axis) == 0 then
        error(prefix .. ": coefficients must not be empty", 2)
      end
    end
    if converted:dim() < 3 then
      local shape = {}
      for axis = 1, converted:dim() do shape[axis] = converted:size(axis) end
      for axis = converted:dim() + 1, 3 do shape[axis] = 1 end
      converted = converted:reshape(shape)
    end
    return converted:to("float64")
  end
  local function grid_axis(value)
    local axis = cheb_point(value, "hermegrid3d")
    if axis:dim() == 0 then axis = axis:reshape({ 1 }) end
    if axis:dim() ~= 1 then
      error(prefix .. ": grid axes must be 1-D", 2)
    end
    return axis
  end
  local c = coefficient_tensor(coefficients)
  local ax, ay, az = grid_axis(x), grid_axis(y), grid_axis(z)
  local vx = numlua.polynomial.hermite_e.hermevander(ax, c:size(1) - 1)
  local vy = numlua.polynomial.hermite_e.hermevander(ay, c:size(2) - 1)
  local vz = numlua.polynomial.hermite_e.hermevander(az, c:size(3) - 1)
  local result = torch.zeros({ ax:size(1), ay:size(1), az:size(1) },
    { dtype = "float64" })
  for i = 1, c:size(1) do
    local column_x = vx:select(2, i):reshape({ ax:size(1), 1, 1 })
    for j = 1, c:size(2) do
      local partial = column_x:mul(
        vy:select(2, j):reshape({ 1, ay:size(1), 1 }))
      for k = 1, c:size(3) do
        local coefficient = c:get(i, j, k)
        if coefficient ~= 0 then
          local column_z = vz:select(2, k):reshape({ 1, 1, az:size(1) })
          result = result:add(partial:mul(column_z):mul(coefficient))
        end
      end
    end
  end
  return result
end

function numlua.polynomial.hermite_e.hermeweight(x)
  local point = cheb_point(x, "hermeweight")
  return torch.zeros_like(point):sub(point:mul(point):div(2)):exp()
end

function numlua.polynomial.hermite_e.hermegauss(degree)
  if type(degree) ~= "number" or degree ~= degree or degree % 1 ~= 0 or
      degree < 1 then
    error("numlua.polynomial.hermite_e.hermegauss: deg must be a positive " ..
      "integer", 2)
  end
  local root_two_pi = math.sqrt(2 * math.pi)
  if degree == 1 then
    return torch.tensor({ 0 }, { dtype = "float64" }),
      torch.tensor({ root_two_pi }, { dtype = "float64" })
  end
  local matrix = {}
  for row = 1, degree do
    matrix[row] = {}
    for column = 1, degree do matrix[row][column] = 0 end
  end
  for index = 1, degree - 1 do
    local value = math.sqrt(index)
    matrix[index][index + 1] = value
    matrix[index + 1][index] = value
  end
  local tensor_matrix = torch.tensor(matrix, { dtype = "float64" })
  local values, vectors = numlua.linalg.eigh(tensor_matrix)
  local weights = {}
  for index = 1, degree do
    local component = vectors:get(1, index)
    weights[index] = root_two_pi * component * component
  end
  return values:to("float64"), torch.tensor(weights, { dtype = "float64" })
end

function numlua.polynomial.hermite_e.hermefit(x, y, degree, options)
  if type(degree) ~= "number" or degree ~= degree or degree % 1 ~= 0 or
      degree < 0 then
    error("numlua.polynomial.hermite_e.hermefit: deg must be a " ..
      "non-negative integer", 2)
  end
  if options ~= nil and type(options) ~= "table" then
    error("numlua.polynomial.hermite_e.hermefit: options must be a table " ..
      "or nil", 2)
  end
  options = options or {}
  for key in pairs(options) do
    if key ~= "w" and key ~= "rcond" and key ~= "full" then
      error("numlua.polynomial.hermite_e.hermefit: unknown option '" ..
        tostring(key) .. "'", 2)
    end
  end
  local point = cheb_point(x, "hermefit")
  if point:dim() ~= 1 then
    error("numlua.polynomial.hermite_e.hermefit: x must be 1-D", 2)
  end
  local values = cheb_point(y, "hermefit")
  if values:dim() ~= 1 and values:dim() ~= 2 then
    error("numlua.polynomial.hermite_e.hermefit: y must be 1-D or 2-D", 2)
  end
  if values:size(1) ~= point:size(1) then
    error("numlua.polynomial.hermite_e.hermefit: x and y lengths differ", 2)
  end
  local matrix = numlua.polynomial.hermite_e.hermevander(point, degree)
  if options.w ~= nil then
    local weights = cheb_point(options.w, "hermefit")
    if weights:dim() ~= 1 or weights:size(1) ~= point:size(1) then
      error("numlua.polynomial.hermite_e.hermefit: w must be 1-D with " ..
        "the same length as x", 2)
    end
    matrix = matrix:mul(weights:reshape({ point:size(1), 1 }))
    if values:dim() == 1 then
      values = values:mul(weights)
    else
      values = values:mul(weights:reshape({ point:size(1), 1 }))
    end
  end
  return numlua._polyfit_solve(matrix, values, options)
end

numlua.polynomial = numlua.polynomial or {}
numlua.polynomial.polynomial = {}

function numlua.polynomial.polynomial.polyval(x, coefficients, tensor)
  local prefix = "numlua.polynomial.polynomial.polyval"
  local c
  if torch.is_tensor(coefficients) then
    c = coefficients
  elseif type(coefficients) == "table" then
    local ok, converted = pcall(torch.tensor, coefficients,
      { dtype = "float64" })
    if not ok then
      error(prefix .. ": coefficients are not numeric", 2)
    end
    c = converted
  elseif type(coefficients) == "number" then
    c = torch.tensor(coefficients, { dtype = "float64" })
  else
    error(prefix .. ": coefficients must be a tensor, table, or number", 2)
  end
  if c:dim() == 0 then c = c:reshape({ 1 }) end
  if c:numel() == 0 then
    error(prefix .. ": coefficients must not be empty", 2)
  end
  for axis = 1, c:dim() do
    if c:size(axis) == 0 then
      error(prefix .. ": coefficients must not be empty", 2)
    end
  end
  local point = (torch.is_tensor(x) and x.is_complex and x:is_complex())
    and x or cheb_point(x, "polyval")
  local c_complex = c.is_complex and c:is_complex()
  local x_complex = point.is_complex and point:is_complex()
  local dtype = (c_complex or x_complex) and "complex128" or "float64"
  c = c:to(dtype)
  point = point:to(dtype)
  if tensor ~= nil and type(tensor) ~= "boolean" then
    error(prefix .. ": tensor must be a boolean or nil", 2)
  end
  if tensor == nil then tensor = true end
  if c:dim() == 1 then
    local result = torch.zeros_like(point):add(c:select(1, c:size(1)))
    for index = c:size(1) - 1, 1, -1 do
      result = result:mul(point):add(c:select(1, index))
    end
    return result
  end
  local degree_count = c:size(1)
  if tensor and point:dim() > 0 then
    local coefficient_shape = {}
    for axis = 2, c:dim() do
      coefficient_shape[#coefficient_shape + 1] = c:size(axis)
    end
    local point_shape = point:sizes()
    local work_shape = {}
    for axis = 1, c:dim() do work_shape[axis] = c:size(axis) end
    for axis = 1, point:dim() do work_shape[#work_shape + 1] = 1 end
    local work = c:reshape(work_shape)
    local full_shape = {}
    for axis = 1, #coefficient_shape do
      full_shape[axis] = coefficient_shape[axis]
    end
    for axis = 1, #point_shape do
      full_shape[#full_shape + 1] = point_shape[axis]
    end
    local ones_full = torch.ones(full_shape, { dtype = dtype })
    local expanded_shape = {}
    for axis = 1, #coefficient_shape do expanded_shape[axis] = 1 end
    for axis = 1, #point_shape do
      expanded_shape[#expanded_shape + 1] = point_shape[axis]
    end
    local x_full = ones_full:mul(point:reshape(expanded_shape))
    local result = work:select(1, degree_count):mul(ones_full)
    for index = degree_count - 1, 1, -1 do
      result = result:mul(x_full):add(work:select(1, index))
    end
    return result
  end
  local point_ones = torch.ones_like(point)
  local result = c:select(1, degree_count):mul(point_ones)
  for index = degree_count - 1, 1, -1 do
    result = result:mul(point):add(c:select(1, index))
  end
  return result
end

function numlua.polynomial.polynomial.polyvalfromroots(x, roots, tensor)
  local prefix = "numlua.polynomial.polynomial.polyvalfromroots"
  local r
  if torch.is_tensor(roots) then
    r = roots
  elseif type(roots) == "table" then
    local ok, converted = pcall(torch.tensor, roots, { dtype = "float64" })
    if not ok then
      error(prefix .. ": roots are not numeric", 2)
    end
    r = converted
  elseif type(roots) == "number" then
    r = torch.tensor(roots, { dtype = "float64" })
  else
    error(prefix .. ": roots must be a tensor, table, or number", 2)
  end
  if r:dim() == 0 then r = r:reshape({ 1 }) end
  local point = (torch.is_tensor(x) and x.is_complex and x:is_complex())
    and x or cheb_point(x, "polyvalfromroots")
  local r_complex = r.is_complex and r:is_complex()
  local x_complex = point.is_complex and point:is_complex()
  local dtype = (r_complex or x_complex) and "complex128" or "float64"
  r = r:to(dtype)
  point = point:to(dtype)
  if tensor ~= nil and type(tensor) ~= "boolean" then
    error(prefix .. ": tensor must be a boolean or nil", 2)
  end
  if tensor == nil then tensor = true end
  local work = r
  if point:dim() > 0 then
    if tensor then
      local shape = {}
      for axis = 1, r:dim() do shape[axis] = r:size(axis) end
      for axis = 1, point:dim() do shape[#shape + 1] = 1 end
      work = r:reshape(shape)
    elseif point:dim() >= r:dim() then
      error(prefix .. ": x.ndim must be < roots rank when tensor == false",
        2)
    end
  end
  local root_count = work:size(1)
  if root_count == 0 then
    local tail_shape = {}
    for axis = 2, work:dim() do tail_shape[#tail_shape + 1] = work:size(axis) end
    local tail = torch.ones(tail_shape, { dtype = dtype })
    return tail:mul(torch.ones_like(point))
  end
  local result = point:sub(work:select(1, 1))
  for index = 2, root_count do
    result = result:mul(point:sub(work:select(1, index)))
  end
  return result
end

function numlua.polynomial.polynomial.polyadd(left, right)
  local prefix = "numlua.polynomial.polynomial.polyadd"
  if numlua._poly_util.is_complex(left) or numlua._poly_util.is_complex(right) then
    local a = numlua._poly_util.pairs(left, prefix)
    local b = numlua._poly_util.pairs(right, prefix)
    local count = math.max(#a, #b)
    local result = {}
    for index = 1, count do
      local pa = a[index] or { 0, 0 }
      local pb = b[index] or { 0, 0 }
      result[index] = { pa[1] + pb[1], pa[2] + pb[2] }
    end
    return numlua._poly_util.tensor(result, true)
  end
  local function values(value)
    if torch.is_tensor(value) then
      if value:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
      if value:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
      return value:to("float64"):totable()
    end
    if type(value) ~= "table" then
      error(prefix .. ": coefficients must be a 1-D tensor or table", 2)
    end
    local ok, converted = pcall(torch.tensor, value, { dtype = "float64" })
    if not ok then error(prefix .. ": coefficients are not numeric", 2) end
    if converted:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
    if converted:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
    return converted:totable()
  end
  local a, b = values(left), values(right)
  local count = math.max(#a, #b)
  local result = {}
  for index = 1, count do
    result[index] = (a[index] or 0) + (b[index] or 0)
  end
  return torch.tensor(result, { dtype = "float64" })
end

function numlua.polynomial.polynomial.polysub(left, right)
  local prefix = "numlua.polynomial.polynomial.polysub"
  if numlua._poly_util.is_complex(left) or numlua._poly_util.is_complex(right) then
    local a = numlua._poly_util.pairs(left, prefix)
    local b = numlua._poly_util.pairs(right, prefix)
    local count = math.max(#a, #b)
    local result = {}
    for index = 1, count do
      local pa = a[index] or { 0, 0 }
      local pb = b[index] or { 0, 0 }
      result[index] = { pa[1] - pb[1], pa[2] - pb[2] }
    end
    return numlua._poly_util.tensor(result, true)
  end
  local function values(value)
    if torch.is_tensor(value) then
      if value:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
      if value:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
      return value:to("float64"):totable()
    end
    if type(value) ~= "table" then
      error(prefix .. ": coefficients must be a 1-D tensor or table", 2)
    end
    local ok, converted = pcall(torch.tensor, value, { dtype = "float64" })
    if not ok then error(prefix .. ": coefficients are not numeric", 2) end
    if converted:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
    if converted:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
    return converted:totable()
  end
  local a, b = values(left), values(right)
  local count = math.max(#a, #b)
  local result = {}
  for index = 1, count do
    result[index] = (a[index] or 0) - (b[index] or 0)
  end
  return torch.tensor(result, { dtype = "float64" })
end

function numlua.polynomial.polynomial.polymulx(coefficients)
  local prefix = "numlua.polynomial.polynomial.polymulx"
  if numlua._poly_util.is_complex(coefficients) then
    local c = numlua._poly_util.pairs(coefficients, prefix)
    if #c == 1 and numlua._poly_util.is_zero_pair(c[1]) then
      return numlua._poly_util.tensor({ { 0, 0 } }, true)
    end
    local result = { { 0, 0 } }
    for index = 1, #c do result[index + 1] = c[index] end
    return numlua._poly_util.tensor(result, true)
  end
  local c
  if torch.is_tensor(coefficients) then
    if coefficients:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
    if coefficients:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
    c = coefficients:to("float64"):totable()
  elseif type(coefficients) == "table" then
    local ok, converted = pcall(torch.tensor, coefficients, { dtype = "float64" })
    if not ok then error(prefix .. ": coefficients are not numeric", 2) end
    if converted:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
    if converted:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
    c = converted:totable()
  else
    error(prefix .. ": coefficients must be a 1-D tensor or table", 2)
  end
  if #c == 1 and c[1] == 0 then
    return torch.tensor({ 0 }, { dtype = "float64" })
  end
  local result = { 0 }
  for index = 1, #c do result[index + 1] = c[index] end
  return torch.tensor(result, { dtype = "float64" })
end

function numlua.polynomial.polynomial.polyvander(x, degree)
  if type(degree) ~= "number" or degree ~= degree or degree % 1 ~= 0 or
      degree < 0 then
    error("numlua.polynomial.polynomial.polyvander: deg must be a " ..
      "non-negative integer", 2)
  end
  local point = cheb_point(x, "polyvander")
  local scalar = point:dim() == 0
  if scalar then point = point:reshape({ 1 }) end
  local columns = { torch.ones_like(point) }
  for index = 1, degree do
    columns[index + 1] = columns[index]:mul(point)
  end
  local matrix = numlua.stack(columns, point:dim() + 1)
  if scalar then return matrix:reshape({ degree + 1 }) end
  return matrix
end

function numlua.polynomial.polynomial.polymul(left, right)
  local prefix = "numlua.polynomial.polynomial.polymul"
  if numlua._poly_util.is_complex(left) or numlua._poly_util.is_complex(right) then
    local a = numlua._poly_util.pairs(left, prefix)
    local b = numlua._poly_util.pairs(right, prefix)
    local result = {}
    for index = 1, #a + #b - 1 do result[index] = { 0, 0 } end
    for i = 1, #a do
      for j = 1, #b do
        local product = numlua._poly_util.multiply_pair(a[i], b[j])
        local slot = result[i + j - 1]
        slot[1], slot[2] = slot[1] + product[1], slot[2] + product[2]
      end
    end
    return numlua._poly_util.tensor(result, true)
  end
  local function values(value)
    if torch.is_tensor(value) then
      if value:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
      if value:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
      return value:to("float64"):totable()
    end
    if type(value) ~= "table" then
      error(prefix .. ": coefficients must be a 1-D tensor or table", 2)
    end
    local ok, converted = pcall(torch.tensor, value, { dtype = "float64" })
    if not ok then error(prefix .. ": coefficients are not numeric", 2) end
    if converted:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
    if converted:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
    return converted:totable()
  end
  local a, b = values(left), values(right)
  local result = {}
  for index = 1, #a + #b - 1 do result[index] = 0 end
  for i = 1, #a do
    for j = 1, #b do
      result[i + j - 1] = result[i + j - 1] + a[i] * b[j]
    end
  end
  return torch.tensor(result, { dtype = "float64" })
end

function numlua.polynomial.polynomial.polydiv(left, right)
  local prefix = "numlua.polynomial.polynomial.polydiv"
  if numlua._poly_util.is_complex(left) or numlua._poly_util.is_complex(right) then
    local a = numlua._poly_util.trim_back(
      numlua._poly_util.pairs(left, prefix), 0)
    local b = numlua._poly_util.trim_back(
      numlua._poly_util.pairs(right, prefix), 0)
    if #b == 1 and numlua._poly_util.is_zero_pair(b[1]) then
      error(prefix .. ": division by zero", 2)
    end
    local remainder = {}
    for index = 1, #a do remainder[index] = { a[index][1], a[index][2] } end
    local quotient_count = math.max(0, #a - #b + 1)
    local quotient = {}
    for index = 1, quotient_count do quotient[index] = { 0, 0 } end
    local divisor_lead = b[#b]
    for degree = #a - #b, 0, -1 do
      local index = degree + 1
      local coefficient = numlua._poly_util.divide_pair(
        remainder[index + #b - 1], divisor_lead)
      quotient[index] = coefficient
      for j = 1, #b do
        local product = numlua._poly_util.multiply_pair(coefficient, b[j])
        local slot = remainder[degree + j]
        slot[1], slot[2] = slot[1] - product[1], slot[2] - product[2]
      end
    end
    if #quotient == 0 then quotient[1] = { 0, 0 } end
    return numlua._poly_util.tensor(
        numlua._poly_util.trim_back(quotient, 0), true),
      numlua._poly_util.tensor(
        numlua._poly_util.trim_back(remainder, 0), true)
  end
  local function values(value)
    if torch.is_tensor(value) then
      if value:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
      if value:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
      return value:to("float64"):totable()
    end
    if type(value) ~= "table" then
      error(prefix .. ": coefficients must be a 1-D tensor or table", 2)
    end
    local ok, converted = pcall(torch.tensor, value, { dtype = "float64" })
    if not ok then error(prefix .. ": coefficients are not numeric", 2) end
    if converted:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
    if converted:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
    return converted:totable()
  end
  local a, b = values(left), values(right)
  local nonzero = false
  for index = 1, #b do
    if b[index] ~= 0 then nonzero = true break end
  end
  if not nonzero then error(prefix .. ": division by zero", 2) end
  local function reversed(values_)
    local result = {}
    for index = #values_, 1, -1 do result[#result + 1] = values_[index] end
    return result
  end
  local quotient, remainder = numlua.polydiv(reversed(a), reversed(b))
  return torch.tensor(reversed(quotient:totable()), { dtype = "float64" }),
    torch.tensor(reversed(remainder:totable()), { dtype = "float64" })
end

function numlua.polynomial.polynomial.polypow(coefficients, power, maxpower)
  local prefix = "numlua.polynomial.polynomial.polypow"
  if numlua._poly_util.is_complex(coefficients) then
    local _ = numlua._poly_util.pairs(coefficients, prefix)
    if type(power) ~= "number" or power ~= power or power % 1 ~= 0 or
        power < 0 then
      error(prefix .. ": power must be a non-negative integer", 2)
    end
    if maxpower == nil then maxpower = 16 end
    if type(maxpower) ~= "number" or maxpower ~= maxpower or
        maxpower % 1 ~= 0 or maxpower < 0 then
      error(prefix .. ": maxpower must be a non-negative integer or nil", 2)
    end
    if power > maxpower then
      error(prefix .. ": power is too large", 2)
    end
    local result = torch.complex(
      torch.tensor({ 1 }, { dtype = "float64" }),
      torch.tensor({ 0 }, { dtype = "float64" }))
    local base = coefficients:to("complex128")
    for _ = 1, power do
      result = numlua.polynomial.polynomial.polymul(result, base)
    end
    return result
  end
  local function values(value)
    if torch.is_tensor(value) then
      if value:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
      if value:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
      return value:to("float64"):totable()
    end
    if type(value) ~= "table" then
      error(prefix .. ": coefficients must be a 1-D tensor or table", 2)
    end
    local ok, converted = pcall(torch.tensor, value, { dtype = "float64" })
    if not ok then error(prefix .. ": coefficients are not numeric", 2) end
    if converted:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
    if converted:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
    return converted:totable()
  end
  local c = values(coefficients)
  if type(power) ~= "number" or power ~= power or power % 1 ~= 0 or
      power < 0 then
    error(prefix .. ": power must be a non-negative integer", 2)
  end
  if maxpower == nil then maxpower = 16 end
  if type(maxpower) ~= "number" or maxpower ~= maxpower or
      maxpower % 1 ~= 0 or maxpower < 0 then
    error(prefix .. ": maxpower must be a non-negative integer or nil", 2)
  end
  if power > maxpower then
    error(prefix .. ": power is too large", 2)
  end
  local result = torch.tensor({ 1 }, { dtype = "float64" })
  local base = torch.tensor(c, { dtype = "float64" })
  for _ = 1, power do
    result = numlua.polynomial.polynomial.polymul(result, base)
  end
  return result
end

function numlua.polynomial.polynomial.polyder(coefficients, m, scl)
  local prefix = "numlua.polynomial.polynomial.polyder"
  if numlua._poly_util.is_complex(coefficients) then
    local c = numlua._poly_util.pairs(coefficients, prefix)
    m = m == nil and 1 or m
    if type(m) ~= "number" or m ~= m or m % 1 ~= 0 or m < 0 then
      error(prefix .. ": m must be a non-negative integer", 2)
    end
    scl = scl == nil and 1 or scl
    if type(scl) ~= "number" then
      error(prefix .. ": scl must be a number", 2)
    end
    for _ = 1, m do
      if #c <= 1 then
        c = { { 0, 0 } }
      else
        local result = {}
        for index = 2, #c do
          local degree = index - 1
          result[index - 1] = {
            c[index][1] * degree, c[index][2] * degree,
          }
        end
        c = result
      end
      for index = 1, #c do
        c[index][1] = c[index][1] * scl
        c[index][2] = c[index][2] * scl
      end
    end
    return numlua._poly_util.tensor(c, true)
  end
  local c
  if torch.is_tensor(coefficients) then
    if coefficients:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
    if coefficients:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
    c = coefficients:to("float64"):totable()
  elseif type(coefficients) == "table" then
    local ok, converted = pcall(torch.tensor, coefficients, { dtype = "float64" })
    if not ok then error(prefix .. ": coefficients are not numeric", 2) end
    if converted:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
    if converted:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
    c = converted:totable()
  else
    error(prefix .. ": coefficients must be a 1-D tensor or table", 2)
  end
  m = m == nil and 1 or m
  if type(m) ~= "number" or m ~= m or m % 1 ~= 0 or m < 0 then
    error(prefix .. ": m must be a non-negative integer", 2)
  end
  scl = scl == nil and 1 or scl
  if type(scl) ~= "number" then error(prefix .. ": scl must be a number", 2) end
  for _ = 1, m do
    if #c <= 1 then
      c = { 0 }
    else
      local result = {}
      for index = 1, #c - 1 do result[index] = 0 end
      for index = 2, #c do
        local degree = index - 1
        result[index - 1] = c[index] * degree
      end
      c = result
    end
    for index = 1, #c do c[index] = c[index] * scl end
  end
  return torch.tensor(c, { dtype = "float64" })
end

function numlua.polynomial.polynomial.polyint(coefficients, m, k, lbnd, scl)
  local prefix = "numlua.polynomial.polynomial.polyint"
  if numlua._poly_util.is_complex(coefficients) then
    local c = numlua._poly_util.pairs(coefficients, prefix)
    m = m == nil and 1 or m
    if type(m) ~= "number" or m ~= m or m % 1 ~= 0 or m < 0 then
      error(prefix .. ": m must be a non-negative integer", 2)
    end
    local constants = {}
    if type(k) == "table" then
      for index = 1, m do constants[index] = k[index] or 0 end
    elseif k ~= nil then
      if type(k) ~= "number" then
        error(prefix .. ": k must be a number, table, or nil", 2)
      end
      for index = 1, m do constants[index] = k end
    else
      for index = 1, m do constants[index] = 0 end
    end
    for index = 1, m do
      if type(constants[index]) ~= "number" then
        error(prefix .. ": k entries must be numbers", 2)
      end
    end
    lbnd = lbnd == nil and 0 or lbnd
    if type(lbnd) ~= "number" then
      error(prefix .. ": lbnd must be a number", 2)
    end
    scl = scl == nil and 1 or scl
    if type(scl) ~= "number" then
      error(prefix .. ": scl must be a number", 2)
    end
    local function evaluate(values, x)
      local result = { 0, 0 }
      for index = #values, 1, -1 do
        result = {
          result[1] * x + values[index][1],
          result[2] * x + values[index][2],
        }
      end
      return result
    end
    for step = 1, m do
      local result = {}
      for index = 1, #c + 1 do result[index] = { 0, 0 } end
      for index = 1, #c do
        result[index + 1] = { c[index][1] / index, c[index][2] / index }
      end
      c = result
      for index = 1, #c do
        c[index][1] = c[index][1] * scl
        c[index][2] = c[index][2] * scl
      end
      local current = evaluate(c, lbnd)
      c[1][1] = c[1][1] + constants[step] - current[1]
      c[1][2] = c[1][2] - current[2]
    end
    return numlua._poly_util.tensor(c, true)
  end
  local function evaluate(c, x)
    local result = 0
    for index = #c, 1, -1 do result = result * x + c[index] end
    return result
  end
  local c
  if torch.is_tensor(coefficients) then
    if coefficients:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
    if coefficients:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
    c = coefficients:to("float64"):totable()
  elseif type(coefficients) == "table" then
    local ok, converted = pcall(torch.tensor, coefficients, { dtype = "float64" })
    if not ok then error(prefix .. ": coefficients are not numeric", 2) end
    if converted:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
    if converted:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
    c = converted:totable()
  else
    error(prefix .. ": coefficients must be a 1-D tensor or table", 2)
  end
  m = m == nil and 1 or m
  if type(m) ~= "number" or m ~= m or m % 1 ~= 0 or m < 0 then
    error(prefix .. ": m must be a non-negative integer", 2)
  end
  local constants = {}
  if type(k) == "table" then
    for index = 1, m do constants[index] = k[index] or 0 end
  elseif k ~= nil then
    if type(k) ~= "number" then
      error(prefix .. ": k must be a number, table, or nil", 2)
    end
    for index = 1, m do constants[index] = k end
  else
    for index = 1, m do constants[index] = 0 end
  end
  lbnd = lbnd == nil and 0 or lbnd
  if type(lbnd) ~= "number" then error(prefix .. ": lbnd must be a number", 2) end
  scl = scl == nil and 1 or scl
  if type(scl) ~= "number" then error(prefix .. ": scl must be a number", 2) end
  for step = 1, m do
    local result = {}
    for index = 1, #c + 1 do result[index] = 0 end
    for index = 1, #c do result[index + 1] = c[index] / index end
    c = result
    for index = 1, #c do c[index] = c[index] * scl end
    local target = constants[step]
    local current = evaluate(c, lbnd)
    c[1] = c[1] + (target - current)
  end
  return torch.tensor(c, { dtype = "float64" })
end

function numlua.polynomial.polynomial.polytrim(coefficients, tol)
  local prefix = "numlua.polynomial.polynomial.polytrim"
  if numlua._poly_util.is_complex(coefficients) then
    local c = numlua._poly_util.pairs(coefficients, prefix)
    tol = tol == nil and 0 or tol
    if type(tol) ~= "number" or tol < 0 then
      error(prefix .. ": tol must be non-negative", 2)
    end
    return numlua._poly_util.tensor(
      numlua._poly_util.trim_back(c, tol), true)
  end
  local c
  if torch.is_tensor(coefficients) then
    if coefficients:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
    if coefficients:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
    c = coefficients:to("float64"):totable()
  elseif type(coefficients) == "table" then
    local ok, converted = pcall(torch.tensor, coefficients, { dtype = "float64" })
    if not ok then error(prefix .. ": coefficients are not numeric", 2) end
    if converted:dim() ~= 1 then error(prefix .. ": coefficients must be 1-D", 2) end
    if converted:numel() == 0 then error(prefix .. ": coefficients must not be empty", 2) end
    c = converted:totable()
  else
    error(prefix .. ": coefficients must be a 1-D tensor or table", 2)
  end
  tol = tol == nil and 0 or tol
  if type(tol) ~= "number" or tol < 0 then
    error(prefix .. ": tol must be non-negative", 2)
  end
  local last = #c
  while last > 1 and math.abs(c[last]) <= tol do last = last - 1 end
  local result = {}
  for index = 1, last do result[index] = c[index] end
  return torch.tensor(result, { dtype = "float64" })
end

function numlua.polynomial.polynomial.polyline(offset, scale)
  local complex_line = numlua._poly_util.line_complex(
    offset, scale, "numlua.polynomial.polynomial.polyline", "same")
  if complex_line ~= nil then return complex_line end
  if type(offset) ~= "number" or offset ~= offset or offset == math.huge or
      offset == -math.huge then
    error("numlua.polynomial.polynomial.polyline: off must be finite", 2)
  end
  if type(scale) ~= "number" or scale ~= scale or scale == math.huge or
      scale == -math.huge then
    error("numlua.polynomial.polynomial.polyline: scl must be finite", 2)
  end
  if scale == 0 then
    return torch.tensor({ offset }, { dtype = "float64" })
  end
  return torch.tensor({ offset, scale }, { dtype = "float64" })
end

function numlua.polynomial.polynomial.polyfromroots(roots)
  if numlua._poly_util.is_complex(roots) then
    if roots:dim() ~= 1 then
      error("numlua.polynomial.polynomial.polyfromroots: roots must be 1-D",
        2)
    end
    return numlua.flip(numlua.poly(roots), 1)
  end
  local values
  if torch.is_tensor(roots) then
    if roots:dim() ~= 1 then
      error("numlua.polynomial.polynomial.polyfromroots: roots must be 1-D",
        2)
    end
    values = roots:to("float64"):totable()
  elseif type(roots) == "table" then
    local ok, converted = pcall(torch.tensor, roots, { dtype = "float64" })
    if not ok then
      error("numlua.polynomial.polynomial.polyfromroots: roots are not numeric",
        2)
    end
    if converted:dim() ~= 1 then
      error("numlua.polynomial.polynomial.polyfromroots: roots must be 1-D",
        2)
    end
    values = converted:totable()
  else
    error("numlua.polynomial.polynomial.polyfromroots: roots must be a " ..
      "1-D tensor or table", 2)
  end
  local polynomial = { 1 }
  for index = 1, #values do
    local factor = { -values[index], 1 }
    local product = {}
    for position = 1, #polynomial + 1 do product[position] = 0 end
    for i = 1, #polynomial do
      for j = 1, #factor do
        product[i + j - 1] = product[i + j - 1] +
          polynomial[i] * factor[j]
      end
    end
    polynomial = product
  end
  return torch.tensor(polynomial, { dtype = "float64" })
end

function numlua.polynomial.polynomial.polyroots(coefficients)
  local trimmed = numlua.polynomial.polynomial.polytrim(coefficients, 0)
  if trimmed:numel() < 2 then
    return numlua._poly_util.empty(
      numlua._poly_util.is_complex(trimmed))
  end
  return numlua.roots(numlua.flip(trimmed, 1))
end

function numlua.polynomial.polynomial.polycompanion(coefficients)
  if numlua._poly_util.is_complex(coefficients) then
    local prefix = "numlua.polynomial.polynomial.polycompanion"
    local c = numlua._poly_util.trim_back(
      numlua._poly_util.pairs(coefficients, prefix), 0)
    if #c < 2 then
      error(prefix .. ": series must have maximum degree of at least 1", 2)
    end
    local n = #c - 1
    if numlua._poly_util.is_zero_pair(c[n + 1]) then
      error(prefix .. ": division by zero", 2)
    end
    local real_matrix, imag_matrix = {}, {}
    for row = 1, n do
      real_matrix[row], imag_matrix[row] = {}, {}
      for column = 1, n do
        real_matrix[row][column], imag_matrix[row][column] = 0, 0
      end
    end
    for row = 2, n do real_matrix[row][row - 1] = 1 end
    for row = 1, n do
      local q = numlua._poly_util.divide_pair(c[row], c[n + 1])
      real_matrix[row][n] = -q[1]
      imag_matrix[row][n] = -q[2]
    end
    return torch.complex(
      torch.tensor(real_matrix, { dtype = "float64" }),
      torch.tensor(imag_matrix, { dtype = "float64" }))
  end
  local c = numlua.polynomial.polynomial.polytrim(coefficients, 0):totable()
  if #c < 2 then
    error("numlua.polynomial.polynomial.polycompanion: series must have " ..
      "maximum degree of at least 1", 2)
  end
  local n = #c - 1
  if c[n + 1] == 0 then
    error("numlua.polynomial.polynomial.polycompanion: division by zero", 2)
  end
  local matrix = {}
  for row = 1, n do
    matrix[row] = {}
    for column = 1, n do matrix[row][column] = 0 end
  end
  for row = 2, n do matrix[row][row - 1] = 1 end
  for row = 1, n do matrix[row][n] = -c[row] / c[n + 1] end
  return torch.tensor(matrix, { dtype = "float64" })
end

function numlua.polynomial.polynomial.polyfit(x, y, degree, options)
  if type(degree) ~= "number" or degree ~= degree or degree % 1 ~= 0 or
      degree < 0 then
    error("numlua.polynomial.polynomial.polyfit: deg must be a " ..
      "non-negative integer", 2)
  end
  if options ~= nil and type(options) ~= "table" then
    error("numlua.polynomial.polynomial.polyfit: options must be a table " ..
      "or nil", 2)
  end
  options = options or {}
  for key in pairs(options) do
    if key ~= "w" and key ~= "rcond" and key ~= "full" then
      error("numlua.polynomial.polynomial.polyfit: unknown option '" ..
        tostring(key) .. "'", 2)
    end
  end
  local point = cheb_point(x, "polyfit")
  if point:dim() ~= 1 then
    error("numlua.polynomial.polynomial.polyfit: x must be 1-D", 2)
  end
  local values = cheb_point(y, "polyfit")
  if values:dim() ~= 1 and values:dim() ~= 2 then
    error("numlua.polynomial.polynomial.polyfit: y must be 1-D or 2-D", 2)
  end
  if values:size(1) ~= point:size(1) then
    error("numlua.polynomial.polynomial.polyfit: x and y lengths differ", 2)
  end
  local matrix = numlua.polynomial.polynomial.polyvander(point, degree)
  if options.w ~= nil then
    local weights = cheb_point(options.w, "polyfit")
    if weights:dim() ~= 1 or weights:size(1) ~= point:size(1) then
      error("numlua.polynomial.polynomial.polyfit: w must be 1-D with " ..
        "the same length as x", 2)
    end
    matrix = matrix:mul(weights:reshape({ point:size(1), 1 }))
    if values:dim() == 1 then
      values = values:mul(weights)
    else
      values = values:mul(weights:reshape({ point:size(1), 1 }))
    end
  end
  return numlua._polyfit_solve(matrix, values, options)
end

function numlua.polynomial.polynomial.poly2cheb(coefficients)
  return numlua.polynomial.chebyshev.poly2cheb(coefficients)
end

function numlua.polynomial.polynomial.cheb2poly(coefficients)
  return numlua.polynomial.chebyshev.cheb2poly(coefficients)
end

function numlua.polynomial.polynomial.polyval2d(x, y, coefficients)
  local prefix = "numlua.polynomial.polynomial.polyval2d"
  local function coefficient_tensor(value)
    local converted
    if torch.is_tensor(value) then
      converted = value
    elseif type(value) == "table" then
      local ok, result = pcall(torch.tensor, value, { dtype = "float64" })
      if not ok then error(prefix .. ": coefficients are not numeric", 2) end
      converted = result
    elseif type(value) == "number" then
      converted = torch.tensor(value, { dtype = "float64" })
    else
      error(prefix .. ": coefficients must be a tensor, table, or number", 2)
    end
    if converted:dim() > 2 then
      error(prefix .. ": coefficients must have at most 2 dimensions", 2)
    end
    if converted:numel() == 0 then
      error(prefix .. ": coefficients must not be empty", 2)
    end
    for axis = 1, converted:dim() do
      if converted:size(axis) == 0 then
        error(prefix .. ": coefficients must not be empty", 2)
      end
    end
    if converted:dim() < 2 then
      local shape = {}
      for axis = 1, converted:dim() do shape[axis] = converted:size(axis) end
      for axis = converted:dim() + 1, 2 do shape[axis] = 1 end
      converted = converted:reshape(shape)
    end
    return converted:to("float64")
  end
  local c = coefficient_tensor(coefficients)
  local xb = cheb_point(x, "polyval2d")
  local yb = cheb_point(y, "polyval2d")
  xb, yb = numlua.broadcast_arrays(xb, yb)
  local scalar = xb:dim() == 0
  local flat_x = scalar and xb:reshape({ 1 }) or xb:reshape({ xb:numel() })
  local flat_y = scalar and yb:reshape({ 1 }) or yb:reshape({ yb:numel() })
  local vx = numlua.polynomial.polynomial.polyvander(flat_x, c:size(1) - 1)
  local vy = numlua.polynomial.polynomial.polyvander(flat_y, c:size(2) - 1)
  local result = torch.zeros_like(vx:select(2, 1))
  for i = 1, c:size(1) do
    local column_x = vx:select(2, i)
    for j = 1, c:size(2) do
      local coefficient = c:get(i, j)
      if coefficient ~= 0 then
        result = result:add(column_x:mul(vy:select(2, j)):mul(coefficient))
      end
    end
  end
  if scalar then return result:select(1, 1) end
  return result:reshape(xb:sizes())
end

function numlua.polynomial.polynomial.polyval3d(x, y, z, coefficients)
  local prefix = "numlua.polynomial.polynomial.polyval3d"
  local function coefficient_tensor(value)
    local converted
    if torch.is_tensor(value) then
      converted = value
    elseif type(value) == "table" then
      local ok, result = pcall(torch.tensor, value, { dtype = "float64" })
      if not ok then error(prefix .. ": coefficients are not numeric", 2) end
      converted = result
    elseif type(value) == "number" then
      converted = torch.tensor(value, { dtype = "float64" })
    else
      error(prefix .. ": coefficients must be a tensor, table, or number", 2)
    end
    if converted:dim() > 3 then
      error(prefix .. ": coefficients must have at most 3 dimensions", 2)
    end
    if converted:numel() == 0 then
      error(prefix .. ": coefficients must not be empty", 2)
    end
    for axis = 1, converted:dim() do
      if converted:size(axis) == 0 then
        error(prefix .. ": coefficients must not be empty", 2)
      end
    end
    if converted:dim() < 3 then
      local shape = {}
      for axis = 1, converted:dim() do shape[axis] = converted:size(axis) end
      for axis = converted:dim() + 1, 3 do shape[axis] = 1 end
      converted = converted:reshape(shape)
    end
    return converted:to("float64")
  end
  local c = coefficient_tensor(coefficients)
  local xb = cheb_point(x, "polyval3d")
  local yb = cheb_point(y, "polyval3d")
  local zb = cheb_point(z, "polyval3d")
  xb, yb = numlua.broadcast_arrays(xb, yb)
  xb, zb = numlua.broadcast_arrays(xb, zb)
  local scalar = xb:dim() == 0
  local flat_x = scalar and xb:reshape({ 1 }) or xb:reshape({ xb:numel() })
  local flat_y = scalar and yb:reshape({ 1 }) or yb:reshape({ yb:numel() })
  local flat_z = scalar and zb:reshape({ 1 }) or zb:reshape({ zb:numel() })
  local vx = numlua.polynomial.polynomial.polyvander(flat_x, c:size(1) - 1)
  local vy = numlua.polynomial.polynomial.polyvander(flat_y, c:size(2) - 1)
  local vz = numlua.polynomial.polynomial.polyvander(flat_z, c:size(3) - 1)
  local result = torch.zeros_like(vx:select(2, 1))
  for i = 1, c:size(1) do
    local column_x = vx:select(2, i)
    for j = 1, c:size(2) do
      local partial = column_x:mul(vy:select(2, j))
      for k = 1, c:size(3) do
        local coefficient = c:get(i, j, k)
        if coefficient ~= 0 then
          result = result:add(partial:mul(vz:select(2, k)):mul(coefficient))
        end
      end
    end
  end
  if scalar then return result:select(1, 1) end
  return result:reshape(xb:sizes())
end

function numlua.polynomial.polynomial.polyvalnd(points, coefficients)
  local prefix = "numlua.polynomial.polynomial.polyvalnd"
  local function coefficient_tensor(value, dimensions)
    local converted
    if torch.is_tensor(value) then
      converted = value
    elseif type(value) == "table" then
      local ok, result = pcall(torch.tensor, value, { dtype = "float64" })
      if not ok then error(prefix .. ": coefficients are not numeric", 2) end
      converted = result
    elseif type(value) == "number" then
      converted = torch.tensor(value, { dtype = "float64" })
    else
      error(prefix .. ": coefficients must be a tensor, table, or number", 2)
    end
    if converted:dim() > dimensions then
      error(prefix .. ": coefficients must have at most " .. dimensions ..
        " dimensions", 2)
    end
    if converted:numel() == 0 then
      error(prefix .. ": coefficients must not be empty", 2)
    end
    for axis = 1, converted:dim() do
      if converted:size(axis) == 0 then
        error(prefix .. ": coefficients must not be empty", 2)
      end
    end
    if converted:dim() < dimensions then
      local shape = {}
      for axis = 1, converted:dim() do shape[axis] = converted:size(axis) end
      for axis = converted:dim() + 1, dimensions do shape[axis] = 1 end
      converted = converted:reshape(shape)
    end
    return converted:to("float64")
  end
  if type(points) ~= "table" or #points == 0 then
    error(prefix .. " expects a non-empty table of points", 2)
  end
  local dimensions = #points
  local c = coefficient_tensor(coefficients, dimensions)
  local converted, shape = {}, nil
  local all_scalar = true
  for index = 1, dimensions do
    local point = cheb_point(points[index], "polyvalnd")
    if point:dim() == 0 then
      point = point:reshape({ 1 })
    else
      all_scalar = false
    end
    if shape == nil then
      shape = point:sizes()
    else
      if point:dim() ~= #shape then
        error(prefix .. ": points must have the same shape", 2)
      end
      for axis = 1, #shape do
        if point:size(axis) ~= shape[axis] then
          error(prefix .. ": points must have the same shape", 2)
        end
      end
    end
    converted[index] = point
  end
  local count = 1
  for axis = 1, #shape do count = count * shape[axis] end
  local vanders = {}
  for index = 1, dimensions do
    local flat = converted[index]:reshape({ count })
    vanders[index] = numlua.polynomial.polynomial.polyvander(flat,
      c:size(index) - 1)
  end
  local result = torch.zeros_like(vanders[1]:select(2, 1))
  local indices = {}
  local function visit(axis, weight)
    if axis > dimensions then
      local coefficient = c:get(unpack(indices, 1, dimensions))
      if coefficient ~= 0 then result = result:add(weight:mul(coefficient)) end
      return
    end
    local vand = vanders[axis]
    for index = 1, c:size(axis) do
      indices[axis] = index
      visit(axis + 1, weight:mul(vand:select(2, index)))
    end
  end
  visit(1, torch.ones_like(vanders[1]:select(2, 1)))
  if all_scalar then return result:select(1, 1) end
  return result:reshape(shape)
end

function numlua.polynomial.polynomial.polyvander2d(x, y, degrees)
  local prefix = "numlua.polynomial.polynomial.polyvander2d"
  if type(degrees) ~= "table" or #degrees ~= 2 then
    error(prefix .. ": deg must be a table with 2 entries", 2)
  end
  for index = 1, 2 do
    local degree = degrees[index]
    if type(degree) ~= "number" or degree ~= degree or degree % 1 ~= 0 or
        degree < 0 then
      error(prefix .. ": deg entries must be non-negative integers", 2)
    end
  end
  local xb = cheb_point(x, "polyvander2d")
  local yb = cheb_point(y, "polyvander2d")
  if xb:dim() == 0 then xb = xb:reshape({ 1 }) end
  if yb:dim() == 0 then yb = yb:reshape({ 1 }) end
  if xb:dim() ~= yb:dim() then
    error(prefix .. ": points must have the same shape", 2)
  end
  for axis = 1, xb:dim() do
    if xb:size(axis) ~= yb:size(axis) then
      error(prefix .. ": points must have the same shape", 2)
    end
  end
  local shape = xb:sizes()
  local count = xb:numel()
  local vx = numlua.polynomial.polynomial.polyvander(xb:reshape({ count }),
    degrees[1]):reshape({ count, degrees[1] + 1 })
  local vy = numlua.polynomial.polynomial.polyvander(yb:reshape({ count }),
    degrees[2]):reshape({ count, degrees[2] + 1 })
  local columns = {}
  for i = 1, degrees[1] + 1 do
    local column_x = vx:select(2, i)
    for j = 1, degrees[2] + 1 do
      columns[#columns + 1] = column_x:mul(vy:select(2, j))
    end
  end
  local order = #columns
  local matrix = numlua.stack(columns, 2):reshape({ count, order })
  local output_shape = {}
  for axis = 1, #shape do output_shape[axis] = shape[axis] end
  output_shape[#output_shape + 1] = order
  return matrix:reshape(output_shape)
end

function numlua.polynomial.polynomial.polyvander3d(x, y, z, degrees)
  local prefix = "numlua.polynomial.polynomial.polyvander3d"
  if type(degrees) ~= "table" or #degrees ~= 3 then
    error(prefix .. ": deg must be a table with 3 entries", 2)
  end
  for index = 1, 3 do
    local degree = degrees[index]
    if type(degree) ~= "number" or degree ~= degree or degree % 1 ~= 0 or
        degree < 0 then
      error(prefix .. ": deg entries must be non-negative integers", 2)
    end
  end
  local xb = cheb_point(x, "polyvander3d")
  local yb = cheb_point(y, "polyvander3d")
  local zb = cheb_point(z, "polyvander3d")
  if xb:dim() == 0 then xb = xb:reshape({ 1 }) end
  if yb:dim() == 0 then yb = yb:reshape({ 1 }) end
  if zb:dim() == 0 then zb = zb:reshape({ 1 }) end
  if xb:dim() ~= yb:dim() or xb:dim() ~= zb:dim() then
    error(prefix .. ": points must have the same shape", 2)
  end
  for axis = 1, xb:dim() do
    if xb:size(axis) ~= yb:size(axis) or xb:size(axis) ~= zb:size(axis) then
      error(prefix .. ": points must have the same shape", 2)
    end
  end
  local shape = xb:sizes()
  local count = xb:numel()
  local vx = numlua.polynomial.polynomial.polyvander(xb:reshape({ count }),
    degrees[1]):reshape({ count, degrees[1] + 1 })
  local vy = numlua.polynomial.polynomial.polyvander(yb:reshape({ count }),
    degrees[2]):reshape({ count, degrees[2] + 1 })
  local vz = numlua.polynomial.polynomial.polyvander(zb:reshape({ count }),
    degrees[3]):reshape({ count, degrees[3] + 1 })
  local columns = {}
  for i = 1, degrees[1] + 1 do
    local column_x = vx:select(2, i)
    for j = 1, degrees[2] + 1 do
      local partial = column_x:mul(vy:select(2, j))
      for k = 1, degrees[3] + 1 do
        columns[#columns + 1] = partial:mul(vz:select(2, k))
      end
    end
  end
  local order = #columns
  local matrix = numlua.stack(columns, 2):reshape({ count, order })
  local output_shape = {}
  for axis = 1, #shape do output_shape[axis] = shape[axis] end
  output_shape[#output_shape + 1] = order
  return matrix:reshape(output_shape)
end

function numlua.polynomial.polynomial.polygrid2d(x, y, coefficients)
  local prefix = "numlua.polynomial.polynomial.polygrid2d"
  local function coefficient_tensor(value)
    local converted
    if torch.is_tensor(value) then
      converted = value
    elseif type(value) == "table" then
      local ok, result = pcall(torch.tensor, value, { dtype = "float64" })
      if not ok then error(prefix .. ": coefficients are not numeric", 2) end
      converted = result
    elseif type(value) == "number" then
      converted = torch.tensor(value, { dtype = "float64" })
    else
      error(prefix .. ": coefficients must be a tensor, table, or number", 2)
    end
    if converted:dim() > 2 then
      error(prefix .. ": coefficients must have at most 2 dimensions", 2)
    end
    if converted:numel() == 0 then
      error(prefix .. ": coefficients must not be empty", 2)
    end
    for axis = 1, converted:dim() do
      if converted:size(axis) == 0 then
        error(prefix .. ": coefficients must not be empty", 2)
      end
    end
    if converted:dim() < 2 then
      local shape = {}
      for axis = 1, converted:dim() do shape[axis] = converted:size(axis) end
      for axis = converted:dim() + 1, 2 do shape[axis] = 1 end
      converted = converted:reshape(shape)
    end
    return converted:to("float64")
  end
  local function grid_axis(value)
    local axis = cheb_point(value, "polygrid2d")
    if axis:dim() == 0 then axis = axis:reshape({ 1 }) end
    if axis:dim() ~= 1 then
      error(prefix .. ": grid axes must be 1-D", 2)
    end
    return axis
  end
  local c = coefficient_tensor(coefficients)
  local ax, ay = grid_axis(x), grid_axis(y)
  local vx = numlua.polynomial.polynomial.polyvander(ax, c:size(1) - 1)
  local vy = numlua.polynomial.polynomial.polyvander(ay, c:size(2) - 1)
  local result = torch.zeros({ ax:size(1), ay:size(1) },
    { dtype = "float64" })
  for i = 1, c:size(1) do
    local column_x = vx:select(2, i):reshape({ ax:size(1), 1 })
    for j = 1, c:size(2) do
      local coefficient = c:get(i, j)
      if coefficient ~= 0 then
        local column_y = vy:select(2, j):reshape({ 1, ay:size(1) })
        result = result:add(column_x:mul(column_y):mul(coefficient))
      end
    end
  end
  return result
end

function numlua.polynomial.polynomial.polygrid3d(x, y, z, coefficients)
  local prefix = "numlua.polynomial.polynomial.polygrid3d"
  local function coefficient_tensor(value)
    local converted
    if torch.is_tensor(value) then
      converted = value
    elseif type(value) == "table" then
      local ok, result = pcall(torch.tensor, value, { dtype = "float64" })
      if not ok then error(prefix .. ": coefficients are not numeric", 2) end
      converted = result
    elseif type(value) == "number" then
      converted = torch.tensor(value, { dtype = "float64" })
    else
      error(prefix .. ": coefficients must be a tensor, table, or number", 2)
    end
    if converted:dim() > 3 then
      error(prefix .. ": coefficients must have at most 3 dimensions", 2)
    end
    if converted:numel() == 0 then
      error(prefix .. ": coefficients must not be empty", 2)
    end
    for axis = 1, converted:dim() do
      if converted:size(axis) == 0 then
        error(prefix .. ": coefficients must not be empty", 2)
      end
    end
    if converted:dim() < 3 then
      local shape = {}
      for axis = 1, converted:dim() do shape[axis] = converted:size(axis) end
      for axis = converted:dim() + 1, 3 do shape[axis] = 1 end
      converted = converted:reshape(shape)
    end
    return converted:to("float64")
  end
  local function grid_axis(value)
    local axis = cheb_point(value, "polygrid3d")
    if axis:dim() == 0 then axis = axis:reshape({ 1 }) end
    if axis:dim() ~= 1 then
      error(prefix .. ": grid axes must be 1-D", 2)
    end
    return axis
  end
  local c = coefficient_tensor(coefficients)
  local ax, ay, az = grid_axis(x), grid_axis(y), grid_axis(z)
  local vx = numlua.polynomial.polynomial.polyvander(ax, c:size(1) - 1)
  local vy = numlua.polynomial.polynomial.polyvander(ay, c:size(2) - 1)
  local vz = numlua.polynomial.polynomial.polyvander(az, c:size(3) - 1)
  local result = torch.zeros({ ax:size(1), ay:size(1), az:size(1) },
    { dtype = "float64" })
  for i = 1, c:size(1) do
    local column_x = vx:select(2, i):reshape({ ax:size(1), 1, 1 })
    for j = 1, c:size(2) do
      local partial = column_x:mul(
        vy:select(2, j):reshape({ 1, ay:size(1), 1 }))
      for k = 1, c:size(3) do
        local coefficient = c:get(i, j, k)
        if coefficient ~= 0 then
          local column_z = vz:select(2, k):reshape({ 1, 1, az:size(1) })
          result = result:add(partial:mul(column_z):mul(coefficient))
        end
      end
    end
  end
  return result
end

numlua.polynomial = numlua.polynomial or {}
numlua.polynomial.legendre = leg_api

numlua.polynomial.polynomial.polyzero = torch.tensor({ 0 },
  { dtype = "float64" })
numlua.polynomial.polynomial.polyone = torch.tensor({ 1 },
  { dtype = "float64" })
numlua.polynomial.polynomial.polyx = torch.tensor({ 0, 1 },
  { dtype = "float64" })
numlua.polynomial.polynomial.polydomain = torch.tensor({ -1, 1 },
  { dtype = "float64" })

numlua.polynomial.polyutils = {}

function numlua.polynomial.polyutils.trimseq(seq)
  local t = shape_array_like(seq, "polynomial.polyutils.trimseq")
  if t:dim() ~= 1 then
    error("numlua.polynomial.polyutils.trimseq expects a 1-D sequence", 2)
  end
  if t:numel() == 0 then return t:clone() end
  local values = t:totable()
  local last = #values
  while last > 1 and values[last] == 0 do last = last - 1 end
  return t:narrow(1, 1, last):clone()
end

function numlua.polynomial.polyutils.trimcoef(c, tol)
  tol = tol == nil and 0 or tol
  if type(tol) ~= "number" or tol ~= tol or tol < 0 or tol == math.huge then
    error("numlua.polynomial.polyutils.trimcoef: tol must be non-negative " ..
      "and finite", 2)
  end
  local t = shape_array_like(c, "polynomial.polyutils.trimcoef")
  if t:dim() ~= 1 then
    error("numlua.polynomial.polyutils.trimcoef expects a 1-D sequence", 2)
  end
  if t:numel() == 0 then return t:clone() end
  local keep = t:abs():gt(tol)
  local values = keep:totable()
  local last = nil
  for index = #values, 1, -1 do
    if values[index] then last = index break end
  end
  if last == nil then
    return t:narrow(1, 1, 1):mul(0)
  end
  return t:narrow(1, 1, last):clone()
end

function numlua.polynomial.polyutils.getdomain(x)
  local t = shape_array_like(x, "polynomial.polyutils.getdomain")
  if t:dim() ~= 1 then
    error("numlua.polynomial.polyutils.getdomain expects a 1-D array", 2)
  end
  if t:numel() == 0 then
    error("numlua.polynomial.polyutils.getdomain expects non-empty input", 2)
  end
  if t.is_complex and t:is_complex() then
    local real = t:real()
    local imag = t:imag()
    local rmin, rmax = real:min():item(), real:max():item()
    local imin, imax = imag:min():item(), imag:max():item()
    local real_dtype = t:dtype() == "complex64" and "float32" or "float64"
    return torch.complex(
      torch.tensor({ rmin, rmax }, { dtype = real_dtype }),
      torch.tensor({ imin, imax }, { dtype = real_dtype }))
  end
  local values = t:to("float64")
  return torch.tensor({ values:min():item(), values:max():item() },
    { dtype = "float64" })
end

function numlua.polynomial.polyutils.as_series(alist, trim)
  if type(alist) ~= "table" then
    error("numlua.polynomial.polyutils.as_series expects a table or list " ..
      "of arrays", 2)
  end
  if trim ~= nil and type(trim) ~= "boolean" then
    error("numlua.polynomial.polyutils.as_series: trim must be boolean or nil",
      2)
  end
  if trim == nil then trim = true end
  local converted = {}
  local has_complex = false
  for index = 1, #alist do
    local item = alist[index]
    local t
    if torch.is_tensor(item) then
      t = item
    elseif type(item) == "number" or type(item) == "boolean" then
      t = torch.tensor({ item })
    elseif type(item) == "table" then
      local ok, result = pcall(torch.tensor, item)
      if not ok then
        error("numlua.polynomial.polyutils.as_series: coefficient array is " ..
          "not numeric", 2)
      end
      t = result
    else
      error("numlua.polynomial.polyutils.as_series expects numeric " ..
        "coefficient arrays", 2)
    end
    if t:dim() == 0 then t = t:reshape({ 1 }) end
    if t:dim() ~= 1 then
      error("numlua.polynomial.polyutils.as_series: coefficient array is " ..
        "not 1-d", 2)
    end
    if t:numel() == 0 then
      error("numlua.polynomial.polyutils.as_series: coefficient array is " ..
        "empty", 2)
    end
    if t.is_complex and t:is_complex() then has_complex = true end
    converted[index] = t
  end
  local dtype = has_complex and "complex128" or "float64"
  local result = {}
  for index = 1, #converted do
    local value = converted[index]:to(dtype)
    if trim then
      value = numlua.polynomial.polyutils.trimseq(value)
    else
      value = value:clone()
    end
    result[index] = value
  end
  return result
end

function numlua.polynomial.polyutils.format_float(x, parens)
  if parens ~= nil and type(parens) ~= "boolean" then
    error("numlua.polynomial.polyutils.format_float: parens must be " ..
      "boolean or nil", 2)
  end
  if type(x) ~= "number" then return tostring(x) end
  local options = numlua.get_printoptions()
  if x ~= x then return options.nanstr end
  if x == math.huge or x == -math.huge then return options.infstr end
  local precision = options.precision
  local exp_format = false
  if x ~= 0 then
    local magnitude = math.abs(x)
    local threshold = 10 ^ math.min(0, math.floor(-(precision - 1) / 2))
    if magnitude >= 1e8 or magnitude < threshold then exp_format = true end
  end
  local trim = options.floatmode == "fixed" and "k" or "0"
  local unique = options.floatmode ~= "fixed"
  local format_options = {
    precision = precision, trim = trim, unique = unique,
    sign = options.sign == "+",
  }
  local text
  if exp_format then
    text = numlua.format_float_scientific(x, format_options)
    if parens then text = "(" .. text .. ")" end
  else
    text = numlua.format_float_positional(x, format_options)
  end
  return text
end

function numlua.polynomial.polyutils.mapparms(old, new)
  local function domain_tensor(value)
    if torch.is_tensor(value) then return value end
    if type(value) == "table" then
      local ok, converted = pcall(torch.tensor, value,
        { dtype = "float64" })
      if not ok then
        error("numlua.polynomial.polyutils.mapparms: domain is not numeric",
          3)
      end
      return converted
    end
    return shape_array_like(value, "polynomial.polyutils.mapparms")
  end
  local old_t = domain_tensor(old)
  local new_t = domain_tensor(new)
  if old_t:dim() ~= 1 or new_t:dim() ~= 1 or old_t:numel() ~= 2 or
      new_t:numel() ~= 2 then
    error("numlua.polynomial.polyutils.mapparms expects two-element domains",
      2)
  end
  local dtype = numlua.result_type(old_t:dtype(), new_t:dtype())
  if dtype ~= "complex64" and dtype ~= "complex128" then dtype = "float64" end
  old_t = old_t:to(dtype)
  new_t = new_t:to(dtype)
  local old0, old1 = old_t:select(1, 1), old_t:select(1, 2)
  local new0, new1 = new_t:select(1, 1), new_t:select(1, 2)
  local oldlen = old1:sub(old0)
  local offset = old1:mul(new0):sub(old0:mul(new1)):div(oldlen)
  local scale = new1:sub(new0):div(oldlen)
  if dtype == "complex64" or dtype == "complex128" then
    return offset, scale
  end
  return offset:item(), scale:item()
end

function numlua.polynomial.polyutils.mapdomain(x, old, new)
  local offset, scale = numlua.polynomial.polyutils.mapparms(old, new)
  local t
  if torch.is_tensor(x) then
    t = x
  elseif type(x) == "table" then
    local ok, converted = pcall(torch.tensor, x, { dtype = "float64" })
    if not ok then
      error("numlua.polynomial.polyutils.mapdomain: input is not numeric", 2)
    end
    t = converted
  else
    t = shape_array_like(x, "polynomial.polyutils.mapdomain")
  end
  if type(offset) == "number" then
    return t:mul(scale):add(offset)
  end
  return numlua.add(numlua.multiply(t, scale), offset)
end

numlua.polynomial = numlua.polynomial or {}
numlua.polynomial.chebyshev = cheb_api

numlua.lib = numlua.lib or {}
numlua.lib.stride_tricks = {
  as_strided = numlua.as_strided,
  sliding_window_view = numlua.sliding_window_view,
  broadcast_to = numlua.broadcast_to,
  broadcast_arrays = numlua.broadcast_arrays,
  broadcast_shapes = numlua.broadcast_shapes,
}

numlua.fft = fft_api

numlua.matvec = linalg.matvec
numlua.vecmat = linalg.vecmat
numlua.little_endian = true
numlua.True_ = true
numlua.False_ = false
numlua.pow = numlua.power
numlua._errstate = {
  divide = "warn", over = "warn", under = "ignore", invalid = "warn",
}
numlua._errcall = nil
numlua._bufsize = 8192

numlua.typecodes = {
  Character = "",
  Complex = "FD",
  Float = "efd",
  Integer = "bBhil",
  All = "?bBhilefdFD",
}

numlua.sctypeDict = {
  bool = "bool", bool_ = "bool", ["?"] = "bool",
  int8 = "int8", byte = "int8", b = "int8",
  uint8 = "uint8", ubyte = "uint8", B = "uint8",
  int16 = "int16", short = "int16", h = "int16",
  int32 = "int32", intc = "int32", i = "int32",
  int64 = "int64", int_ = "int64", long = "int64",
  longlong = "int64", intp = "int64", l = "int64", q = "int64",
  float16 = "float16", half = "float16", e = "float16",
  float32 = "float32", single = "float32", f = "float32",
  float64 = "float64", double = "float64", d = "float64",
  complex64 = "complex64", csingle = "complex64", F = "complex64",
  complex128 = "complex128", cdouble = "complex128", D = "complex128",
}

numlua.bool_ = "bool"
numlua.bool = "bool"
numlua.int8 = "int8"
numlua.int16 = "int16"
numlua.int32 = "int32"
numlua.int64 = "int64"
numlua.int_ = "int64"
numlua.intp = "int64"
numlua.byte = "int8"
numlua.ubyte = "uint8"
numlua.short = "int16"
numlua.intc = "int32"
numlua.long = "int64"
numlua.longlong = "int64"
numlua.uint8 = "uint8"
numlua.float16 = "float16"
numlua.half = "float16"
numlua.float32 = "float32"
numlua.single = "float32"
numlua.float64 = "float64"
numlua.double = "float64"
numlua.complex64 = "complex64"
numlua.complex128 = "complex128"
numlua.csingle = "complex64"
numlua.cdouble = "complex128"

numlua.generic = "generic"
numlua.number = "number"
numlua.integer = "integer"
numlua.signedinteger = "signedinteger"
numlua.unsignedinteger = "unsignedinteger"
numlua.floating = "floating"
numlua.complexfloating = "complexfloating"
numlua.inexact = "inexact"

function numlua.geterr()
  local state = numlua._errstate
  return {
    divide = state.divide, over = state.over,
    under = state.under, invalid = state.invalid,
  }
end

function numlua.seterr(options)
  if options ~= nil and type(options) ~= "table" then
    error("numlua.seterr: options must be a table or nil", 2)
  end
  local previous = numlua.geterr()
  if options ~= nil then
    for key, value in pairs(options) do
      if key ~= "divide" and key ~= "over" and key ~= "under" and
          key ~= "invalid" then
        error("numlua.seterr: unknown option '" .. tostring(key) .. "'", 2)
      end
      local valid = value == "ignore" or value == "warn" or
        value == "raise" or value == "call" or value == "print" or
        value == "log"
      if not valid then
        error("numlua.seterr: invalid mode '" .. tostring(value) .. "'", 2)
      end
      numlua._errstate[key] = value
    end
  end
  return previous
end

function numlua.geterrcall()
  return numlua._errcall
end

function numlua.seterrcall(callback)
  if callback ~= nil and type(callback) ~= "function" then
    error("numlua.seterrcall: callback must be a function or nil", 2)
  end
  local previous = numlua._errcall
  numlua._errcall = callback
  return previous
end

function numlua.errstate(options, callback)
  if type(callback) ~= "function" then
    error("numlua.errstate: callback must be a function", 2)
  end
  local previous = numlua.seterr(options)
  local results = { pcall(callback) }
  numlua.seterr(previous)
  if not results[1] then error(results[2], 0) end
  return unpack(results, 2, table.maxn(results))
end

function numlua.getbufsize()
  return numlua._bufsize
end

function numlua.setbufsize(size)
  if type(size) ~= "number" or size ~= size or size % 1 ~= 0 or size < 0 then
    error("numlua.setbufsize: size must be a non-negative integer", 2)
  end
  numlua._bufsize = size
end

numlua._busday = {}

function numlua._busday.days_from_civil(year, month, day)
  if month <= 2 then year = year - 1 end
  local era = math.floor(year / 400)
  local yoe = year - era * 400
  local mp = (month + 9) % 12
  local doy = math.floor((153 * mp + 2) / 5) + day - 1
  local doe = yoe * 365 + math.floor(yoe / 4) -
    math.floor(yoe / 100) + doy
  return era * 146097 + doe - 719468
end

function numlua._busday.civil_from_days(ordinal)
  local z = ordinal + 719468
  local era = math.floor(z / 146097)
  local doe = z - era * 146097
  local yoe = math.floor((doe - math.floor(doe / 1460) +
    math.floor(doe / 36524) - math.floor(doe / 146096)) / 365)
  local year = yoe + era * 400
  local doy = doe - (365 * yoe + math.floor(yoe / 4) -
    math.floor(yoe / 100))
  local mp = math.floor((5 * doy + 2) / 153)
  local day = doy - math.floor((153 * mp + 2) / 5) + 1
  local month = mp + (mp < 10 and 3 or -9)
  if month <= 2 then year = year + 1 end
  return year, month, day
end

function numlua._busday.parse_date(value)
  if type(value) ~= "string" then
    error("numlua.busday: dates must be 'YYYY-MM-DD' strings", 3)
  end
  local year, month, day = value:match("^(%d%d%d%d)%-(%d%d?)%-(%d%d?)$")
  year, month, day = tonumber(year), tonumber(month), tonumber(day)
  if year == nil or month == nil or month < 1 or month > 12 or
      day == nil or day < 1 then
    error("numlua.busday: invalid date '" .. tostring(value) .. "'", 3)
  end
  local days_in_month = { 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31 }
  local limit = days_in_month[month]
  if month == 2 and ((year % 4 == 0 and year % 100 ~= 0) or
      year % 400 == 0) then
    limit = 29
  end
  if day > limit then
    error("numlua.busday: invalid date '" .. tostring(value) .. "'", 3)
  end
  return numlua._busday.days_from_civil(year, month, day)
end

function numlua._busday.parse_weekmask(value)
  if value == nil then value = "1111100" end
  if type(value) ~= "string" or #value ~= 7 or
      not value:match("^[01]+$") then
    error("numlua.busday: weekmask must be a 7-character 0/1 string", 3)
  end
  local mask = {}
  for index = 1, 7 do mask[index] = value:sub(index, index) == "1" end
  return mask
end

function numlua._busday.parse_holidays(value)
  local holidays = {}
  if value == nil then return holidays end
  if type(value) == "string" then value = { value } end
  if type(value) ~= "table" then
    error("numlua.busday: holidays must be a date string, table, or nil",
      3)
  end
  for index = 1, #value do
    holidays[numlua._busday.parse_date(value[index])] = true
  end
  return holidays
end

function numlua.busdaycalendar(weekmask, holidays)
  local mask = numlua._busday.parse_weekmask(weekmask)
  local holiday_set = numlua._busday.parse_holidays(holidays)
  local normalized_mask = weekmask == nil and "1111100" or weekmask
  local holiday_list = {}
  if type(holidays) == "string" then holiday_list = { holidays }
  elseif type(holidays) == "table" then
    for index = 1, #holidays do holiday_list[index] = holidays[index] end
  end
  return {
    _busdaycalendar = true,
    weekmask = normalized_mask,
    holidays = holiday_list,
    _mask = mask,
    _holiday_set = holiday_set,
  }
end

function numlua._busday.resolve_calendar(weekmask, holidays, busdaycal)
  if type(weekmask) == "table" and weekmask._busdaycalendar then
    if holidays ~= nil or busdaycal ~= nil then
      error("numlua.busday: calendar cannot be combined with weekmask/holidays",
        3)
    end
    busdaycal = weekmask
    weekmask = nil
  end
  if busdaycal ~= nil then
    if type(busdaycal) ~= "table" or not busdaycal._busdaycalendar then
      error("numlua.busday: busdaycal must be a busdaycalendar table", 3)
    end
    if weekmask ~= nil or holidays ~= nil then
      error("numlua.busday: busdaycal cannot be combined with weekmask/holidays",
        3)
    end
    return busdaycal._mask, busdaycal._holiday_set
  end
  return numlua._busday.parse_weekmask(weekmask),
    numlua._busday.parse_holidays(holidays)
end

function numlua._busday.is_business(ordinal, mask, holidays)
  local weekday = (ordinal + 3) % 7 + 1
  return mask[weekday] and not holidays[ordinal]
end

function numlua._busday.date_list(value)
  if type(value) == "string" then return { value }, true end
  if type(value) ~= "table" then
    error("numlua.busday: dates must be a string or 1-D table of strings",
      3)
  end
  return value, false
end

function numlua._busday.count_between(begin_ordinal, end_ordinal, mask,
    holidays)
  if begin_ordinal == end_ordinal then return 0 end
  if begin_ordinal > end_ordinal then
    return -numlua._busday.count_between(end_ordinal, begin_ordinal, mask,
      holidays)
  end
  local total = 0
  local per_week = 0
  for index = 1, 7 do if mask[index] then per_week = per_week + 1 end end
  local days = end_ordinal - begin_ordinal
  total = math.floor(days / 7) * per_week
  for offset = 0, days % 7 - 1 do
    if numlua._busday.is_business(begin_ordinal + offset, mask, holidays)
        then total = total + 1 end
  end
  for holiday in pairs(holidays) do
    if holiday >= begin_ordinal and holiday < end_ordinal and
        numlua._busday.is_business(holiday, mask, {}) then
      total = total - 1
    end
  end
  return total
end

function numlua.is_busday(dates, weekmask, holidays, busdaycal)
  local mask, holiday_set = numlua._busday.resolve_calendar(weekmask,
    holidays, busdaycal)
  local values, scalar = numlua._busday.date_list(dates)
  local result = {}
  for index = 1, #values do
    local ordinal = numlua._busday.parse_date(values[index])
    result[index] = numlua._busday.is_business(ordinal, mask, holiday_set)
  end
  if scalar then
    return torch.tensor(result[1], { dtype = "bool" })
  end
  return torch.tensor(result, { dtype = "bool" })
end

function numlua.busday_count(begin_dates, end_dates, weekmask, holidays,
    busdaycal)
  local mask, holiday_set = numlua._busday.resolve_calendar(weekmask,
    holidays, busdaycal)
  local begins, begin_scalar = numlua._busday.date_list(begin_dates)
  local ends, end_scalar = numlua._busday.date_list(end_dates)
  if not begin_scalar and not end_scalar and #begins ~= #ends then
    error("numlua.busday_count: begin and end date lengths differ", 2)
  end
  local count = math.max(#begins, #ends)
  local result = {}
  for index = 1, count do
    local begin_ordinal = numlua._busday.parse_date(
      begins[begin_scalar and 1 or index])
    local end_ordinal = numlua._busday.parse_date(
      ends[end_scalar and 1 or index])
    result[index] = numlua._busday.count_between(begin_ordinal,
      end_ordinal, mask, holiday_set)
  end
  if begin_scalar and end_scalar then
    return torch.tensor(result[1], { dtype = "int64" })
  end
  return torch.tensor(result, { dtype = "int64" })
end

function numlua._busday.select_busday(ordinal, roll, mask, holidays)
  local valid = roll == "raise" or roll == "forward" or
    roll == "following" or roll == "modifiedfollowing" or
    roll == "backward" or roll == "preceding" or
    roll == "modifiedpreceding"
  if not valid then
    error("numlua.busday_offset: invalid roll mode '" .. tostring(roll) .. "'",
      2)
  end
  if numlua._busday.is_business(ordinal, mask, holidays) then
    return ordinal
  end
  if roll == "raise" then
    error("numlua.busday_offset: date is not a business day", 2)
  end
  if roll == "forward" or roll == "following" or
      roll == "modifiedfollowing" then
    local candidate = ordinal
    while not numlua._busday.is_business(candidate, mask, holidays) do
      candidate = candidate + 1
    end
    if roll == "modifiedfollowing" then
      local y1, m1 = numlua._busday.civil_from_days(ordinal)
      local y2, m2 = numlua._busday.civil_from_days(candidate)
      if y1 ~= y2 or m1 ~= m2 then
        candidate = ordinal
        while not numlua._busday.is_business(candidate, mask, holidays) do
          candidate = candidate - 1
        end
      end
    end
    return candidate
  end
  if roll == "backward" or roll == "preceding" or
      roll == "modifiedpreceding" then
    local candidate = ordinal
    while not numlua._busday.is_business(candidate, mask, holidays) do
      candidate = candidate - 1
    end
    if roll == "modifiedpreceding" then
      local y1, m1 = numlua._busday.civil_from_days(ordinal)
      local y2, m2 = numlua._busday.civil_from_days(candidate)
      if y1 ~= y2 or m1 ~= m2 then
        candidate = ordinal
        while not numlua._busday.is_business(candidate, mask, holidays) do
          candidate = candidate + 1
        end
      end
    end
    return candidate
  end
  error("numlua.busday_offset: invalid roll mode '" .. tostring(roll) .. "'",
    2)
end

function numlua.busday_offset(dates, offsets, roll, weekmask, holidays,
    busdaycal)
  local mask, holiday_set = numlua._busday.resolve_calendar(weekmask,
    holidays, busdaycal)
  local values, date_scalar = numlua._busday.date_list(dates)
  local offset_values, offset_scalar
  if type(offsets) == "number" then
    offset_values, offset_scalar = { offsets }, true
  elseif type(offsets) == "table" then
    offset_values, offset_scalar = offsets, false
  else
    error("numlua.busday_offset: offsets must be a number or table", 2)
  end
  for index = 1, #offset_values do
    local value = offset_values[index]
    if type(value) ~= "number" or value ~= value or value % 1 ~= 0 then
      error("numlua.busday_offset: offsets must be integers", 2)
    end
  end
  if not date_scalar and not offset_scalar and
      #values ~= #offset_values then
    error("numlua.busday_offset: date and offset lengths differ", 2)
  end
  roll = roll == nil and "raise" or roll
  if type(roll) ~= "string" then
    error("numlua.busday_offset: roll must be a string or nil", 2)
  end
  local count = math.max(#values, #offset_values)
  local result = {}
  for index = 1, count do
    local ordinal = numlua._busday.parse_date(
      values[date_scalar and 1 or index])
    local offset = offset_values[offset_scalar and 1 or index]
    local current = numlua._busday.select_busday(ordinal, roll, mask,
      holiday_set)
    local remaining = math.abs(offset)
    local direction = offset >= 0 and 1 or -1
    while remaining > 0 do
      current = current + direction
      if numlua._busday.is_business(current, mask, holiday_set) then
        remaining = remaining - 1
      end
    end
    local year, month, day = numlua._busday.civil_from_days(current)
    result[index] = string.format("%04d-%02d-%02d", year, month, day)
  end
  if date_scalar and offset_scalar then return result[1] end
  return result
end

function numlua.sort_complex(t)
  t = shape_array_like(t, "sort_complex")
  if not (t.is_complex and t:is_complex()) then
    local dtype = (t:dtype() == "int8" or t:dtype() == "uint8" or
      t:dtype() == "int16") and "complex64" or "complex128"
    t = t:to(dtype)
  end
  return numlua.sort(t)
end

function numlua.einsum_path(subscripts, ...)
  if type(subscripts) ~= "string" then
    error("numlua.einsum_path expects a subscript string", 2)
  end
  local total = select("#", ...)
  local operands = {}
  local optimize
  for index = 1, total do
    local value = select(index, ...)
    if index == total and type(value) == "string" then
      optimize = value
    else
      operands[#operands + 1] = shape_array_like(value, "einsum_path")
    end
  end
  if optimize ~= nil and optimize ~= "greedy" and optimize ~= "optimal" and
      optimize ~= "auto" then
    error("numlua.einsum_path: optimize must be 'greedy', 'optimal', " ..
      "'auto', or nil", 2)
  end
  if #operands == 0 then
    error("numlua.einsum_path expects at least one operand", 2)
  end
  local util = numlua._einsum_util
  local arrow = subscripts:find("->", 1, true)
  local input_spec, output_spec, explicit_output
  if arrow then
    input_spec = subscripts:sub(1, arrow - 1)
    output_spec = subscripts:sub(arrow + 2)
    explicit_output = true
  else
    input_spec = subscripts
    explicit_output = false
  end
  local specs = util.split_inputs(input_spec, "einsum_path")
  if #specs ~= #operands then
    error(string.format(
      "numlua.einsum_path: %d input subscripts but %d operands", #specs,
      #operands), 2)
  end
  local entries = {}
  for index = 1, #operands do
    entries[index] = util.parse_operand(operands[index], specs[index],
      "einsum_path")
  end
  local ell_shape = util.broadcast_ellipsis(entries, "einsum_path")
  local ell_labels = util.ellipsis_labels(ell_shape, "einsum_path")
  for index = 1, #entries do
    local tensor, labels = util.materialize(entries[index], ell_shape,
      ell_labels)
    util.prepare_repeated(tensor, labels, "einsum_path")
  end
  if explicit_output then
    util.parse_output(output_spec, ell_labels, "einsum_path")
  else
    local output = util.build_implicit_output(entries, ell_labels,
      "einsum_path")
    output_spec = table.concat(output, "")
  end
  if #operands == 1 then
    return {}, "einsum_path: single operand -> " .. output_spec
  end
  local path = {}
  path[1] = { 1, 2 }
  for index = 3, #operands do path[#path + 1] = { 1, index } end
  return path, string.format(
    "einsum_path: contract %d operands -> %s", #operands, output_spec)
end

numlua.lib.tracemalloc_domain = 389047

numlua._docstrings = {}

function numlua.lib.add_docstring(obj, docstring)
  if obj == nil then
    error("numlua.lib.add_docstring expects an object", 2)
  end
  if type(docstring) ~= "string" then
    error("numlua.lib.add_docstring: docstring must be a string", 2)
  end
  if type(obj) == "table" then
    rawset(obj, "__doc__", docstring)
  end
  return nil
end

function numlua.lib.add_newdoc(place, obj, doc)
  if type(place) ~= "string" and type(place) ~= "table" then
    error("numlua.lib.add_newdoc: place must be a string or table", 2)
  end
  if type(doc) ~= "string" then
    error("numlua.lib.add_newdoc: doc must be a string", 2)
  end
  local target
  if type(place) == "table" and type(obj) == "string" then
    target = place[obj]
  elseif type(place) == "string" and type(obj) == "string" then
    target = numlua[place] ~= nil and numlua[place][obj] or nil
    if target == nil and place == "numlua" then target = numlua[obj] end
  elseif type(obj) == "table" then
    target = obj
  end
  if type(target) == "table" then
    rawset(target, "__doc__", doc)
  else
    local key = (type(place) == "string" and place or "obj") .. "." ..
      tostring(obj)
    numlua._docstrings[key] = doc
  end
  return nil
end

numlua.lib.introspect = {}

function numlua.lib.introspect.opt_func_info(func_name, signature)
  if func_name ~= nil and type(func_name) ~= "string" then
    error("numlua.lib.introspect.opt_func_info: func_name must be a " ..
      "string or nil", 2)
  end
  if signature ~= nil and type(signature) ~= "string" then
    error("numlua.lib.introspect.opt_func_info: signature must be a " ..
      "string or nil", 2)
  end
  return {}
end

numlua.lib.scimath = {}

function numlua.lib.scimath._tocomplex(t)
  local dtype = t:dtype()
  if dtype == "float16" or dtype == "float32" or dtype == "int8" or
      dtype == "int16" or dtype == "uint8" or dtype == "complex64" then
    return t:to("complex64")
  end
  return t:to("complex128")
end

function numlua.lib.scimath._fix_real_lt_zero(value, name)
  local t = shape_array_like(value, "lib.scimath." .. name)
  if t.is_complex and t:is_complex() then return t end
  if t:numel() > 0 and t:min():item() < 0 then
    return numlua.lib.scimath._tocomplex(t)
  end
  return t
end

function numlua.lib.scimath._fix_real_abs_gt_1(value, name)
  local t = shape_array_like(value, "lib.scimath." .. name)
  if t.is_complex and t:is_complex() then return t end
  if t:numel() > 0 and t:abs():max():item() > 1 then
    return numlua.lib.scimath._tocomplex(t)
  end
  return t
end

function numlua.lib.scimath.sqrt(x)
  local t = numlua.lib.scimath._fix_real_lt_zero(x, "sqrt")
  if t.is_complex and t:is_complex() then return t:sqrt() end
  return numlua.sqrt(t)
end

function numlua.lib.scimath.log(x)
  local t = numlua.lib.scimath._fix_real_lt_zero(x, "log")
  if t.is_complex and t:is_complex() then return t:log() end
  return numlua.log(t)
end

function numlua.lib.scimath.log2(x)
  local t = numlua.lib.scimath._fix_real_lt_zero(x, "log2")
  if t.is_complex and t:is_complex() then
    return t:log():div(math.log(2))
  end
  return numlua.log2(t)
end

function numlua.lib.scimath.log10(x)
  local t = numlua.lib.scimath._fix_real_lt_zero(x, "log10")
  if t.is_complex and t:is_complex() then
    return t:log():div(math.log(10))
  end
  return numlua.log10(t)
end

function numlua.lib.scimath.logn(n, x)
  local base = numlua.lib.scimath._fix_real_lt_zero(n, "logn")
  local value = numlua.lib.scimath._fix_real_lt_zero(x, "logn")
  return numlua.divide(numlua.lib.scimath.log(value),
    numlua.lib.scimath.log(base))
end

function numlua.lib.scimath.power(x, p)
  local base = numlua.lib.scimath._fix_real_lt_zero(x, "power")
  local exponent = shape_array_like(p, "lib.scimath.power")
  local exponent_complex = exponent.is_complex and exponent:is_complex()
  if not exponent_complex and exponent:numel() > 0 and
      exponent:min():item() < 0 then
    exponent = exponent:to("float64")
  end
  return numlua.power(base, exponent)
end

function numlua.lib.scimath.arccos(x)
  local t = numlua.lib.scimath._fix_real_abs_gt_1(x, "arccos")
  if t.is_complex and t:is_complex() then return t:acos() end
  return numlua.arccos(t)
end

function numlua.lib.scimath.arcsin(x)
  local t = numlua.lib.scimath._fix_real_abs_gt_1(x, "arcsin")
  if t.is_complex and t:is_complex() then return t:asin() end
  return numlua.arcsin(t)
end

function numlua.lib.scimath.arctanh(x)
  local t = numlua.lib.scimath._fix_real_abs_gt_1(x, "arctanh")
  if t.is_complex and t:is_complex() then
    local real_dtype = t:dtype() == "complex64" and "float32" or "float64"
    local one = torch.complex(torch.tensor(1, { dtype = real_dtype }),
      torch.tensor(0, { dtype = real_dtype }))
    return t:add(one):log():sub(t:neg():add(one):log()):mul(0.5)
  end
  return numlua.arctanh(t)
end

numlua.emath = numlua.lib.scimath

numlua.lib.format = npy.format

numlua.__version__ = numlua.VERSION
numlua.version = {
  version = numlua.VERSION,
  full_version = numlua.VERSION,
  short_version = numlua.VERSION,
  release = true,
  git_revision = "unknown",
  git_revision_short = "unknown",
}

numlua.lib.npyio = {
  load = numlua.load,
  save = numlua.save,
  savez = numlua.savez,
  savez_compressed = numlua.savez_compressed,
  loadz = numlua.loadz,
  fromfile = numlua.fromfile,
  tofile = numlua.tofile,
  loadtxt = numlua.loadtxt,
  savetxt = numlua.savetxt,
  genfromtxt = numlua.genfromtxt,
  fromregex = numlua.fromregex,
}

numlua.lib.array_utils = {}

function numlua.lib.array_utils.normalize_axis_index(axis, ndim, message_prefix)
  if type(ndim) ~= "number" or ndim ~= ndim or ndim % 1 ~= 0 or ndim < 0 then
    error("numlua.lib.array_utils.normalize_axis_index: ndim must be a " ..
      "non-negative integer", 2)
  end
  if type(axis) ~= "number" or axis ~= axis or axis % 1 ~= 0 or axis == 0 then
    error("numlua.lib.array_utils.normalize_axis_index: axis must be a " ..
      "non-zero integer", 2)
  end
  local normalized = axis < 0 and ndim + axis + 1 or axis
  if normalized < 1 or normalized > ndim then
    local prefix = message_prefix ~= nil and tostring(message_prefix) ..
      ": " or ""
    error(prefix .. "numlua.lib.array_utils.normalize_axis_index: axis is " ..
      "out of bounds for array of dimension " .. ndim, 2)
  end
  return normalized
end

function numlua.lib.array_utils.normalize_axis_tuple(axis, ndim, argname,
    allow_duplicate)
  if argname ~= nil and type(argname) ~= "string" then
    error("numlua.lib.array_utils.normalize_axis_tuple: argname must be a " ..
      "string or nil", 2)
  end
  if allow_duplicate ~= nil and type(allow_duplicate) ~= "boolean" then
    error("numlua.lib.array_utils.normalize_axis_tuple: allow_duplicate " ..
      "must be a boolean or nil", 2)
  end
  local values
  if type(axis) == "number" then
    values = { axis }
  elseif type(axis) == "table" then
    values = axis
  else
    error("numlua.lib.array_utils.normalize_axis_tuple: axis must be a " ..
      "number or table", 2)
  end
  local result, seen = {}, {}
  local prefix = argname ~= nil and argname or nil
  for index = 1, #values do
    local normalized = numlua.lib.array_utils.normalize_axis_index(
      values[index], ndim, prefix)
    if seen[normalized] and not allow_duplicate then
      error("numlua.lib.array_utils.normalize_axis_tuple: repeated axis '" ..
        (argname or "axis") .. "'", 2)
    end
    seen[normalized] = true
    result[index] = normalized
  end
  return result
end

function numlua.lib.array_utils.byte_bounds(t)
  t = shape_array_like(t, "byte_bounds")
  return npy.byte_bounds(t)
end

function numlua.may_share_memory(a, b)
  a = shape_array_like(a, "may_share_memory")
  b = shape_array_like(b, "may_share_memory")
  if a:numel() == 0 or b:numel() == 0 then return false end
  local low_a, high_a = npy._memory_bounds(a)
  local low_b, high_b = npy._memory_bounds(b)
  return low_a < high_b and low_b < high_a
end

function numlua.shares_memory(a, b)
  a = shape_array_like(a, "shares_memory")
  b = shape_array_like(b, "shares_memory")
  if a:numel() == 0 or b:numel() == 0 then return false end
  local low_a, high_a, base_a, size_a = npy._memory_bounds(a)
  local low_b, high_b, base_b, size_b = npy._memory_bounds(b)
  if not (low_a < high_b and low_b < high_a) then return false end
  if (a:is_contiguous() and b:is_contiguous()) or
      a:numel() * b:numel() > 4096 then
    return true
  end
  local function addresses(t, base, itemsize)
    local result = { base }
    for dim = 1, t:dim() do
      local stride = t:stride(dim) * itemsize
      local size = t:size(dim)
      if size > 1 then
        local expanded = {}
        for index = 1, #result do
          local start = result[index]
          for value = 0, size - 1 do
            expanded[#expanded + 1] = start + value * stride
          end
        end
        result = expanded
      end
    end
    return result
  end
  local entries_a = addresses(a, base_a, size_a)
  local entries_b = addresses(b, base_b, size_b)
  for i = 1, #entries_a do
    local start_a, end_a = entries_a[i], entries_a[i] + size_a
    for j = 1, #entries_b do
      local start_b, end_b = entries_b[j], entries_b[j] + size_b
      if start_a < end_b and start_b < end_a then return true end
    end
  end
  return false
end

numlua.lib._numpyversion_mt = {}

function numlua.lib._numpyversion_mt._compare(left, right)
  if type(right) == "string" then
    right = numlua.lib.NumpyVersion(right)
  end
  if type(right) ~= "table" or
      getmetatable(right) ~= numlua.lib._numpyversion_mt then
    error("numlua.lib.NumpyVersion: invalid object to compare with " ..
      "NumpyVersion", 3)
  end
  local fields = { "major", "minor", "bugfix" }
  for index = 1, #fields do
    local field = fields[index]
    if left[field] ~= right[field] then
      return left[field] < right[field] and -1 or 1
    end
  end
  if left.pre_release ~= right.pre_release then
    if left.pre_release == "final" then return 1 end
    if right.pre_release == "final" then return -1 end
    return left.pre_release < right.pre_release and -1 or 1
  end
  if left.is_devversion ~= right.is_devversion then
    return left.is_devversion and -1 or 1
  end
  return 0
end

function numlua.lib._numpyversion_mt.compare(left, right)
  return numlua.lib._numpyversion_mt._compare(left, right)
end

function numlua.lib._numpyversion_mt.__lt(left, right)
  return numlua.lib._numpyversion_mt._compare(left, right) < 0
end

function numlua.lib._numpyversion_mt.__le(left, right)
  return numlua.lib._numpyversion_mt._compare(left, right) <= 0
end

function numlua.lib._numpyversion_mt.__eq(left, right)
  return numlua.lib._numpyversion_mt._compare(left, right) == 0
end

function numlua.lib._numpyversion_mt.__gt(left, right)
  return numlua.lib._numpyversion_mt._compare(left, right) > 0
end

function numlua.lib._numpyversion_mt.__ge(left, right)
  return numlua.lib._numpyversion_mt._compare(left, right) >= 0
end

function numlua.lib._numpyversion_mt.__tostring(value)
  return "NumpyVersion(" .. value.vstring .. ")"
end

numlua.lib._numpyversion_mt.__index = numlua.lib._numpyversion_mt

function numlua.lib.NumpyVersion(vstring)
  if type(vstring) ~= "string" then
    error("numlua.lib.NumpyVersion expects a version string", 2)
  end
  local major, minor, bugfix, rest = vstring:match(
    "^(%d+)%.(%d+)%.(%d+)(.*)$")
  if major == nil then
    error("Not a valid numpy version string", 2)
  end
  major, minor, bugfix = tonumber(major), tonumber(minor), tonumber(bugfix)
  local version = string.format("%d.%d.%d", major, minor, bugfix)
  local pre_release = "final"
  if rest ~= "" then
    local prefix = rest:match("^(a%d+)")
      or rest:match("^(b%d+)")
      or rest:match("^(rc%d+)")
    pre_release = prefix or ""
  end
  return setmetatable({
    vstring = vstring,
    version = version,
    major = major,
    minor = minor,
    bugfix = bugfix,
    pre_release = pre_release,
    is_devversion = vstring:find(".dev", 1, true) ~= nil,
  }, numlua.lib._numpyversion_mt)
end

function numlua.set_string_function(callback, repr)
  if callback ~= nil and type(callback) ~= "function" then
    error("numlua.set_string_function: callback must be a function or nil",
      2)
  end
  if repr ~= nil and type(repr) ~= "boolean" then
    error("numlua.set_string_function: repr must be a boolean or nil", 2)
  end
  if repr == nil then repr = true end
  if repr then
    numlua._string_function_repr = callback
  else
    numlua._string_function_str = callback
  end
end

function numlua.show_config(mode)
  if mode ~= nil and mode ~= "stdout" and mode ~= "dicts" then
    error("numlua.show_config: mode must be 'stdout', 'dicts', or nil", 2)
  end
  local info = {
    numlua_version = numlua.VERSION,
    lua_version = _VERSION,
    luajit_version = jit and jit.version or nil,
    os = jit and jit.os or nil,
    arch = jit and jit.arch or nil,
  }
  if mode == "dicts" then return info end
  print("numlua:", info.numlua_version)
  print("lua:", info.lua_version)
  if info.luajit_version then print("luajit:", info.luajit_version) end
  if info.os then print("os:", info.os) end
  if info.arch then print("arch:", info.arch) end
  return info
end

function numlua.show_runtime(mode)
  if mode ~= nil and mode ~= "stdout" and mode ~= "dicts" then
    error("numlua.show_runtime: mode must be 'stdout', 'dicts', or nil", 2)
  end
  local info = {
    lua_version = _VERSION,
    luajit_version = jit and jit.version or nil,
    os = jit and jit.os or nil,
    arch = jit and jit.arch or nil,
    memory_kb = collectgarbage("count"),
  }
  local ok, stats = pcall(function()
    return torch.Tensor._memory_stats()
  end)
  if ok and type(stats) == "table" then
    info.tensor_count = stats.tensor_count
    info.tensor_bytes = stats.allocated_bytes
  end
  if mode == "dicts" then return info end
  print("lua:", info.lua_version)
  if info.luajit_version then print("luajit:", info.luajit_version) end
  if info.os then print("os:", info.os) end
  if info.arch then print("arch:", info.arch) end
  print("memory_kb:", info.memory_kb)
  if info.tensor_count then print("tensors:", info.tensor_count) end
  if info.tensor_bytes then print("tensor_bytes:", info.tensor_bytes) end
  return info
end

function numlua.get_include()
  local info = debug.getinfo(1, "S")
  local source = info and info.source or ""
  source = source:gsub("^@", "")
  local directory = source:match("^(.*)/[^/]+$")
  if directory == nil or directory == "" then directory = "." end
  return directory
end

numlua._poly1d_mt = { __numlua_poly1d = true }

function numlua._poly1d_mt.__index(self, key)
  if type(key) == "number" then
    return numlua._poly1d_mt.get_coeff(self, key)
  end
  if key == "c" or key == "coef" or key == "coeffs" or
      key == "coefficients" then
    return self._c
  end
  if key == "order" or key == "o" then
    return self._c:numel() - 1
  end
  if key == "variable" then
    return self._variable
  end
  if key == "roots" or key == "r" then
    return numlua.roots(self._c)
  end
  return numlua._poly1d_mt[key]
end

function numlua.poly1d(coefficients, from_roots, variable)
  local source = coefficients
  local inherited_variable = nil
  if type(source) == "table" and
      getmetatable(source) == numlua._poly1d_mt then
    inherited_variable = source._variable
    if not from_roots then
      local copy = source._c:clone()
      if variable ~= nil then
        if type(variable) ~= "string" then
          error("numlua.poly1d: variable must be a string or nil", 2)
        end
        return setmetatable({ _c = copy, _variable = variable },
          numlua._poly1d_mt)
      end
      return setmetatable({ _c = copy, _variable = inherited_variable },
        numlua._poly1d_mt)
    end
  end
  if from_roots ~= nil and type(from_roots) ~= "boolean" then
    error("numlua.poly1d: r must be a boolean or nil", 2)
  end
  local coeffs
  local function zero_like_dtype(dtype)
    if dtype == "complex64" or dtype == "complex128" then
      local real_dtype = dtype == "complex64" and "float32" or "float64"
      return torch.complex(torch.zeros({ 1 }, { dtype = real_dtype }),
        torch.zeros({ 1 }, { dtype = real_dtype }))
    end
    return torch.tensor({ 0 }, { dtype = "float64" })
  end
  if from_roots then
    coeffs = numlua.poly(source)
    local complex = coeffs.is_complex and coeffs:is_complex()
    if not complex then coeffs = coeffs:to("float64") end
    coeffs = numlua.trim_zeros(coeffs, "f")
    if coeffs:numel() == 0 then coeffs = zero_like_dtype(coeffs:dtype()) end
  else
    local tensor = shape_array_like(source, "poly1d")
    if tensor:dim() == 0 then tensor = tensor:reshape({ 1 }) end
    if tensor:dim() ~= 1 then
      error("numlua.poly1d: Polynomial must be 1d only.", 2)
    end
    local complex = tensor.is_complex and tensor:is_complex()
    if not complex then tensor = tensor:to("float64") end
    coeffs = numlua.trim_zeros(tensor, "f")
    if coeffs:numel() == 0 then
      coeffs = zero_like_dtype(tensor:dtype())
    end
  end
  if variable == nil then variable = inherited_variable or "x" end
  if type(variable) ~= "string" then
    error("numlua.poly1d: variable must be a string or nil", 2)
  end
  return setmetatable({ _c = coeffs, _variable = variable },
    numlua._poly1d_mt)
end

function numlua._poly1d_mt.__call(self, x)
  return numlua.polyval(self._c, x)
end

function numlua._poly1d_mt.__len(self)
  return self._c:numel() - 1
end

function numlua._poly1d_mt.get_coeff(self, power)
  if type(power) ~= "number" or power ~= power or power % 1 ~= 0 then
    error("numlua.poly1d: power must be an integer", 2)
  end
  local order = self._c:numel() - 1
  if power > order or power < 0 then return 0 end
  return self._c:get(order - power + 1)
end

function numlua._poly1d_mt.__tostring(self)
  local values = self._c:totable()
  local parts = {}
  local complex = self._c.is_complex and self._c:is_complex()
  for index = 1, #values do
    if complex then
      local value = values[index]
      local real = rawget(value, "real") or value[1]
      local imag = rawget(value, "imag") or value[2]
      local sign = imag < 0 and "-" or "+"
      parts[index] = string.format("%.12g%s%.12gj", real, sign,
        math.abs(imag))
    else
      parts[index] = string.format("%.12g", values[index])
    end
  end
  return "poly1d([" .. table.concat(parts, ", ") .. "])"
end

function numlua._poly1d_mt.__eq(left, right)
  if getmetatable(right) ~= numlua._poly1d_mt then return false end
  if left._c:numel() ~= right._c:numel() then return false end
  local left_complex = left._c.is_complex and left._c:is_complex()
  local right_complex = right._c.is_complex and right._c:is_complex()
  for index = 1, left._c:numel() do
    if left_complex or right_complex then
      local lr, li, rr, ri
      if left_complex then
        lr, li = left._c:real():get(index), left._c:imag():get(index)
      else
        lr, li = left._c:get(index), 0
      end
      if right_complex then
        rr, ri = right._c:real():get(index), right._c:imag():get(index)
      else
        rr, ri = right._c:get(index), 0
      end
      if lr ~= rr or li ~= ri then return false end
    elseif left._c:get(index) ~= right._c:get(index) then
      return false
    end
  end
  return true
end

function numlua._poly1d_mt.__unm(self)
  return numlua.poly1d(self._c:mul(-1))
end

function numlua._poly1d_mt.__add(left, right)
  local lhs = type(left) == "number" and numlua.poly1d(left) or left
  local rhs = numlua.poly1d(right)
  return numlua.poly1d(numlua.polyadd(lhs._c, rhs._c))
end

function numlua._poly1d_mt.__sub(left, right)
  local lhs = type(left) == "number" and numlua.poly1d(left) or left
  local rhs = numlua.poly1d(right)
  return numlua.poly1d(numlua.polysub(lhs._c, rhs._c))
end

function numlua._poly1d_mt.__mul(left, right)
  local lhs = type(left) == "number" and numlua.poly1d(left) or left
  local rhs = numlua.poly1d(right)
  return numlua.poly1d(numlua.polymul(lhs._c, rhs._c))
end

function numlua._poly1d_mt.__div(left, right)
  if type(right) == "number" then
    if right == 0 then error("numlua.poly1d: division by zero", 2) end
    return numlua.poly1d(left._c:mul(1 / right))
  end
  if type(left) == "number" then
    local divisor = numlua.poly1d(right)
    if divisor._c.is_complex and divisor._c:is_complex() then
      local real_in = divisor._c:real():totable()
      local imag_in = divisor._c:imag():totable()
      local real_out, imag_out = {}, {}
      for index = 1, #real_in do
        local vr, vi = real_in[index], imag_in[index]
        local denominator = vr * vr + vi * vi
        if denominator == 0 then
          error("numlua.poly1d: division by zero coefficient", 2)
        end
        real_out[index] = left * vr / denominator
        imag_out[index] = -left * vi / denominator
      end
      local real_dtype = divisor._c:dtype() == "complex64" and "float32" or
        "float64"
      return numlua.poly1d(torch.complex(
        torch.tensor(real_out, { dtype = real_dtype }),
        torch.tensor(imag_out, { dtype = real_dtype })))
    end
    local values = divisor._c:totable()
    local result = {}
    for index = 1, #values do
      if values[index] == 0 then
        error("numlua.poly1d: division by zero coefficient", 2)
      end
      result[index] = left / values[index]
    end
    return numlua.poly1d(torch.tensor(result, { dtype = "float64" }))
  end
  local divisor = numlua.poly1d(right)
  local quotient = numlua.polydiv(left._c, divisor._c)
  return numlua.poly1d(quotient)
end

function numlua._poly1d_mt.__newindex(self, key, value)
  if type(key) ~= "number" then
    error("numlua.poly1d: only numeric coefficient assignment is supported",
      2)
  end
  if key ~= key or key % 1 ~= 0 then
    error("numlua.poly1d: power must be an integer", 2)
  end
  if key < 0 then
    error("numlua.poly1d: Does not support negative powers.", 2)
  end
  local pair
  if type(value) == "number" then
    pair = { value, 0 }
  elseif type(value) == "table" then
    local real = rawget(value, "real") or rawget(value, 1)
    local imag = rawget(value, "imag") or rawget(value, 2)
    if type(real) ~= "number" or type(imag) ~= "number" then
      error("numlua.poly1d: coefficient value must be a number or complex pair",
        2)
    end
    pair = { real, imag }
  else
    error("numlua.poly1d: coefficient value must be a number or complex pair",
      2)
  end
  local complex = self._c.is_complex and self._c:is_complex()
  if pair[2] ~= 0 then complex = true end
  local order = self._c:numel() - 1
  local size = key > order and key + 1 or order + 1
  local real_values, imag_values = {}, {}
  for index = 1, size do real_values[index], imag_values[index] = 0, 0 end
  local existing = self._c:totable()
  local shift = size - #existing
  for index = 1, #existing do
    local source = existing[index]
    if self._c.is_complex and self._c:is_complex() then
      real_values[shift + index] = rawget(source, "real") or source[1]
      imag_values[shift + index] = rawget(source, "imag") or source[2]
    else
      real_values[shift + index] = source
      imag_values[shift + index] = 0
    end
  end
  local position = size - key
  real_values[position] = pair[1]
  imag_values[position] = pair[2]
  if complex then
    local source_dtype = self._c:dtype()
    local dtype = source_dtype == "complex64" and "complex64" or "complex128"
    local real_dtype = dtype == "complex64" and "float32" or "float64"
    self._c = torch.complex(
      torch.tensor(real_values, { dtype = real_dtype }),
      torch.tensor(imag_values, { dtype = real_dtype }))
  else
    local source_dtype = self._c:dtype()
    local dtype = source_dtype == "complex64" and "float32" or
      (source_dtype == "complex128" and "float64" or source_dtype)
    self._c = torch.tensor(real_values, { dtype = dtype })
  end
end

function numlua._poly1d_mt.divmod(self, divisor)
  local divisor_poly = numlua.poly1d(divisor)
  local quotient, remainder = numlua.polydiv(self._c, divisor_poly._c)
  return numlua.poly1d(quotient), numlua.poly1d(remainder)
end

function numlua._poly1d_mt.__pow(self, exponent)
  if type(exponent) ~= "number" or exponent ~= exponent or
      exponent % 1 ~= 0 or exponent < 0 then
    error("numlua.poly1d: Power to non-negative integers only.", 2)
  end
  local result = torch.ones({ 1 }, { dtype = self._c:dtype() })
  for _ = 1, exponent do result = numlua.polymul(result, self._c) end
  return numlua.poly1d(result)
end

function numlua._poly1d_mt.deriv(self, order)
  return numlua.poly1d(numlua.polyder(self._c, order))
end

function numlua._poly1d_mt.integ(self, order, constant)
  order = order == nil and 1 or order
  if type(order) ~= "number" or order ~= order or order % 1 ~= 0 or
      order < 0 then
    error("numlua.poly1d.integ: order must be a non-negative integer", 2)
  end
  local coeffs = self._c
  for step = 1, order do
    local value
    if type(constant) == "table" then
      value = constant[step] or 0
    else
      value = constant == nil and 0 or constant
    end
    coeffs = numlua.polyint(coeffs, value)
  end
  return numlua.poly1d(coeffs)
end

function numlua._polyfit_solve(matrix, values, options)
  local prefix = "numlua.polynomial.fit"
  if options.full ~= nil and type(options.full) ~= "boolean" then
    error(prefix .. ": full must be a boolean or nil", 2)
  end
  local rcond = options.rcond == nil and 1e-15 or options.rcond
  if type(rcond) ~= "number" or rcond ~= rcond or rcond < 0 then
    error(prefix .. ": rcond must be a non-negative number or nil", 2)
  end
  local coefficients = numlua.linalg.lstsq(matrix, values, rcond)
  if not options.full then return coefficients end
  local u, singular, vh = numlua.linalg.svd(matrix, false)
  local largest = singular:numel() > 0 and singular:max():item() or 0
  local cutoff = rcond * (largest > 0 and largest or 1)
  local rank = 0
  for index = 1, singular:numel() do
    if singular:get(index) > cutoff then rank = rank + 1 end
  end
  local rows, columns = matrix:size(1), matrix:size(2)
  local residuals
  if rows > columns and rank == columns then
    local difference = matrix:matmul(coefficients):sub(values):pow(2)
    if difference:dim() == 1 then
      residuals = difference:sum():reshape({ 1 })
    else
      residuals = difference:sum(1):reshape({ difference:size(2) })
    end
  else
    residuals = torch.empty({ 0 }, { dtype = "float64" })
  end
  return coefficients, residuals, torch.tensor(rank, { dtype = "int64" }),
    singular, rcond
end

numlua.testing = {}

function numlua.testing.assert_array_equal(actual, desired, options)
  if options ~= nil and type(options) ~= "table" then
    error("numlua.testing.assert_array_equal: options must be a table or nil",
      2)
  end
  options = options or {}
  for key in pairs(options) do
    if key ~= "equal_nan" and key ~= "strict" and key ~= "err_msg" then
      error("numlua.testing.assert_array_equal: unknown option '" ..
        tostring(key) .. "'", 2)
    end
  end
  if options.equal_nan ~= nil and type(options.equal_nan) ~= "boolean" then
    error("numlua.testing.assert_array_equal: equal_nan must be boolean",
      2)
  end
  if options.strict ~= nil and type(options.strict) ~= "boolean" then
    error("numlua.testing.assert_array_equal: strict must be boolean", 2)
  end
  if options.err_msg ~= nil and type(options.err_msg) ~= "string" then
    error("numlua.testing.assert_array_equal: err_msg must be a string", 2)
  end
  local a = shape_array_like(actual, "testing.assert_array_equal")
  local b = shape_array_like(desired, "testing.assert_array_equal")
  local function fail(message)
    local extra = options.err_msg and (": " .. options.err_msg) or ""
    error("numlua.testing.assert_array_equal: " .. message .. extra, 2)
  end
  local ashape, bshape = a:sizes(), b:sizes()
  if #ashape ~= #bshape then fail("shapes are not equal") end
  for index = 1, #ashape do
    if ashape[index] ~= bshape[index] then fail("shapes are not equal") end
  end
  if options.strict and a:dtype() ~= b:dtype() then
    fail("dtypes are not equal")
  end
  local nan_equal = options.equal_nan
  if nan_equal == nil then nan_equal = true end
  if not numlua.array_equal(a, b, nan_equal) then
    fail("arrays are not equal")
  end
  return true
end

function numlua.testing.assert_equal(actual, desired, options)
  return numlua.testing.assert_array_equal(actual, desired, options)
end

function numlua.testing.assert_allclose(actual, desired, options)
  if options ~= nil and type(options) ~= "table" then
    error("numlua.testing.assert_allclose: options must be a table or nil",
      2)
  end
  options = options or {}
  for key in pairs(options) do
    if key ~= "rtol" and key ~= "atol" and key ~= "equal_nan" and
        key ~= "err_msg" then
      error("numlua.testing.assert_allclose: unknown option '" ..
        tostring(key) .. "'", 2)
    end
  end
  local rtol = options.rtol == nil and 1e-7 or options.rtol
  local atol = options.atol == nil and 0 or options.atol
  if type(rtol) ~= "number" or rtol ~= rtol or rtol < 0 then
    error("numlua.testing.assert_allclose: rtol must be non-negative", 2)
  end
  if type(atol) ~= "number" or atol ~= atol or atol < 0 then
    error("numlua.testing.assert_allclose: atol must be non-negative", 2)
  end
  if options.equal_nan ~= nil and type(options.equal_nan) ~= "boolean" then
    error("numlua.testing.assert_allclose: equal_nan must be boolean", 2)
  end
  if options.err_msg ~= nil and type(options.err_msg) ~= "string" then
    error("numlua.testing.assert_allclose: err_msg must be a string", 2)
  end
  local nan_equal = options.equal_nan
  if nan_equal == nil then nan_equal = true end
  if not numlua.allclose(actual, desired, rtol, atol, nan_equal) then
    local extra = options.err_msg and (": " .. options.err_msg) or ""
    error("numlua.testing.assert_allclose: arrays are not close" .. extra, 2)
  end
  return true
end

function numlua.testing.assert_array_almost_equal(actual, desired, decimal)
  decimal = decimal == nil and 6 or decimal
  if type(decimal) ~= "number" or decimal ~= decimal then
    error("numlua.testing.assert_array_almost_equal: decimal must be a " ..
      "number", 2)
  end
  local a = shape_array_like(actual, "testing.assert_array_almost_equal")
  local b = shape_array_like(desired, "testing.assert_array_almost_equal")
  local ashape, bshape = a:sizes(), b:sizes()
  if #ashape ~= #bshape then
    error("numlua.testing.assert_array_almost_equal: shapes are not equal",
      2)
  end
  for index = 1, #ashape do
    if ashape[index] ~= bshape[index] then
      error("numlua.testing.assert_array_almost_equal: shapes are not equal",
        2)
    end
  end
  local atol = 1.5 * 10 ^ (-decimal)
  if not numlua.allclose(a, b, 0, atol, false) then
    error("numlua.testing.assert_array_almost_equal: arrays are not almost " ..
      "equal", 2)
  end
  return true
end

function numlua.testing.assert_raises(callback, ...)
  if type(callback) ~= "function" then
    error("numlua.testing.assert_raises: callback must be a function", 2)
  end
  local results = { pcall(callback, ...) }
  if results[1] then
    error("numlua.testing.assert_raises: callback did not raise an error", 2)
  end
  return tostring(results[2])
end

function numlua.testing.assert_almost_equal(actual, desired, decimal)
  decimal = decimal == nil and 7 or decimal
  if type(decimal) ~= "number" or decimal ~= decimal then
    error("numlua.testing.assert_almost_equal: decimal must be a number", 2)
  end
  local a = shape_array_like(actual, "testing.assert_almost_equal")
  local b = shape_array_like(desired, "testing.assert_almost_equal")
  local ashape, bshape = a:sizes(), b:sizes()
  if #ashape ~= #bshape then
    error("numlua.testing.assert_almost_equal: shapes are not equal", 2)
  end
  for index = 1, #ashape do
    if ashape[index] ~= bshape[index] then
      error("numlua.testing.assert_almost_equal: shapes are not equal", 2)
    end
  end
  local atol = 1.5 * 10 ^ (-decimal)
  if not numlua.allclose(a, b, 0, atol, false) then
    error("numlua.testing.assert_almost_equal: arrays are not almost equal",
      2)
  end
  return true
end

function numlua.testing.assert_array_less(x, y, options)
  if options ~= nil and type(options) ~= "table" then
    error("numlua.testing.assert_array_less: options must be a table or nil",
      2)
  end
  options = options or {}
  for key in pairs(options) do
    if key ~= "err_msg" and key ~= "strict" then
      error("numlua.testing.assert_array_less: unknown option '" ..
        tostring(key) .. "'", 2)
    end
  end
  if options.err_msg ~= nil and type(options.err_msg) ~= "string" then
    error("numlua.testing.assert_array_less: err_msg must be a string", 2)
  end
  if options.strict ~= nil and type(options.strict) ~= "boolean" then
    error("numlua.testing.assert_array_less: strict must be boolean", 2)
  end
  local a = shape_array_like(x, "testing.assert_array_less")
  local b = shape_array_like(y, "testing.assert_array_less")
  if options.strict then
    local ashape, bshape = a:sizes(), b:sizes()
    if #ashape ~= #bshape then
      error("numlua.testing.assert_array_less: shapes are not equal", 2)
    end
    for index = 1, #ashape do
      if ashape[index] ~= bshape[index] then
        error("numlua.testing.assert_array_less: shapes are not equal", 2)
      end
    end
    if a:dtype() ~= b:dtype() then
      error("numlua.testing.assert_array_less: dtypes are not equal", 2)
    end
  end
  local less = a:lt(b):logical_or(a:ne(a):logical_and(b:ne(b)))
  local ok, reduced = pcall(function() return less:all():item() ~= false end)
  if not ok or not reduced then
    local extra = options.err_msg and (": " .. options.err_msg) or ""
    error("numlua.testing.assert_array_less: arrays are not ordered by less" ..
      extra, 2)
  end
  return true
end

function numlua.testing.assert_string_equal(actual, desired)
  if type(actual) ~= "string" then
    error("numlua.testing.assert_string_equal: actual must be a string", 2)
  end
  if type(desired) ~= "string" then
    error("numlua.testing.assert_string_equal: desired must be a string", 2)
  end
  if actual ~= desired then
    error("numlua.testing.assert_string_equal: strings differ: '" ..
      actual .. "' != '" .. desired .. "'", 2)
  end
  return true
end

function numlua.testing.assert_raises_regex(callback, pattern, ...)
  if type(callback) ~= "function" then
    error("numlua.testing.assert_raises_regex: callback must be a function",
      2)
  end
  if type(pattern) ~= "string" then
    error("numlua.testing.assert_raises_regex: pattern must be a string", 2)
  end
  local results = { pcall(callback, ...) }
  if results[1] then
    error("numlua.testing.assert_raises_regex: callback did not raise an " ..
      "error", 2)
  end
  local message = tostring(results[2])
  if message:find(pattern) == nil then
    error("numlua.testing.assert_raises_regex: error message '" .. message ..
      "' does not match pattern '" .. pattern .. "'", 2)
  end
  return message
end

function numlua.testing.assert_approx_equal(actual, desired, significant)
  local function number(value, label)
    if type(value) == "number" then return value end
    if torch.is_tensor(value) and value:numel() == 1 then
      return value:item()
    end
    error("numlua.testing.assert_approx_equal: " .. label ..
      " must be a scalar number", 3)
  end
  actual = number(actual, "actual")
  desired = number(desired, "desired")
  significant = significant == nil and 7 or significant
  if type(significant) ~= "number" or significant ~= significant or
      significant % 1 ~= 0 or significant < 1 then
    error("numlua.testing.assert_approx_equal: significant must be a " ..
      "positive integer", 2)
  end
  if desired == actual then return true end
  local function is_nan(v) return v ~= v end
  local function is_finite(v) return v == v and v ~= math.huge and
    v ~= -math.huge end
  if not (is_finite(actual) and is_finite(desired)) then
    if is_nan(actual) and is_nan(desired) then return true end
    error("numlua.testing.assert_approx_equal: items are not equal to " ..
      significant .. " significant digits", 2)
  end
  local scale = 0.5 * (math.abs(desired) + math.abs(actual))
  if scale > 0 then
    scale = 10 ^ math.floor(math.log(scale) / math.log(10))
  else
    scale = 1
  end
  local sc_desired = scale ~= 0 and desired / scale or 0
  local sc_actual = scale ~= 0 and actual / scale or 0
  if math.abs(sc_desired - sc_actual) >= 10 ^ (-(significant - 1)) then
    error("numlua.testing.assert_approx_equal: items are not equal to " ..
      significant .. " significant digits", 2)
  end
  return true
end

numlua._ulp_util = {}

function numlua._ulp_util.parameters(dtype)
  if dtype == "float16" then
    return 11, 5, 15
  elseif dtype == "float32" then
    return 24, 8, 127
  end
  return 53, 11, 1023
end

function numlua._ulp_util.precision(dtype)
  if dtype == "float16" then return 11 end
  if dtype == "float32" then return 24 end
  return 53
end

function numlua._ulp_util.ordered(x, precision)
  precision = precision or 53
  if x ~= x or x == math.huge or x == -math.huge then return nil end
  if x == 0 then return 0, 0, false end
  local negative = x < 0
  local ax = math.abs(x)
  local _, bits, bias = numlua._ulp_util.parameters(
    precision == 11 and "float16" or (precision == 24 and "float32"
      or "float64"))
  local fbits = precision - 1
  local m, e = math.frexp(ax)
  local exponent = 0
  local fraction
  if ax >= 2 ^ (1 - bias) then
    exponent = e + bias - 1
    fraction = m * 2 ^ precision - 2 ^ fbits
  else
    exponent = 0
    fraction = m * 2 ^ (e - (1 - bias - fbits))
  end
  local hi, lo
  if fbits >= 32 then
    hi = exponent * 2 ^ (fbits - 32) + math.floor(fraction / 4294967296)
    lo = fraction % 4294967296
  else
    local total = exponent * 2 ^ fbits + fraction
    hi = math.floor(total / 4294967296)
    lo = total % 4294967296
  end
  return hi, lo, negative
end

function numlua._ulp_util.spacing(x, precision)
  precision = precision or 53
  local _, _, bias = numlua._ulp_util.parameters(
    precision == 11 and "float16" or (precision == 24 and "float32"
      or "float64"))
  local fbits = precision - 1
  if x ~= x or x == math.huge or x == -math.huge then return nil end
  local ax = math.abs(x)
  if ax < 2 ^ (1 - bias) then return 2 ^ (1 - bias - fbits) end
  local _, e = math.frexp(ax)
  return 2 ^ (e - precision)
end

function numlua._ulp_util.distance(a, b, precision)
  precision = precision or 53
  if a == b then return 0 end
  if a ~= a and b ~= b then return 0 end
  if a ~= a or b ~= b then return math.huge end
  if a == math.huge or a == -math.huge or b == math.huge or
      b == -math.huge then
    return math.huge
  end
  local ah, al, an = numlua._ulp_util.ordered(a, precision)
  local bh, bl, bn = numlua._ulp_util.ordered(b, precision)
  if an == bn then
    local dh, dl = ah - bh, al - bl
    if dl < 0 then dl = dl + 4294967296; dh = dh - 1 end
    return math.abs(dh * 4294967296 + dl)
  end
  local lo = al + bl
  local carry = 0
  if lo >= 4294967296 then lo = lo - 4294967296; carry = 1 end
  return (ah + bh + carry) * 4294967296 + lo
end

function numlua._ulp_util.pair_shapes(a, b, name)
  local ashape, bshape = a:sizes(), b:sizes()
  if #ashape ~= #bshape then
    error("numlua.testing." .. name .. ": shapes are not equal", 3)
  end
  for index = 1, #ashape do
    if ashape[index] ~= bshape[index] then
      error("numlua.testing." .. name .. ": shapes are not equal", 3)
    end
  end
end

function numlua._ulp_util.pair_float(a, b, name)
  local common = numlua.result_type(a:dtype(), b:dtype())
  if common ~= "float16" and common ~= "float32" and common ~= "float64" then
    common = "float64"
  end
  if a:dtype() ~= common then a = a:to(common) end
  if b:dtype() ~= common then b = b:to(common) end
  return a, b
end

function numlua.testing.assert_array_max_ulp(a, b, maxulp, dtype)
  maxulp = maxulp == nil and 1 or maxulp
  if type(maxulp) ~= "number" or maxulp ~= maxulp or maxulp < 0 then
    error("numlua.testing.assert_array_max_ulp: maxulp must be " ..
      "non-negative", 2)
  end
  local left = shape_array_like(a, "testing.assert_array_max_ulp")
  local right = shape_array_like(b, "testing.assert_array_max_ulp")
  if dtype ~= nil then
    if type(dtype) ~= "string" and type(dtype) ~= "number" then
      error("numlua.testing.assert_array_max_ulp: dtype must be a dtype or " ..
        "nil", 2)
    end
    left = left:to(dtype)
    right = right:to(dtype)
  end
  left, right = numlua._ulp_util.pair_float(left, right,
    "assert_array_max_ulp")
  numlua._ulp_util.pair_shapes(left, right, "assert_array_max_ulp")
  local precision = numlua._ulp_util.precision(left:dtype())
  local flat_left = left:contiguous():reshape({ left:numel() }):totable()
  local flat_right = right:contiguous():reshape({ right:numel() }):totable()
  local diffs = {}
  local max_difference = 0
  for index = 1, #flat_left do
    local difference = numlua._ulp_util.distance(flat_left[index],
      flat_right[index], precision)
    diffs[index] = difference
    if difference > max_difference then max_difference = difference end
  end
  if max_difference > maxulp then
    error(string.format(
      "Arrays are not almost equal up to %g ULP (max difference is %g ULP)",
      maxulp, max_difference), 2)
  end
  if #diffs == 0 then
    return torch.empty(left:sizes(), { dtype = "float64" })
  end
  return torch.tensor(diffs, { dtype = "float64" }):reshape(left:sizes())
end

function numlua.testing.assert_array_almost_equal_nulp(x, y, nulp)
  nulp = nulp == nil and 1 or nulp
  if type(nulp) ~= "number" or nulp ~= nulp or nulp % 1 ~= 0 or nulp < 0 then
    error("numlua.testing.assert_array_almost_equal_nulp: nulp must be a " ..
      "non-negative integer", 2)
  end
  local left = shape_array_like(x,
    "testing.assert_array_almost_equal_nulp")
  local right = shape_array_like(y,
    "testing.assert_array_almost_equal_nulp")
  left, right = numlua._ulp_util.pair_float(left, right,
    "assert_array_almost_equal_nulp")
  numlua._ulp_util.pair_shapes(left, right,
    "assert_array_almost_equal_nulp")
  local precision = numlua._ulp_util.precision(left:dtype())
  local flat_left = left:contiguous():reshape({ left:numel() }):totable()
  local flat_right = right:contiguous():reshape({ right:numel() }):totable()
  for index = 1, #flat_left do
    local a, b = flat_left[index], flat_right[index]
    if a ~= b then
      local maxabs = math.max(math.abs(a), math.abs(b))
      local spacing = numlua._ulp_util.spacing(maxabs, precision)
      local allowed = (spacing == nil) and math.huge or (nulp * spacing)
      if not (math.abs(a - b) <= allowed) then
        error(string.format("Arrays are not equal to %d ULP", nulp), 2)
      end
    end
  end
  return true
end

numlua._arrayterator_mt = {}
numlua._arrayterator_mt.__index = numlua._arrayterator_mt

function numlua.lib.Arrayterator(var, buf_size)
  var = shape_array_like(var, "lib.Arrayterator")
  if buf_size ~= nil and (type(buf_size) ~= "number" or buf_size ~= buf_size or
      buf_size % 1 ~= 0 or buf_size < 1) then
    error("numlua.lib.Arrayterator: buf_size must be a positive integer or " ..
      "nil", 2)
  end
  local ndim = var:dim()
  local start, stop, step, shape = {}, {}, {}, {}
  for dim = 1, ndim do
    start[dim] = 1
    stop[dim] = var:size(dim)
    step[dim] = 1
    shape[dim] = var:size(dim)
  end
  return setmetatable({
    var = var,
    buf_size = buf_size,
    start = start,
    stop = stop,
    step = step,
    shape = shape,
    ndim = ndim,
    size = var:numel(),
  }, numlua._arrayterator_mt)
end

function numlua._arrayterator_mt._slice_tensor(self, starts, stops, steps)
  local result = self.var
  for dim = 1, self.ndim do
    local indices = {}
    for value = starts[dim], stops[dim], steps[dim] do
      indices[#indices + 1] = value
    end
    if #indices == 0 then
      error("numlua.lib.Arrayterator: empty slices are not supported", 2)
    end
    local full = #indices == result:size(dim) and steps[dim] == 1 and
      indices[1] == 1
    if not full then
      result = result:index_select(dim,
        torch.tensor(indices, { dtype = "int64" }))
    end
  end
  return result
end

function numlua._arrayterator_mt.tensor(self)
  return self:_slice_tensor(self.start, self.stop, self.step)
end

function numlua._arrayterator_mt.slice(self, axis, start_value, stop_value,
    step_value)
  if type(axis) ~= "number" or axis ~= axis or axis % 1 ~= 0 or axis == 0 then
    error("numlua.lib.Arrayterator.slice: axis must be a non-zero integer", 2)
  end
  local dim = axis > 0 and axis or self.ndim + axis + 1
  if dim < 1 or dim > self.ndim then
    error("numlua.lib.Arrayterator.slice: axis is out of range", 2)
  end
  local length = self.shape[dim]
  local function normalize(value, default)
    if value == nil then return default end
    if type(value) ~= "number" or value ~= value or value % 1 ~= 0 then
      error("numlua.lib.Arrayterator.slice: slice bounds must be integers", 2)
    end
    if value < 0 then value = length + value + 1 end
    if value < 1 or value > length then
      error("numlua.lib.Arrayterator.slice: slice bound is out of range", 2)
    end
    return value
  end
  start_value = normalize(start_value, 1)
  stop_value = normalize(stop_value, length)
  step_value = step_value == nil and 1 or step_value
  if type(step_value) ~= "number" or step_value ~= step_value or
      step_value % 1 ~= 0 or step_value < 1 then
    error("numlua.lib.Arrayterator.slice: step must be a positive integer", 2)
  end
  if start_value > stop_value then
    error("numlua.lib.Arrayterator.slice: empty slices are not supported", 2)
  end
  local start, stop, step, shape = {}, {}, {}, {}
  for index = 1, self.ndim do
    start[index] = self.start[index]
    stop[index] = self.stop[index]
    step[index] = self.step[index]
    shape[index] = self.shape[index]
  end
  start[dim] = self.start[dim] + (start_value - 1) * self.step[dim]
  stop[dim] = self.start[dim] + (stop_value - 1) * self.step[dim]
  step[dim] = self.step[dim] * step_value
  shape[dim] = math.floor((stop[dim] - start[dim]) / step[dim]) + 1
  local size = 1
  for index = 1, self.ndim do size = size * shape[index] end
  return setmetatable({
    var = self.var,
    buf_size = self.buf_size,
    start = start,
    stop = stop,
    step = step,
    shape = shape,
    ndim = self.ndim,
    size = size,
  }, numlua._arrayterator_mt)
end

function numlua._arrayterator_mt.blocks(self)
  if self.ndim == 0 then
    local yielded = false
    return function()
      if yielded then return nil end
      yielded = true
      return self.var
    end
  end
  local total = 1
  for dim = 1, self.ndim do total = total * self.shape[dim] end
  local block_size = {}
  local remaining = self.buf_size or total
  for dim = self.ndim, 1, -1 do
    if remaining == 0 then
      block_size[dim] = 1
    elseif remaining <= self.shape[dim] then
      block_size[dim] = remaining
      remaining = math.floor(remaining / self.shape[dim])
    else
      block_size[dim] = self.shape[dim]
      remaining = math.floor(remaining / self.shape[dim])
    end
  end
  local ranges = {}
  local empty = false
  for dim = 1, self.ndim do
    local list = {}
    local start = self.start[dim]
    while start <= self.stop[dim] do
      local available = math.floor(
        (self.stop[dim] - start) / self.step[dim]) + 1
      local count = math.min(block_size[dim], available)
      local last = start + (count - 1) * self.step[dim]
      list[#list + 1] = { start, last }
      start = last + self.step[dim]
    end
    if #list == 0 then empty = true end
    ranges[dim] = list
  end
  if empty then return function() return nil end end
  local counters = {}
  for dim = 1, self.ndim do counters[dim] = 1 end
  local done = false
  return function()
    if done then return nil end
    local starts, stops = {}, {}
    for dim = 1, self.ndim do
      local range = ranges[dim][counters[dim]]
      starts[dim] = range[1]
      stops[dim] = range[2]
    end
    local block = self:_slice_tensor(starts, stops, self.step)
    local dim = self.ndim
    while dim >= 1 do
      counters[dim] = counters[dim] + 1
      if counters[dim] <= #ranges[dim] then break end
      counters[dim] = 1
      dim = dim - 1
    end
    if dim < 1 then done = true end
    return block
  end
end

function numlua._arrayterator_mt.flat(self)
  local data = self:tensor()
  local values = data:reshape({ data:numel() }):totable()
  local index = 0
  return function()
    index = index + 1
    if index > #values then return nil end
    return values[index]
  end
end

-- Eager top-level compatibility alias for the lib.format wrapper.
numlua.memmap = npy.format.open_memmap

numlua._flatiter_mt = {}
numlua._flatiter_mt.__index = numlua._flatiter_mt

function numlua._flatiter_mt.next(self)
  self.index = self.index + 1
  if self.index > #self._values then return nil end
  return self._values[self.index]
end

function numlua._flatiter_mt.__call(self)
  return self:next()
end

function numlua._flatiter_mt.reset(self)
  self.index = 0
  return self
end

function numlua._flatiter_mt.copy(self)
  local copy = numlua.flatiter(self.base)
  copy.index = self.index
  return copy
end

function numlua.flatiter(t)
  t = shape_array_like(t, "flatiter")
  local values = t:contiguous():reshape({ t:numel() }):totable()
  return setmetatable({
    base = t,
    _values = values,
    index = 0,
  }, numlua._flatiter_mt)
end

numlua._npzfile_mt = {}
numlua._npzfile_mt.__index = function(self, key)
  local mt = numlua._npzfile_mt
  if type(key) == "string" then
    local method = mt[key]
    if method ~= nil then return method end
  end
  if self._closed then
    error("numlua.lib.npyio.NpzFile: archive is closed", 2)
  end
  local value = self._data[key]
  if value ~= nil then return value end
  error("numlua.lib.npyio.NpzFile: key '" .. tostring(key) .. "' not found",
    2)
end

function numlua.lib.npyio.NpzFile(path, options)
  local data = numlua.loadz(path, options)
  local files = {}
  for key in pairs(data) do files[#files + 1] = key end
  table.sort(files)
  return setmetatable({
    _data = data,
    files = files,
    _closed = false,
    _path = type(path) == "string" and path or nil,
  }, numlua._npzfile_mt)
end

function numlua._npzfile_mt.get(self, key, default)
  if self._closed then
    error("numlua.lib.npyio.NpzFile: archive is closed", 2)
  end
  if type(key) ~= "string" then
    error("numlua.lib.npyio.NpzFile: key must be a string", 2)
  end
  local value = self._data[key]
  if value ~= nil then return value end
  return default
end

function numlua._npzfile_mt.keys(self)
  if self._closed then
    error("numlua.lib.npyio.NpzFile: archive is closed", 2)
  end
  local result = {}
  for index = 1, #self.files do result[index] = self.files[index] end
  return result
end

function numlua._npzfile_mt.values(self)
  if self._closed then
    error("numlua.lib.npyio.NpzFile: archive is closed", 2)
  end
  local result = {}
  for index = 1, #self.files do
    result[index] = self._data[self.files[index]]
  end
  return result
end

function numlua._npzfile_mt.items(self)
  if self._closed then
    error("numlua.lib.npyio.NpzFile: archive is closed", 2)
  end
  local result = {}
  for key, value in pairs(self._data) do result[key] = value end
  return result
end

function numlua._npzfile_mt.close(self)
  self._closed = true
  self._data = {}
  return true
end

function numlua._npzfile_mt.is_closed(self)
  return self._closed
end

numlua.random.SeedSequence = setmetatable({}, {
  __call = function(_, entropy, spawn_key, pool_size)
    if entropy == nil then entropy = 0 end
    if spawn_key == nil then spawn_key = {} end
    if type(spawn_key) ~= "table" then
      error("numlua.random.SeedSequence: spawn_key must be a table", 2)
    end
    local key_copy = {}
    for index = 1, #spawn_key do
      local value = spawn_key[index]
      if type(value) ~= "number" or value ~= value or value % 1 ~= 0 or
          value < 0 then
        error("numlua.random.SeedSequence: spawn_key entries must be " ..
          "non-negative integers", 2)
      end
      key_copy[index] = value
    end
    if pool_size == nil then pool_size = 4 end
    if type(pool_size) ~= "number" or pool_size ~= pool_size or
        pool_size % 1 ~= 0 or pool_size < 1 then
      error("numlua.random.SeedSequence: pool_size must be a positive integer",
        2)
    end
    return setmetatable({
      entropy = entropy,
      spawn_key = key_copy,
      pool_size = pool_size,
      n_children_spawned = 0,
    }, numlua._seedsequence_mt or {})
  end,
})
numlua._seedsequence_mt = {}
numlua._seedsequence_mt.__index = numlua._seedsequence_mt

function numlua._seedsequence_mt.generate_state(self, n, dtype)
  if type(n) ~= "number" or n ~= n or n % 1 ~= 0 or n < 0 then
    error("numlua.random.SeedSequence.generate_state: n must be a " ..
      "non-negative integer", 2)
  end
  if dtype ~= nil and dtype ~= "uint32" and dtype ~= "uint64" then
    error("numlua.random.SeedSequence.generate_state: dtype must be " ..
      "'uint32' or 'uint64'", 2)
  end
  local seed = 1
  local function feed(value)
    local text = tostring(value)
    for index = 1, #text do
      seed = (seed * 131 + text:byte(index)) % 2147483647
    end
  end
  feed(self.entropy)
  feed("|")
  for index = 1, #self.spawn_key do
    feed(self.spawn_key[index])
    feed(",")
  end
  feed(self.pool_size)
  if seed == 0 then seed = 1 end
  local values = {}
  for index = 1, n do
    seed = (seed * 48271) % 2147483647
    values[index] = seed
  end
  return torch.tensor(values, { dtype = "int64" })
end

function numlua._seedsequence_mt.spawn(self, n_children)
  if type(n_children) ~= "number" or n_children ~= n_children or
      n_children % 1 ~= 0 or n_children < 0 then
    error("numlua.random.SeedSequence.spawn: n_children must be a " ..
      "non-negative integer", 2)
  end
  local children = {}
  for index = 1, n_children do
    local key = {}
    for key_index = 1, #self.spawn_key do
      key[key_index] = self.spawn_key[key_index]
    end
    key[#key + 1] = self.n_children_spawned
    self.n_children_spawned = self.n_children_spawned + 1
    children[index] = numlua.random.SeedSequence(self.entropy, key,
      self.pool_size)
  end
  return children
end

numlua._bitgen_mt = {}
numlua._bitgen_mt.__index = numlua._bitgen_mt

function numlua._bitgen_mt.seed(self, seed)
  if type(seed) ~= "number" or seed ~= seed or seed % 1 ~= 0 then
    error("numlua.random." .. (self.algorithm or "BitGenerator") ..
      ".seed: seed must be an integer", 2)
  end
  local saved = numlua._rng.state
  local mixed = seed
  if self.algorithm ~= "PCG64" then
    for index = 1, #self.algorithm do
      mixed = (mixed + self.algorithm:byte(index) * 17) % 2147483647
    end
  end
  numlua._rng.seed(mixed)
  self._state = numlua._rng.state
  numlua._rng.state = saved
  return nil
end

function numlua._bitgen_mt.get_state(self)
  return { algorithm = self.algorithm, state = self._state }
end

function numlua._bitgen_mt.set_state(self, state)
  if type(state) ~= "table" then
    error("numlua.random." .. (self.algorithm or "BitGenerator") ..
      ".set_state: state must be a table", 2)
  end
  local value = state.state
  if type(value) ~= "number" or value ~= value or value % 1 ~= 0 or
      value < 1 or value > 4294967295 then
    error("numlua.random." .. (self.algorithm or "BitGenerator") ..
      ".set_state: state must be an integer in [1, 4294967295]", 2)
  end
  self._state = value
end

function numlua._bitgen_mt.next_u32(self)
  local value = self._state
  value = bit.bxor(value, bit.lshift(value, 13))
  value = bit.bxor(value, bit.rshift(value, 17))
  value = bit.bxor(value, bit.lshift(value, 5))
  if value < 0 then value = value + 4294967296 end
  self._state = value
  return value
end

function numlua._bitgen_mt.random_raw(self, size)
  if size == nil then
    return self:next_u32()
  end
  local shape
  if type(size) == "number" then
    if size ~= size or size % 1 ~= 0 or size < 0 then
      error("numlua.random." .. self.algorithm ..
        ".random_raw: size must be a non-negative integer or table", 2)
    end
    shape = { size }
  elseif type(size) == "table" then
    shape = size
  else
    error("numlua.random." .. self.algorithm ..
      ".random_raw: size must be a non-negative integer or table", 2)
  end
  local count = 1
  for index = 1, #shape do
    local dimension = shape[index]
    if type(dimension) ~= "number" or dimension ~= dimension or
        dimension % 1 ~= 0 or dimension < 0 then
      error("numlua.random." .. self.algorithm ..
        ".random_raw: shape entries must be non-negative integers", 2)
    end
    count = count * dimension
  end
  local values = {}
  for index = 1, count do values[index] = self:next_u32() end
  if count == 0 then
    return torch.empty(shape, { dtype = "int64" })
  end
  return torch.tensor(values, { dtype = "int64" }):reshape(shape)
end

function numlua.random._new_bit_generator(name, seed)
  local saved = numlua._rng.state
  if seed ~= nil then
    local mixed = seed
    if name ~= "PCG64" then
      for index = 1, #name do
        mixed = (mixed + name:byte(index) * 17) % 2147483647
      end
    end
    numlua._rng.seed(mixed)
  end
  local state = numlua._rng.state
  numlua._rng.state = saved
  return setmetatable({ algorithm = name, _state = state }, numlua._bitgen_mt)
end

function numlua.random._define_bit_generator(name)
  numlua.random[name] = setmetatable({ __name = name }, {
    __call = function(_, seed)
      if seed ~= nil and (type(seed) ~= "number" or seed ~= seed or
          seed % 1 ~= 0) then
        error("numlua.random." .. name ..
          ": seed must be an integer or nil", 2)
      end
      return numlua.random._new_bit_generator(name, seed)
    end,
    __tostring = function() return name end,
  })
end
numlua.random._define_bit_generator("PCG64")
numlua.random._define_bit_generator("MT19937")
numlua.random._define_bit_generator("SFC64")
numlua.random._define_bit_generator("Philox")

numlua._generator_mt = {}
numlua._generator_mt.__index = numlua._generator_mt

function numlua._generator_mt._invoke(self, func, ...)
  local saved = numlua._rng.state
  numlua._rng.state = self._state
  local results = { pcall(func, ...) }
  self._state = numlua._rng.state
  if self.bit_generator ~= nil then
    self.bit_generator._state = self._state
  end
  numlua._rng.state = saved
  if not results[1] then error(results[2], 0) end
  return unpack(results, 2, table.maxn(results))
end

function numlua.random.default_rng(seed)
  if type(seed) == "table" and getmetatable(seed) == numlua._generator_mt then
    return seed
  end
  if type(seed) == "table" and getmetatable(seed) == numlua._bitgen_mt then
    return setmetatable({
      _state = seed._state,
      bit_generator = seed,
    }, numlua._generator_mt)
  end
  if seed ~= nil and (type(seed) ~= "number" or seed ~= seed or
      seed % 1 ~= 0) then
    error("numlua.random.default_rng expects an integer seed, Generator, " ..
      "BitGenerator, or nil", 2)
  end
  local bit_generator
  local state
  if seed ~= nil then
    bit_generator = numlua.random.PCG64(seed)
    state = bit_generator._state
  else
    bit_generator = numlua.random.PCG64(0)
    state = numlua._rng.state
    bit_generator._state = state
  end
  return setmetatable({
    _state = state,
    bit_generator = bit_generator,
  }, numlua._generator_mt)
end

function numlua._generator_mt.random(self, size, dtype, out)
  local result = self:_invoke(random_api.random_sample, size)
  if dtype ~= nil then
    if type(dtype) ~= "string" and type(dtype) ~= "number" then
      error("numlua.random.Generator.random: dtype must be a floating " ..
        "dtype or nil", 2)
    end
    local ok, converted = pcall(numlua.astype, result, dtype)
    if not ok then
      error("numlua.random.Generator.random: unsupported dtype " ..
        tostring(dtype), 2)
    end
    result = converted
    local name = result:dtype()
    if name ~= "float16" and name ~= "float32" and name ~= "float64" then
      error("numlua.random.Generator.random: dtype must be float16, " ..
        "float32, or float64", 2)
    end
  end
  if out ~= nil then
    if not torch.is_tensor(out) then
      error("numlua.random.Generator.random: out must be a tensor or nil", 2)
    end
    local expected = result:sizes()
    local actual = out:sizes()
    if #expected ~= #actual then
      error("numlua.random.Generator.random: out shape mismatch", 2)
    end
    for index = 1, #expected do
      if expected[index] ~= actual[index] then
        error("numlua.random.Generator.random: out shape mismatch", 2)
      end
    end
    out:copy_(result)
    return out
  end
  return result
end

function numlua._generator_mt.random_sample(self, size)
  return self:_invoke(random_api.random_sample, size)
end

function numlua._generator_mt.ranf(self, size)
  return self:_invoke(random_api.random_sample, size)
end

function numlua._generator_mt.sample(self, size)
  return self:_invoke(random_api.random_sample, size)
end

function numlua._generator_mt.uniform(self, low, high, size)
  return self:_invoke(random_api.uniform, low, high, size)
end

function numlua._generator_mt.integers(self, low, high, size, endpoint, dtype)
  if high == nil then high = low; low = 0 end
  if endpoint ~= nil and type(endpoint) ~= "boolean" then
    error("numlua.random.Generator.integers: endpoint must be boolean", 2)
  end
  if endpoint then high = high + 1 end
  local result = self:_invoke(random_api.randint, low, high, size)
  if dtype ~= nil then result = numlua.astype(result, dtype) end
  return result
end

function numlua._generator_mt.bytes(self, length)
  return self:_invoke(random_api.bytes, length)
end

function numlua._generator_mt.normal(self, loc, scale, size)
  return self:_invoke(random_api.normal, loc, scale, size)
end

function numlua._generator_mt.standard_normal(self, size)
  return self:_invoke(random_api.standard_normal, size)
end

function numlua._generator_mt.exponential(self, scale, size)
  return self:_invoke(random_api.exponential, scale, size)
end

function numlua._generator_mt.poisson(self, lam, size)
  return self:_invoke(random_api.poisson, lam, size)
end

function numlua._generator_mt.binomial(self, trials, probability, size)
  return self:_invoke(random_api.binomial, trials, probability, size)
end

function numlua._generator_mt.gamma(self, shape, scale, size)
  return self:_invoke(random_api.gamma, shape, scale, size)
end

function numlua._generator_mt.beta(self, alpha, beta, size)
  return self:_invoke(random_api.beta, alpha, beta, size)
end

function numlua._generator_mt.geometric(self, probability, size)
  return self:_invoke(random_api.geometric, probability, size)
end

function numlua._generator_mt.choice(self, source, size, replace, probabilities)
  return self:_invoke(random_api.choice, source, size, replace, probabilities)
end

function numlua._generator_mt.shuffle(self, t, axis)
  return self:_invoke(random_api.shuffle, t, axis)
end

function numlua._generator_mt.permutation(self, source, axis)
  return self:_invoke(random_api.permutation, source, axis)
end

function numlua._generator_mt.permuted(self, x, axis, out)
  local t = shape_array_like(x, "random.Generator.permuted")
  if t:dim() < 1 then
    error("numlua.random.Generator.permuted: x must be at least 1-D", 2)
  end
  if out ~= nil then
    if not torch.is_tensor(out) then
      error("numlua.random.Generator.permuted: out must be a tensor or nil",
        2)
    end
    local expected, actual = t:sizes(), out:sizes()
    if #expected ~= #actual then
      error("numlua.random.Generator.permuted: out shape mismatch", 2)
    end
    for index = 1, #expected do
      if expected[index] ~= actual[index] then
        error("numlua.random.Generator.permuted: out shape mismatch", 2)
      end
    end
  end
  local result = t:clone()
  local ndim = result:dim()
  if axis == nil then
    local flat = result:reshape(-1)
    self:_invoke(random_api.shuffle, flat, 1)
    result = flat:reshape(t:sizes())
  else
    if type(axis) ~= "number" or axis ~= axis or axis % 1 ~= 0 or
        axis == 0 then
      error("numlua.random.Generator.permuted: axis must be a non-zero " ..
        "integer or nil", 2)
    end
    local normalized = axis > 0 and axis or ndim + axis + 1
    if normalized < 1 or normalized > ndim then
      error("numlua.random.Generator.permuted: axis is out of range", 2)
    end
    if result:size(normalized) > 1 then
      local moved = numlua.moveaxis(result, normalized, ndim):clone()
      local moved_shape = moved:sizes()
      local rows = moved:reshape(-1, moved_shape[ndim])
      for row = 1, rows:size(1) do
        self:_invoke(random_api.shuffle, rows:select(1, row), 1)
      end
      result = numlua.moveaxis(
        rows:reshape(moved_shape), ndim, normalized):clone()
    end
  end
  if out ~= nil then
    out:copy_(result)
    return out
  end
  return result
end

function numlua._generator_mt.spawn(self, n_children)
  if type(n_children) ~= "number" or n_children ~= n_children or
      n_children % 1 ~= 0 or n_children < 0 then
    error("numlua.random.Generator.spawn: n_children must be a " ..
      "non-negative integer", 2)
  end
  local children = {}
  for index = 1, n_children do
    local seed = self:_invoke(random_api.randint, 1, 2147483647, nil):item()
    children[index] = numlua.random.default_rng(seed)
  end
  return children
end

function numlua._generator_mt.get_state(self)
  return { algorithm = "xorshift32", state = self._state }
end

function numlua._generator_mt.set_state(self, state)
  if type(state) ~= "table" then
    error("numlua.random.Generator.set_state expects a state table", 2)
  end
  local value = state.state
  if type(value) ~= "number" or value ~= value or value % 1 ~= 0 or
      value < 1 or value > 4294967295 then
    error("numlua.random.Generator.set_state: state must be an integer in " ..
      "[1, 4294967295]", 2)
  end
  self._state = value
  if self.bit_generator ~= nil then self.bit_generator._state = value end
end

function numlua._generator_mt.seed(self, seed)
  if type(seed) ~= "number" or seed ~= seed or seed % 1 ~= 0 then
    error("numlua.random.Generator.seed expects an integer", 2)
  end
  local saved = numlua._rng.state
  numlua._rng.state = self._state
  numlua._rng.seed(seed)
  self._state = numlua._rng.state
  if self.bit_generator ~= nil then
    self.bit_generator._state = self._state
  end
  numlua._rng.state = saved
end

function numlua._generator_mt.standard_gamma(self, shape, size)
  return self:_invoke(random_api.standard_gamma, shape, size)
end

function numlua._generator_mt.chisquare(self, df, size)
  return self:_invoke(random_api.chisquare, df, size)
end

function numlua._generator_mt.standard_exponential(self, size)
  return self:_invoke(random_api.standard_exponential, size)
end

function numlua._generator_mt.logistic(self, loc, scale, size)
  return self:_invoke(random_api.logistic, loc, scale, size)
end

function numlua._generator_mt.laplace(self, loc, scale, size)
  return self:_invoke(random_api.laplace, loc, scale, size)
end

function numlua._generator_mt.rayleigh(self, scale, size)
  return self:_invoke(random_api.rayleigh, scale, size)
end

function numlua._generator_mt.gumbel(self, loc, scale, size)
  return self:_invoke(random_api.gumbel, loc, scale, size)
end

function numlua._generator_mt.standard_cauchy(self, size)
  return self:_invoke(random_api.standard_cauchy, size)
end

function numlua._generator_mt.standard_t(self, df, size)
  return self:_invoke(random_api.standard_t, df, size)
end

function numlua._generator_mt.f(self, dfn, dfd, size)
  return self:_invoke(random_api.f, dfn, dfd, size)
end

function numlua._generator_mt.pareto(self, shape, size)
  return self:_invoke(random_api.pareto, shape, size)
end

function numlua._generator_mt.weibull(self, shape, size)
  return self:_invoke(random_api.weibull, shape, size)
end

function numlua._generator_mt.lognormal(self, mean, sigma, size)
  return self:_invoke(random_api.lognormal, mean, sigma, size)
end

function numlua._generator_mt.triangular(self, left, mode, right, size)
  return self:_invoke(random_api.triangular, left, mode, right, size)
end

function numlua._generator_mt.vonmises(self, mu, kappa, size)
  return self:_invoke(random_api.vonmises, mu, kappa, size)
end

function numlua._generator_mt.wald(self, mean, scale, size)
  return self:_invoke(random_api.wald, mean, scale, size)
end

function numlua._generator_mt.power(self, shape, size)
  return self:_invoke(random_api.power, shape, size)
end

function numlua._generator_mt.dirichlet(self, alpha, size)
  return self:_invoke(random_api.dirichlet, alpha, size)
end

function numlua._generator_mt.multinomial(self, trials, probabilities, size)
  return self:_invoke(random_api.multinomial, trials, probabilities, size)
end

function numlua._generator_mt.multivariate_normal(self, mean, covariance, size)
  return self:_invoke(random_api.multivariate_normal, mean, covariance, size)
end

function numlua._generator_mt.multivariate_hypergeometric(self, colors,
    samples, size)
  return self:_invoke(random_api.multivariate_hypergeometric, colors, samples,
    size)
end

function numlua._generator_mt.hypergeometric(self, good, bad, samples, size)
  return self:_invoke(random_api.hypergeometric, good, bad, samples, size)
end

function numlua._generator_mt.zipf(self, shape, size)
  return self:_invoke(random_api.zipf, shape, size)
end

function numlua._generator_mt.logseries(self, probability, size)
  return self:_invoke(random_api.logseries, probability, size)
end

function numlua._generator_mt.negative_binomial(self, successes, probability,
    size)
  return self:_invoke(random_api.negative_binomial, successes, probability,
    size)
end

function numlua._generator_mt.noncentral_chisquare(self, df, noncentrality,
    size)
  return self:_invoke(random_api.noncentral_chisquare, df, noncentrality, size)
end

function numlua._generator_mt.noncentral_f(self, dfn, dfd, noncentrality, size)
  return self:_invoke(random_api.noncentral_f, dfn, dfd, noncentrality, size)
end

function numlua._generator_mt.random_integers(self, low, high, size)
  return self:_invoke(random_api.random_integers, low, high, size)
end

function numlua._generator_mt.tomaxint(self, size)
  return self:_invoke(random_api.tomaxint, size)
end

numlua._datasource_mt = {}
numlua._datasource_mt.__index = numlua._datasource_mt

function numlua.lib.npyio.DataSource(root)
  if type(root) ~= "string" or root == "" then
    error("numlua.lib.npyio.DataSource expects a non-empty root path", 2)
  end
  return setmetatable({
    root = root,
    _handles = {},
    _closed = false,
  }, numlua._datasource_mt)
end

function numlua._datasource_mt.abspath(self, relative)
  if type(relative) ~= "string" or relative == "" then
    error("numlua.lib.npyio.DataSource.abspath expects a non-empty path", 2)
  end
  if relative:sub(1, 1) == "/" then return relative end
  local root = self.root:gsub("/+$", "")
  if root == "" then root = "/" end
  if root == "/" then return "/" .. relative end
  return root .. "/" .. relative
end

function numlua._datasource_mt.exists(self, relative)
  local path = self:abspath(relative)
  local handle = io.open(path, "rb")
  if handle == nil then return false end
  handle:close()
  return true
end

function numlua._datasource_mt.open(self, relative, mode)
  if self._closed then
    error("numlua.lib.npyio.DataSource: source is closed", 2)
  end
  mode = mode == nil and "r" or mode
  if type(mode) ~= "string" or mode == "" then
    error("numlua.lib.npyio.DataSource.open: mode must be a string", 2)
  end
  local path = self:abspath(relative)
  local handle, open_error = io.open(path, mode)
  if handle == nil then
    error("numlua.lib.npyio.DataSource.open: cannot open '" .. path ..
      "': " .. tostring(open_error), 2)
  end
  self._handles[handle] = path
  return handle
end

function numlua._datasource_mt.close(self)
  for handle in pairs(self._handles) do
    if io.type(handle) == "file" then
      pcall(function() handle:close() end)
    end
  end
  self._handles = {}
  self._closed = true
  return true
end

function numlua._datasource_mt.load(self, relative, options)
  if self._closed then
    error("numlua.lib.npyio.DataSource: source is closed", 2)
  end
  return numlua.load(self:abspath(relative), options)
end

function numlua._datasource_mt.save(self, relative, tensor, options)
  if self._closed then
    error("numlua.lib.npyio.DataSource: source is closed", 2)
  end
  return numlua.save(self:abspath(relative), tensor, options)
end

numlua._axes_util = {}

function numlua._axes_util.normalize(axis, ndim, name)
  if type(axis) ~= "table" then
    error("numlua." .. name .. ": axis must be a table of integers", 3)
  end
  if #axis == 0 then
    error("numlua." .. name .. ": axis table must not be empty", 3)
  end
  local result, seen = {}, {}
  for index = 1, #axis do
    local value = axis[index]
    if type(value) ~= "number" or value ~= value or value % 1 ~= 0 or
        value == 0 then
      error("numlua." .. name .. ": axis entries must be non-zero integers",
        3)
    end
    local dim = value < 0 and ndim + value + 1 or value
    if dim < 1 or dim > ndim then
      error("numlua." .. name .. ": axis is out of bounds", 3)
    end
    if seen[dim] then
      error("numlua." .. name .. ": repeated axis", 3)
    end
    seen[dim] = true
    result[#result + 1] = dim
  end
  return result
end

function numlua._axes_util.sum_keep(t, axes)
  for index = 1, #axes do t = t:sum(axes[index], true) end
  return t
end

function numlua._axes_util.combine_axes(t, axis, name)
  local axes = numlua._axes_util.normalize(axis, t:dim(), name)
  local selected = {}
  for index = 1, #axes do selected[axes[index]] = true end
  local order, remaining_shape = {}, {}
  for dim = 1, t:dim() do
    if not selected[dim] then
      order[#order + 1] = dim
      remaining_shape[#remaining_shape + 1] = t:size(dim)
    end
  end
  local count = 1
  for index = 1, #axes do
    order[#order + 1] = axes[index]
    count = count * t:size(axes[index])
  end
  if count == 0 then
    error("numlua." .. name .. ": cannot reduce an empty axis", 3)
  end
  local rows = 1
  for index = 1, #remaining_shape do
    rows = rows * remaining_shape[index]
  end
  local target_shape = {}
  for dim = 1, t:dim() do
    target_shape[dim] = selected[dim] and 1 or t:size(dim)
  end
  local moved = numlua.transpose(t, order)
  return moved:reshape({ rows, count }), remaining_shape, target_shape
end

function numlua._axes_util.squeeze_axes(t, axes)
  local sorted = {}
  for index = 1, #axes do sorted[index] = axes[index] end
  table.sort(sorted, function(a, b) return a > b end)
  for index = 1, #sorted do t = t:squeeze(sorted[index]) end
  return t
end

function numlua.iterable(value)
  local kind = type(value)
  return kind == "table" or kind == "string"
end

numlua.linalg = linalg
numlua.vdot = numlua.linalg.vdot
numlua.linalg.vecdot = numlua.vecdot
numlua.linalg.cross = numlua.cross
numlua.linalg.matmul = numlua.matmul
numlua.linalg.outer = numlua.outer
numlua.linalg.trace = numlua.trace
numlua.linalg.diagonal = numlua.diagonal
numlua.linalg.matrix_transpose = numlua.matrix_transpose

-- ---------------------------------------------------------------------------
-- Polynomial class facades (Polynomial/Chebyshev/Legendre/Hermite/HermiteE/
-- Laguerre) over the existing basis helper modules.
-- ---------------------------------------------------------------------------

numlua._poly_class_util = {}

function numlua._poly_class_util.build(name, module, names, default_domain)
  local function is_instance(value)
    return type(value) == "table" and
      getmetatable(value) == rawget(_G, "__numlua_poly_class_mt_" .. name)
  end

  local class = {}
  local methods = {}
  local mt = {}
  local instance_mt = { __numlua_poly_instance = true }

  local function coerce_domain(value, label)
    local tensor
    if torch.is_tensor(value) then
      tensor = value
    elseif type(value) == "table" or type(value) == "number" then
      local ok, converted = pcall(torch.tensor, value,
        { dtype = "float64" })
      if not ok then
        error("numlua.polynomial." .. name .. ": " .. label ..
          " is not numeric", 3)
      end
      tensor = converted
    else
      error("numlua.polynomial." .. name .. ": " .. label ..
        " must be a 2-element sequence", 3)
    end
    tensor = tensor:to("float64")
    if tensor:dim() ~= 1 or tensor:numel() ~= 2 then
      error("numlua.polynomial." .. name .. ": " .. label ..
        " must have 2 elements", 3)
    end
    local first, second = tensor:get(1), tensor:get(2)
    if first ~= first or second ~= second or first == math.huge or
        first == -math.huge or second == math.huge or
        second == -math.huge then
      error("numlua.polynomial." .. name .. ": " .. label ..
        " must be finite", 3)
    end
    return tensor:clone()
  end

  local function coerce_coef(value)
    local coef
    if torch.is_tensor(value) then
      coef = value
    elseif type(value) == "table" or type(value) == "number" then
      local ok, converted = pcall(torch.tensor, value)
      if not ok then
        error("numlua.polynomial." .. name ..
          ": coefficients are not numeric", 3)
      end
      coef = converted
    else
      error("numlua.polynomial." .. name ..
        ": coefficients must be a tensor, table, or number", 3)
    end
    if coef:dim() == 0 then coef = coef:reshape({ 1 }) end
    if coef:dim() ~= 1 then
      error("numlua.polynomial." .. name ..
        ": coefficients must be 1-D", 3)
    end
    if coef:numel() == 0 then
      error("numlua.polynomial." .. name ..
        ": coefficients must not be empty", 3)
    end
    local complex = coef.is_complex and coef:is_complex()
    if not complex and not coef:is_floating_point() then
      coef = coef:to("float64")
    end
    return coef:clone()
  end

  local function make(value, domain, window, symbol)
    local instance = {
      coef = coerce_coef(value),
      domain = coerce_domain(domain == nil and default_domain or domain,
        "domain"),
      window = coerce_domain(window == nil and default_domain or window,
        "window"),
      symbol = symbol == nil and "x" or symbol,
      basis_name = name,
    }
    if type(instance.symbol) ~= "string" then
      error("numlua.polynomial." .. name ..
        ": symbol must be a string", 3)
    end
    return setmetatable(instance, instance_mt)
  end

  local function instance_class(value)
    if type(value) == "table" and getmetatable(value) == instance_mt then
      return instance_mt
    end
    return nil
  end

  local function same_instance(value)
    return type(value) == "table" and getmetatable(value) == instance_mt
  end

  local function scalar_coef(value)
    if torch.is_tensor(value) then
      local tensor = value
      if tensor:dim() == 0 then tensor = tensor:reshape({ 1 }) end
      if tensor:dim() ~= 1 or tensor:numel() ~= 1 then
        error("numlua.polynomial." .. name ..
          ": scalar operand must have one element", 3)
      end
      if not (tensor.is_complex and tensor:is_complex()) and
          not tensor:is_floating_point() then
        tensor = tensor:to("float64")
      end
      return tensor:clone()
    end
    if type(value) == "number" then
      return torch.tensor({ value }, { dtype = "float64" })
    end
    if type(value) == "table" then
      local mt = getmetatable(value)
      if mt ~= nil and rawget(mt, "__numlua_poly_instance") then
        error("numlua.polynomial." .. name ..
          ": operands must both be " .. name .. " instances", 3)
      end
    end
    error("numlua.polynomial." .. name ..
      ": operand must be a number, scalar tensor, or " .. name, 3)
  end

  local function result_instance(self, coef)
    return make(coef, self.domain, self.window, self.symbol)
  end

  local function check_same(self, other)
    if same_instance(other) then return other end
    error("numlua.polynomial." .. name ..
      ": operands must both be " .. name .. " instances", 3)
  end

  local function add_impl(self, other, subtract)
    local coef
    if same_instance(other) then
      coef = subtract and module[names.sub](self.coef, other.coef)
        or module[names.add](self.coef, other.coef)
    else
      coef = subtract and module[names.sub](self.coef, scalar_coef(other))
        or module[names.add](self.coef, scalar_coef(other))
    end
    return result_instance(self, coef)
  end

  function instance_mt.__index(self, key)
    if rawget(self, key) ~= nil then return rawget(self, key) end
    return methods[key]
  end

  function instance_mt.__call(self, x)
    local point = x
    if not numlua.array_equal(self.domain, self.window) then
      point = numlua.polynomial.polyutils.mapdomain(
        x, self.domain, self.window)
    end
    return module[names.val](point, self.coef)
  end

  function instance_mt.__tostring(self)
    return name .. "(coef = " .. tostring(self.coef) .. ")"
  end

  methods.val = function(self, x) return self(x) end

  methods.degree = function(self)
    return self.coef:numel() - 1
  end

  methods.trim = function(self, tol)
    return result_instance(self, module[names.trim](self.coef, tol))
  end

  methods.deriv = function(self, m, scl)
    local _, map_scale = self:mapparms()
    local scale = (scl == nil and 1 or scl) * map_scale
    return result_instance(self, module[names.deriv](self.coef, m, scale))
  end

  methods.integ = function(self, m, k, lbnd, scl)
    local offset, map_scale = self:mapparms()
    local mapped_lbnd = lbnd == nil and 0 or (offset + map_scale * lbnd)
    local scale = (scl == nil and 1 or scl) / map_scale
    return result_instance(
      self, module[names.integ](self.coef, m, k, mapped_lbnd, scale))
  end

  methods.roots = function(self)
    local roots = module[names.roots](self.coef)
    if numlua.array_equal(self.domain, self.window) then return roots end
    return numlua.polynomial.polyutils.mapdomain(
      roots, self.window, self.domain)
  end

  methods.companion = function(self)
    return module[names.companion](self.coef)
  end

  methods.copy = function(self)
    return make(self.coef:clone(), self.domain, self.window, self.symbol)
  end

  methods.mapparms = function(self)
    return numlua.polynomial.polyutils.mapparms(
      self.domain, self.window)
  end

  methods.has_samecoef = function(self, other)
    if not same_instance(other) then return false end
    return numlua.array_equal(self.coef, other.coef)
  end

  methods.has_samedomain = function(self, other)
    if not same_instance(other) then return false end
    return numlua.array_equal(self.domain, other.domain)
  end

  methods.has_samewindow = function(self, other)
    if not same_instance(other) then return false end
    return numlua.array_equal(self.window, other.window)
  end

  methods.has_sametype = function(self, other)
    return same_instance(other)
  end

  methods.cutdeg = function(self, degree)
    if type(degree) ~= "number" or degree ~= degree or degree % 1 ~= 0 or
        degree < 0 then
      error("numlua.polynomial." .. name ..
        ": deg must be a non-negative integer", 3)
    end
    if degree >= self:degree() then return self:copy() end
    return result_instance(self, self.coef:narrow(1, 1, degree + 1):clone())
  end

  methods.truncate = function(self, degree)
    if type(degree) ~= "number" or degree ~= degree or degree % 1 ~= 0 or
        degree < 0 then
      error("numlua.polynomial." .. name ..
        ": deg must be a non-negative integer", 3)
    end
    local target = degree + 1
    local coef
    if target <= self.coef:numel() then
      coef = self.coef:narrow(1, 1, target):clone()
    else
      local missing = target - self.coef:numel()
      local padding
      if self.coef.is_complex and self.coef:is_complex() then
        local real_dtype = self.coef:dtype() == "complex64" and "float32"
          or "float64"
        padding = torch.complex(
          torch.zeros({ missing }, { dtype = real_dtype }),
          torch.zeros({ missing }, { dtype = real_dtype }))
      else
        padding = torch.zeros({ missing }, { dtype = self.coef:dtype() })
      end
      coef = torch.cat({ self.coef, padding }, 1)
    end
    return result_instance(self, coef)
  end

  methods.linspace = function(self, n, domain)
    n = n == nil and 100 or n
    if type(n) ~= "number" or n ~= n or n % 1 ~= 0 or n < 0 then
      error("numlua.polynomial." .. name ..
        ": n must be a non-negative integer", 3)
    end
    local range_domain = domain == nil and self.domain
      or coerce_domain(domain, "domain")
    local x = numlua.linspace(
      range_domain:get(1), range_domain:get(2), n, { dtype = "float64" })
    return x, self(x)
  end

  methods.convert = function(self, domain, window, kind)
    if type(window) == "table" and window._descriptor ~= nil and
        (kind == nil or type(kind) ~= "table" or kind._descriptor == nil) then
      kind, window = window, kind
    end
    local target = kind or class
    if type(target) ~= "table" or target._descriptor == nil then
      error("numlua.polynomial." .. name ..
        ": kind must be a polynomial class", 3)
    end
    if target == class and domain == nil and window == nil then
      return self:copy()
    end
    local source_descriptor = class._descriptor
    local target_descriptor = target._descriptor
    local target_domain = domain == nil and target_descriptor.default_domain
      or coerce_domain(domain, "domain")
    local target_window = window == nil and target_descriptor.default_domain
      or coerce_domain(window, "window")
    local source_power
    if source_descriptor.names.to_power == nil then
      source_power = self.coef:clone()
    else
      source_power = source_descriptor.module[
        source_descriptor.names.to_power](self.coef)
    end
    local source_complex = source_power.is_complex and
      source_power:is_complex()
    local items = numlua._poly_util.pairs(source_power,
      "numlua.polynomial." .. name .. ".convert")
    local off_source, scl_source = numlua.polynomial.polyutils.mapparms(
      self.domain, self.window)
    local off_target, scl_target = numlua.polynomial.polyutils.mapparms(
      target_domain, target_window)
    local affine_scale = scl_source / scl_target
    local affine_offset = off_source - affine_scale * off_target
    local result = {}
    for index = 1, #items do result[index] = { 0, 0 } end
    for degree = 0, #items - 1 do
      local coefficient = items[degree + 1]
      local binomial = 1
      for power = 0, degree do
        local scale = binomial * (affine_offset ^ (degree - power)) *
          (affine_scale ^ power)
        numlua._poly_util.add_scaled(result, power + 1, coefficient, scale)
        binomial = binomial * (degree - power) / (power + 1)
      end
    end
    local power = numlua._poly_util.tensor(result, source_complex)
    local coef
    if target_descriptor.names.from_power == nil then
      coef = power
    else
      coef = target_descriptor.module[
        target_descriptor.names.from_power](power)
    end
    return target(coef, target_domain, target_window, self.symbol)
  end

  methods.divmod = function(self, other)
    local right = same_instance(other) and other.coef or scalar_coef(other)
    local quotient, remainder = module[names.div](self.coef, right)
    return result_instance(self, quotient),
      result_instance(self, remainder)
  end

  function instance_mt.__add(self, other)
    if not same_instance(self) then
      return add_impl(other, self, false)
    end
    return add_impl(self, other, false)
  end

  function instance_mt.__sub(self, other)
    if not same_instance(self) then
      if same_instance(other) then
        return result_instance(other,
          module[names.sub](scalar_coef(self), other.coef))
      end
      error("numlua.polynomial." .. name .. ": invalid operands", 3)
    end
    return add_impl(self, other, true)
  end

  function instance_mt.__unm(self)
    return result_instance(self, self.coef:mul(-1))
  end

  function instance_mt.__mul(self, other)
    if not same_instance(self) then
      if same_instance(other) then
        return result_instance(other,
          numlua.multiply(scalar_coef(self), other.coef))
      end
      return result_instance(self,
        numlua.multiply(self.coef, scalar_coef(other)))
    end
    if not same_instance(other) then
      return result_instance(self,
        numlua.multiply(self.coef, scalar_coef(other)))
    end
    return result_instance(self, module[names.mul](self.coef, other.coef))
  end

  function instance_mt.__div(self, other)
    if not same_instance(self) then
      error("numlua.polynomial." .. name ..
        ": division requires a polynomial left operand", 3)
    end
    if not same_instance(other) then
      local scalar = scalar_coef(other)
      local complex_scalar = scalar.is_complex and scalar:is_complex()
      local scalar_real = complex_scalar and scalar:real():item()
        or scalar:item()
      local scalar_imag = complex_scalar and scalar:imag():item() or 0
      if scalar_real == 0 and scalar_imag == 0 then
        error("numlua.polynomial." .. name .. ": division by zero", 3)
      end
      return result_instance(self, numlua.divide(self.coef, scalar))
    end
    local quotient = module[names.div](self.coef, other.coef)
    return result_instance(self, quotient)
  end

  function instance_mt.__pow(self, exponent)
    if type(exponent) ~= "number" or exponent ~= exponent or
        exponent % 1 ~= 0 or exponent < 0 then
      error("numlua.polynomial." .. name ..
        ": power must be a non-negative integer", 3)
    end
    return result_instance(self,
      module[names.pow](self.coef, exponent))
  end

  function instance_mt.__eq(left, right)
    if not same_instance(left) or not same_instance(right) then
      return false
    end
    return numlua.array_equal(left.coef, right.coef) and
      numlua.array_equal(left.domain, right.domain) and
      numlua.array_equal(left.window, right.window)
  end

  class._descriptor = {
    name = name, module = module, names = names,
    default_domain = default_domain,
  }
  class._mt = instance_mt

  function mt.__call(_, coef, domain, window, symbol)
    return make(coef, domain, window, symbol)
  end
  function mt.__tostring(_) return name end
  setmetatable(class, mt)

  rawset(_G, "__numlua_poly_class_mt_" .. name, instance_mt)

  class.basis = function(degree, domain, window, symbol)
    if type(degree) ~= "number" or degree ~= degree or degree % 1 ~= 0 or
        degree < 0 then
      error("numlua.polynomial." .. name ..
        ": deg must be a non-negative integer", 3)
    end
    local values = {}
    for index = 1, degree + 1 do values[index] = 0 end
    values[degree + 1] = 1
    return make(torch.tensor(values, { dtype = "float64" }),
      domain, window, symbol)
  end

  class.identity = function(domain, window, symbol)
    local identity_domain = coerce_domain(
      domain == nil and default_domain or domain, "domain")
    local identity_window = coerce_domain(
      window == nil and default_domain or window, "window")
    local offset, scale = numlua.polynomial.polyutils.mapparms(
      identity_window, identity_domain)
    local coef = module[names.line](offset, scale)
    return make(coef, identity_domain, identity_window, symbol)
  end

  class.fromroots = function(roots, domain, window, symbol)
    local roots_tensor
    if torch.is_tensor(roots) then
      roots_tensor = roots
    elseif type(roots) == "table" or type(roots) == "number" then
      local ok, converted = pcall(torch.tensor, roots)
      if not ok then
        error("numlua.polynomial." .. name ..
          ": roots are not numeric", 3)
      end
      roots_tensor = converted
    else
      error("numlua.polynomial." .. name ..
        ": roots must be a 1-D tensor or table", 3)
    end
    if roots_tensor:dim() ~= 1 then
      error("numlua.polynomial." .. name .. ": roots must be 1-D", 3)
    end
    local root_domain
    if domain == nil then
      root_domain = coerce_domain(
        numlua.polynomial.polyutils.getdomain(roots_tensor), "domain")
      local first, second = root_domain:get(1), root_domain:get(2)
      if first == second then
        root_domain = torch.tensor({ first - 1, second + 1 },
          { dtype = "float64" })
      end
    elseif type(domain) == "table" and #domain == 0 then
      root_domain = coerce_domain(default_domain, "domain")
    else
      root_domain = coerce_domain(domain, "domain")
    end
    local root_window = coerce_domain(
      window == nil and default_domain or window, "window")
    local offset, scale = numlua.polynomial.polyutils.mapparms(
      root_domain, root_window)
    local mapped_roots = numlua.polynomial.polyutils.mapdomain(
      roots_tensor, root_domain, root_window)
    local coef = module[names.fromroots](mapped_roots)
    local degree = roots_tensor:numel()
    local divisor = scale ^ degree
    if divisor == 0 then
      error("numlua.polynomial." .. name ..
        ": invalid domain/window scale", 3)
    end
    coef = numlua.divide(coef, divisor)
    return make(coef, root_domain, root_window, symbol)
  end

  class.cast = function(series, domain, window)
    if type(series) ~= "table" or type(series.convert) ~= "function" then
      error("numlua.polynomial." .. name ..
        ": cast expects a polynomial instance", 3)
    end
    return series:convert(domain, window, class)
  end

  class.fit = function(x, y, degree, opts)
    if opts ~= nil and type(opts) ~= "table" then
      error("numlua.polynomial." .. name ..
        ": fit options must be a table or nil", 3)
    end
    local fit_opts = {}
    local domain, window, symbol
    if opts ~= nil then
      for key, value in pairs(opts) do
        if key == "domain" then domain = value
        elseif key == "window" then window = value
        elseif key == "symbol" then symbol = value
        else fit_opts[key] = value end
      end
    end
    local fit_domain
    if domain == nil then
      fit_domain = coerce_domain(
        numlua.polynomial.polyutils.getdomain(x), "domain")
      local first, second = fit_domain:get(1), fit_domain:get(2)
      if first == second then
        fit_domain = torch.tensor({ first - 1, second + 1 },
          { dtype = "float64" })
      end
    elseif type(domain) == "table" and #domain == 0 then
      fit_domain = coerce_domain(default_domain, "domain")
    else
      fit_domain = coerce_domain(domain, "domain")
    end
    local fit_window = window == nil and coerce_domain(default_domain, "window")
      or coerce_domain(window, "window")
    local mapped_x = numlua.polynomial.polyutils.mapdomain(
      x, fit_domain, fit_window)
    local results = { module[names.fit](mapped_x, y, degree, fit_opts) }
    local instance = make(results[1], fit_domain, fit_window, symbol)
    if #results == 1 then return instance end
    return instance, unpack(results, 2, #results)
  end

  if names.interpolate ~= nil then
    class.interpolate = function(func, degree, domain, args)
      if type(func) ~= "function" then
        error("numlua.polynomial." .. name ..
          ": interpolate expects a function", 3)
      end
      local target_domain = domain == nil and default_domain
        or coerce_domain(domain, "domain")
      local mapped = false
      if not numlua.array_equal(
          coerce_domain(target_domain, "domain"),
          coerce_domain(default_domain, "domain")) then
        mapped = true
      end
      local wrapper
      if mapped then
        wrapper = function(x, ...)
          local point = numlua.polynomial.polyutils.mapdomain(
            x, default_domain, target_domain)
          return func(point, ...)
        end
      else
        wrapper = func
      end
      local coef = module[names.interpolate](wrapper, degree, args)
      return class(coef, target_domain, default_domain, "x")
    end
  end

  numlua.polynomial[name] = class
  return class
end

numlua._poly_class_util.build("Polynomial",
  numlua.polynomial.polynomial, {
    val = "polyval", add = "polyadd", sub = "polysub", mul = "polymul",
    div = "polydiv", pow = "polypow", deriv = "polyder", integ = "polyint",
    trim = "polytrim", roots = "polyroots", companion = "polycompanion",
    fromroots = "polyfromroots", fit = "polyfit",
    line = "polyline",
  }, { -1, 1 })

numlua._poly_class_util.build("Chebyshev",
  numlua.polynomial.chebyshev, {
    val = "chebval", add = "chebadd", sub = "chebsub", mul = "chebmul",
    div = "chebdiv", pow = "chebpow", deriv = "chebder", integ = "chebint",
    trim = "chebtrim", roots = "chebroots", companion = "chebcompanion",
    fromroots = "chebfromroots", fit = "chebfit",
    line = "chebline",
    to_power = "cheb2poly", from_power = "poly2cheb",
    interpolate = "chebinterpolate",
  }, { -1, 1 })

numlua._poly_class_util.build("Legendre",
  numlua.polynomial.legendre, {
    val = "legval", add = "legadd", sub = "legsub", mul = "legmul",
    div = "legdiv", pow = "legpow", deriv = "legder", integ = "legint",
    trim = "legtrim", roots = "legroots", companion = "legcompanion",
    fromroots = "legfromroots", fit = "legfit",
    line = "legline",
    to_power = "leg2poly", from_power = "poly2leg",
  }, { -1, 1 })

numlua._poly_class_util.build("Hermite",
  numlua.polynomial.hermite, {
    val = "hermval", add = "hermadd", sub = "hermsub", mul = "hermmul",
    div = "hermdiv", pow = "hermpow", deriv = "hermder", integ = "hermint",
    trim = "hermtrim", roots = "hermroots", companion = "hermcompanion",
    fromroots = "hermfromroots", fit = "hermfit",
    line = "hermline",
    to_power = "herm2poly", from_power = "poly2herm",
  }, { -1, 1 })

numlua._poly_class_util.build("HermiteE",
  numlua.polynomial.hermite_e, {
    val = "hermeval", add = "hermeadd", sub = "hermesub", mul = "hermemul",
    div = "hermediv", pow = "hermepow", deriv = "hermeder",
    integ = "hermeint", trim = "hermetrim", roots = "hermeroots",
    companion = "hermecompanion", fromroots = "hermefromroots",
    fit = "hermefit",
    line = "hermeline",
    to_power = "herme2poly", from_power = "poly2herme",
  }, { -1, 1 })

numlua._poly_class_util.build("Laguerre",
  numlua.polynomial.laguerre, {
    val = "lagval", add = "lagadd", sub = "lagsub", mul = "lagmul",
    div = "lagdiv", pow = "lagpow", deriv = "lagder", integ = "lagint",
    trim = "lagtrim", roots = "lagroots", companion = "lagcompanion",
    fromroots = "lagfromroots", fit = "lagfit",
    line = "lagline",
    to_power = "lag2poly", from_power = "poly2lag",
  }, { 0, 1 })


-- ---------------------------------------------------------------------------
-- Compatibility modules: exceptions, dtypes, typing, and lib.mixins.
-- ---------------------------------------------------------------------------

numlua.exceptions = { __all__ = {
  "ComplexWarning", "VisibleDeprecationWarning", "ModuleDeprecationWarning",
  "RankWarning", "TooHardError", "AxisError", "DTypePromotionError",
} }

function numlua.exceptions._class(name, message_builder)
  local class = { __name = name }
  local instance_mt = {}
  function instance_mt.__tostring(self) return self.message end
  function instance_mt.__index(self, key)
    if rawget(self, key) ~= nil then return rawget(self, key) end
    return class[key]
  end
  local class_mt = {}
  function class_mt.__call(_, ...)
    local instance = message_builder(...)
    instance.name = name
    instance.message = instance.message or name
    return setmetatable(instance, instance_mt)
  end
  function class_mt.__tostring(_) return name end
  class._mt = instance_mt
  return setmetatable(class, class_mt)
end

numlua.exceptions.ComplexWarning = numlua.exceptions._class("ComplexWarning",
  function(message)
    return { message = message or "Casting complex values to real discards " ..
      "the imaginary part" }
  end)

numlua.exceptions.VisibleDeprecationWarning =
  numlua.exceptions._class("VisibleDeprecationWarning", function(message)
    return { message = message or "VisibleDeprecationWarning" }
  end)

numlua.exceptions.ModuleDeprecationWarning =
  numlua.exceptions._class("ModuleDeprecationWarning", function(message)
    return { message = message or "ModuleDeprecationWarning" }
  end)

numlua.exceptions.RankWarning = numlua.exceptions._class("RankWarning",
  function(message)
    return { message = message or "Polyfit may be poorly conditioned" }
  end)

numlua.exceptions.TooHardError = numlua.exceptions._class("TooHardError",
  function(message)
    return { message = message or "max_work was exceeded" }
  end)

numlua.exceptions.DTypePromotionError = numlua.exceptions._class(
  "DTypePromotionError", function(message)
    return { message = message or "no common dtype could be found" }
  end)

numlua.exceptions.AxisError = numlua.exceptions._class("AxisError",
  function(axis, ndim, msg_prefix)
    if type(axis) == "string" then
      return { message = axis, axis = nil, ndim = ndim }
    end
    if type(axis) ~= "number" or axis ~= axis or axis % 1 ~= 0 then
      error("numlua.exceptions.AxisError: axis must be an integer or string",
        2)
    end
    if type(ndim) ~= "number" or ndim ~= ndim or ndim % 1 ~= 0 or ndim < 0
        then
      error("numlua.exceptions.AxisError: ndim must be a non-negative integer",
        2)
    end
    local prefix = msg_prefix == nil and "" or tostring(msg_prefix)
    if prefix ~= "" then prefix = prefix .. ": " end
    return {
      axis = axis, ndim = ndim, msg_prefix = msg_prefix,
      message = string.format(
        "%saxis %d is out of bounds for array of dimension %d",
        prefix, axis, ndim),
    }
  end)

numlua.dtypes = {
  __all__ = {
    "register_dlpack_dtype", "NumberAbstractDType",
    "IntegerAbstractDType", "SignedIntegerAbstractDType",
    "UnsignedIntegerAbstractDType", "InexactAbstractDType",
    "FloatingAbstractDType", "ComplexFloatingAbstractDType", "BoolDType",
    "Int8DType", "ByteDType", "UInt8DType", "UByteDType", "Int16DType",
    "ShortDType", "UInt16DType", "UShortDType", "Int32DType", "IntDType",
    "UInt32DType", "UIntDType", "Int64DType", "LongDType", "UInt64DType",
    "ULongDType", "LongLongDType", "ULongLongDType", "Float16DType",
    "Float32DType", "Float64DType", "Complex64DType", "Complex128DType",
  },
  _registry = {},
}

function numlua.dtypes._add(class_name, dtype_name, kind, bits, abstract)
  local class = {
    __name = class_name, name = dtype_name, kind = kind, bits = bits,
    abstract = abstract,
  }
  if not abstract then class.itemsize = math.floor(bits / 8) end
  local mt = {}
  function mt.__call(_)
    if abstract then
      error("numlua.dtypes." .. class_name ..
        ": abstract dtype classes cannot be instantiated", 2)
    end
    if dtype_name == "float16" or dtype_name == "uint16" or
        dtype_name == "uint32" or dtype_name == "uint64" then
      error("numlua.dtypes." .. class_name ..
        ": dtype '" .. dtype_name .. "' is not supported by this facade", 2)
    end
    return dtype_name
  end
  function mt.__tostring(_) return class_name end
  class._mt = mt
  numlua.dtypes[class_name] = setmetatable(class, mt)
  return class
end

numlua.dtypes._add("NumberAbstractDType", nil, nil, nil, true)
numlua.dtypes._add("IntegerAbstractDType", nil, nil, nil, true)
numlua.dtypes._add("SignedIntegerAbstractDType", nil, nil, nil, true)
numlua.dtypes._add("UnsignedIntegerAbstractDType", nil, nil, nil, true)
numlua.dtypes._add("InexactAbstractDType", nil, nil, nil, true)
numlua.dtypes._add("FloatingAbstractDType", nil, nil, nil, true)
numlua.dtypes._add("ComplexFloatingAbstractDType", nil, nil, nil, true)

numlua.dtypes._add("BoolDType", "bool", "b", 8, false)
numlua.dtypes._add("Int8DType", "int8", "i", 8, false)
numlua.dtypes._add("ByteDType", "int8", "i", 8, false)
numlua.dtypes._add("UInt8DType", "uint8", "u", 8, false)
numlua.dtypes._add("UByteDType", "uint8", "u", 8, false)
numlua.dtypes._add("Int16DType", "int16", "i", 16, false)
numlua.dtypes._add("ShortDType", "int16", "i", 16, false)
numlua.dtypes._add("UInt16DType", "uint16", "u", 16, false)
numlua.dtypes._add("UShortDType", "uint16", "u", 16, false)
numlua.dtypes._add("Int32DType", "int32", "i", 32, false)
numlua.dtypes._add("IntDType", "int32", "i", 32, false)
numlua.dtypes._add("UInt32DType", "uint32", "u", 32, false)
numlua.dtypes._add("UIntDType", "uint32", "u", 32, false)
numlua.dtypes._add("Int64DType", "int64", "i", 64, false)
numlua.dtypes._add("LongDType", "int64", "i", 64, false)
numlua.dtypes._add("UInt64DType", "uint64", "u", 64, false)
numlua.dtypes._add("ULongDType", "uint64", "u", 64, false)
numlua.dtypes._add("LongLongDType", "int64", "i", 64, false)
numlua.dtypes._add("ULongLongDType", "uint64", "u", 64, false)
numlua.dtypes._add("Float16DType", "float16", "f", 16, false)
numlua.dtypes._add("Float32DType", "float32", "f", 32, false)
numlua.dtypes._add("Float64DType", "float64", "f", 64, false)
numlua.dtypes._add("Complex64DType", "complex64", "c", 64, false)
numlua.dtypes._add("Complex128DType", "complex128", "c", 128, false)

function numlua.dtypes.register_dlpack_dtype(key, dtype)
  if type(key) ~= "table" or #key ~= 2 or
      type(key[1]) ~= "number" or key[1] % 1 ~= 0 or
      type(key[2]) ~= "number" or key[2] % 1 ~= 0 then
    error("numlua.dtypes.register_dlpack_dtype: key must be a {code, bits} " ..
      "integer pair", 2)
  end
  local resolved
  if torch.is_tensor(dtype) then
    resolved = dtype:dtype()
  elseif type(dtype) == "string" then
    resolved = numlua.typename(dtype)
  elseif type(dtype) == "table" and type(dtype.name) == "string" then
    resolved = numlua.typename(dtype.name)
  else
    error("numlua.dtypes.register_dlpack_dtype: invalid dtype", 2)
  end
  local registry_key = tostring(key[1]) .. ":" .. tostring(key[2])
  local existing = numlua.dtypes._registry[registry_key]
  if existing ~= nil and existing ~= resolved then
    error("numlua.dtypes.register_dlpack_dtype: DLPack dtype already " ..
      "registered for " .. registry_key, 2)
  end
  numlua.dtypes._registry[registry_key] = resolved
  return resolved
end

numlua.typing = {}

function numlua.typing._install()
  for _, type_name in ipairs({
    "ArrayLike", "DTypeLike", "NDArray", "DType", "NBitBase",
    "NBitByte", "NBitShort", "NBitIntC", "NBitIntP", "NBitInt",
    "NBitLong", "NBitLongLong", "NBitHalf", "NBitSingle", "NBitDouble",
    "NBitLongDouble", "ChannelType", "SupportsDType", "_SupportsArray",
  }) do
    local marker = { __name = type_name }
    setmetatable(marker, {
      __tostring = function() return type_name end,
      __call = function() return marker end,
    })
    numlua.typing[type_name] = marker
  end
end
numlua.typing._install()

numlua.lib.mixins = { __all__ = { "NDArrayOperatorsMixin" } }

numlua.lib.mixins.NDArrayOperatorsMixin = {}

function numlua._lib_mixins_dispatch(self, operator, ...)
  local handler = rawget(self, "__array_ufunc__")
  if type(handler) ~= "function" then
    error("NDArrayOperatorsMixin: object must define __array_ufunc__", 3)
  end
  return handler(self, operator, ...)
end

function numlua.lib.mixins.NDArrayOperatorsMixin._ufunc(operator)
  return function(left, right)
    if type(left) == "table" then
      return numlua._lib_mixins_dispatch(left, operator, left, right)
    end
    return numlua._lib_mixins_dispatch(right, operator, left, right)
  end
end

function numlua.lib.mixins.NDArrayOperatorsMixin._install()
  local function_names = {
    add = "__add", subtract = "__sub", multiply = "__mul",
    true_divide = "__div", floor_divide = "__idiv",
    remainder = "__mod", power = "__pow", matmul = "__matmul",
    equal = "__eq", not_equal = "__ne", less = "__lt",
    less_equal = "__le", greater = "__gt", greater_equal = "__ge",
    logical_and = "__band", logical_or = "__bor", logical_xor = "__bxor",
  }
  for operator, function_name in pairs(function_names) do
    numlua.lib.mixins.NDArrayOperatorsMixin[function_name] =
      numlua.lib.mixins.NDArrayOperatorsMixin._ufunc(operator)
  end
  local mixin = numlua.lib.mixins.NDArrayOperatorsMixin
  mixin.__unary = function(operator)
    return function(value)
      return numlua._lib_mixins_dispatch(value, operator, value)
    end
  end
  for _, operator in ipairs({
    "negative", "positive", "absolute", "conjugate", "sin", "cos", "tan",
    "exp", "log", "sqrt",
  }) do
    mixin["__" .. operator] = mixin.__unary(operator)
  end
  mixin.__unm = mixin.__negative
end
numlua.lib.mixins.NDArrayOperatorsMixin._install()

numlua.Inf = math.huge
numlua.Infinity = math.huge
numlua.infty = math.huge
numlua.inf = math.huge
numlua.NAN = 0 / 0
numlua.NaN = 0 / 0
numlua.nan = 0 / 0
numlua.NINF = -math.huge
numlua.PINF = math.huge
numlua.PZERO = 0
numlua.NZERO = -0.0
numlua.newaxis = setmetatable({}, {
  __tostring = function() return "newaxis" end,
})

function numlua.geterrobj()
  local state = numlua._errstate
  local modes = { "ignore", "warn", "raise", "call", "print", "log" }
  local values = {}
  for index, mode in ipairs(modes) do values[mode] = index - 1 end
  local mask = 0
  for _, key in ipairs({ "divide", "over", "under", "invalid" }) do
    mask = mask * 8 + (values[state[key]] or 0)
  end
  return {
    numlua.getbufsize(), mask, numlua.geterrcall(),
    divide = state.divide, over = state.over, under = state.under,
    invalid = state.invalid,
  }
end

function numlua.seterrobj(obj)
  if type(obj) ~= "table" then
    error("numlua.seterrobj: object must be a table", 2)
  end
  if #obj < 2 then
    error("numlua.seterrobj: object must have at least bufsize and errormask",
      2)
  end
  local modes = { "ignore", "warn", "raise", "call", "print", "log" }
  numlua.setbufsize(obj[1])
  if type(obj[2]) == "table" then
    numlua.seterr(obj[2])
  elseif type(obj[2]) == "number" and obj[2] == obj[2] and
      obj[2] % 1 == 0 and obj[2] >= 0 then
    local mask = obj[2]
    local decoded = {}
    for index = 4, 1, -1 do
      local digit = mask % 8
      mask = math.floor(mask / 8)
      if digit < 0 or digit > 5 then
        error("numlua.seterrobj: invalid errormask", 2)
      end
      decoded[index] = modes[digit + 1]
    end
    if mask ~= 0 then
      error("numlua.seterrobj: invalid errormask", 2)
    end
    numlua.seterr({
      divide = decoded[1], over = decoded[2], under = decoded[3],
      invalid = decoded[4],
    })
  else
    error("numlua.seterrobj: errormask must be a non-negative integer or " ..
      "mode table", 2)
  end
  if obj[3] ~= nil then numlua.seterrcall(obj[3]) end
  return nil
end

function numlua.deprecate(message)
  if type(message) ~= "string" then
    error("numlua.deprecate: message must be a string", 2)
  end
  return function(func)
    if type(func) ~= "function" then
      error("numlua.deprecate: decorator expects a function", 2)
    end
    return function(...) return func(...) end
  end
end

numlua.deprecate_with_doc = numlua.deprecate

function numlua.add_newdoc(place, obj, doc)
  return numlua.lib.add_newdoc(place, obj, doc)
end

function numlua.add_newdoc_ufunc(func, doc)
  if type(func) ~= "function" and type(func) ~= "table" then
    error("numlua.add_newdoc_ufunc: ufunc must be a function or table", 2)
  end
  if type(doc) ~= "string" then
    error("numlua.add_newdoc_ufunc: doc must be a string", 2)
  end
  numlua._docstrings[tostring(func)] = doc
  return nil
end

numlua.warnings = {
  __all__ = {
    "warn", "warn_explicit", "showwarning", "formatwarning",
    "filterwarnings", "simplefilter", "resetwarnings", "catch_warnings",
  },
  _filters = {
    { action = "default", message = "", category = nil, module = "",
      lineno = 0 },
  },
  _seen = {},
}

function numlua.warnings._category_name(category)
  if category == nil then return "UserWarning" end
  if type(category) == "string" then return category end
  if type(category) == "table" then
    return rawget(category, "__name") or rawget(category, "name") or
      tostring(category)
  end
  return tostring(category)
end

function numlua.warnings._same_category(left, right)
  if left == nil then return true end
  if left == right then return true end
  return numlua.warnings._category_name(left) ==
    numlua.warnings._category_name(right)
end

function numlua.warnings.formatwarning(message, category, filename, lineno,
    line)
  if type(message) ~= "string" then message = tostring(message) end
  local category_name = numlua.warnings._category_name(category)
  filename = filename or "<unknown>"
  lineno = lineno or 0
  local result = string.format("%s:%s: %s: %s\n", tostring(filename),
    tostring(lineno), category_name, message)
  if line ~= nil and type(line) == "string" and line ~= "" then
    result = result .. line .. "\n"
  end
  return result
end

function numlua.warnings.showwarning(message, category, filename, lineno,
    file, line)
  local text = numlua.warnings.formatwarning(message, category, filename,
    lineno, line)
  local output = file or io.stderr
  if type(output) == "table" and type(output.write) == "function" then
    output:write(text)
  elseif type(output) == "userdata" then
    output:write(text)
  else
    io.stderr:write(text)
  end
end

function numlua.warnings._matches_warning(filter, message, category, filename,
    lineno)
  if not numlua.warnings._same_category(filter.category, category) then
    return false
  end
  if filter.message ~= "" and filter.message ~= nil then
    local ok, found = pcall(string.find, message, filter.message)
    if not ok or not found then return false end
  end
  if filter.module ~= nil and filter.module ~= "" then
    local ok, found = pcall(string.find, tostring(filename), filter.module)
    if not ok or not found then return false end
  end
  if filter.lineno ~= nil and filter.lineno ~= 0 then
    if filter.lineno ~= lineno then return false end
  end
  return true
end

function numlua.warnings._emit(message, category, filename, lineno, line)
  local category_name = numlua.warnings._category_name(category)
  local key_base = category_name .. ":" .. message
  local function seen(key)
    if numlua.warnings._seen[key] then return true end
    numlua.warnings._seen[key] = true
    return false
  end
  for index = 1, #numlua.warnings._filters do
    local filter = numlua.warnings._filters[index]
    if numlua.warnings._matches_warning(filter, message, category, filename,
        lineno) then
      local action = filter.action
      if action == "error" then
        error(string.format("%s: %s", category_name, message), 3)
      elseif action == "ignore" then
        return nil
      elseif action == "always" then
        numlua.warnings.showwarning(message, category, filename, lineno,
          nil, line)
        return nil
      elseif action == "default" then
        if not seen(category_name .. ":" .. tostring(filename) .. ":" ..
            tostring(lineno) .. ":" .. message) then
          numlua.warnings.showwarning(message, category, filename, lineno,
            nil, line)
        end
        return nil
      elseif action == "module" then
        local module_name = tostring(filename):match("([^/\\]+)$") or
          tostring(filename)
        if not seen("module:" .. module_name .. ":" .. key_base) then
          numlua.warnings.showwarning(message, category, filename, lineno,
            nil, line)
        end
        return nil
      elseif action == "once" then
        if not seen("once:" .. key_base) then
          numlua.warnings.showwarning(message, category, filename, lineno,
            nil, line)
        end
        return nil
      end
    end
  end
  numlua.warnings.showwarning(message, category, filename, lineno, nil, line)
end

function numlua.warnings.warn(message, category, stacklevel, source)
  if type(message) ~= "string" then message = tostring(message) end
  if category == nil then category = "UserWarning" end
  if stacklevel == nil then stacklevel = 1 end
  if type(stacklevel) ~= "number" or stacklevel % 1 ~= 0 or stacklevel < 1 then
    error("numlua.warnings.warn: stacklevel must be a positive integer", 2)
  end
  if source ~= nil and type(source) ~= "table" then
    error("numlua.warnings.warn: source must be a table or nil", 2)
  end
  local filename, lineno, line = "?", 0, nil
  if source ~= nil then
    filename = source.filename or filename
    lineno = source.lineno or lineno
    line = source.line
  else
    local info = debug.getinfo(stacklevel + 1, "Sl")
    if info ~= nil then
      filename = info.short_src or info.source or filename
      lineno = info.currentline or lineno
    end
  end
  return numlua.warnings._emit(message, category, filename, lineno, line)
end

function numlua.warnings.warn_explicit(message, category, filename, lineno,
    module, registry, source)
  if type(message) ~= "string" then message = tostring(message) end
  if category == nil then category = "UserWarning" end
  if type(filename) ~= "string" then
    error("numlua.warnings.warn_explicit: filename must be a string", 2)
  end
  if lineno ~= nil and (type(lineno) ~= "number" or lineno % 1 ~= 0 or
      lineno < 0) then
    error("numlua.warnings.warn_explicit: lineno must be a non-negative " ..
      "integer or nil", 2)
  end
  return numlua.warnings._emit(message, category, filename, lineno or 0,
    source)
end

function numlua.warnings.filterwarnings(action, message, category, module,
    lineno, append)
  local valid = {
    default = true, error = true, ignore = true, always = true,
    module = true, once = true,
  }
  if type(action) ~= "string" or not valid[action] then
    error("numlua.warnings.filterwarnings: invalid action '" ..
      tostring(action) .. "'", 2)
  end
  message = message == nil and "" or message
  module = module == nil and "" or module
  lineno = lineno == nil and 0 or lineno
  if type(message) ~= "string" then
    error("numlua.warnings.filterwarnings: message must be a string", 2)
  end
  if type(module) ~= "string" then
    error("numlua.warnings.filterwarnings: module must be a string", 2)
  end
  if type(lineno) ~= "number" or lineno ~= lineno or lineno % 1 ~= 0 or
      lineno < 0 then
    error("numlua.warnings.filterwarnings: lineno must be a non-negative " ..
      "integer", 2)
  end
  if append ~= nil and type(append) ~= "boolean" then
    error("numlua.warnings.filterwarnings: append must be a boolean or nil",
      2)
  end
  local filter = {
    action = action, message = message, category = category,
    module = module, lineno = lineno,
  }
  if append then
    numlua.warnings._filters[#numlua.warnings._filters + 1] = filter
  else
    table.insert(numlua.warnings._filters, 1, filter)
  end
  return nil
end

function numlua.warnings.simplefilter(action, category, lineno, append)
  return numlua.warnings.filterwarnings(action, "", category, "", lineno,
    append)
end

function numlua.warnings.resetwarnings()
  numlua.warnings._filters = {
    { action = "default", message = "", category = nil, module = "",
      lineno = 0 },
  }
  numlua.warnings._seen = {}
  return nil
end

function numlua.warnings.catch_warnings(callback, options)
  if type(callback) ~= "function" then
    error("numlua.warnings.catch_warnings: callback must be a function", 2)
  end
  if options ~= nil and type(options) ~= "table" then
    error("numlua.warnings.catch_warnings: options must be a table or nil",
      2)
  end
  options = options or {}
  if options.record ~= nil and type(options.record) ~= "boolean" then
    error("numlua.warnings.catch_warnings: record must be a boolean or nil",
      2)
  end
  if options.records ~= nil and type(options.records) ~= "table" then
    error("numlua.warnings.catch_warnings: records must be a table or nil",
      2)
  end
  local records
  if options.records ~= nil then
    records = options.records
  elseif options.record then
    records = {}
  end
  local saved_filters = {}
  for index = 1, #numlua.warnings._filters do
    local filter = numlua.warnings._filters[index]
    saved_filters[index] = {
      action = filter.action, message = filter.message,
      category = filter.category, module = filter.module,
      lineno = filter.lineno,
    }
  end
  local saved_showwarning = numlua.warnings.showwarning
  if records ~= nil then
    numlua.warnings.showwarning = function(message, category, filename,
        lineno, file, line)
      records[#records + 1] = {
        message = message, category = category, filename = filename,
        lineno = lineno, line = line,
      }
    end
  end
  local packed = { pcall(callback) }
  numlua.warnings._filters = saved_filters
  numlua.warnings.showwarning = saved_showwarning
  if not packed[1] then error(packed[2], 0) end
  local returned = {}
  for index = 2, table.maxn(packed) do
    returned[#returned + 1] = packed[index]
  end
  if options.record and options.records == nil then
    returned[#returned + 1] = records
  end
  return unpack(returned, 1, #returned)
end

function numlua.testing.assert_warns(callback, ...)
  if type(callback) ~= "function" then
    error("numlua.testing.assert_warns: callback must be a function", 2)
  end
  local arguments = { ... }
  local count = select("#", ...)
  local records = {}
  local packed = { pcall(function()
    return numlua.warnings.catch_warnings(function()
      return callback(unpack(arguments, 1, count))
    end, { records = records })
  end) }
  if not packed[1] then error(packed[2], 0) end
  if #records == 0 then
    error("numlua.testing.assert_warns: callback did not emit a warning", 2)
  end
  local returned = {}
  for index = 2, table.maxn(packed) do returned[#returned + 1] = packed[index] end
  return unpack(returned, 1, #returned)
end

function numlua.testing.assert_no_warnings(callback, ...)
  if type(callback) ~= "function" then
    error("numlua.testing.assert_no_warnings: callback must be a function", 2)
  end
  local arguments = { ... }
  local count = select("#", ...)
  local records = {}
  local packed = { pcall(function()
    return numlua.warnings.catch_warnings(function()
      return callback(unpack(arguments, 1, count))
    end, { records = records })
  end) }
  if not packed[1] then error(packed[2], 0) end
  if #records > 0 then
    error(string.format(
      "numlua.testing.assert_no_warnings: callback emitted %d warning(s): %s",
      #records, tostring(records[1].message)), 2)
  end
  local returned = {}
  for index = 2, table.maxn(packed) do returned[#returned + 1] = packed[index] end
  return unpack(returned, 1, #returned)
end

function numlua.testing.assert_array_compare(comparison, actual, desired,
    options)
  if type(comparison) ~= "function" then
    error("numlua.testing.assert_array_compare: comparison must be a function",
      2)
  end
  if options ~= nil and type(options) ~= "table" then
    error("numlua.testing.assert_array_compare: options must be a table or " ..
      "nil", 2)
  end
  options = options or {}
  for key in pairs(options) do
    if key ~= "err_msg" and key ~= "header" and key ~= "strict" and
        key ~= "equal_nan" then
      error("numlua.testing.assert_array_compare: unknown option '" ..
        tostring(key) .. "'", 2)
    end
  end
  if options.err_msg ~= nil and type(options.err_msg) ~= "string" then
    error("numlua.testing.assert_array_compare: err_msg must be a string " ..
      "or nil", 2)
  end
  if options.header ~= nil and type(options.header) ~= "string" then
    error("numlua.testing.assert_array_compare: header must be a string " ..
      "or nil", 2)
  end
  if options.strict ~= nil and type(options.strict) ~= "boolean" then
    error("numlua.testing.assert_array_compare: strict must be a boolean " ..
      "or nil", 2)
  end
  if options.equal_nan ~= nil and type(options.equal_nan) ~= "boolean" then
    error("numlua.testing.assert_array_compare: equal_nan must be a " ..
      "boolean or nil", 2)
  end
  local a = shape_array_like(actual, "testing.assert_array_compare")
  local b = shape_array_like(desired, "testing.assert_array_compare")
  local header = options.header or "Arrays are not equal"
  local function fail(detail)
    local extra = options.err_msg and (": " .. options.err_msg) or ""
    error(header .. extra .. (detail and ("\n" .. detail) or ""), 2)
  end
  local ashape, bshape = a:sizes(), b:sizes()
  if #ashape ~= #bshape then fail("shapes are not equal") end
  for index = 1, #ashape do
    if ashape[index] ~= bshape[index] then fail("shapes are not equal") end
  end
  if options.strict and a:dtype() ~= b:dtype() then
    fail("dtypes are not equal")
  end
  local equal_nan = options.equal_nan
  if equal_nan == nil then equal_nan = true end
  local av = a:reshape(-1):totable()
  local bv = b:reshape(-1):totable()
  for index = 1, #av do
    local left, right = av[index], bv[index]
    local nan_pair = false
    if equal_nan and type(left) == "number" and type(right) == "number" and
        left ~= left and right ~= right then
      nan_pair = true
    end
    if not nan_pair then
      local ok, passed = pcall(comparison, left, right)
      if not ok then
        fail("comparison failed at index " .. index .. ": " .. tostring(passed))
      end
      if torch.is_tensor(passed) then
        passed = passed:all():item() ~= false
      end
      if not passed then
        fail(string.format("mismatch at index %d: %s vs %s", index,
          tostring(left), tostring(right)))
      end
    end
  end
  return true
end

function numlua.testing.suppress_warnings(callback, ...)
  if type(callback) ~= "function" then
    error("numlua.testing.suppress_warnings: callback must be a function", 2)
  end
  local arguments = { ... }
  local count = select("#", ...)
  return numlua.warnings.catch_warnings(function()
    numlua.warnings.simplefilter("ignore")
    return callback(unpack(arguments, 1, count))
  end)
end

numlua.byte_bounds = numlua.lib.array_utils.byte_bounds
numlua.tracemalloc_domain = numlua.lib.tracemalloc_domain

numlua.format_parser = function(formats, names, titles, aligned, byteorder)
  local aliases = {
    i1 = "int8", i2 = "int16", i4 = "int32", i8 = "int64",
    u1 = "uint8", u2 = "uint16", u4 = "uint32", u8 = "uint64",
    f2 = "float16", f4 = "float32", f8 = "float64",
    c8 = "complex64", c16 = "complex128", b1 = "bool", ["?"] = "bool",
  }
  local function split_list(value)
    if type(value) == "string" then
      local list = {}
      for item in value:gmatch("[^,]+") do
        list[#list + 1] = item:gsub("^%s+", ""):gsub("%s+$", "")
      end
      return list
    end
    return value
  end
  local function normalize_format(value)
    if type(value) ~= "string" then
      error("numlua.format_parser: formats must be strings", 2)
    end
    local trimmed = value:gsub("^%s+", ""):gsub("%s+$", "")
    local mapped = aliases[trimmed] or trimmed
    if numlua.typename ~= nil then
      local ok, name = pcall(numlua.typename, mapped)
      if ok and type(name) == "string" then mapped = name end
    end
    if type(mapped) == "string" and
        pcall(torch.empty, { 0 }, { dtype = mapped }) then
      return mapped
    end
    error("numlua.format_parser: unsupported format '" .. trimmed .. "'", 2)
  end
  local format_list = split_list(formats)
  if type(format_list) ~= "table" or #format_list == 0 then
    error("numlua.format_parser: formats must be a non-empty string or table",
      2)
  end
  local normalized = {}
  for index = 1, #format_list do
    normalized[index] = normalize_format(format_list[index])
  end
  local name_list = names == nil and {} or split_list(names)
  if names == nil then
    for index = 1, #normalized do name_list[index] = "f" .. (index - 1) end
  end
  if type(name_list) ~= "table" or #name_list ~= #normalized then
    error("numlua.format_parser: names must match formats length", 2)
  end
  local seen_names = {}
  for index = 1, #name_list do
    local name = name_list[index]
    if type(name) ~= "string" or name == "" then
      error("numlua.format_parser: names must be non-empty strings", 2)
    end
    if seen_names[name] then
      error("numlua.format_parser: duplicate name '" .. name .. "'", 2)
    end
    seen_names[name] = true
  end
  local title_list = titles == nil and {} or split_list(titles)
  if titles == nil then
    for index = 1, #normalized do title_list[index] = name_list[index] end
  end
  if type(title_list) ~= "table" or #title_list ~= #normalized then
    error("numlua.format_parser: titles must match formats length", 2)
  end
  if aligned ~= nil and type(aligned) ~= "boolean" then
    error("numlua.format_parser: aligned must be a boolean or nil", 2)
  end
  if byteorder ~= nil and byteorder ~= "=" and byteorder ~= "<" and
      byteorder ~= ">" and byteorder ~= "|" then
    error("numlua.format_parser: byteorder must be '=', '<', '>', '|', or nil",
      2)
  end
  local parser = {
    formats = normalized,
    names = name_list,
    titles = title_list,
    aligned = aligned == true,
    byteorder = byteorder or "=",
    delimiter = ",",
  }
  parser.dtype = {
    names = name_list,
    titles = title_list,
    formats = normalized,
  }
  function parser.parse(first, second, third)
    local data, delimiter
    if type(first) == "string" then
      data, delimiter = first, second
    else
      data, delimiter = second, third
    end
    if type(data) ~= "string" then
      error("numlua.format_parser.parse: data must be a string", 2)
    end
    if delimiter == nil then delimiter = parser.delimiter end
    if type(delimiter) ~= "string" or delimiter == "" then
      error("numlua.format_parser.parse: delimiter must be a non-empty string",
        2)
    end
    local rows = {}
    for line in data:gmatch("[^\r\n]+") do
      if line:match("%S") then
        local fields = {}
        if delimiter:match("^%s+$") then
          for item in line:gmatch("%S+") do fields[#fields + 1] = item end
        else
          local start = 1
          while true do
            local found = line:find(delimiter, start, true)
            if not found then
              fields[#fields + 1] = line:sub(start):gsub("^%s+", ""):gsub(
                "%s+$", "")
              break
            end
            fields[#fields + 1] = line:sub(start, found - 1):gsub("^%s+", ""):
              gsub("%s+$", "")
            start = found + #delimiter
          end
        end
        if #fields ~= #parser.names then
          error("numlua.format_parser.parse: row has " .. #fields ..
            " fields, expected " .. #parser.names, 2)
        end
        rows[#rows + 1] = fields
      end
    end
    local columns = {}
    for column = 1, #parser.names do
      local raw = {}
      for row = 1, #rows do raw[row] = rows[row][column] end
      local joined = table.concat(raw, "\001")
      local values = #raw == 0 and torch.empty({ 0 }, {
        dtype = parser.formats[column] }) or
        numlua.fromstring(joined, parser.formats[column], nil, "\001")
      columns[parser.names[column]] = values
    end
    return columns
  end
  return parser
end

function numlua.testing.build_err_msg(arrays, options, header, names,
    precision, verbose)
  local err_msg, names_list = "", nil
  if type(options) == "table" then
    err_msg = options.err_msg or ""
    header = options.header or header or ""
    names_list = options.names or names
    precision = options.precision or precision
    verbose = options.verbose
  else
    err_msg = options or ""
  end
  if type(err_msg) ~= "string" then
    error("numlua.testing.build_err_msg: err_msg must be a string", 2)
  end
  local lines = {}
  if header ~= nil and header ~= "" then lines[#lines + 1] = tostring(header) end
  if err_msg ~= "" then lines[#lines + 1] = tostring(err_msg) end
  local list = {}
  if type(arrays) == "table" and not torch.is_tensor(arrays) then
    for index = 1, #arrays do list[index] = arrays[index] end
  else
    list[1] = arrays
  end
  for index = 1, #list do
    local tensor = shape_array_like(list[index], "testing.build_err_msg")
    local label = names_list and names_list[index] or
      (index == 1 and "x" or (index == 2 and "y" or "array" .. index))
    lines[#lines + 1] = string.format("%s shape %s dtype %s", tostring(label),
      table.concat(tensor:sizes(), "x"), tensor:dtype())
    if verbose ~= false then
      local opts = {}
      if precision ~= nil then opts.precision = precision end
      lines[#lines + 1] = numlua.array2string(tensor, opts)
    end
  end
  return table.concat(lines, "\n")
end

function numlua.testing.print_assert_equal(test_string, actual, desired)
  if type(test_string) ~= "string" then
    error("numlua.testing.print_assert_equal: test_string must be a string",
      2)
  end
  local text = numlua.testing.build_err_msg({ actual, desired },
    { err_msg = test_string, header = "", verbose = true })
  print(text)
  return nil
end

function numlua.testing.jiffies()
  return os.clock()
end

function numlua.testing.memusage()
  return collectgarbage("count")
end

function numlua.testing.decorate_methods(class_table, decorator, testmatch)
  if type(class_table) ~= "table" then
    error("numlua.testing.decorate_methods: class must be a table", 2)
  end
  if type(decorator) ~= "function" then
    error("numlua.testing.decorate_methods: decorator must be a function", 2)
  end
  if testmatch ~= nil and type(testmatch) ~= "string" and
      type(testmatch) ~= "function" then
    error("numlua.testing.decorate_methods: testmatch must be a string, " ..
      "function, or nil", 2)
  end
  local keys = {}
  for key in pairs(class_table) do
    if type(key) == "string" and type(class_table[key]) == "function" and
        key:sub(1, 4) == "test" then
      if testmatch == nil or
          (type(testmatch) == "string" and key:find(testmatch, 1, true)) or
          (type(testmatch) == "function" and testmatch(key)) then
        keys[#keys + 1] = key
      end
    end
  end
  table.sort(keys)
  for index = 1, #keys do
    local key = keys[index]
    class_table[key] = decorator(class_table[key])
  end
  return nil
end

function numlua.testing.break_cycles()
  collectgarbage("collect")
  collectgarbage("collect")
  return nil
end

function numlua.testing.assert_no_gc_cycles(callback, ...)
  if type(callback) ~= "function" then
    error("numlua.testing.assert_no_gc_cycles: callback must be a function",
      2)
  end
  local arguments = { ... }
  local count = select("#", ...)
  local packed = { pcall(callback, unpack(arguments, 1, count)) }
  collectgarbage("collect")
  collectgarbage("collect")
  if not packed[1] then error(packed[2], 0) end
  local returned = {}
  for index = 2, table.maxn(packed) do returned[#returned + 1] = packed[index] end
  return unpack(returned, 1, #returned)
end

function numlua._introspection_write(text, output)
  if output == nil then
    print(text)
    return nil
  end
  if type(output) == "function" then
    output(text)
    return nil
  end
  if type(output) == "table" and type(output.write) == "function" then
    output:write(text)
    return nil
  end
  if io.type(output) == "file" then
    output:write(text)
    return nil
  end
  if type(output) == "string" and output ~= "" then
    local handle, open_error = io.open(output, "w")
    if handle == nil then
      error("numlua._introspection_write: cannot open '" .. output ..
        "': " .. tostring(open_error), 2)
    end
    handle:write(text)
    handle:close()
    return nil
  end
  error("numlua._introspection_write: output must be nil, a function, a " ..
    "file handle, a table with write, or a path string", 2)
end

function numlua.info(object, maxwidth, output, toplevel)
  if maxwidth ~= nil and (type(maxwidth) ~= "number" or maxwidth ~= maxwidth or
      maxwidth <= 0) then
    error("numlua.info: maxwidth must be a positive number or nil", 2)
  end
  local lines = {}
  if object == nil then
    lines[#lines + 1] = "numlua NumPy-compatible facade"
    local count = 0
    for _ in pairs(numlua) do count = count + 1 end
    lines[#lines + 1] = string.format("%d top-level entries", count)
  elseif torch.is_tensor(object) then
    lines[#lines + 1] = "tensor"
    lines[#lines + 1] = "dtype: " .. object:dtype()
    lines[#lines + 1] = "shape: " .. table.concat(object:sizes(), " x ")
    lines[#lines + 1] = "numel: " .. tostring(object:numel())
    local opts = {}
    if maxwidth ~= nil then opts.max_line_width = maxwidth end
    lines[#lines + 1] = numlua.array2string(object, opts)
  elseif type(object) == "function" then
    local info = debug.getinfo(object, "Sln")
    lines[#lines + 1] = "function " .. tostring(info and info.name or
      "<anonymous>")
    if info ~= nil then
      lines[#lines + 1] = string.format("source: %s:%d", tostring(
        info.short_src or info.source), tonumber(info.linedefined) or 0)
    end
  elseif type(object) == "table" then
    local mt = getmetatable(object)
    if mt ~= nil and rawget(mt, "__numlua_poly1d") then
      lines[#lines + 1] = "poly1d"
      lines[#lines + 1] = tostring(object)
    elseif rawget(object, "__name") ~= nil then
      lines[#lines + 1] = tostring(rawget(object, "__name"))
    elseif rawget(object, "dtype") ~= nil then
      lines[#lines + 1] = "dtype metadata: " ..
        tostring(type(rawget(object, "dtype")) == "table" and
          rawget(object, "dtype").name or rawget(object, "dtype"))
    else
      local count = 0
      for _ in pairs(object) do count = count + 1 end
      lines[#lines + 1] = string.format("table (%d entries)", count)
    end
  else
    lines[#lines + 1] = type(object)
    lines[#lines + 1] = tostring(object)
  end
  return numlua._introspection_write(table.concat(lines, "\n") .. "\n",
    output)
end

function numlua.source(object, output)
  local text
  if type(object) == "function" then
    local info = debug.getinfo(object, "Sln")
    local source = info and info.source or ""
    local first = info and info.linedefined or -1
    local last = info and info.lastlinedefined or -1
    if source:sub(1, 1) == "@" and first > 0 and last >= first then
      local path = source:sub(2)
      local handle = io.open(path, "r")
      if handle ~= nil then
        local all = handle:read("*a") or ""
        handle:close()
        local lines = {}
        local number = 0
        for line in all:gmatch("([^\n]*)\n") do
          number = number + 1
          if number >= first and number <= last then
            lines[#lines + 1] = line
          end
        end
        if #lines > 0 then text = table.concat(lines, "\n") .. "\n" end
      end
    end
    if text == nil then
      text = string.format("function %s at %s:%d (source unavailable)\n",
        tostring(info and info.name or "<anonymous>"), tostring(source),
        tonumber(first) or 0)
    end
  elseif type(object) == "table" and getmetatable(object) ~= nil and
      rawget(getmetatable(object), "__numlua_poly1d") then
    text = tostring(object) .. "\n"
  elseif type(object) == "table" or type(object) == "string" or
      type(object) == "number" then
    text = tostring(object) .. "\n"
  else
    error("numlua.source: unsupported object type " .. type(object), 2)
  end
  return numlua._introspection_write(text, output)
end

function numlua.lookfor(what, module)
  if type(what) ~= "string" or what == "" then
    error("numlua.lookfor: what must be a non-empty string", 2)
  end
  if module == nil then module = numlua end
  if type(module) ~= "table" then
    error("numlua.lookfor: module must be a table or nil", 2)
  end
  local needle = what:lower()
  local keys = {}
  for key in pairs(module) do
    if type(key) == "string" then keys[#keys + 1] = key end
  end
  table.sort(keys)
  local results = {}
  for index = 1, #keys do
    local key = keys[index]
    local value = module[key]
    local doc = nil
    if type(value) == "table" then doc = rawget(value, "__doc__") end
    if doc == nil then doc = numlua._docstrings[key] end
    local matches_name = key:lower():find(needle, 1, true) ~= nil
    local matches_doc = type(doc) == "string" and
      doc:lower():find(needle, 1, true) ~= nil
    if matches_name or matches_doc then
      results[#results + 1] = { name = key, doc = doc }
    end
  end
  return results
end

function numlua.testing.jiffies()
  return math.floor(os.clock() * 100)
end

function numlua.testing.memusage()
  local handle = io.open("/proc/self/stat", "r")
  if handle ~= nil then
    local line = handle:read("*l") or ""
    handle:close()
    local fields = {}
    for field in line:gmatch("%S+") do fields[#fields + 1] = field end
    if fields[23] ~= nil then
      local value = tonumber(fields[23])
      if value ~= nil then return value end
    end
  end
  return math.floor(collectgarbage("count") * 1024)
end

function numlua.testing.measure(code_string, times, label)
  if type(code_string) ~= "string" then
    error("numlua.testing.measure: code must be a string", 2)
  end
  times = times == nil and 1 or times
  if type(times) ~= "number" or times ~= times or times % 1 ~= 0 or
      times < 1 then
    error("numlua.testing.measure: times must be a positive integer", 2)
  end
  if label ~= nil and type(label) ~= "string" then
    error("numlua.testing.measure: label must be a string or nil", 2)
  end
  local chunk, load_error = loadstring(code_string,
    label and (tostring(label)) or nil)
  if chunk == nil then
    error("numlua.testing.measure: syntax error: " .. tostring(load_error), 2)
  end
  local started = os.clock()
  for _ = 1, times do chunk() end
  return os.clock() - started
end

function numlua.testing.runstring(code_string, environment)
  if type(code_string) ~= "string" then
    error("numlua.testing.runstring: code must be a string", 2)
  end
  if type(environment) ~= "table" then
    error("numlua.testing.runstring: environment must be a table", 2)
  end
  local chunk, load_error = loadstring(code_string)
  if chunk == nil then
    error("numlua.testing.runstring: syntax error: " .. tostring(load_error),
      2)
  end
  if getmetatable(environment) == nil then
    setmetatable(environment, { __index = _G })
  end
  setfenv(chunk, environment)
  chunk()
  return nil
end

function numlua.testing.temppath(callback)
  if type(callback) ~= "function" then
    error("numlua.testing.temppath: callback must be a function", 2)
  end
  local path = os.tmpname()
  local packed = { pcall(callback, path) }
  os.remove(path)
  if not packed[1] then error(packed[2], 0) end
  local returned = {}
  for index = 2, table.maxn(packed) do returned[#returned + 1] = packed[index] end
  return unpack(returned, 1, #returned)
end

function numlua.testing.clear_and_catch_warnings(callback, options)
  if type(callback) ~= "function" then
    error("numlua.testing.clear_and_catch_warnings: callback must be a " ..
      "function", 2)
  end
  if options ~= nil and type(options) ~= "table" then
    error("numlua.testing.clear_and_catch_warnings: options must be a " ..
      "table or nil", 2)
  end
  local saved_seen = numlua.warnings._seen
  local result_pack = { pcall(function()
    return numlua.warnings.catch_warnings(function()
      numlua.warnings._seen = {}
      return callback()
    end, options)
  end) }
  numlua.warnings._seen = saved_seen
  if not result_pack[1] then error(result_pack[2], 0) end
  local returned = {}
  for index = 2, table.maxn(result_pack) do
    returned[#returned + 1] = result_pack[index]
  end
  return unpack(returned, 1, #returned)
end

numlua.sctypes = {
  int = {
    numlua.dtypes.Int8DType,
    numlua.dtypes.Int16DType,
    numlua.dtypes.Int32DType,
    numlua.dtypes.Int64DType,
  },
  uint = {
    numlua.dtypes.UInt8DType,
    numlua.dtypes.UInt16DType,
    numlua.dtypes.UInt32DType,
    numlua.dtypes.UInt64DType,
  },
  float = {
    numlua.dtypes.Float16DType,
    numlua.dtypes.Float32DType,
    numlua.dtypes.Float64DType,
  },
  complex = {
    numlua.dtypes.Complex64DType,
    numlua.dtypes.Complex128DType,
  },
  others = {
    numlua.dtypes.BoolDType,
  },
}

return numlua
