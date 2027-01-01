--
-- numlua / npy.lua
--
-- Minimal, dependency-free NumPy .npy reader/writer.
--
-- Supported dtypes:
--   float16 -> '<f2'
--   float32 -> '<f4'
--   float64 -> '<f8'
--   int8    -> '|i1'
--   int16   -> '<i2'
--   int32   -> '<i4'
--   int64   -> '<i8'
--   uint8   -> '|u1'
--   bool    -> '|b1'
--
-- Arrays are written as NPY v1.0 in C order by default; pass
-- `{ version = 2 }` or `{ version = 3 }` to write v2.0/v3.0 instead.  The
-- reader accepts NPY v1.0, v2.0, and v3.0 headers with the dtypes above and
-- any 1-D/2-D/N-D C-order file; it rejects big-endian files, Fortran order,
-- unsupported versions, and unsupported descr values with clear errors.
-- v2.0 and v3.0 differ from v1.0 only in their 4-byte header-length field (and
-- v3.0's UTF-8 header encoding), which this reader already parses as byte
-- strings.  On little-endian hosts, native-endian '=' descr values are
-- accepted as aliases for the '<' spellings, matching NumPy's dtype parser.
-- Only little-endian hosts are supported (LuaJIT ffi.abi("le")).
--
-- The raw fromfile/tofile helpers support NumPy's binary mode (sep = "") and
-- simple numeric text mode (non-empty sep).  Text mode has no header, comment,
-- quoting, or column selection; loadtxt/savetxt cover those cases.
--

local ffi = require("ffi")
local torch = require("torch")
local libmod = require("torch.lib")
local lib = libmod.lib

local npy = {}

local MAGIC = "\147NUMPY"
local DEFAULT_VERSION = 1
local SUPPORTED_VERSIONS = "1.0, 2.0, 3.0"
local VERSION_ALIASES = {
  ["1.0"] = 1,
  ["2.0"] = 2,
  ["3.0"] = 3,
}

local DTYPES = {
  [0] = { descr = "<f4", name = "float32" },
  [1] = { descr = "<f8", name = "float64" },
  [2] = { descr = "<i8", name = "int64" },
  [3] = { descr = "<i4", name = "int32" },
  [4] = { descr = "<i2", name = "int16" },
  [5] = { descr = "|i1", name = "int8" },
  [6] = { descr = "|u1", name = "uint8" },
  [7] = { descr = "|b1", name = "bool" },
  [8] = { descr = "<f2", name = "float16" },
}

local LOAD_DTYPES = {
  ["<f2"] = { dtype = 8, size = 2 },
  ["<f4"] = { dtype = 0, size = 4 },
  ["<f8"] = { dtype = 1, size = 8 },
  ["<i2"] = { dtype = 4, size = 2 },
  ["<i4"] = { dtype = 3, size = 4 },
  ["<i8"] = { dtype = 2, size = 8 },
  ["|i1"] = { dtype = 5, size = 1 },
  ["|u1"] = { dtype = 6, size = 1 },
  ["|b1"] = { dtype = 7, size = 1 },
  -- NumPy writes the byte-sized integer dtypes with '|', but accept the
  -- explicit little-endian spellings too.
  ["<i1"] = { dtype = 5, size = 1 },
  ["<u1"] = { dtype = 6, size = 1 },
  ["<b1"] = { dtype = 7, size = 1 },
}

local SUPPORTED_DESCR =
  "'<f2', '<f4', '<f8', '<i2', '<i4', '<i8', '|i1', '|u1', '|b1'"
local SUPPORTED_NAMES =
  "float16, float32, float64, int8, int16, int32, int64, uint8, bool"

local function host_is_little_endian()
  return ffi.abi("le")
end

local function last_error()
  return ffi.string(lib.lt_last_error())
end

-- NPY v2.0 and v3.0 store the header length as a little-endian uint32 instead
-- of v1.0's uint16.
local function read_u32(data, offset)
  return data:byte(offset) + data:byte(offset + 1) * 256 +
    data:byte(offset + 2) * 65536 + data:byte(offset + 3) * 16777216
end

local function write_u32(value)
  return string.char(value % 256, math.floor(value / 256) % 256,
    math.floor(value / 65536) % 256, math.floor(value / 16777216) % 256)
end

-- Normalize an optional NPY header version.  Both the .npy writer and the
-- .npz member writer use this so the accepted spellings cannot drift apart.
-- `what` names the public function in error messages.
function npy.parse_version(requested, what)
  local version = requested
  if type(requested) == "string" then
    version = VERSION_ALIASES[requested]
  end
  if version ~= 1 and version ~= 2 and version ~= 3 then
    error(string.format(
      "%s: version must be 1, 2, or 3 (or '1.0', '2.0', '3.0'), got %s",
      what, tostring(requested)), 2)
  end
  return version
end

-- Validate the optional save() options table.  Only `version` is understood,
-- and unknown keys are rejected so a typo cannot silently write v1.0.
local function parse_save_options(options)
  if options == nil then return DEFAULT_VERSION end
  if type(options) ~= "table" then
    error("numlua.save: options must be a table or nil", 3)
  end
  for key in pairs(options) do
    if key ~= "version" and key ~= "allow_pickle" and
        key ~= "fix_imports" then
      error("numlua.save: unknown option '" .. tostring(key) .. "'", 3)
    end
  end
  if options.allow_pickle ~= nil and
      type(options.allow_pickle) ~= "boolean" then
    error("numlua.save: allow_pickle must be a boolean or nil", 3)
  end
  if options.allow_pickle then
    error("numlua.save: pickled object arrays are not supported", 3)
  end
  if options.fix_imports ~= nil and type(options.fix_imports) ~= "boolean" then
    error("numlua.save: fix_imports must be a boolean or nil", 3)
  end
  local requested = options.version
  if requested == nil then return DEFAULT_VERSION end
  return npy.parse_version(requested, "numlua.save")
end

local function parse_load_options(options)
  if options == nil then
    return { max_header_size = 10000 }
  end
  if type(options) ~= "table" then
    error("numlua.load: options must be a table or nil", 3)
  end
  for key in pairs(options) do
    if key ~= "allow_pickle" and key ~= "mmap_mode" and
        key ~= "max_header_size" and key ~= "fix_imports" and
        key ~= "encoding" then
      error("numlua.load: unknown option '" .. tostring(key) .. "'", 3)
    end
  end
  if options.allow_pickle ~= nil and
      type(options.allow_pickle) ~= "boolean" then
    error("numlua.load: allow_pickle must be a boolean or nil", 3)
  end
  if options.allow_pickle then
    error("numlua.load: pickled object arrays are not supported", 3)
  end
  if options.mmap_mode ~= nil then
    error("numlua.load: mmap_mode is not supported", 3)
  end
  if options.fix_imports ~= nil and
      type(options.fix_imports) ~= "boolean" then
    error("numlua.load: fix_imports must be a boolean or nil", 3)
  end
  if options.encoding ~= nil and type(options.encoding) ~= "string" then
    error("numlua.load: encoding must be a string or nil", 3)
  end
  local max_header_size = options.max_header_size == nil and 10000
    or options.max_header_size
  if type(max_header_size) ~= "number" or max_header_size % 1 ~= 0 or
      max_header_size < 1 then
    error("numlua.load: max_header_size must be a positive integer", 3)
  end
  return { max_header_size = max_header_size }
end

local function shape_to_string(shape)
  if #shape == 0 then
    return "()"
  end
  local parts = {}
  for i = 1, #shape do
    parts[i] = tostring(shape[i])
  end
  if #shape == 1 then
    return "(" .. parts[1] .. ",)"
  end
  return "(" .. table.concat(parts, ", ") .. ")"
end

local function make_header(descr, shape, version, fortran)
  local fortran_text = fortran and "True" or "False"
  local dict = string.format(
    "{'descr': '%s', 'fortran_order': %s, 'shape': %s, }",
    descr, fortran_text, shape_to_string(shape))
  -- NPY v1.0 pads the header with spaces, terminated by '\n', so that the
  -- complete prefix (magic + version + uint16 length + header) is a multiple
  -- of 64 bytes.  v2.0/v3.0 use a uint32 length, so their 12-byte prefix
  -- changes the padding but keeps the same 64-byte alignment rule.
  local prefix_size = version == 1 and 10 or 12
  local total_without_padding = prefix_size + #dict + 1
  local padding = (64 - (total_without_padding % 64)) % 64
  return dict .. string.rep(" ", padding) .. "\n"
end

local function extract_quoted(header, key)
  local single = header:match("'" .. key .. "'%s*:%s*'([^']*)'")
  if single ~= nil then
    return single
  end
  return header:match('"' .. key .. '"%s*:%s*"([^"]*)"')
end

local function parse_shape(header)
  local shape_text = header:match("'shape'%s*:%s*(%b())")
    or header:match('"shape"%s*:%s*(%b())')
  if shape_text == nil then
    error("numlua.load: malformed .npy header (missing 'shape')", 3)
  end
  local inner = shape_text:sub(2, -2):gsub("%s+", "")
  local dims = {}
  local rest = inner
  while rest ~= "" do
    local value, remainder = rest:match("^(%d+),?(.*)$")
    if value == nil then
      error("numlua.load: malformed .npy shape " .. shape_text, 3)
    end
    dims[#dims + 1] = tonumber(value)
    rest = remainder
  end
  return dims
end

local function read_file(path)
  local handle, open_error = io.open(path, "rb")
  if handle == nil then
    error("numlua.load: cannot open '" .. path .. "' for reading: " ..
      tostring(open_error), 3)
  end
  local data, read_error = handle:read("*a")
  local close_ok, close_error = handle:close()
  if data == nil then
    error("numlua.load: failed reading '" .. path .. "': " ..
      tostring(read_error), 3)
  end
  if not close_ok then
    error("numlua.load: failed closing '" .. path .. "': " ..
      tostring(close_error), 3)
  end
  return data
end

-- Read from a path or an already-open Lua file handle.  Caller-owned handles
-- are read from their current position and are never closed by numlua.
local function read_input(source)
  local kind = io.type(source)
  if kind == "file" then
    local data, read_error = source:read("*a")
    if data == nil then
      error("numlua.load: failed reading file handle: " ..
        tostring(read_error), 3)
    end
    return data
  end
  if kind == "closed file" then
    error("numlua.load: cannot read from a closed file handle", 3)
  end
  if type(source) ~= "string" or source == "" then
    error("numlua.load expects a non-empty file path or open file handle", 3)
  end
  return read_file(source)
end

-- Write a tensor to a path or open file handle as a C-order .npy file.  The
-- default is NPY v1.0; pass an options table with `version = 2`/`3` (or
-- "2.0"/"3.0") to write the wider-header versions.  Open handles are written
-- at their current position and are never closed by numlua.  Returns true.
function npy.save(path, tensor, options)
  local target_kind = io.type(path)
  if target_kind == "closed file" then
    error("numlua.save: cannot write to a closed file handle", 2)
  end
  if target_kind ~= "file" and (type(path) ~= "string" or path == "") then
    error("numlua.save expects a non-empty file path or open file handle", 2)
  end
  if not torch.is_tensor(tensor) then
    if type(tensor) == "number" or type(tensor) == "boolean" then
      tensor = torch.tensor(tensor)
    elseif type(tensor) == "table" then
      local mt = getmetatable(tensor)
      if mt ~= nil and rawget(mt, "__numlua_poly1d") then
        tensor = rawget(tensor, "_c")
      else
        local ok, converted = pcall(torch.tensor, tensor)
        if not ok then
          error("numlua.save: input is not numeric", 2)
        end
        tensor = converted
      end
    else
      error("numlua.save expects a tensor, got " .. type(tensor), 2)
    end
  end
  if not host_is_little_endian() then
    error("numlua.save: only little-endian hosts are supported", 2)
  end
  local version = parse_save_options(options)

  local dtype_id = tensor:dtype_id()
  local info = DTYPES[dtype_id]
  if info == nil then
    error(string.format(
      "numlua.save: unsupported dtype '%s' (supported: %s)",
      tensor:dtype(), SUPPORTED_NAMES), 2)
  end

  -- detach() keeps autograd metadata out of the file; contiguous() makes the
  -- raw buffer C-order regardless of the input's strides.
  local contiguous = tensor:detach():contiguous()
  local header = make_header(info.descr, contiguous:sizes(), version)
  if version == 1 and #header > 65535 then
    error("numlua.save: .npy v1.0 header exceeds 65535 bytes " ..
      "(pass { version = 2 } for a wider header)", 2)
  end
  local header_size = #header
  local prefix = MAGIC .. string.char(version, 0)
  if version == 1 then
    prefix = prefix .. string.char(header_size % 256,
      math.floor(header_size / 256))
  else
    prefix = prefix .. write_u32(header_size)
  end

  local handle, open_error
  local owns_handle = target_kind ~= "file"
  if owns_handle then
    handle, open_error = io.open(path, "wb")
    if handle == nil then
      error("numlua.save: cannot open '" .. path .. "' for writing: " ..
        tostring(open_error), 2)
    end
  else
    handle = path
  end
  local label = owns_handle and ("'" .. path .. "'") or "file handle"

  local ok, write_error = handle:write(prefix, header)
  if ok ~= nil then
    local nbytes = contiguous:nbytes()
    if nbytes > 0 then
      local pointer = lib.lt_data_ptr(contiguous.h)
      if pointer == nil then
        ok, write_error = nil, last_error()
      else
        ok, write_error = handle:write(ffi.string(pointer, nbytes))
      end
    end
  end
  local close_ok, close_error = true, nil
  if owns_handle then
    close_ok, close_error = handle:close()
  end

  if ok == nil then
    error("numlua.save: failed writing " .. label .. ": " ..
      tostring(write_error), 2)
  end
  if not close_ok then
    error("numlua.save: failed closing " .. label .. ": " ..
      tostring(close_error), 2)
  end
  return true
end

-- Load a NumPy .npy v1.0 file from a path or open file handle and return a
-- luatorch Tensor.  Caller-owned handles are read from their current position
-- and are never closed by numlua.
function npy.load(path, options)
  local load_options = parse_load_options(options)
  local target_kind = io.type(path)
  if target_kind == "closed file" then
    error("numlua.load: cannot read from a closed file handle", 2)
  end
  if target_kind ~= "file" and (type(path) ~= "string" or path == "") then
    error("numlua.load expects a non-empty file path or open file handle", 2)
  end
  if not host_is_little_endian() then
    error("numlua.load: only little-endian hosts are supported", 2)
  end

  local data = read_input(path)
  if #data < 10 then
    error("numlua.load: truncated .npy file (missing header)", 2)
  end
  if data:sub(1, 6) ~= MAGIC then
    error("numlua.load: not an NPY file (bad magic)", 2)
  end
  local major, minor = data:byte(7), data:byte(8)
  if minor ~= 0 or major < 1 or major > 3 then
    error(string.format(
      "numlua.load: unsupported NPY version %d.%d (supported: %s)",
      major, minor, SUPPORTED_VERSIONS), 2)
  end

  local prefix_size, header_size
  if major == 1 then
    prefix_size = 10
    header_size = data:byte(9) + data:byte(10) * 256
  else
    if #data < 12 then
      error("numlua.load: truncated .npy file (missing header)", 2)
    end
    prefix_size = 12
    header_size = read_u32(data, 9)
  end
  if header_size < 1 then
    error("numlua.load: malformed .npy header (zero length)", 2)
  end
  if header_size > load_options.max_header_size then
    error(string.format(
      "numlua.load: header size %d exceeds max_header_size %d",
      header_size, load_options.max_header_size), 2)
  end
  if #data < prefix_size + header_size then
    error("numlua.load: truncated .npy header", 2)
  end
  local header = data:sub(prefix_size + 1, prefix_size + header_size)
  if header:sub(-1) ~= "\n" then
    error("numlua.load: malformed .npy header (missing trailing newline)", 2)
  end

  local descr = extract_quoted(header, "descr")
  if descr == nil then
    error("numlua.load: malformed .npy header (missing 'descr')", 2)
  end
  if descr:sub(1, 1) == ">" then
    error("numlua.load: big-endian .npy files are not supported " ..
      "(descr '" .. descr .. "')", 2)
  end

  local fortran = header:match("'fortran_order'%s*:%s*(%a+)")
    or header:match('"fortran_order"%s*:%s*(%a+)')
  if fortran == nil then
    error("numlua.load: malformed .npy header (missing 'fortran_order')", 2)
  end
  if fortran ~= "False" then
    if fortran == "True" then
      error("numlua.load: fortran_order=True is not supported; save with " ..
        "C order", 2)
    end
    error("numlua.load: malformed .npy header (invalid fortran_order '" ..
      fortran .. "')", 2)
  end

  local info = LOAD_DTYPES[descr]
  if info == nil and descr:sub(1, 1) == "=" then
    -- '=' selects the host byte order.  Only little-endian hosts reach this
    -- point, so it is an alias for the '<' spelling, as in NumPy.
    info = LOAD_DTYPES["<" .. descr:sub(2)]
  end
  if info == nil then
    error("numlua.load: unsupported .npy descr '" .. descr ..
      "' (supported: " .. SUPPORTED_DESCR .. ")", 2)
  end

  local shape = parse_shape(header)
  local numel = 1
  for i = 1, #shape do
    numel = numel * shape[i]
  end
  local expected_bytes = numel * info.size
  local consumed = prefix_size + header_size + expected_bytes
  -- A caller-owned handle may contain another array after this one.  Read all
  -- available bytes to parse the header, then put back anything beyond this
  -- array so a later load() starts at the next NPY prefix.
  if target_kind == "file" and #data > consumed then
    local position, seek_error = path:seek("cur", -(#data - consumed))
    if position == nil then
      error("numlua.load: failed positioning file handle: " ..
        tostring(seek_error), 2)
    end
  end
  local payload
  if target_kind == "file" then
    payload = data:sub(prefix_size + header_size + 1, consumed)
  else
    payload = data:sub(prefix_size + header_size + 1)
  end
  if #payload ~= expected_bytes then
    error(string.format(
      "numlua.load: shape/data size mismatch: expected %d bytes, got %d",
      expected_bytes, #payload), 2)
  end

  local tensor
  if #shape == 0 then
    -- luatorch's public empty() constructors require at least one dimension,
    -- and its scalar constructors cannot create float16 tensors.  Allocate a
    -- one-element tensor of the right dtype and reshape it to 0-D instead.
    tensor = torch.empty({ 1 }, { dtype = info.dtype }):reshape({})
  else
    tensor = torch.empty(shape, { dtype = info.dtype })
  end

  if expected_bytes > 0 then
    local pointer = lib.lt_data_ptr(tensor.h)
    if pointer == nil then
      error("numlua.load: could not access tensor storage: " ..
        tostring(last_error()), 2)
    end
    ffi.copy(ffi.cast("void*", pointer), payload, expected_bytes)
  end
  return tensor
end

-- ---------------------------------------------------------------------------
-- raw binary array I/O (NumPy fromfile/tofile)
-- ---------------------------------------------------------------------------

local COMPLEX_IO_DTYPES = {
  complex64 = { name = "complex64", descr = "<c8", size = 8 },
  complex128 = { name = "complex128", descr = "<c16", size = 16 },
}
local COMPLEX_IO_BY_NAME = {
  complex64 = COMPLEX_IO_DTYPES.complex64,
  complex128 = COMPLEX_IO_DTYPES.complex128,
  ["<c8"] = COMPLEX_IO_DTYPES.complex64,
  ["<c16"] = COMPLEX_IO_DTYPES.complex128,
}
local IO_DTYPE_BY_NAME = {}
for _, info in pairs(DTYPES) do
  IO_DTYPE_BY_NAME[info.name] = info
  IO_DTYPE_BY_NAME[info.descr] = info
end
for name, info in pairs(COMPLEX_IO_BY_NAME) do
  IO_DTYPE_BY_NAME[name] = info
end

local function io_dtype(value, name, default_id)
  if value == nil then
    local default = DTYPES[default_id]
    return { name = default.name, size = LOAD_DTYPES[default.descr].size }
  end
  local info
  if type(value) == "string" then
    info = IO_DTYPE_BY_NAME[value]
  elseif type(value) == "number" and value % 1 == 0 then
    info = DTYPES[value]
  end
  if info == nil then
    error(string.format(
      "numlua.%s: unsupported dtype %s (supported: %s, complex64, " ..
      "complex128)", name,
      type(value) == "string" and ("'" .. value .. "'") or tostring(value),
      SUPPORTED_NAMES), 3)
  end
  local size = info.size
  if size == nil then size = LOAD_DTYPES[info.descr].size end
  return { name = info.name, size = size }
end

local function io_options(options, name, allowed)
  if options ~= nil and type(options) ~= "table" then
    error("numlua." .. name .. ": options must be a table or nil", 3)
  end
  options = options or {}
  for key in pairs(options) do
    if not allowed[key] then
      error("numlua." .. name .. ": unknown option '" ..
        tostring(key) .. "'", 3)
    end
  end
  return options
end

local FROMFILE_OPTIONS = {
  dtype = true,
  count = true,
  offset = true,
  sep = true,
  like = true,
}

local TOFILE_OPTIONS = { sep = true, format = true }

-- An empty separator selects the binary format.  Any non-empty string
-- selects NumPy-style text mode, where items are separated by that string
-- (whitespace runs when the separator itself is whitespace).
local function check_sep(sep, name)
  if sep == nil then return "" end
  if type(sep) ~= "string" then
    error("numlua." .. name .. ": sep must be a string or nil", 3)
  end
  return sep
end

-- Default text formats.  The floating formats carry enough significant digits
-- to round-trip the corresponding IEEE dtype; integer and bool values have
-- exact spellings.
local TEXT_FORMATS = {
  float16 = "%.5g",
  float32 = "%.9g",
  float64 = "%.17g",
  int8 = "%d",
  int16 = "%d",
  int32 = "%d",
  int64 = "%d",
  uint8 = "%d",
}

local function text_label(label)
  return label or "input"
end

-- Parse one numeric or boolean text field.  NumPy's text readers accept nan
-- and infinity spellings for floating dtypes; integer tokens truncate toward
-- zero, matching numlua's other integer casts, and reject non-finite values.
local function parse_complex_text_value(token, name, label)
  local body = token:gsub("%s+", "")
  if body == "" then
    error(string.format(
      "numlua.%s: cannot parse text value %q as complex in %s", name, token,
      text_label(label)), 3)
  end
  if body:sub(1, 1) == "(" and body:sub(-1) == ")" then
    body = body:sub(2, -2)
  end
  local lower = body:lower()
  if lower == "j" or lower == "+j" then return { 0, 1 } end
  if lower == "-j" then return { 0, -1 } end
  local last = body:sub(-1)
  local function component(text)
    local lower_text = text:lower()
    if lower_text == "nan" or lower_text == "+nan" or
        lower_text == "-nan" then return 0 / 0 end
    if lower_text == "inf" or lower_text == "+inf" or
        lower_text == "infinity" or lower_text == "+infinity" then
      return math.huge
    end
    if lower_text == "-inf" or lower_text == "-infinity" then
      return -math.huge
    end
    return tonumber(text)
  end
  if last ~= "j" and last ~= "J" then
    local real = component(body)
    if real == nil then
      error(string.format(
        "numlua.%s: cannot parse text value %q as complex in %s", name, token,
        text_label(label)), 3)
    end
    return { real, 0 }
  end
  local core = body:sub(1, -2)
  if core == "" or core == "+" then return { 0, 1 } end
  if core == "-" then return { 0, -1 } end
  local split
  for position = #core, 2, -1 do
    local char = core:sub(position, position)
    if char == "+" or char == "-" then
      local previous = core:sub(position - 1, position - 1)
      if previous ~= "e" and previous ~= "E" then
        split = position
        break
      end
    end
  end
  if split == nil then
    local imaginary = component(core)
    if imaginary == nil then
      error(string.format(
        "numlua.%s: cannot parse text value %q as complex in %s", name, token,
        text_label(label)), 3)
    end
    return { 0, imaginary }
  end
  local real = component(core:sub(1, split - 1))
  local imaginary_text = core:sub(split)
  local imaginary
  if imaginary_text == "+" then imaginary = 1
  elseif imaginary_text == "-" then imaginary = -1
  else imaginary = component(imaginary_text) end
  if real == nil or imaginary == nil then
    error(string.format(
      "numlua.%s: cannot parse text value %q as complex in %s", name, token,
      text_label(label)), 3)
  end
  return { real, imaginary }
end

local function parse_text_value(token, info, name, label)
  if info.name == "complex64" or info.name == "complex128" then
    return parse_complex_text_value(token, name, label)
  end
  local lower = token:lower()
  if info.name == "bool" then
    if lower == "true" or token == "1" then return true end
    if lower == "false" or token == "0" then return false end
    error(string.format(
      "numlua.%s: cannot parse text value %q as bool in %s",
      name, token, text_label(label)), 3)
  end

  local value
  if lower == "nan" or lower == "+nan" or lower == "-nan" then
    value = 0 / 0
  elseif lower == "inf" or lower == "+inf" or lower == "infinity" or
      lower == "+infinity" then
    value = math.huge
  elseif lower == "-inf" or lower == "-infinity" then
    value = -math.huge
  else
    value = tonumber(token)
  end
  if value == nil then
    error(string.format(
      "numlua.%s: cannot parse text value %q as %s in %s",
      name, token, info.name, text_label(label)), 3)
  end
  if not info.name:match("^float") then
    if value ~= value or value == math.huge or value == -math.huge then
      error(string.format(
        "numlua.%s: non-finite text value %q cannot be stored as %s in %s",
        name, token, info.name, text_label(label)), 3)
    end
    value = value >= 0 and math.floor(value) or math.ceil(value)
  end
  return value
end

-- Split text input into fields.  A whitespace-only separator uses runs of
-- whitespace; any other separator is matched literally and surrounding
-- whitespace is trimmed.  Empty trailing fields are ignored, while an empty
-- field between two separators is an error so malformed CSV is not silently
-- reinterpreted.
local function split_text_fields(data, sep, name, label)
  local fields = {}
  if sep:match("^%s+$") then
    for token in data:gmatch("%S+") do fields[#fields + 1] = token end
    return fields
  end

  local position = 1
  while true do
    local found = data:find(sep, position, true)
    local raw = found and data:sub(position, found - 1) or data:sub(position)
    local token = raw:match("^%s*(.-)%s*$")
    if token ~= "" then
      fields[#fields + 1] = token
    elseif found ~= nil then
      local rest = data:sub(found + #sep)
      if rest:match("^%s*$") then break end
      error(string.format(
        "numlua.%s: empty text field in %s", name, text_label(label)), 3)
    end
    if found == nil then break end
    position = found + #sep
  end
  return fields
end

local function read_text_data(handle, info, sep, count, name, label)
  local data, read_error = handle:read("*a")
  if data == nil then
    error("numlua." .. name .. ": failed reading " .. text_label(label) ..
      ": " .. tostring(read_error), 3)
  end
  local fields = split_text_fields(data, sep, name, label)
  local limit = count < 0 and #fields or math.min(count, #fields)
  local values = {}
  if info.name == "complex64" or info.name == "complex128" then
    local real_values, imag_values = {}, {}
    for index = 1, limit do
      local pair = parse_text_value(fields[index], info, name, label)
      real_values[index], imag_values[index] = pair[1], pair[2]
    end
    local real_dtype = info.name == "complex64" and "float32" or "float64"
    return torch.complex(
      torch.tensor(real_values, { dtype = real_dtype }),
      torch.tensor(imag_values, { dtype = real_dtype }))
  end
  for index = 1, limit do
    values[index] = parse_text_value(fields[index], info, name, label)
  end
  if #values == 0 then
    return torch.empty({ 0 }, { dtype = info.name })
  end
  return torch.tensor(values, { dtype = info.name })
end

local function format_text_value(value, info, format, name)
  if info.name == "complex64" or info.name == "complex128" then
    local real = rawget(value, "real") or value[1]
    local imag = rawget(value, "imag") or value[2]
    local pattern = format or TEXT_FORMATS[
      info.name == "complex64" and "float32" or "float64"]
    local function format_part(component)
      local ok, out = pcall(string.format, pattern, component)
      if not ok then
        error("numlua." .. name .. ": invalid text format '" .. pattern ..
          "': " .. tostring(out), 3)
      end
      return out
    end
    local result = "(" .. format_part(real) .. "+" .. format_part(imag) ..
      "j)"
    return (result:gsub("%+%-", "-"))
  end
  if info.name == "bool" and format == nil then
    return value and "True" or "False"
  end
  local pattern = format or TEXT_FORMATS[info.name]
  local argument = info.name == "bool" and (value and 1 or 0) or value
  local ok, formatted = pcall(string.format, pattern, argument)
  if not ok then
    error("numlua." .. name .. ": invalid text format '" .. pattern ..
      "': " .. tostring(formatted), 3)
  end
  return formatted
end

local function write_text_data(handle, tensor, info, sep, format, name,
    label)
  local contiguous = tensor:detach():contiguous()
  local values = contiguous:reshape({ contiguous:numel() }):totable()
  local parts = {}
  for index = 1, #values do
    parts[index] = format_text_value(values[index], info, format, name)
  end
  local payload = table.concat(parts, sep)
  if #parts > 0 then payload = payload .. "\n" end
  local ok, write_error = handle:write(payload)
  if ok == nil then
    error("numlua." .. name .. ": failed writing " .. text_label(label) ..
      ": " .. tostring(write_error), 3)
  end
end

local function check_count(value, name)
  if value == nil then return -1 end
  if type(value) ~= "number" or value ~= value or value % 1 ~= 0 or
      value < -1 or value == math.huge or value == -math.huge then
    error("numlua." .. name .. ": count must be an integer >= -1", 3)
  end
  return value
end

local function check_offset(value, name)
  if value == nil then return 0 end
  if type(value) ~= "number" or value ~= value or value % 1 ~= 0 or
      value < 0 or value == math.huge or value == -math.huge then
    error("numlua." .. name .. ": offset must be a non-negative integer", 3)
  end
  return value
end

local function raw_target(source, name)
  local kind = io.type(source)
  if kind == "closed file" then
    error("numlua." .. name .. ": cannot use a closed file handle", 3)
  end
  if kind ~= "file" and (type(source) ~= "string" or source == "") then
    error("numlua." .. name ..
      " expects a non-empty file path or open file handle", 3)
  end
  return kind == "file"
end

local function open_raw_source(source, name)
  local handle, open_error = io.open(source, "rb")
  if handle == nil then
    error("numlua." .. name .. ": cannot open '" .. source ..
      "' for reading: " .. tostring(open_error), 3)
  end
  return handle
end

local function skip_raw_bytes(handle, offset, name, label)
  if offset == 0 then return end
  local position, seek_error = handle:seek("cur", offset)
  if position ~= nil then return end
  local skipped, read_error = handle:read(offset)
  if skipped == nil or #skipped < offset then
    error(string.format(
      "numlua.%s: cannot skip %d byte(s) in %s: %s", name, offset, label,
      tostring(read_error or seek_error)), 3)
  end
end

local function read_raw_data(handle, count, size, name, label)
  if count < 0 then
    local data, read_error = handle:read("*a")
    if data == nil then
      error("numlua." .. name .. ": failed reading " .. label .. ": " ..
        tostring(read_error), 3)
    end
    if #data % size ~= 0 then
      error(string.format(
        "numlua.%s: %s contains %d byte(s), not a multiple of the %d-byte " ..
        "dtype size", name, label, #data, size), 3)
    end
    return data, #data / size
  end
  local expected = count * size
  if expected == 0 then return "", 0 end
  local data, read_error = handle:read(expected)
  if data == nil or #data < expected then
    error(string.format(
      "numlua.%s: truncated %s: expected %d byte(s), got %d", name, label,
      expected, data == nil and 0 or #data), 3)
  end
  return data, count
end

-- fromfile(path_or_file[, options]) reads a 1-D tensor.  Options are dtype
-- (default float64), count (-1 for all), offset in bytes, and sep.  sep = ""
-- (the default) reads raw little-endian bytes; a non-empty sep reads numeric
-- text with that item separator, following NumPy's text mode.
function npy.fromfile(source, options)
  local is_handle = raw_target(source, "fromfile")
  if not host_is_little_endian() then
    error("numlua.fromfile: only little-endian hosts are supported", 2)
  end
  options = io_options(options, "fromfile", FROMFILE_OPTIONS)
  if options.like ~= nil and type(options.like) ~= "table" then
    error("numlua.fromfile: like must be a table or nil", 3)
  end
  local info = io_dtype(options.dtype, "fromfile", 1)
  local count = check_count(options.count, "fromfile")
  local offset = check_offset(options.offset, "fromfile")
  local sep = check_sep(options.sep, "fromfile")
  local text_mode = sep ~= ""

  local handle, owns_handle = source, false
  local label = "file handle"
  if not is_handle then
    handle = open_raw_source(source, "fromfile")
    owns_handle = true
    label = "'" .. source .. "'"
  end

  local ok, data_or_error, element_count = pcall(function()
    skip_raw_bytes(handle, offset, "fromfile", label)
    if text_mode then
      return read_text_data(handle, info, sep, count, "fromfile", label)
    end
    return read_raw_data(handle, count, info.size, "fromfile", label)
  end)
  local close_ok, close_error = true, nil
  if owns_handle then
    close_ok, close_error = handle:close()
  end
  if not ok then
    error(data_or_error, 0)
  end
  if not close_ok then
    error("numlua.fromfile: failed closing " .. label .. ": " ..
      tostring(close_error), 2)
  end

  if text_mode then return data_or_error end

  local data = data_or_error
  local elements = element_count
  local tensor
  if elements == 0 then
    tensor = torch.empty({ 0 }, { dtype = info.name })
  else
    tensor = torch.empty({ elements }, { dtype = info.name })
    local pointer = lib.lt_data_ptr(tensor.h)
    if pointer == nil then
      error("numlua.fromfile: could not access tensor storage: " ..
        tostring(last_error()), 2)
    end
    ffi.copy(ffi.cast("void*", pointer), data, #data)
  end
  return tensor
end

-- tofile(path_or_file, tensor[, options]) writes the tensor's C-order data.
-- sep = "" (the default) writes raw little-endian bytes; a non-empty sep
-- writes text with that separator and an optional printf-style `format`.
-- Caller-owned handles are written at their current position and are never
-- closed.
function npy.tofile(target, tensor, options)
  local is_handle = raw_target(target, "tofile")
  if not torch.is_tensor(tensor) then
    if type(tensor) == "number" or type(tensor) == "boolean" then
      tensor = torch.tensor(tensor)
    elseif type(tensor) == "table" then
      local mt = getmetatable(tensor)
      if mt ~= nil and rawget(mt, "__numlua_poly1d") then
        tensor = rawget(tensor, "_c")
      else
        local ok, converted = pcall(torch.tensor, tensor)
        if not ok then
          error("numlua.tofile: input is not numeric", 2)
        end
        tensor = converted
      end
    else
      error("numlua.tofile expects a tensor, got " .. type(tensor), 2)
    end
  end
  if not host_is_little_endian() then
    error("numlua.tofile: only little-endian hosts are supported", 2)
  end
  options = io_options(options, "tofile", TOFILE_OPTIONS)
  local sep = check_sep(options.sep, "tofile")
  local format = options.format
  if format ~= nil then
    if type(format) ~= "string" or format == "" then
      error("numlua.tofile: format must be a non-empty string or nil", 2)
    end
    if sep == "" then
      error("numlua.tofile: format requires a non-empty sep", 2)
    end
  end

  local info = DTYPES[tensor:dtype_id()]
  if info == nil then info = COMPLEX_IO_DTYPES[tensor:dtype()] end
  if info == nil then
    error(string.format(
      "numlua.tofile: unsupported dtype '%s' (supported: %s, complex64, " ..
      "complex128)", tensor:dtype(), SUPPORTED_NAMES), 2)
  end

  local handle, owns_handle = target, false
  local label = "file handle"
  if not is_handle then
    local open_error
    handle, open_error = io.open(target, "wb")
    if handle == nil then
      error("numlua.tofile: cannot open '" .. target ..
        "' for writing: " .. tostring(open_error), 2)
    end
    owns_handle = true
    label = "'" .. target .. "'"
  end

  if sep ~= "" then
    local text_ok, text_error = pcall(write_text_data, handle, tensor, info,
      sep, format, "tofile", label)
    local close_ok, close_error = true, nil
    if owns_handle then
      close_ok, close_error = handle:close()
    end
    if not text_ok then
      error(text_error, 0)
    end
    if not close_ok then
      error("numlua.tofile: failed closing " .. label .. ": " ..
        tostring(close_error), 2)
    end
    return true
  end

  -- detach() and contiguous() mirror save(): autograd metadata is not written
  -- and a non-contiguous input is serialized in C order.
  local contiguous = tensor:detach():contiguous()
  local ok, write_error = true, nil
  local nbytes = contiguous:nbytes()
  if nbytes > 0 then
    local pointer = lib.lt_data_ptr(contiguous.h)
    if pointer == nil then
      ok, write_error = nil, last_error()
    else
      ok, write_error = handle:write(ffi.string(pointer, nbytes))
    end
  end
  local close_ok, close_error = true, nil
  if owns_handle then
    close_ok, close_error = handle:close()
  end

  if ok == nil then
    error("numlua.tofile: failed writing " .. label .. ": " ..
      tostring(write_error), 2)
  end
  if not close_ok then
    error("numlua.tofile: failed closing " .. label .. ": " ..
      tostring(close_error), 2)
  end
  return true
end

function npy._memory_bounds(t)
  if not torch.is_tensor(t) then
    error("numlua.byte_bounds: expects a tensor", 3)
  end
  local pointer = lib.lt_data_ptr(t.h)
  if pointer == nil then
    error("numlua.byte_bounds: failed to read tensor pointer", 3)
  end
  local base = tonumber(ffi.cast("uintptr_t", pointer))
  local itemsize = t:element_size()
  local low, high = base, base
  for dim = 1, t:dim() do
    local stride = t:stride(dim) * itemsize
    local extent = (t:size(dim) - 1) * stride
    if extent < 0 then low = low + extent else high = high + extent end
  end
  high = high + itemsize
  return low, high, base, itemsize
end

function npy.byte_bounds(t)
  local low, high = npy._memory_bounds(t)
  return low, high
end

npy.format = {}

local function format_read_exact(handle, count, what)
  local data, read_error = handle:read(count)
  if data == nil then
    error("numlua.lib.format: failed reading " .. what .. ": " ..
      tostring(read_error), 3)
  end
  if #data < count then
    error("numlua.lib.format: truncated " .. what, 3)
  end
  return data
end

function npy.format.magic(major, minor)
  if type(major) ~= "number" or type(minor) ~= "number" or
      major ~= major or minor ~= minor or major % 1 ~= 0 or
      minor % 1 ~= 0 or minor ~= 0 or major < 1 or major > 3 then
    error("numlua.lib.format.magic: version must be 1.0, 2.0, or 3.0", 2)
  end
  return MAGIC .. string.char(major, minor)
end

function npy.format.read_magic(source)
  local kind = io.type(source)
  local handle, owns = nil, false
  if kind == "file" then
    handle = source
  elseif kind == "closed file" then
    error("numlua.lib.format.read_magic: closed file handle", 2)
  elseif type(source) == "string" and source ~= "" then
    local open_error
    handle, open_error = io.open(source, "rb")
    if handle == nil then
      error("numlua.lib.format.read_magic: cannot open '" .. source ..
        "': " .. tostring(open_error), 2)
    end
    owns = true
  else
    error("numlua.lib.format.read_magic: expected a path or file handle", 2)
  end
  local header = format_read_exact(handle, 8, "NPY magic")
  if owns then handle:close() end
  if header:sub(1, 6) ~= MAGIC then
    error("numlua.lib.format.read_magic: not an NPY file (bad magic)", 2)
  end
  return header:byte(7), header:byte(8)
end

function npy.format._read_header(source, expected_major, max_header_size)
  max_header_size = max_header_size == nil and 10000 or max_header_size
  if type(max_header_size) ~= "number" or max_header_size ~= max_header_size or
      max_header_size % 1 ~= 0 or max_header_size < 1 then
    error("numlua.lib.format: max_header_size must be a positive integer", 2)
  end
  local kind = io.type(source)
  local handle, owns = nil, false
  if kind == "file" then
    handle = source
  elseif kind == "closed file" then
    error("numlua.lib.format: closed file handle", 2)
  elseif type(source) == "string" and source ~= "" then
    local open_error
    handle, open_error = io.open(source, "rb")
    if handle == nil then
      error("numlua.lib.format: cannot open '" .. source .. "': " ..
        tostring(open_error), 2)
    end
    owns = true
  else
    error("numlua.lib.format: expected a path or file handle", 2)
  end
  if owns then
    local header = format_read_exact(handle, 8, "NPY magic")
    if header:sub(1, 6) ~= MAGIC then
      handle:close()
      error("numlua.lib.format: not an NPY file (bad magic)", 2)
    end
    local major, minor = header:byte(7), header:byte(8)
    local valid = minor == 0 and ((expected_major == 1 and major == 1) or
      (expected_major == 2 and (major == 2 or major == 3)))
    if not valid then
      handle:close()
      error(string.format(
        "numlua.lib.format: NPY version %d.%d does not match requested " ..
        "header format", major, minor), 2)
    end
  end

  local length
  if expected_major == 1 then
    local bytes = format_read_exact(handle, 2, "header length")
    length = bytes:byte(1) + bytes:byte(2) * 256
  else
    local bytes = format_read_exact(handle, 4, "header length")
    length = bytes:byte(1) + bytes:byte(2) * 256 +
      bytes:byte(3) * 65536 + bytes:byte(4) * 16777216
  end
  if length < 1 then
    if owns then handle:close() end
    error("numlua.lib.format: malformed NPY header (zero length)", 2)
  end
  if length > max_header_size then
    if owns then handle:close() end
    error(string.format(
      "numlua.lib.format: header size %d exceeds max_header_size %d",
      length, max_header_size), 2)
  end
  local header = format_read_exact(handle, length, "NPY header")
  if owns then handle:close() end
  if header:sub(-1) ~= "\n" then
    error("numlua.lib.format: malformed NPY header (missing newline)", 2)
  end

  local descr = extract_quoted(header, "descr")
  if descr == nil then
    error("numlua.lib.format: malformed NPY header (missing 'descr')", 2)
  end
  local fortran_text = header:match("'fortran_order'%s*:%s*(%a+)")
    or header:match('"fortran_order"%s*:%s*(%a+)')
  if fortran_text == nil or
      (fortran_text ~= "True" and fortran_text ~= "False") then
    error("numlua.lib.format: malformed NPY header (invalid 'fortran_order')",
      2)
  end
  local shape
  local ok, parsed = pcall(parse_shape, header)
  if not ok then
    local message = tostring(parsed):gsub("numlua%.load", "numlua.lib.format")
    error(message, 2)
  end
  shape = parsed

  local info = LOAD_DTYPES[descr]
  if info == nil and descr:sub(1, 1) == "=" and
      host_is_little_endian() then
    info = LOAD_DTYPES["<" .. descr:sub(2)]
  end
  local dtype_name = nil
  if info ~= nil and DTYPES[info.dtype] ~= nil then
    dtype_name = DTYPES[info.dtype].name
  end
  return shape, fortran_text == "True", dtype_name, descr
end

function npy.format.read_array_header_1_0(source, max_header_size)
  return npy.format._read_header(source, 1, max_header_size)
end

function npy.format.read_array_header_2_0(source, max_header_size)
  return npy.format._read_header(source, 2, max_header_size)
end

function npy.format.header_data_from_array_1_0(t)
  if not torch.is_tensor(t) then
    error("numlua.lib.format.header_data_from_array_1_0 expects a tensor", 2)
  end
  local name = t:dtype()
  local descr = nil
  for _, info in pairs(DTYPES) do
    if info.name == name then descr = info.descr break end
  end
  if descr == nil then
    error("numlua.lib.format.header_data_from_array_1_0: unsupported dtype '" ..
      tostring(name) .. "'", 2)
  end
  local fortran = false
  if not t:is_contiguous() and t:dim() > 1 then
    local expected = 1
    local f_contiguous = true
    for dim = 1, t:dim() do
      if t:stride(dim) ~= expected then
        f_contiguous = false
        break
      end
      expected = expected * t:size(dim)
    end
    fortran = f_contiguous
  end
  return { shape = t:sizes(), fortran_order = fortran, descr = descr }
end

function npy.format.dtype_to_descr(value)
  local name = nil
  if torch.is_tensor(value) then
    name = value:dtype()
  elseif type(value) == "number" then
    local info = DTYPES[value]
    if info == nil then
      error("numlua.lib.format.dtype_to_descr: unknown dtype id " ..
        tostring(value), 2)
    end
    return info.descr
  elseif type(value) == "string" then
    for _, info in pairs(DTYPES) do
      if info.name == value then
        name = info.name
        break
      end
    end
    if name == nil then
      for _, info in pairs(LOAD_DTYPES) do
        if DTYPES[info.dtype] ~= nil and DTYPES[info.dtype].descr == value then
          return DTYPES[info.dtype].descr
        end
      end
    end
  else
    error("numlua.lib.format.dtype_to_descr expects a tensor, dtype name, " ..
      "dtype id, or descriptor", 2)
  end
  if name == nil then
    error("numlua.lib.format.dtype_to_descr: unsupported dtype '" ..
      tostring(value) .. "'", 2)
  end
  for _, info in pairs(DTYPES) do
    if info.name == name then return info.descr end
  end
  error("numlua.lib.format.dtype_to_descr: unsupported dtype '" ..
    tostring(name) .. "'", 2)
end

function npy.format.descr_to_dtype(descr)
  if type(descr) ~= "string" then
    error("numlua.lib.format.descr_to_dtype: descr must be a string", 2)
  end
  if descr:sub(1, 1) == ">" then
    error("numlua.lib.format.descr_to_dtype: big-endian descriptors are " ..
      "not supported", 2)
  end
  local info = LOAD_DTYPES[descr]
  if info == nil and descr:sub(1, 1) == "=" and
      host_is_little_endian() then
    info = LOAD_DTYPES["<" .. descr:sub(2)]
  end
  if info == nil or DTYPES[info.dtype] == nil then
    error("numlua.lib.format.descr_to_dtype: unsupported descr '" ..
      tostring(descr) .. "'", 2)
  end
  return DTYPES[info.dtype].name
end

local function format_write_header(target, data, version)
  local prefix = "numlua.lib.format.write_array_header_" .. version .. "_0"
  if type(data) ~= "table" then
    error(prefix .. ": data must be a table", 2)
  end
  local shape = data.shape
  if type(shape) ~= "table" then
    error(prefix .. ": data.shape must be a table", 2)
  end
  local shape_copy = {}
  for index = 1, #shape do
    local dim = shape[index]
    if type(dim) ~= "number" or dim ~= dim or dim % 1 ~= 0 or dim < 0 then
      error(prefix .. ": shape entries must be non-negative integers", 2)
    end
    shape_copy[index] = dim
  end
  local fortran = data.fortran_order
  if fortran ~= nil and type(fortran) ~= "boolean" then
    error(prefix .. ": fortran_order must be a boolean or nil", 2)
  end
  fortran = fortran == true
  local descr = data.descr
  if type(descr) ~= "string" then
    error(prefix .. ": data.descr must be a string", 2)
  end
  npy.format.descr_to_dtype(descr)
  local header = make_header(descr, shape_copy, version, fortran)
  if version == 1 and #header > 65535 then
    error(prefix .. ": header is too long for NPY v1.0", 2)
  end
  local length_bytes
  if version == 1 then
    length_bytes = string.char(#header % 256, math.floor(#header / 256) % 256)
  else
    length_bytes = write_u32(#header)
  end
  local kind = io.type(target)
  local handle, owns = nil, false
  if kind == "file" then
    handle = target
  elseif kind == "closed file" then
    error(prefix .. ": closed file handle", 2)
  elseif type(target) == "string" and target ~= "" then
    local open_error
    handle, open_error = io.open(target, "wb")
    if handle == nil then
      error(prefix .. ": cannot open '" .. target .. "': " ..
        tostring(open_error), 2)
    end
    owns = true
  else
    error(prefix .. ": expected a path or file handle", 2)
  end
  local payload = header
  if owns then
    payload = MAGIC .. string.char(version, 0) .. length_bytes .. header
  else
    payload = length_bytes .. header
  end
  local ok, write_error = handle:write(payload)
  local close_ok, close_error = true, nil
  if owns then close_ok, close_error = handle:close() end
  if ok == nil then
    error(prefix .. ": failed writing header: " .. tostring(write_error), 2)
  end
  if not close_ok then
    error(prefix .. ": failed closing header target: " ..
      tostring(close_error), 2)
  end
  return true
end

function npy.format.write_array_header_1_0(target, data)
  return format_write_header(target, data, 1)
end

function npy.format.write_array_header_2_0(target, data)
  return format_write_header(target, data, 2)
end

function npy.format.write_array(target, array, options)
  return npy.save(target, array, options)
end

function npy.format.open_memmap(filename, options)
  if io.type(filename) ~= nil then
    error("numlua.lib.format.open_memmap does not accept file handles", 2)
  end
  if type(filename) ~= "string" or filename == "" then
    error("numlua.lib.format.open_memmap expects a non-empty path", 2)
  end
  if options ~= nil and type(options) ~= "table" then
    error("numlua.lib.format.open_memmap: options must be a table or nil", 2)
  end
  options = options or {}
  for key in pairs(options) do
    if key ~= "mode" and key ~= "dtype" and key ~= "shape" and
        key ~= "fortran_order" and key ~= "version" and
        key ~= "max_header_size" then
      error("numlua.lib.format.open_memmap: unknown option '" ..
        tostring(key) .. "'", 2)
    end
  end
  local mode = options.mode or "r+"
  if mode ~= "r" and mode ~= "r+" and mode ~= "w+" and mode ~= "c" then
    error("numlua.lib.format.open_memmap: mode must be 'r', 'r+', 'w+', " ..
      "or 'c'", 2)
  end
  if options.fortran_order ~= nil and
      type(options.fortran_order) ~= "boolean" then
    error("numlua.lib.format.open_memmap: fortran_order must be boolean", 2)
  end
  if options.fortran_order then
    error("numlua.lib.format.open_memmap: fortran_order=True is not " ..
      "supported", 2)
  end
  if mode ~= "w+" then
    local load_options = nil
    if options.max_header_size ~= nil then
      load_options = { max_header_size = options.max_header_size }
    end
    return npy.load(filename, load_options)
  end
  local shape = options.shape
  if type(shape) ~= "table" then
    error("numlua.lib.format.open_memmap: shape is required in 'w+' mode",
      2)
  end
  local clean_shape = {}
  for index = 1, #shape do
    local dim = shape[index]
    if type(dim) ~= "number" or dim ~= dim or dim % 1 ~= 0 or dim < 0 then
      error("numlua.lib.format.open_memmap: shape entries must be " ..
        "non-negative integers", 2)
    end
    clean_shape[index] = dim
  end
  local dtype = options.dtype or "float64"
  if type(dtype) ~= "string" and type(dtype) ~= "number" then
    error("numlua.lib.format.open_memmap: dtype must be a supported dtype",
      2)
  end
  local dtype_name
  if type(dtype) == "string" then
    dtype_name = npy.format.descr_to_dtype(
      npy.format.dtype_to_descr(dtype))
  else
    local info = DTYPES[dtype]
    if info == nil then
      error("numlua.lib.format.open_memmap: unsupported dtype id " ..
        tostring(dtype), 2)
    end
    dtype_name = info.name
  end
  local tensor
  if #clean_shape == 0 then
    tensor = torch.zeros({ 1 }, { dtype = dtype_name }):reshape({})
  else
    tensor = torch.zeros(clean_shape, { dtype = dtype_name })
  end
  local save_options = {}
  if options.version ~= nil then save_options.version = options.version end
  npy.save(filename, tensor, save_options)
  return tensor
end

function npy.format.read_array(target, options)
  return npy.load(target, options)
end

function npy.format.isfileobj(value)
  if io.type(value) == "file" then return true end
  if type(value) == "table" and type(value.read) == "function" and
      type(value.write) == "function" then
    return true
  end
  return false
end

return npy
