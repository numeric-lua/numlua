--
-- numlua / text.lua
--
-- Minimal, dependency-free whitespace/CSV numeric text I/O.
--
--   loadtxt(path, options)  -> luatorch Tensor (1-D or 2-D)
--   savetxt(path, tensor, options) -> true
--
-- Options:
--   delimiter  field separator.  loadtxt defaults to runs of whitespace;
--              savetxt defaults to a single space.
--   comments   loadtxt comment marker(s), as a string or table of strings.
--              Defaults to "#"; false or "" disables comment stripping.
--              savetxt defaults to "# " for header/footer prefixes.
--   dtype      loadtxt result dtype (default "float32").
--   fmt        savetxt printf-style format string or function, or a table with
--              one format per column.
--   skiprows   loadtxt physical lines to skip before parsing (default 0).
--   max_rows   loadtxt data rows to read after skipping (default all).
--   usecols    loadtxt 1-based column number or table of column numbers.
--   unpack     loadtxt transpose a 2-D result.
--   ndmin      loadtxt minimum rank, 0/1/2 (default 0).
--   header     savetxt comment-prefixed text before the data.
--   footer     savetxt comment-prefixed text after the data.
--   newline    savetxt line terminator (default "\n").
--
-- Text files do not record shape or dtype.  A one-row or one-column file loads
-- as 1-D unless ndmin=2; files with two or more rows and columns load as 2-D.
-- bool is not a supported text dtype; use an integral dtype and 0/1 values.
--

local torch = require("torch")

local text = {}

local DEFAULT_LOAD_DTYPE = "float32"
local DEFAULT_COMMENT = "#"
local DEFAULT_SAVE_DELIMITER = " "
local DEFAULT_SAVE_NEWLINE = "\n"
local DEFAULT_SAVE_COMMENTS = "# "

local SUPPORTED_DTYPES = {
  float16 = true,
  float32 = true,
  float64 = true,
  int8 = true,
  int16 = true,
  int32 = true,
  int64 = true,
  uint8 = true,
  bool = true,
  complex64 = true,
  complex128 = true,
}

local FLOAT_FORMATS = {
  float16 = "%.5g",
  float32 = "%.9g",
  float64 = "%.17g",
}

local LOAD_OPTIONS = {
  delimiter = true,
  comments = true,
  dtype = true,
  skiprows = true,
  max_rows = true,
  usecols = true,
  converters = true,
  unpack = true,
  ndmin = true,
  quotechar = true,
  encoding = true,
  like = true,
}

local GENFROMTXT_OPTIONS = {
  delimiter = true,
  comments = true,
  dtype = true,
  skip_header = true,
  skip_footer = true,
  max_rows = true,
  usecols = true,
  converters = true,
  unpack = true,
  ndmin = true,
  missing_values = true,
  filling_values = true,
  quotechar = true,
  invalid_raise = true,
  names = true,
  skiprows = true,
  autostrip = true,
  encoding = true,
  deletechars = true,
  replace_space = true,
  usemask = true,
  loose = true,
  case_sensitive = true,
  defaultfmt = true,
  excludelist = true,
  like = true,
}

local SAVE_OPTIONS = {
  delimiter = true,
  fmt = true,
  header = true,
  footer = true,
  comments = true,
  newline = true,
  encoding = true,
}

local function check_options(options, name, allowed)
  if options ~= nil and type(options) ~= "table" then
    error(string.format("numlua.%s: options must be a table or nil", name), 3)
  end
  options = options or {}
  for key in pairs(options) do
    if not allowed[key] then
      error(string.format("numlua.%s: unknown option '%s'",
        name, tostring(key)), 3)
    end
  end
  return options
end

local function check_delimiter(delimiter, name)
  if delimiter ~= nil and (type(delimiter) ~= "string" or delimiter == "") then
    error(string.format(
      "numlua.%s: delimiter must be a non-empty string or nil", name), 3)
  end
  return delimiter
end

local function check_quotechar(quotechar, name)
  if quotechar == nil then
    return nil
  end
  if type(quotechar) ~= "string" or #quotechar ~= 1 then
    error(string.format(
      "numlua.%s: quotechar must be a single character or nil", name), 3)
  end
  return quotechar
end

local function check_nonnegative_integer(value, option, name)
  if value == nil then
    return nil
  end
  if type(value) ~= "number" or value % 1 ~= 0 or value < 0 then
    error(string.format(
      "numlua.%s: %s must be a non-negative integer or nil, got %s",
      name, option, tostring(value)), 3)
  end
  return value
end

-- Normalize usecols to a list of 1-based column numbers.  The upper bound is
-- checked once the first data row establishes the total column count.
local function parse_usecols(value, name)
  if value == nil then
    return nil
  end
  local columns
  if type(value) == "number" then
    columns = { value }
  elseif type(value) == "table" then
    if #value == 0 then
      error(string.format(
        "numlua.%s: usecols must be a column number or a non-empty table " ..
        "of column numbers", name), 3)
    end
    columns = value
  else
    error(string.format(
      "numlua.%s: usecols must be a column number or a table of column " ..
      "numbers, got %s", name, type(value)), 3)
  end
  local normalized = {}
  for i = 1, #columns do
    local column = columns[i]
    if type(column) ~= "number" or column % 1 ~= 0 then
      error(string.format(
        "numlua.%s: usecols entries must be integers, got %s",
        name, tostring(column)), 3)
    end
    if column == 0 then
      error(string.format(
        "numlua.%s: usecols columns are 1-based; column 0 is invalid " ..
        "(use 1 for the first column)", name), 3)
    end
    normalized[i] = column
  end
  return normalized
end

local function check_unpack(value, name)
  if value ~= nil and type(value) ~= "boolean" then
    error(string.format(
      "numlua.%s: unpack must be a boolean or nil, got %s",
      name, tostring(value)), 3)
  end
  return value == true
end

local DEFAULT_DELETECHARS = "~!@#$%^&*()-=+~\\|]}[{';: /?>,<"

local function pattern_escape(char)
  return (char:gsub("([%^%$%(%)%%%.%[%]%*%+%-%?])", "%%%1"))
end

local function sanitize_name(label, deletechars, replace_space)
  label = label:gsub(" ", replace_space)
  for index = 1, #deletechars do
    label = label:gsub(pattern_escape(deletechars:sub(index, index)), "")
  end
  return label
end

local function check_encoding(value, name)
  if value == nil then return end
  if type(value) ~= "string" or value == "" then
    error("numlua." .. name .. ": encoding must be a non-empty string or nil",
      3)
  end
end

local function check_string(value, option, name)
  if value ~= nil and type(value) ~= "string" then
    error(string.format(
      "numlua.%s: %s must be a string or nil, got %s",
      name, option, type(value)), 3)
  end
  return value
end

local function check_ndmin(value, name)
  if value == nil then
    return 0
  end
  if type(value) ~= "number" or value % 1 ~= 0 or
      (value ~= 0 and value ~= 1 and value ~= 2) then
    error(string.format(
      "numlua.%s: ndmin must be 0, 1, or 2, got %s",
      name, tostring(value)), 3)
  end
  return value
end

local function comment_markers(comments, name)
  if comments == nil then
    return { DEFAULT_COMMENT }
  end
  if comments == false or comments == "" then
    return {}
  end
  if type(comments) == "string" then
    return { comments }
  end
  if type(comments) == "table" then
    local markers = {}
    for i = 1, #comments do
      local marker = comments[i]
      if type(marker) ~= "string" or marker == "" then
        error(string.format(
          "numlua.%s: comments must contain non-empty strings", name), 3)
      end
      markers[#markers + 1] = marker
    end
    return markers
  end
  error(string.format(
    "numlua.%s: comments must be a string, a table of strings, false, " ..
    "or nil", name), 3)
end

local function check_load_dtype(dtype, name)
  if dtype == nil then
    return DEFAULT_LOAD_DTYPE
  end
  if type(dtype) ~= "string" and type(dtype) ~= "number" then
    error(string.format(
      "numlua.%s: dtype must be a luatorch dtype name or id", name), 3)
  end
  local ok, probe = pcall(torch.empty, { 0 }, { dtype = dtype })
  if not ok then
    error(string.format("numlua.%s: unsupported dtype %s", name,
      type(dtype) == "string" and ("'" .. dtype .. "'") or tostring(dtype)), 3)
  end
  local dtype_name = probe:dtype()
  if not SUPPORTED_DTYPES[dtype_name] then
    error(string.format(
      "numlua.%s: unsupported dtype '%s' (text I/O supports float16/" ..
      "float32/float64, int8/int16/int32/int64, uint8, and bool)",
      name, dtype_name), 3)
  end
  return dtype_name
end

local function check_save_dtype(tensor)
  local name = tensor:dtype()
  if not SUPPORTED_DTYPES[name] then
    error(string.format(
      "numlua.savetxt: unsupported dtype '%s' (text I/O supports " ..
      "float16/float32/float64, int8/int16/int32/int64, uint8, bool, and " ..
      "complex64/complex128)", name), 3)
  end
  return name
end

local function trim(value)
  return (value:gsub("^%s+", ""):gsub("%s+$", ""))
end

-- Read text from a path or an already-open Lua file handle.  Caller-owned
-- handles are read from their current position and are never closed.
local function read_input(source, name)
  local kind = io.type(source)
  if kind == "file" then
    local data, read_error = source:read("*a")
    if data == nil then
      error(string.format(
        "numlua.%s: failed reading file handle: %s",
        name, tostring(read_error)), 3)
    end
    return data
  end
  if kind == "closed file" then
    error(string.format(
      "numlua.%s: cannot read from a closed file handle", name), 3)
  end
  if type(source) ~= "string" or source == "" then
    error(string.format(
      "numlua.%s expects a non-empty file path or open file handle",
      name), 3)
  end
  local gzip = source:sub(-3) == ".gz"
  local handle, open_error = io.open(source, gzip and "rb" or "r")
  if handle == nil then
    error(string.format(
      "numlua.%s: cannot open '%s' for reading: %s",
      name, source, tostring(open_error)), 3)
  end
  local data, read_error = handle:read("*a")
  local close_ok, close_error = handle:close()
  if data == nil then
    error(string.format(
      "numlua.%s: failed reading '%s': %s",
      name, source, tostring(read_error)), 3)
  end
  if not close_ok then
    error(string.format(
      "numlua.%s: failed closing '%s': %s",
      name, source, tostring(close_error)), 3)
  end
  if gzip then
    local ok, npz = pcall(require, "numlua.npz")
    if not ok or npz == nil or npz.gzip_decompress == nil then
      error(string.format(
        "numlua.%s: gzip decompression requires a system zlib library",
        name), 3)
    end
    local decoded, decode_error = npz.gzip_decompress(data)
    if decoded == nil then
      error(string.format(
        "numlua.%s: failed decompressing '%s': %s", name, source,
        tostring(decode_error)), 3)
    end
    data = decoded
  end
  return data
end

local function strip_comments(line, markers, quotechar)
  if quotechar == nil then
    local first = nil
    for i = 1, #markers do
      local index = line:find(markers[i], 1, true)
      if index ~= nil and (first == nil or index < first) then
        first = index
      end
    end
    if first == nil then
      return line
    end
    return line:sub(1, first - 1)
  end

  local quoted = false
  local position = 1
  while position <= #line do
    local char = line:sub(position, position)
    if char == quotechar then
      if quoted and line:sub(position + 1, position + 1) == quotechar then
        position = position + 2
      else
        quoted = not quoted
        position = position + 1
      end
    elseif not quoted then
      for index = 1, #markers do
        local marker = markers[index]
        if line:sub(position, position + #marker - 1) == marker then
          return line:sub(1, position - 1)
        end
      end
      position = position + 1
    else
      position = position + 1
    end
  end
  return line
end

local function split_fields(line, delimiter, quotechar, name)
  local fields = {}
  if quotechar == nil then
    if delimiter == nil then
      for field in line:gmatch("%S+") do
        fields[#fields + 1] = field
      end
      return fields
    end
    local start = 1
    while true do
      local index = line:find(delimiter, start, true)
      if index == nil then
        fields[#fields + 1] = trim(line:sub(start))
        return fields
      end
      fields[#fields + 1] = trim(line:sub(start, index - 1))
      start = index + #delimiter
    end
  end

  local length = #line
  local position = 1
  local function is_space(at)
    return line:sub(at, at):match("%s") ~= nil
  end

  while true do
    while position <= length and is_space(position) do
      position = position + 1
    end
    if position > length then
      if delimiter ~= nil and #fields > 0 then
        fields[#fields + 1] = ""
      end
      break
    end

    if line:sub(position, position) == quotechar then
      position = position + 1
      local parts = {}
      local closed = false
      while position <= length do
        local char = line:sub(position, position)
        if char == quotechar then
          if line:sub(position + 1, position + 1) == quotechar then
            parts[#parts + 1] = quotechar
            position = position + 2
          else
            position = position + 1
            closed = true
            break
          end
        else
          parts[#parts + 1] = char
          position = position + 1
        end
      end
      if not closed then
        error(string.format(
          "numlua.%s: unterminated quoted field", name), 3)
      end
      fields[#fields + 1] = table.concat(parts)

      if delimiter == nil then
        if position <= length and not is_space(position) then
          error(string.format(
            "numlua.%s: unexpected characters after a closing quote", name), 3)
        end
        while position <= length and is_space(position) do
          position = position + 1
        end
        if position > length then break end
      else
        while position <= length and is_space(position) do
          position = position + 1
        end
        if position > length then break end
        if line:sub(position, position + #delimiter - 1) ~= delimiter then
          error(string.format(
            "numlua.%s: unexpected characters after a closing quote", name), 3)
        end
        position = position + #delimiter
        if position > length then
          fields[#fields + 1] = ""
          break
        end
      end
    elseif delimiter == nil then
      local start = position
      while position <= length and not is_space(position) do
        position = position + 1
      end
      fields[#fields + 1] = line:sub(start, position - 1)
      if position > length then break end
    else
      local index = line:find(delimiter, position, true)
      if index == nil then
        fields[#fields + 1] = trim(line:sub(position))
        break
      end
      fields[#fields + 1] = trim(line:sub(position, index - 1))
      position = index + #delimiter
      if position > length then
        fields[#fields + 1] = ""
        break
      end
    end
  end
  return fields
end

local function parse_number(field)
  local value = tonumber(field)
  if value ~= nil then
    return value
  end
  local lower = field:lower()
  if lower == "nan" or lower == "+nan" or lower == "-nan" then
    return 0 / 0
  end
  if lower == "inf" or lower == "+inf" or lower == "infinity"
    or lower == "+infinity" then
    return math.huge
  end
  if lower == "-inf" or lower == "-infinity" then
    return -math.huge
  end
  return nil
end

-- Boolean text accepts NumPy's True/False spelling and 0/1 (or any numeric
-- field via truth testing).
local function parse_bool(field)
  local lower = field:lower()
  if lower == "true" then return 1 end
  if lower == "false" then return 0 end
  local value = parse_number(field)
  if value == nil then return nil end
  return value ~= 0 and 1 or 0
end

local function is_complex_dtype(dtype)
  return dtype == "complex64" or dtype == "complex128"
end

local function complex_real_dtype(dtype)
  return dtype == "complex64" and "float32" or "float64"
end

local function complex_pair_value(value)
  if type(value) == "number" then return { value, 0 } end
  if type(value) == "table" then
    local real = rawget(value, "real")
    local imag = rawget(value, "imag")
    if type(real) ~= "number" then real = rawget(value, 1) end
    if type(imag) ~= "number" then imag = rawget(value, 2) end
    if type(real) == "number" and type(imag) == "number" then
      return { real, imag }
    end
  end
  return nil
end

local function parse_complex_number(field)
  if type(field) ~= "string" then return nil end
  local body = field:gsub("%s+", "")
  if body == "" then return nil end
  if body:sub(1, 1) == "(" and body:sub(-1) == ")" then
    body = body:sub(2, -2)
  end
  local lower = body:lower()
  if lower == "j" or lower == "+j" then return { 0, 1 } end
  if lower == "-j" then return { 0, -1 } end
  local last = body:sub(-1)
  if last ~= "j" and last ~= "J" then
    local real = parse_number(body)
    if real == nil then return nil end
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
    local imaginary = parse_number(core)
    if imaginary == nil then return nil end
    return { 0, imaginary }
  end
  local real_string = core:sub(1, split - 1)
  local imaginary_string = core:sub(split)
  local real = parse_number(real_string)
  local imaginary
  if imaginary_string == "+" then
    imaginary = 1
  elseif imaginary_string == "-" then
    imaginary = -1
  else
    imaginary = parse_number(imaginary_string)
  end
  if real == nil or imaginary == nil then return nil end
  return { real, imaginary }
end

local function parse_complex_value(value)
  if type(value) == "string" then return parse_complex_number(value) end
  return complex_pair_value(value)
end

local function empty_tensor(shape, dtype)
  if is_complex_dtype(dtype) then
    local real_dtype = complex_real_dtype(dtype)
    return torch.complex(
      torch.empty(shape, { dtype = real_dtype }),
      torch.empty(shape, { dtype = real_dtype }))
  end
  return torch.empty(shape, { dtype = dtype })
end

local function tensor_from_values(values, dtype)
  if not is_complex_dtype(dtype) then
    return torch.tensor(values, { dtype = dtype })
  end
  local real_dtype = complex_real_dtype(dtype)
  if #values == 0 then
    return empty_tensor({ 0 }, dtype)
  end
  local first = values[1]
  local is_2d = type(first) == "table" and
    type(rawget(first, 1)) == "table" and
    type(rawget(rawget(first, 1), 1)) == "number"
  if is_2d then
    local real_rows, imag_rows = {}, {}
    for row_index = 1, #values do
      local row = values[row_index]
      local real_row, imag_row = {}, {}
      for column_index = 1, #row do
        local pair = complex_pair_value(row[column_index])
        if pair == nil then
          error("numlua: complex value is not a number pair", 3)
        end
        real_row[column_index] = pair[1]
        imag_row[column_index] = pair[2]
      end
      real_rows[row_index], imag_rows[row_index] = real_row, imag_row
    end
    return torch.complex(
      torch.tensor(real_rows, { dtype = real_dtype }),
      torch.tensor(imag_rows, { dtype = real_dtype }))
  end
  local real_values, imag_values = {}, {}
  for index = 1, #values do
    local pair = complex_pair_value(values[index])
    if pair == nil then
      error("numlua: complex value is not a number pair", 3)
    end
    real_values[index], imag_values[index] = pair[1], pair[2]
  end
  return torch.complex(
    torch.tensor(real_values, { dtype = real_dtype }),
    torch.tensor(imag_values, { dtype = real_dtype }))
end

-- luatorch's bool constructor treats every numeric table entry as truthy, so
-- convert parsed 0/1 values to Lua booleans before building a bool tensor.
local function bool_rows(rows)
  for i = 1, #rows do
    local row = rows[i]
    for j = 1, #row do
      row[j] = row[j] ~= 0
    end
  end
end

-- Normalize the converters option.  A single function applies to every input
-- column; a table maps 1-based physical column numbers to functions.  Unlike
-- NumPy's 0-based dictionary keys, numlua keeps the facade's 1-based column
-- convention.  Bounds are checked once the first data row establishes the
-- file width.
local function parse_converters(value, name)
  if value == nil then
    return nil
  end
  if type(value) == "function" then
    return { all = value }
  end
  if type(value) ~= "table" then
    error(string.format(
      "numlua.%s: converters must be a function, a table, or nil", name), 3)
  end
  local mapping = {}
  for column, converter in pairs(value) do
    if type(column) ~= "number" or column % 1 ~= 0 then
      error(string.format(
        "numlua.%s: converter columns must be integers, got %s",
        name, tostring(column)), 3)
    end
    if column == 0 then
      error(string.format(
        "numlua.%s: converter columns are 1-based; column 0 is invalid " ..
        "(use 1 for the first column)", name), 3)
    end
    if column < 0 then
      error(string.format(
        "numlua.%s: converter columns must be positive 1-based column " ..
        "numbers, got %s", name, tostring(column)), 3)
    end
    if type(converter) ~= "function" then
      error(string.format(
        "numlua.%s: converter for column %d must be a function, got %s",
        name, column, type(converter)), 3)
    end
    mapping[column] = converter
  end
  return { map = mapping }
end

-- Read a whitespace- or delimiter-separated text file and return a 1-D/2-D
-- luatorch tensor.  Each non-comment line must have the same number of fields.
function text.loadtxt(path, options)
  local target_kind = io.type(path)
  if target_kind == "closed file" then
    error("numlua.loadtxt: cannot read from a closed file handle", 2)
  end
  if target_kind ~= "file" and (type(path) ~= "string" or path == "") then
    error("numlua.loadtxt expects a non-empty file path or open file " ..
      "handle", 2)
  end
  options = check_options(options, "loadtxt", LOAD_OPTIONS)
  check_encoding(options.encoding, "loadtxt")
  if options.like ~= nil and type(options.like) ~= "table" then
    error("numlua.loadtxt: like must be a table or nil", 2)
  end
  local delimiter = check_delimiter(options.delimiter, "loadtxt")
  local quotechar = check_quotechar(options.quotechar, "loadtxt")
  local markers = comment_markers(options.comments, "loadtxt")
  local dtype = check_load_dtype(options.dtype, "loadtxt")
  local skiprows = check_nonnegative_integer(
    options.skiprows, "skiprows", "loadtxt")
  local max_rows = check_nonnegative_integer(
    options.max_rows, "max_rows", "loadtxt")
  local usecols = parse_usecols(options.usecols, "loadtxt")
  local converters = parse_converters(options.converters, "loadtxt")
  local unpack = check_unpack(options.unpack, "loadtxt")
  local ndmin = check_ndmin(options.ndmin, "loadtxt")

  local data = read_input(path, "loadtxt")
  local rows = {}
  local columns = nil
  local selected = nil

  -- Resolve usecols against the first row's total width.  Negative entries
  -- count from the end, and duplicates are preserved in the requested order.
  local function resolve_usecols()
    if usecols == nil then
      return
    end
    selected = {}
    for i = 1, #usecols do
      local requested = usecols[i]
      -- 1-based negative columns count from the end: -1 is the last column.
      local column = requested < 0 and requested + columns + 1 or requested
      if column < 1 or column > columns then
        error(string.format(
          "numlua.loadtxt: usecols index %d is out of range for %d " ..
          "column(s)", requested, columns), 3)
      end
      selected[i] = column
    end
  end

  -- Converter keys refer to physical input columns, not output positions, so
  -- they are validated against the full file width even when usecols is set.
  local function validate_converters()
    if converters == nil or converters.map == nil then
      return
    end
    for column in pairs(converters.map) do
      if column > columns then
        error(string.format(
          "numlua.loadtxt: converter column %d is out of range for %d " ..
          "column(s)", column, columns), 3)
      end
    end
  end

  -- Apply a per-column converter before the built-in numeric parser.  The
  -- callback receives the raw field string and must return one number; this
  -- lets callers handle sentinels such as "NA" without adding a text parser.
  local function parse_field(field, line_number, column)
    local converter = converters ~= nil and
      (converters.all or (converters.map and converters.map[column])) or nil
    if converter == nil then
      if dtype == "bool" then return parse_bool(field) end
      if is_complex_dtype(dtype) then return parse_complex_number(field) end
      return parse_number(field)
    end
    local ok, value = pcall(converter, field)
    if not ok then
      error(string.format(
        "numlua.loadtxt: line %d: converter for column %d failed: %s",
        line_number, column, tostring(value)), 3)
    end
    if is_complex_dtype(dtype) then
      local parsed = parse_complex_value(value)
      if parsed == nil then
        error(string.format(
          "numlua.loadtxt: line %d: converter for column %d must return " ..
          "a number or complex pair, got %s", line_number, column,
          type(value)), 3)
      end
      return parsed
    end
    if type(value) ~= "number" then
      error(string.format(
        "numlua.loadtxt: line %d: converter for column %d must return a " ..
        "number, got %s", line_number, column, type(value)), 3)
    end
    return value
  end

  -- max_rows=0 reads no data rows at all, but still validates/open-reads the
  -- path and options first, like NumPy.
  if data ~= "" and max_rows ~= 0 then
    -- Split on CRLF and lone CR as well as LF, matching Python's splitlines
    -- and NumPy's text reader.  Numeric fields never contain a carriage
    -- return, so normalizing before splitting cannot merge or split values.
    data = data:gsub("\r\n", "\n"):gsub("\r", "\n")
    if data:sub(-1) ~= "\n" then
      data = data .. "\n"
    end
    local line_number = 0
    for raw in data:gmatch("([^\n]*)\n") do
      line_number = line_number + 1
      -- skiprows counts physical lines, including comments and blank lines,
      -- exactly like NumPy's skiprows.  max_rows below counts data rows only.
      if line_number > (skiprows or 0) then
        local line = strip_comments(raw, markers, quotechar)
        if trim(line) ~= "" then
          local fields = split_fields(line, delimiter, quotechar, "loadtxt")
          if columns == nil then
            columns = #fields
            resolve_usecols()
            validate_converters()
          elseif #fields ~= columns then
            error(string.format(
              "numlua.loadtxt: line %d has %d column(s), expected %d",
              line_number, #fields, columns), 2)
          end
          local row = {}
          if selected ~= nil then
            for output_column = 1, #selected do
              local source_column = selected[output_column]
              local value = parse_field(
                fields[source_column], line_number, source_column)
              if value == nil then
                error(string.format(
                  "numlua.loadtxt: line %d: invalid number '%s' in " ..
                  "column %d", line_number, fields[source_column],
                  source_column), 2)
              end
              row[output_column] = value
            end
          else
            for column = 1, #fields do
              local value = parse_field(fields[column], line_number, column)
              if value == nil then
                error(string.format(
                  "numlua.loadtxt: line %d: invalid number '%s' in " ..
                  "column %d", line_number, fields[column], column), 2)
              end
              row[column] = value
            end
          end
          rows[#rows + 1] = row
          if max_rows ~= nil and #rows >= max_rows then
            break
          end
        end
      end
    end
  end

  if #rows == 0 then
    if names ~= nil then
      error("numlua.genfromtxt: names requires at least one data row", 2)
    end
    local empty = ndmin == 2 and empty_tensor({ 0, 1 }, dtype)
      or empty_tensor({ 0 }, dtype)
    if unpack and empty:dim() == 2 then
      empty = empty:transpose(1, 2)
    end
    return empty
  end
  if dtype == "bool" then bool_rows(rows) end
  local output_columns = selected ~= nil and #selected or columns
  -- ndmin=2 keeps the physical row/column shape, so a one-row file stays
  -- (1, N) and a one-column file stays (N, 1).  The default (ndmin=0) and
  -- ndmin=1 keep NumPy's squeeze behavior for a single row or column.
  local result
  if ndmin < 2 and (output_columns == 1 or #rows == 1) then
    local values = {}
    for i = 1, #rows do
      for j = 1, output_columns do
        values[#values + 1] = rows[i][j]
      end
    end
    result = tensor_from_values(values, dtype)
  else
    result = tensor_from_values(rows, dtype)
  end
  if unpack and result:dim() == 2 then
    result = result:transpose(1, 2)
  end
  return result
end

-- A numeric table with contiguous 1-based integer keys is an array; anything
-- else is a column map.  This distinguishes a global missing-value list from
-- a per-column table such as { [2] = "NA" }.
local function is_array_table(value)
  local count = 0
  for key in pairs(value) do
    if type(key) ~= "number" or key % 1 ~= 0 or key < 1 then
      return false
    end
    count = count + 1
  end
  return count == 0 or #value == count
end

local function marker_list(value, name, label)
  local markers = {}
  local function add(entry)
    if type(entry) == "number" then entry = tostring(entry) end
    if type(entry) ~= "string" then
      error(string.format(
        "numlua.%s: %s must contain strings or numbers, got %s",
        name, label, type(entry)), 3)
    end
    if entry ~= "" then markers[#markers + 1] = entry end
  end
  if type(value) == "string" then
    for entry in value:gmatch("[^,]+") do add(trim(entry)) end
  elseif type(value) == "number" then
    add(value)
  elseif type(value) == "table" then
    for index = 1, #value do add(value[index]) end
  else
    error(string.format(
      "numlua.%s: %s must be a string, number, or table, got %s",
      name, label, type(value)), 3)
  end
  return markers
end

local function default_fill(dtype)
  if dtype:match("float") then return 0 / 0 end
  if is_complex_dtype(dtype) then return { 0 / 0, 0 } end
  return 0
end

local function normalize_missing_values(value, columns, name)
  local per_column = {}
  for column = 1, columns do per_column[column] = {} end
  if value == nil then
    return per_column
  end
  if type(value) == "string" or type(value) == "number" then
    local markers = marker_list(value, name, "missing_values")
    for column = 1, columns do per_column[column] = markers end
    return per_column
  end
  if type(value) ~= "table" then
    error(string.format(
      "numlua.%s: missing_values must be a string, number, table, or nil",
      name), 3)
  end
  if is_array_table(value) then
    local markers = marker_list(value, name, "missing_values")
    for column = 1, columns do per_column[column] = markers end
    return per_column
  end
  for column, entry in pairs(value) do
    if type(column) ~= "number" or column % 1 ~= 0 or column < 1 then
      error(string.format(
        "numlua.%s: missing_values column keys must be positive integers, " ..
        "got %s", name, tostring(column)), 3)
    end
    if column > columns then
      error(string.format(
        "numlua.%s: missing_values column %d is out of range for %d " ..
        "column(s)", name, column, columns), 3)
    end
    per_column[column] = marker_list(entry, name,
      "missing_values for column " .. column)
  end
  return per_column
end

local function normalize_filling_values(value, columns, dtype, name)
  local per_column = {}
  for column = 1, columns do per_column[column] = default_fill(dtype) end
  local function assign(column, entry)
    if is_complex_dtype(dtype) then
      local pair = parse_complex_value(entry)
      if pair == nil then
        error(string.format(
          "numlua.%s: filling_values must be numbers or complex strings, " ..
          "got %s for column %d", name, type(entry), column), 3)
      end
      per_column[column] = pair
      return
    end
    if type(entry) ~= "number" then
      error(string.format(
        "numlua.%s: filling_values must be numbers, got %s for column %d",
        name, type(entry), column), 3)
    end
    if not dtype:match("float") and (entry ~= entry or
        entry == math.huge or entry == -math.huge) then
      error(string.format(
        "numlua.%s: filling_values for integer dtype '%s' must be finite",
        name, dtype), 3)
    end
    per_column[column] = entry
  end
  if value == nil then
    return per_column
  end
  if type(value) == "number" or
      (type(value) == "string" and is_complex_dtype(dtype)) then
    for column = 1, columns do assign(column, value) end
    return per_column
  end
  if type(value) ~= "table" then
    error(string.format(
      "numlua.%s: filling_values must be a number, table, or nil", name), 3)
  end
  if is_array_table(value) then
    for column = 1, math.min(columns, #value) do
      assign(column, value[column])
    end
    return per_column
  end
  for column, entry in pairs(value) do
    if type(column) ~= "number" or column % 1 ~= 0 or column < 1 then
      error(string.format(
        "numlua.%s: filling_values column keys must be positive integers, " ..
        "got %s", name, tostring(column)), 3)
    end
    if column > columns then
      error(string.format(
        "numlua.%s: filling_values column %d is out of range for %d " ..
        "column(s)", name, column, columns), 3)
    end
    assign(column, entry)
  end
  return per_column
end

-- genfromtxt(path_or_file[, options]) is loadtxt with missing-value handling.
-- It deliberately keeps the numeric-only scope of the rest of text.lua: no
-- structured dtypes, names, or string columns.
function text.genfromtxt(path, options)
  local target_kind = io.type(path)
  if target_kind == "closed file" then
    error("numlua.genfromtxt: cannot read from a closed file handle", 2)
  end
  if target_kind ~= "file" and (type(path) ~= "string" or path == "") then
    error("numlua.genfromtxt expects a non-empty file path or open file " ..
      "handle", 2)
  end
  options = check_options(options, "genfromtxt", GENFROMTXT_OPTIONS)
  check_encoding(options.encoding, "genfromtxt")
  if options.like ~= nil and type(options.like) ~= "table" then
    error("numlua.genfromtxt: like must be a table or nil", 2)
  end
  local delimiter = check_delimiter(options.delimiter, "genfromtxt")
  local quotechar = check_quotechar(options.quotechar, "genfromtxt")
  local markers = comment_markers(options.comments, "genfromtxt")
  local dtype = check_load_dtype(options.dtype, "genfromtxt")
  if options.skiprows ~= nil and options.skip_header ~= nil then
    error("numlua.genfromtxt: skiprows and skip_header cannot be combined", 2)
  end
  local skip_header = check_nonnegative_integer(
    options.skiprows ~= nil and options.skiprows or options.skip_header,
    options.skiprows ~= nil and "skiprows" or "skip_header", "genfromtxt") or 0
  local skip_footer = check_nonnegative_integer(
    options.skip_footer, "skip_footer", "genfromtxt") or 0
  local max_rows = check_nonnegative_integer(
    options.max_rows, "max_rows", "genfromtxt")
  if max_rows ~= nil and options.skip_footer ~= nil then
    error("numlua.genfromtxt: max_rows and skip_footer cannot be combined", 2)
  end
  local usecols = parse_usecols(options.usecols, "genfromtxt")
  local converters = parse_converters(options.converters, "genfromtxt")
  local unpack = check_unpack(options.unpack, "genfromtxt")
  local ndmin = check_ndmin(options.ndmin, "genfromtxt")
  local autostrip = options.autostrip
  if autostrip ~= nil and type(autostrip) ~= "boolean" then
    error("numlua.genfromtxt: autostrip must be a boolean or nil", 2)
  end
  autostrip = autostrip == true
  local deletechars = options.deletechars
  if deletechars == nil then deletechars = DEFAULT_DELETECHARS end
  if type(deletechars) ~= "string" then
    error("numlua.genfromtxt: deletechars must be a string or nil", 2)
  end
  local replace_space = options.replace_space
  if replace_space == nil then replace_space = "_" end
  if type(replace_space) ~= "string" then
    error("numlua.genfromtxt: replace_space must be a string or nil", 2)
  end
  local invalid_raise = options.invalid_raise
  if invalid_raise ~= nil and type(invalid_raise) ~= "boolean" then
    error("numlua.genfromtxt: invalid_raise must be a boolean or nil", 2)
  end
  if invalid_raise == nil then invalid_raise = true end
  local usemask = options.usemask
  if usemask ~= nil and type(usemask) ~= "boolean" then
    error("numlua.genfromtxt: usemask must be a boolean or nil", 2)
  end
  if usemask == true then
    error("numlua.genfromtxt: masked-array output is not supported", 2)
  end
  local loose = options.loose
  if loose ~= nil and type(loose) ~= "boolean" then
    error("numlua.genfromtxt: loose must be a boolean or nil", 2)
  end
  loose = loose == true
  local case_sensitive = options.case_sensitive
  if case_sensitive ~= nil and type(case_sensitive) ~= "boolean" then
    error("numlua.genfromtxt: case_sensitive must be a boolean or nil", 2)
  end
  if case_sensitive == nil then case_sensitive = true end
  local defaultfmt = options.defaultfmt
  if defaultfmt ~= nil and type(defaultfmt) ~= "string" then
    error("numlua.genfromtxt: defaultfmt must be a string or nil", 2)
  end
  local excludelist = options.excludelist
  local excluded = {}
  if excludelist ~= nil then
    if type(excludelist) ~= "table" then
      error("numlua.genfromtxt: excludelist must be a table or nil", 2)
    end
    for index = 1, #excludelist do
      local entry = excludelist[index]
      if type(entry) ~= "string" then
        error("numlua.genfromtxt: excludelist entries must be strings", 2)
      end
      excluded[entry] = true
    end
  end

  local names = options.names
  if names ~= nil and names ~= false and type(names) ~= "boolean" and
      type(names) ~= "table" then
    error("numlua.genfromtxt: names must be a boolean, table, or nil", 2)
  end
  if names == false then names = nil end

  local data = read_input(path, "genfromtxt")
  data = data:gsub("\r\n", "\n"):gsub("\r", "\n")
  if data ~= "" and data:sub(-1) ~= "\n" then
    data = data .. "\n"
  end
  local lines = {}
  for line in data:gmatch("([^\n]*)\n") do
    lines[#lines + 1] = line
  end

  local rows = {}
  local columns = nil
  local selected = nil
  local missing_by_column = nil
  local filling_by_column = nil

  local function resolve_columns()
    selected = nil
    if usecols ~= nil then
      selected = {}
      for index = 1, #usecols do
        local requested = usecols[index]
        local column = requested < 0 and requested + columns + 1 or requested
        if column < 1 or column > columns then
          error(string.format(
            "numlua.genfromtxt: usecols index %d is out of range for %d " ..
            "column(s)", requested, columns), 3)
        end
        selected[index] = column
      end
    end
    missing_by_column = normalize_missing_values(
      options.missing_values, columns, "genfromtxt")
    filling_by_column = normalize_filling_values(
      options.filling_values, columns, dtype, "genfromtxt")
    if converters ~= nil and converters.map ~= nil then
      for column in pairs(converters.map) do
        if column > columns then
          error(string.format(
            "numlua.genfromtxt: converter column %d is out of range for " ..
            "%d column(s)", column, columns), 3)
        end
      end
    end
  end

  local function is_missing(field, column)
    local list = missing_by_column[column]
    for index = 1, #list do
      if field == list[index] then return true end
    end
    return false
  end

  local function parse_field(field, line_number, column)
    local converter = converters ~= nil and
      (converters.all or (converters.map and converters.map[column])) or nil
    if converter ~= nil then
      local ok, value = pcall(converter, field)
      if not ok then
        error(string.format(
          "numlua.genfromtxt: line %d: converter for column %d failed: %s",
          line_number, column, tostring(value)), 3)
      end
      if is_complex_dtype(dtype) then
        local parsed = parse_complex_value(value)
        if parsed == nil then
          error(string.format(
            "numlua.genfromtxt: line %d: converter for column %d must " ..
            "return a number or complex pair, got %s", line_number, column,
            type(value)), 3)
        end
        return parsed
      end
      if type(value) ~= "number" then
        error(string.format(
          "numlua.genfromtxt: line %d: converter for column %d must return " ..
          "a number, got %s", line_number, column, type(value)), 3)
      end
      return value
    end
    if is_missing(field, column) then
      return filling_by_column[column]
    end
    local value
    if dtype == "bool" then
      value = parse_bool(field)
    elseif is_complex_dtype(dtype) then
      value = parse_complex_number(field)
    else
      value = parse_number(field)
    end
    if value == nil then
      if loose then return filling_by_column[column] end
      error(string.format(
        "numlua.genfromtxt: line %d: invalid number '%s' in column %d",
        line_number, field, column), 2)
    end
    return value
  end

  local first_line = skip_header + 1
  local header_names
  if names == true then
    local scan = first_line
    while scan <= #lines do
      local candidate = strip_comments(lines[scan], markers, quotechar)
      if trim(candidate) ~= "" then
        header_names = split_fields(candidate, delimiter, quotechar,
          "genfromtxt")
        for index = 1, #header_names do
          header_names[index] = trim(header_names[index])
        end
        break
      end
      scan = scan + 1
    end
    if header_names == nil then
      error("numlua.genfromtxt: names=true requires a header row", 2)
    end
    first_line = scan + 1
  end
  local last_line = #lines - skip_footer
  for line_number = first_line, last_line do
    if max_rows == 0 then break end
    local line = strip_comments(lines[line_number], markers, quotechar)
    if trim(line) ~= "" then
      local fields = split_fields(line, delimiter, quotechar, "genfromtxt")
      if autostrip then
        for index = 1, #fields do fields[index] = trim(fields[index]) end
      end
      local skip_line = false
      if columns == nil then
        columns = #fields
        resolve_columns()
      elseif #fields ~= columns then
        local message = string.format(
          "numlua.genfromtxt: line %d has %d column(s), expected %d",
          line_number, #fields, columns)
        if invalid_raise then error(message, 2) end
        skip_line = true
      end
      if not skip_line then
        local ok, row = pcall(function()
          local values = {}
          if selected ~= nil then
            for output_column = 1, #selected do
              local source_column = selected[output_column]
              values[output_column] = parse_field(
                fields[source_column], line_number, source_column)
            end
          else
            for column = 1, #fields do
              values[column] = parse_field(fields[column], line_number, column)
            end
          end
          return values
        end)
        if not ok then
          if invalid_raise then error(row, 0) end
          skip_line = true
        end
        if not skip_line then
          rows[#rows + 1] = row
          if max_rows ~= nil and #rows >= max_rows then break end
        end
      end
    end
  end

  if #rows == 0 then
    local empty = ndmin == 2 and empty_tensor({ 0, 1 }, dtype)
      or empty_tensor({ 0 }, dtype)
    if unpack and empty:dim() == 2 then
      empty = empty:transpose(1, 2)
    end
    return empty
  end
  if dtype == "bool" then bool_rows(rows) end
  local output_columns = selected ~= nil and #selected or columns
  if names ~= nil then
    if unpack then
      error("numlua.genfromtxt: names and unpack cannot be combined", 2)
    end
    if ndmin == 2 then
      error("numlua.genfromtxt: names and ndmin=2 cannot be combined", 2)
    end
    local labels
    if names == true then
      labels = header_names
    else
      if #names ~= output_columns then
        error(string.format(
          "numlua.genfromtxt: names has %d entries but %d columns were read",
          #names, output_columns), 2)
      end
      labels = names
    end
    if #labels ~= output_columns then
      error(string.format(
        "numlua.genfromtxt: header has %d names but %d columns were read",
        #labels, output_columns), 2)
    end
    local named, seen = {}, {}
    for column = 1, output_columns do
      local label = sanitize_name(labels[column], deletechars, replace_space)
      if type(label) ~= "string" or label == "" then
        error("numlua.genfromtxt: names entries must be non-empty strings", 2)
      end
      if not case_sensitive then label = label:upper() end
      while excluded[label] do label = label .. "_" end
      if seen[label] then
        error("numlua.genfromtxt: duplicate column name '" .. label .. "'", 2)
      end
      seen[label] = true
      local values = {}
      for row = 1, #rows do values[row] = rows[row][column] end
      named[label] = tensor_from_values(values, dtype)
    end
    return named
  end
  local result
  if ndmin < 2 and (output_columns == 1 or #rows == 1) then
    local values = {}
    for i = 1, #rows do
      for j = 1, output_columns do
        values[#values + 1] = rows[i][j]
      end
    end
    result = tensor_from_values(values, dtype)
  else
    result = tensor_from_values(rows, dtype)
  end
  if unpack and result:dim() == 2 then
    result = result:transpose(1, 2)
  end
  return result
end

local function format_value(value, dtype, fmt)
  if is_complex_dtype(dtype) then
    local pair = complex_pair_value(value)
    if pair == nil then
      error("numlua.savetxt: complex value is not a number pair", 3)
    end
    local real_dtype = complex_real_dtype(dtype)
    local function component_text(component, component_fmt)
      if component_fmt ~= nil then
        if type(component_fmt) == "function" then
          local ok, out = pcall(component_fmt, component)
          if not ok then
            error("numlua.savetxt: fmt function failed: " .. tostring(out), 3)
          end
          return tostring(out)
        end
        local ok, out = pcall(string.format, component_fmt, component)
        if not ok then
          error(string.format(
            "numlua.savetxt: invalid fmt '%s' for value %s: %s",
            component_fmt, tostring(component), tostring(out)), 3)
        end
        return out
      end
      if component ~= component then return "nan" end
      if component == math.huge then return "inf" end
      if component == -math.huge then return "-inf" end
      return string.format(FLOAT_FORMATS[real_dtype], component)
    end
    local real_text, imag_text
    if type(fmt) == "string" then
      local placeholders = 0
      for _ in fmt:gmatch("%%") do placeholders = placeholders + 1 end
      if placeholders >= 2 then
        local ok, out = pcall(string.format, fmt, pair[1], pair[2])
        if not ok then
          error(string.format(
            "numlua.savetxt: invalid fmt '%s' for complex value: %s",
            fmt, tostring(out)), 3)
        end
        return out
      end
      real_text = component_text(pair[1], fmt)
      imag_text = component_text(pair[2], fmt)
    else
      real_text = component_text(pair[1], nil)
      imag_text = component_text(pair[2], nil)
    end
    local result = "(" .. real_text .. "+" .. imag_text .. "j)"
    return result:gsub("%+%-", "-")
  end
  if dtype == "bool" then
    local numeric = value and 1 or 0
    if fmt == nil then
      return value and "True" or "False"
    end
    value = numeric
  end
  if fmt ~= nil then
    local result
    if type(fmt) == "function" then
      local ok, out = pcall(fmt, value)
      if not ok then
        error("numlua.savetxt: fmt function failed: " .. tostring(out), 3)
      end
      result = out
    else
      local ok, out = pcall(string.format, fmt, value)
      if not ok then
        error(string.format(
          "numlua.savetxt: invalid fmt '%s' for value %s: %s",
          fmt, tostring(value), tostring(out)), 3)
      end
      result = out
    end
    if type(result) ~= "string" then
      error("numlua.savetxt: fmt must produce a string, got " ..
        type(result), 3)
    end
    return result
  end

  if FLOAT_FORMATS[dtype] then
    if value ~= value then
      return "nan"
    end
    if value == math.huge then
      return "inf"
    end
    if value == -math.huge then
      return "-inf"
    end
    return string.format(FLOAT_FORMATS[dtype], value)
  end
  return string.format("%d", math.floor(value))
end

-- Validate the fmt option against the number of output columns.  A table
-- supplies one format string or function per column; a string/function
-- applies to every column.
local function check_fmt(fmt, columns)
  if fmt == nil then
    return nil
  end
  if type(fmt) == "string" or type(fmt) == "function" then
    return fmt
  end
  if type(fmt) ~= "table" then
    error("numlua.savetxt: fmt must be a format string, function, table, " ..
      "or nil", 2)
  end
  if #fmt ~= columns then
    error(string.format(
      "numlua.savetxt: fmt table has %d entries, expected %d",
      #fmt, columns), 2)
  end
  for i = 1, #fmt do
    local entry = fmt[i]
    if type(entry) ~= "string" and type(entry) ~= "function" then
      error(string.format(
        "numlua.savetxt: fmt table entry %d must be a format string or " ..
        "function, got %s", i, type(entry)), 2)
    end
  end
  return fmt
end

local function write_row(handle, parts, delimiter, newline)
  local ok, write_error = handle:write(
    table.concat(parts, delimiter), newline)
  if ok == nil then
    return nil, write_error
  end
  return true
end

-- Write a header or footer, prefixing every line with the comment marker and
-- terminating it with the configured newline, following np.savetxt.
local function write_annotation(handle, text, comments, newline)
  if text == nil or text == "" then
    return true
  end
  local marked = comments .. text:gsub("\n", function()
    return "\n" .. comments
  end)
  local ok, write_error = handle:write(marked, newline)
  if ok == nil then
    return nil, write_error
  end
  return true
end

-- Write a 1-D/2-D tensor as numeric text.  Floating-point defaults use enough
-- digits to round-trip at the tensor's dtype; integral dtypes use base 10.
text.ndfromtxt = text.genfromtxt
text.recfromtxt = text.genfromtxt

function text.recfromcsv(source, options)
  if options ~= nil and type(options) ~= "table" then
    error("numlua.recfromcsv: options must be a table or nil", 2)
  end
  local merged = {}
  for key, value in pairs(options or {}) do merged[key] = value end
  if merged.delimiter == nil then merged.delimiter = "," end
  if merged.names == nil then merged.names = true end
  return text.genfromtxt(source, merged)
end

function text.savetxt(path, tensor, options)
  local target_kind = io.type(path)
  if target_kind == "closed file" then
    error("numlua.savetxt: cannot write to a closed file handle", 2)
  end
  if target_kind ~= "file" and (type(path) ~= "string" or path == "") then
    error("numlua.savetxt expects a non-empty file path or open file " ..
      "handle", 2)
  end
  local gzip_path = target_kind ~= "file" and type(path) == "string" and
    path:sub(-3) == ".gz"
  local gzip_module
  if gzip_path then
    local ok, module = pcall(require, "numlua.npz")
    if not ok or module == nil or module.gzip_compress == nil or
        not module.zlib_available() then
      error("numlua.savetxt: gzip compression requires a system zlib " ..
        "library (NUMLUA_DISABLE_ZLIB disables loading)", 2)
    end
    gzip_module = module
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
          error("numlua.savetxt: input is not numeric", 2)
        end
        tensor = converted
      end
    else
      error("numlua.savetxt expects a tensor, got " .. type(tensor), 2)
    end
  end
  options = check_options(options, "savetxt", SAVE_OPTIONS)
  check_encoding(options.encoding, "savetxt")
  local delimiter = check_delimiter(options.delimiter, "savetxt")
    or DEFAULT_SAVE_DELIMITER
  local header = check_string(options.header, "header", "savetxt") or ""
  local footer = check_string(options.footer, "footer", "savetxt") or ""
  local comments = check_string(
    options.comments, "comments", "savetxt") or DEFAULT_SAVE_COMMENTS
  local newline = check_string(
    options.newline, "newline", "savetxt") or DEFAULT_SAVE_NEWLINE

  local dim = tensor:dim()
  if dim ~= 1 and dim ~= 2 then
    error(string.format(
      "numlua.savetxt supports 1-D and 2-D arrays, got %d-D", dim), 2)
  end
  local dtype = check_save_dtype(tensor)
  local sizes = tensor:sizes()
  local columns = dim == 1 and 1 or sizes[2]
  local fmt = check_fmt(options.fmt, columns)
  local complex_row_fmt
  if is_complex_dtype(dtype) and type(fmt) == "string" then
    local placeholders = 0
    for _ in fmt:gmatch("%%") do placeholders = placeholders + 1 end
    local entries = dim == 1 and sizes[1] or sizes[2]
    if entries > 0 and placeholders == 2 * entries then
      complex_row_fmt = fmt
    end
  end
  local function complex_row_line(row)
    local arguments = {}
    for index = 1, #row do
      local pair = complex_pair_value(row[index])
      if pair == nil then
        error("numlua.savetxt: complex value is not a number pair", 3)
      end
      arguments[#arguments + 1] = pair[1]
      arguments[#arguments + 1] = pair[2]
    end
    local ok, line = pcall(string.format, complex_row_fmt, unpack(arguments))
    if not ok then
      error(string.format(
        "numlua.savetxt: invalid fmt '%s' for complex row: %s",
        complex_row_fmt, tostring(line)), 3)
    end
    return (line:gsub("%+%-", "-"))
  end

  local handle, owns_handle = path, false
  local gzip_buffer
  local label = "file handle"
  if gzip_path then
    gzip_buffer = { chunks = {} }
    function gzip_buffer:write(...)
      for index = 1, select("#", ...) do
        local value = select(index, ...)
        if type(value) ~= "string" then
          return nil, "write expects strings"
        end
        self.chunks[#self.chunks + 1] = value
      end
      return true
    end
    handle = gzip_buffer
    label = "'" .. path .. "'"
  elseif target_kind ~= "file" then
    local open_error
    handle, open_error = io.open(path, "w")
    if handle == nil then
      error("numlua.savetxt: cannot open '" .. path .. "' for writing: " ..
        tostring(open_error), 2)
    end
    owns_handle = true
    label = "'" .. path .. "'"
  end

  local write_ok, write_error = true, nil
  local format_ok, format_error = pcall(function()
    write_ok, write_error = write_annotation(
      handle, header, comments, newline)
    if write_ok == nil then
      return
    end
    if dim == 1 then
      if sizes[1] > 0 then
        local values = tensor:totable()
        if complex_row_fmt ~= nil then
          local line = complex_row_line(values)
          write_ok, write_error = handle:write(line, newline)
        else
          local parts = {}
          local column_fmt = type(fmt) == "table" and fmt[1] or fmt
          for i = 1, sizes[1] do
            parts[i] = format_value(values[i], dtype, column_fmt)
          end
          write_ok, write_error = write_row(
            handle, parts, delimiter, newline)
        end
      end
    else
      local rows = tensor:totable()
      for i = 1, sizes[1] do
        local row = rows[i]
        if complex_row_fmt ~= nil then
          local line = complex_row_line(row)
          write_ok, write_error = handle:write(line, newline)
        else
          local parts = {}
          for j = 1, sizes[2] do
            local column_fmt = type(fmt) == "table" and fmt[j] or fmt
            parts[j] = format_value(row[j], dtype, column_fmt)
          end
          if sizes[2] == 0 then
            local ok, err = handle:write(newline)
            write_ok, write_error = ok, err
          else
            write_ok, write_error = handle:write(
              table.concat(parts, delimiter), newline)
          end
        end
        if write_ok == nil then
          break
        end
      end
    end
    if write_ok ~= nil then
      write_ok, write_error = write_annotation(
        handle, footer, comments, newline)
    end
  end)
  local close_ok, close_error = true, nil
  if gzip_path then
    if format_ok and write_ok ~= nil then
      local compressed, compress_error =
        gzip_module.gzip_compress(table.concat(gzip_buffer.chunks))
      if compressed == nil then
        format_ok, format_error = false,
          "numlua.savetxt: failed compressing '" .. path .. "': " ..
          tostring(compress_error)
      else
        local output, open_error = io.open(path, "wb")
        if output == nil then
          format_ok, format_error = false,
            "numlua.savetxt: cannot open '" .. path ..
            "' for writing: " .. tostring(open_error)
        else
          local wrote, write_error = output:write(compressed)
          local closed, close_error = output:close()
          if wrote == nil then
            format_ok, format_error = false,
              "numlua.savetxt: failed writing '" .. path .. "': " ..
              tostring(write_error)
          elseif not closed then
            format_ok, format_error = false,
              "numlua.savetxt: failed closing '" .. path .. "': " ..
              tostring(close_error)
          end
        end
      end
    end
  elseif owns_handle then
    close_ok, close_error = handle:close()
  end

  if not format_ok then
    error(format_error, 0)
  end
  if write_ok == nil then
    error("numlua.savetxt: failed writing " .. label .. ": " ..
      tostring(write_error), 2)
  end
  if not close_ok then
    error("numlua.savetxt: failed closing " .. label .. ": " ..
      tostring(close_error), 2)
  end
  return true
end

-- fromstring parses numeric text into a 1-D tensor.  Binary mode (an empty
-- separator) is intentionally unsupported; pass a text separator.
function text.fromstring(data, dtype, count, sep, options)
  if options ~= nil and type(options) ~= "table" then
    error("numlua.fromstring: options must be a table or nil", 2)
  end
  options = options or {}
  for key in pairs(options) do
    if key ~= "encoding" and key ~= "like" then
      error("numlua.fromstring: unknown option '" .. tostring(key) .. "'", 2)
    end
  end
  if options.like ~= nil and type(options.like) ~= "table" then
    error("numlua.fromstring: like must be a table or nil", 2)
  end
  check_encoding(options.encoding, "fromstring")
  if type(data) ~= "string" then
    error("numlua.fromstring expects a string", 2)
  end
  dtype = dtype or "float64"
  if not SUPPORTED_DTYPES[dtype] then
    error("numlua.fromstring: unsupported dtype '" .. tostring(dtype) .. "'", 2)
  end
  if count == -1 then count = nil end
  if count ~= nil and (type(count) ~= "number" or count % 1 ~= 0 or
      count < 0) then
    error("numlua.fromstring: count must be a non-negative integer or nil", 2)
  end
  if type(sep) ~= "string" or sep == "" then
    error("numlua.fromstring requires a non-empty text separator", 2)
  end
  local delimiter = sep:match("^%s+$") and nil or sep
  if count == 0 then
    return empty_tensor({ 0 }, dtype)
  end

  local values = {}
  local line_number = 0
  for line in (data .. "\n"):gmatch("(.-)\n") do
    line_number = line_number + 1
    line = line:gsub("\r$", "")
    if line ~= "" then
      local fields = split_fields(line, delimiter, nil, "fromstring")
      for column = 1, #fields do
        local value
        if dtype == "bool" then
          value = parse_bool(fields[column])
        elseif is_complex_dtype(dtype) then
          value = parse_complex_number(fields[column])
        else
          value = parse_number(fields[column])
        end
        if value == nil then
          error(string.format(
            "numlua.fromstring: cannot parse '%s' on line %d column %d",
            fields[column], line_number, column), 2)
        end
        if dtype == "bool" then value = value ~= 0 end
        values[#values + 1] = value
        if count ~= nil and #values >= count then
          return tensor_from_values(values, dtype)
        end
      end
    end
  end
  return tensor_from_values(values, dtype)
end

-- fromregex extracts all non-overlapping Lua-pattern matches (the first
-- capture, or the whole match when there is no capture) and parses them as a
-- 1-D tensor.  Python regular-expression syntax is not supported.
function text.fromregex(source, pattern, dtype, count, options)
  if options ~= nil and type(options) ~= "table" then
    error("numlua.fromregex: options must be a table or nil", 2)
  end
  options = options or {}
  for key in pairs(options) do
    if key ~= "encoding" then
      error("numlua.fromregex: unknown option '" .. tostring(key) .. "'", 2)
    end
  end
  check_encoding(options.encoding, "fromregex")
  if type(pattern) ~= "string" or pattern == "" then
    error("numlua.fromregex expects a non-empty Lua pattern", 2)
  end
  dtype = dtype or "float64"
  local multi = type(dtype) == "table"
  local columns = 1
  if multi then
    columns = #dtype
    if columns == 0 or columns > 4 then
      error("numlua.fromregex: dtype table must have 1..4 entries", 2)
    end
    for index = 1, columns do
      if not SUPPORTED_DTYPES[dtype[index]] then
        error("numlua.fromregex: unsupported dtype '" ..
          tostring(dtype[index]) .. "'", 2)
      end
      if dtype[index] ~= dtype[1] then
        error("numlua.fromregex: all dtype columns must match", 2)
      end
    end
  elseif not SUPPORTED_DTYPES[dtype] then
    error("numlua.fromregex: unsupported dtype '" .. tostring(dtype) .. "'", 2)
  end
  if count == -1 then count = nil end
  if count ~= nil and (type(count) ~= "number" or count % 1 ~= 0 or
      count < 0) then
    error("numlua.fromregex: count must be a non-negative integer or nil", 2)
  end
  local data = read_input(source, "fromregex")

  local function parse(field, field_dtype)
    local value
    if field_dtype == "bool" then
      value = parse_bool(field)
    elseif is_complex_dtype(field_dtype) then
      value = parse_complex_number(field)
    else
      value = parse_number(field)
    end
    if value == nil then
      error("numlua.fromregex: cannot parse match '" .. tostring(field) ..
        "'", 2)
    end
    if field_dtype == "bool" then value = value ~= 0 end
    return value
  end

  if multi then
    local rows = {}
    for first, second, third, fourth in data:gmatch(pattern) do
      local fields = { first, second, third, fourth }
      local row = {}
      for column = 1, columns do
        if fields[column] == nil then
          error("numlua.fromregex: pattern did not provide capture " ..
            column, 2)
        end
        row[column] = parse(fields[column], dtype[column])
      end
      rows[#rows + 1] = row
      if count ~= nil and #rows >= count then break end
    end
    if #rows == 0 and columns > 0 then
      return empty_tensor({ 0, columns }, dtype[1])
    end
    return tensor_from_values(rows, dtype[1])
  end

  local values = {}
  for field in data:gmatch(pattern) do
    values[#values + 1] = parse(field, dtype)
    if count ~= nil and #values >= count then break end
  end
  return tensor_from_values(values, dtype)
end

return text
