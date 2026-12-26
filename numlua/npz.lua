--
-- Minimal .npz archive support.
--
-- Reads ZIP archives with STORED (method 0) and deflate (method 8) entries.
-- Writing uses STORED by default, matching NumPy's np.savez(); savez_compressed
-- writes deflate entries when a system zlib library can be loaded through
-- LuaJIT FFI.  Stored archives remain dependency-free; requesting deflate
-- compression without zlib fails with a clear error unless the caller asks to
-- fall back to stored entries.  Both writers accept `{ version = 1|2|3 }` to
-- choose the NPY header version used for every member (the default is v1.0).
--
local bit = require("bit")
local ffi = require("ffi")
local torch = require("torch")
local npy = require("numlua.npy")

local M = {}

-- ZIP32 field widths.  `_writer_limits` is an internal test hook: the suite
-- lowers these limits to exercise overflow errors without allocating
-- multi-gigabyte arrays.  It is not part of the public API and callers must
-- not mutate it.
M._writer_limits = {
  max_entries = 0xffff,
  max_u16 = 0xffff,
  max_u32 = 0xffffffff,
  force_zip64 = false,
}

local function u16(value)
  return string.char(value % 256, math.floor(value / 256) % 256)
end

local function u32(value)
  return string.char(value % 256, math.floor(value / 256) % 256,
    math.floor(value / 65536) % 256, math.floor(value / 16777216) % 256)
end

local function u64(value)
  return u32(value % 4294967296) .. u32(math.floor(value / 4294967296))
end

local function read_slice(data, offset, count, what)
  if type(offset) ~= "number" or offset < 1 or count < 0 or
      (count > 0 and offset + count - 1 > #data) then
    error("numlua.loadz: truncated archive while reading " .. what, 3)
  end
  if count == 0 then return "" end
  return data:sub(offset, offset + count - 1)
end

local function read_u16(data, offset, what)
  local bytes = read_slice(data, offset, 2, what or "central directory")
  return bytes:byte(1) + bytes:byte(2) * 256
end

local function read_u32(data, offset, what)
  local bytes = read_slice(data, offset, 4, what or "central directory")
  return bytes:byte(1) + bytes:byte(2) * 256 +
    bytes:byte(3) * 65536 + bytes:byte(4) * 16777216
end

-- ZIP64 fields are 64-bit little-endian.  Lua numbers are IEEE doubles, so
-- values above 2^53 cannot be represented exactly; such archives are far
-- beyond any practical in-memory load and are rejected instead of silently
-- truncating an offset or size.
local MAX_EXACT = 9007199254740992

local function read_u64(data, offset, what)
  local low = read_u32(data, offset, what)
  local high = read_u32(data, offset + 4, what)
  local value = high * 4294967296 + low
  if value > MAX_EXACT then
    error("numlua.loadz: ZIP64 value exceeds Lua's exact integer range", 3)
  end
  return value
end

-- Find a ZIP extra field by id.  Returns the 1-based start and end offsets of
-- the field payload, or nil when the id is absent.
local function find_extra(data, start, length, wanted, what)
  local position = start
  local finish = start + length
  while position + 4 <= finish do
    local id = read_u16(data, position, what)
    local size = read_u16(data, position + 2, what)
    if position + 4 + size > finish then
      error("numlua.loadz: malformed ZIP extra field in " .. what, 3)
    end
    if id == wanted then
      return position + 4, position + 4 + size
    end
    position = position + 4 + size
  end
  return nil
end

-- Resolve the ZIP64 central-directory extra field (id 0x0001).  The payload
-- contains only the fields whose 32-bit header slot is saturated, in the fixed
-- order: uncompressed size, compressed size, local-header offset, disk start.
local function central_zip64_values(data, extra_start, extra_length,
    compressed_size, uncompressed_size, local_offset, start_disk, name)
  local needed = compressed_size == 0xffffffff or
    uncompressed_size == 0xffffffff or local_offset == 0xffffffff or
    start_disk == 0xffff
  if not needed then
    return compressed_size, uncompressed_size, local_offset, start_disk
  end
  local position, finish = find_extra(data, extra_start, extra_length, 0x0001,
    "central directory for '" .. name .. "'")
  if position == nil then
    error("numlua.loadz: ZIP64 central-directory entry '" .. name ..
      "' is missing its ZIP64 extra field", 2)
  end
  local what = "ZIP64 extra field for '" .. name .. "'"
  local function take64(label)
    if position + 8 > finish then
      error("numlua.loadz: truncated " .. what .. " (" .. label .. ")", 2)
    end
    local value = read_u64(data, position, what)
    position = position + 8
    return value
  end
  local function take32(label)
    if position + 4 > finish then
      error("numlua.loadz: truncated " .. what .. " (" .. label .. ")", 2)
    end
    local value = read_u32(data, position, what)
    position = position + 4
    return value
  end
  if uncompressed_size == 0xffffffff then
    uncompressed_size = take64("uncompressed size")
  end
  if compressed_size == 0xffffffff then
    compressed_size = take64("compressed size")
  end
  if local_offset == 0xffffffff then
    local_offset = take64("local-header offset")
  end
  if start_disk == 0xffff then
    start_disk = take32("disk start")
  end
  return compressed_size, uncompressed_size, local_offset, start_disk
end

-- Resolve saturated sizes in a local header from its ZIP64 extra field.  Only
-- the uncompressed and compressed sizes appear there, in that order.
local function local_zip64_sizes(data, extra_start, extra_length,
    compressed_size, uncompressed_size, name)
  if compressed_size ~= 0xffffffff and uncompressed_size ~= 0xffffffff then
    return compressed_size, uncompressed_size
  end
  local position, finish = find_extra(data, extra_start, extra_length, 0x0001,
    "local header for '" .. name .. "'")
  if position == nil then
    error("numlua.loadz: ZIP64 local header for '" .. name ..
      "' is missing its ZIP64 extra field", 3)
  end
  local what = "ZIP64 local extra field for '" .. name .. "'"
  if position + (uncompressed_size == 0xffffffff and 8 or 0) +
      (compressed_size == 0xffffffff and 8 or 0) > finish then
    error("numlua.loadz: truncated " .. what, 3)
  end
  if uncompressed_size == 0xffffffff then
    uncompressed_size = read_u64(data, position, what)
    position = position + 8
  end
  if compressed_size == 0xffffffff then
    compressed_size = read_u64(data, position, what)
    position = position + 8
  end
  return compressed_size, uncompressed_size
end

local crc_table
local function make_crc_table()
  crc_table = {}
  for n = 0, 255 do
    local c = n
    for _ = 1, 8 do
      if bit.band(c, 1) ~= 0 then
        c = bit.bxor(0xedb88320, bit.rshift(c, 1))
      else
        c = bit.rshift(c, 1)
      end
    end
    crc_table[n] = c
  end
end

local function crc32(value)
  if crc_table == nil then make_crc_table() end
  local crc = 0xffffffff
  for index = 1, #value do
    local byte = value:byte(index)
    crc = bit.bxor(crc_table[bit.band(bit.bxor(crc, byte), 0xff)],
      bit.rshift(crc, 8))
  end
  crc = bit.bxor(crc, 0xffffffff)
  if crc < 0 then crc = crc + 4294967296 end
  return crc
end

-- ---------------------------------------------------------------------------
-- optional system zlib for deflate-compressed entries
-- ---------------------------------------------------------------------------

local ZLIB_CDEF = [[
typedef struct {
  const unsigned char *next_in;
  unsigned int avail_in;
  unsigned long total_in;
  unsigned char *next_out;
  unsigned int avail_out;
  unsigned long total_out;
  const char *msg;
  void *state;
  void *zalloc;
  void *zfree;
  void *opaque;
  int data_type;
  unsigned long adler;
  unsigned long reserved;
} numlua_z_stream;

int inflateInit2_(numlua_z_stream *strm, int windowBits,
  const char *version, int stream_size);
int inflate(numlua_z_stream *strm, int flush);
int inflateEnd(numlua_z_stream *strm);
int deflateInit2_(numlua_z_stream *strm, int level, int method,
  int windowBits, int memLevel, int strategy, const char *version,
  int stream_size);
int deflate(numlua_z_stream *strm, int flush);
int deflateEnd(numlua_z_stream *strm);
const char *zlibVersion(void);
]]

local zlib_state -- nil = not checked, false = unavailable, table = loaded

local function zlib_disabled_by_environment()
  local value = os.getenv("NUMLUA_DISABLE_ZLIB")
  return value == "1" or value == "true" or value == "yes"
end

-- Built once per error path so callers get an actionable diagnostic when the
-- environment switch, rather than a missing library, is why zlib is absent.
local function zlib_unavailable_reason()
  if zlib_disabled_by_environment() then
    return "a system zlib library; loading is disabled by " ..
      "NUMLUA_DISABLE_ZLIB"
  end
  return "a system zlib library; none could be loaded through LuaJIT FFI"
end

local function load_zlib()
  if zlib_state ~= nil then
    return zlib_state or nil
  end
  if zlib_disabled_by_environment() then
    zlib_state = false
    return nil
  end

  local candidates = {
    "z",
    "libz.so.1",
    "libz.so",
    "libz.dylib",
    "zlib1",
  }
  local loaded = false
  for index = 1, #candidates do
    local ok, handle = pcall(ffi.load, candidates[index])
    if ok then
      local defined = pcall(ffi.cdef, ZLIB_CDEF)
      if defined and pcall(function() return handle.zlibVersion() end) then
        loaded = handle
        break
      end
    end
  end

  zlib_state = loaded
  return zlib_state or nil
end

-- Public only as a small testing/diagnostic helper; the facade does not
-- expose it.  Deflate support is optional and must not be a hard dependency.
function M.zlib_available()
  return load_zlib() ~= nil
end

local ZLIB_ERROR_NAMES = {
  [2] = "Z_NEED_DICT",
  [-2] = "Z_STREAM_ERROR",
  [-3] = "Z_DATA_ERROR",
  [-4] = "Z_MEM_ERROR",
  [-5] = "Z_BUF_ERROR",
  [-6] = "Z_VERSION_ERROR",
}

local function zlib_error(code, stream)
  local message = ZLIB_ERROR_NAMES[code] or
    ("zlib error " .. tostring(code))
  if stream ~= nil and stream.msg ~= nil then
    local detail = ffi.string(stream.msg)
    if detail ~= "" then
      message = message .. ": " .. detail
    end
  end
  return message
end

-- zlib's documented maximum DEFLATE expansion ratio is 1032:1.  The allowance
-- covers stream framing, so every size a valid writer can produce is accepted
-- while an implausible central-directory size is rejected before allocating
-- the output buffer.  Without this check a tiny corrupt archive could ask for
-- a multi-gigabyte allocation.
local MAX_DEFLATE_RATIO = 1032
local INFLATE_ALLOWANCE = 1024

-- Inflate a raw DEFLATE stream (as stored inside a ZIP method-8 entry) into a
-- string of exactly `expected` bytes.  Returns nil plus a diagnostic on error.
local function inflate_raw(compressed, expected)
  local zlib = load_zlib()
  if zlib == nil then
    return nil, "zlib unavailable"
  end
  if expected > #compressed * MAX_DEFLATE_RATIO + INFLATE_ALLOWANCE then
    return nil, string.format(
      "declared uncompressed size %d is implausible for %d compressed " ..
      "bytes (deflate expands at most %d:1)", expected, #compressed,
      MAX_DEFLATE_RATIO)
  end

  local stream = ffi.new("numlua_z_stream")
  local out_size = expected + 1
  local out = ffi.new("unsigned char[?]", out_size)
  stream.next_in = ffi.cast("const unsigned char *", compressed)
  stream.avail_in = #compressed
  stream.next_out = out
  stream.avail_out = out_size

  local code = zlib.inflateInit2_(stream, -15, zlib.zlibVersion(),
    ffi.sizeof(stream))
  if code ~= 0 then
    return nil, zlib_error(code, stream)
  end

  code = zlib.inflate(stream, 4) -- Z_FINISH
  if code ~= 1 then -- Z_STREAM_END
    local message = zlib_error(code, stream)
    zlib.inflateEnd(stream)
    return nil, message
  end
  local end_code = zlib.inflateEnd(stream)
  if end_code ~= 0 then
    return nil, zlib_error(end_code, nil)
  end
  if tonumber(stream.total_out) ~= expected then
    return nil, string.format(
      "inflated size mismatch: expected %d bytes, got %d",
      expected, tonumber(stream.total_out))
  end
  if stream.avail_in ~= 0 then
    return nil, "compressed data has trailing bytes"
  end
  return ffi.string(out, expected)
end

-- Compress a string into a raw DEFLATE stream (as stored inside a ZIP
-- method-8 entry).  Returns nil plus a diagnostic on error.
local function deflate_raw(payload)
  local zlib = load_zlib()
  if zlib == nil then
    return nil, "zlib unavailable"
  end

  local stream = ffi.new("numlua_z_stream")
  -- zlib's documented worst-case bound for the default strategy, plus
  -- headroom for raw-deflate framing.
  local out_size = #payload + math.floor(#payload / 4096) +
    math.floor(#payload / 16384) + math.floor(#payload / 33554432) + 64
  local out = ffi.new("unsigned char[?]", out_size)
  stream.next_in = ffi.cast("const unsigned char *", payload)
  stream.avail_in = #payload
  stream.next_out = out
  stream.avail_out = out_size

  -- Negative windowBits select a raw DEFLATE stream with no zlib wrapper,
  -- which is what ZIP method 8 stores.  Level -1 and memLevel 8 are zlib's
  -- defaults.
  local code = zlib.deflateInit2_(stream, -1, 8, -15, 8, 0,
    zlib.zlibVersion(), ffi.sizeof(stream))
  if code ~= 0 then
    return nil, zlib_error(code, stream)
  end

  code = zlib.deflate(stream, 4) -- Z_FINISH
  if code ~= 1 then -- Z_STREAM_END
    local message = zlib_error(code, stream)
    zlib.deflateEnd(stream)
    return nil, message
  end
  local end_code = zlib.deflateEnd(stream)
  if end_code ~= 0 then
    return nil, zlib_error(end_code, nil)
  end
  return ffi.string(out, tonumber(stream.total_out))
end

-- ---------------------------------------------------------------------------
-- archive writing (stored by default; deflate through optional zlib)
-- ---------------------------------------------------------------------------

-- Accept either a non-empty path or a caller-owned Lua file handle, matching
-- the .npy and raw I/O entry points.  Returns true for a handle.
local function archive_target(value, name)
  local kind = io.type(value)
  if kind == "closed file" then
    error("numlua." .. name .. ": cannot use a closed file handle", 2)
  end
  if kind ~= "file" and (type(value) ~= "string" or value == "") then
    error("numlua." .. name ..
      " expects a non-empty path or open file handle", 2)
  end
  return kind == "file"
end

local function check_archive(path, tensor, name)
  archive_target(path, name)
  if type(tensor) ~= "table" then
    error("numlua." .. name .. " expects a table of tensors", 2)
  end
  for key, value in pairs(tensor) do
    if type(key) ~= "string" or key == "" then
      error("numlua." .. name .. ": array names must be non-empty strings", 2)
    end
    if not torch.is_tensor(value) then
      if type(value) == "number" or type(value) == "boolean" then
        tensor[key] = torch.tensor(value)
      elseif type(value) == "table" then
        local mt = getmetatable(value)
        if mt ~= nil and rawget(mt, "__numlua_poly1d") then
          tensor[key] = rawget(value, "_c")
        else
          local ok, converted = pcall(torch.tensor, value)
          if not ok then
            error("numlua." .. name .. ": " .. key .. " is not numeric", 2)
          end
          tensor[key] = converted
        end
      else
        error("numlua." .. name .. ": " .. key .. " is not a Tensor", 2)
      end
    end
  end
  return tensor
end

-- Validate the optional archive-writer options.  `version` selects the NPY
-- header version used for every member; `fallback` is only meaningful for
-- savez_compressed.  Unknown keys are rejected so a typo cannot silently
-- produce v1.0 members or an uncompressed fallback.
local function parse_options(options, function_name, compressed)
  if options == nil then return 1, nil end
  if type(options) ~= "table" then
    error("numlua." .. function_name .. " expects an options table", 2)
  end
  for key in pairs(options) do
    if key ~= "version" and key ~= "allow_pickle" and
        key ~= "fix_imports" and not (compressed and key == "fallback") then
      error("numlua." .. function_name .. ": unknown option '" ..
        tostring(key) .. "'", 2)
    end
  end
  if options.allow_pickle ~= nil and
      type(options.allow_pickle) ~= "boolean" then
    error("numlua." .. function_name ..
      ": allow_pickle must be a boolean or nil", 2)
  end
  if options.allow_pickle then
    error("numlua." .. function_name ..
      ": pickled object arrays are not supported", 2)
  end
  if options.fix_imports ~= nil and type(options.fix_imports) ~= "boolean" then
    error("numlua." .. function_name ..
      ": fix_imports must be a boolean or nil", 2)
  end
  local version = 1
  if options.version ~= nil then
    version = npy.parse_version(options.version,
      "numlua." .. function_name)
  end
  local fallback = options.fallback
  if compressed and fallback ~= nil and fallback ~= "stored" then
    error("numlua." .. function_name .. ": fallback must be 'stored'", 2)
  end
  return version, fallback
end

-- Public gzip helpers for text I/O (.txt.gz).  They use the same optional
-- system zlib library as compressed .npz archives; when zlib is unavailable
-- they return nil plus a diagnostic instead of creating partial output.
function M.gzip_decompress(data)
  if type(data) ~= "string" then
    return nil, "gzip input must be a string"
  end
  local zlib = load_zlib()
  if zlib == nil then
    return nil, "gzip decompression requires " .. zlib_unavailable_reason()
  end
  local stream = ffi.new("numlua_z_stream")
  stream.next_in = ffi.cast("const unsigned char *", data)
  stream.avail_in = #data
  local code = zlib.inflateInit2_(stream, 31, zlib.zlibVersion(),
    ffi.sizeof(stream))
  if code ~= 0 then return nil, zlib_error(code, stream) end
  local parts = {}
  local chunk_size = 65536
  local guard = 0
  while true do
    guard = guard + 1
    if guard > 1000000 then
      zlib.inflateEnd(stream)
      return nil, "gzip stream produced too many chunks"
    end
    local out = ffi.new("unsigned char[?]", chunk_size)
    stream.next_out = out
    stream.avail_out = chunk_size
    code = zlib.inflate(stream, 0) -- Z_NO_FLUSH
    if code ~= 0 and code ~= 1 then
      local message = zlib_error(code, stream)
      zlib.inflateEnd(stream)
      return nil, message
    end
    local produced = chunk_size - tonumber(stream.avail_out)
    if produced > 0 then parts[#parts + 1] = ffi.string(out, produced) end
    if code == 1 then break end
    if produced == 0 and tonumber(stream.avail_in) == 0 then
      zlib.inflateEnd(stream)
      return nil, "truncated gzip stream"
    end
  end
  local end_code = zlib.inflateEnd(stream)
  if end_code ~= 0 then return nil, zlib_error(end_code, nil) end
  if tonumber(stream.avail_in) ~= 0 then
    return nil, "gzip stream has trailing bytes"
  end
  return table.concat(parts)
end

function M.gzip_compress(payload)
  if type(payload) ~= "string" then
    return nil, "gzip payload must be a string"
  end
  local zlib = load_zlib()
  if zlib == nil then
    return nil, "gzip compression requires " .. zlib_unavailable_reason()
  end
  local stream = ffi.new("numlua_z_stream")
  stream.next_in = ffi.cast("const unsigned char *", payload)
  stream.avail_in = #payload
  local code = zlib.deflateInit2_(stream, -1, 8, 31, 8, 0,
    zlib.zlibVersion(), ffi.sizeof(stream))
  if code ~= 0 then return nil, zlib_error(code, stream) end
  local parts = {}
  local chunk_size = 65536
  local guard = 0
  while true do
    guard = guard + 1
    if guard > 1000000 then
      zlib.deflateEnd(stream)
      return nil, "gzip payload produced too many chunks"
    end
    local out = ffi.new("unsigned char[?]", chunk_size)
    stream.next_out = out
    stream.avail_out = chunk_size
    code = zlib.deflate(stream, 4) -- Z_FINISH
    if code ~= 0 and code ~= 1 then
      local message = zlib_error(code, stream)
      zlib.deflateEnd(stream)
      return nil, message
    end
    local produced = chunk_size - tonumber(stream.avail_out)
    if produced > 0 then parts[#parts + 1] = ffi.string(out, produced) end
    if code == 1 then break end
    if produced == 0 and tonumber(stream.avail_in) == 0 then
      zlib.deflateEnd(stream)
      return nil, "gzip compression made no progress"
    end
  end
  local end_code = zlib.deflateEnd(stream)
  if end_code ~= 0 then return nil, zlib_error(end_code, nil) end
  return table.concat(parts)
end

local function write_archive(path, arrays, function_name, compressed,
    fallback, version)
  arrays = check_archive(path, arrays, function_name)
  local deflate_ready = compressed and load_zlib() ~= nil
  local fallback_used = false
  if compressed and not deflate_ready then
    if fallback ~= "stored" then
      error("numlua." .. function_name .. ": deflate compression requires " ..
        zlib_unavailable_reason() ..
        " (pass { fallback = 'stored' } to write uncompressed entries)", 2)
    end
    fallback_used = true
  end

  local limits = M._writer_limits or {}
  local max_entries = limits.max_entries or 0xffff
  local max_u16 = limits.max_u16 or 0xffff
  local max_u32 = limits.max_u32 or 0xffffffff

  local names = {}
  for name in pairs(arrays) do names[#names + 1] = name end
  table.sort(names)

  -- Keys that already end in .npy are written verbatim; every other key gains
  -- the suffix.  Validate the normalized member names in a pre-pass so a
  -- collision (for example "x" and "x.npy") cannot silently overwrite a
  -- member on read, and so no temporary or output file is created first.
  local members = {}
  local member_owner = {}
  for _, name in ipairs(names) do
    local file_name = name:match("%.npy$") and name or name .. ".npy"
    if #file_name > max_u16 then
      error(string.format(
        "numlua.%s: member name is %d bytes; ZIP member names are limited " ..
        "to %d bytes", function_name, #file_name, max_u16), 2)
    end
    local owner = member_owner[file_name]
    if owner ~= nil then
      error(string.format(
        "numlua.%s: keys '%s' and '%s' both map to archive member '%s'",
        function_name, owner, name, file_name), 2)
    end
    member_owner[file_name] = name
    if file_name == ".npy" then
      error(string.format(
        "numlua.%s: member '%s' has no array name after removing '.npy'",
        function_name, name), 2)
    end
    members[#members + 1] = { key = name, file_name = file_name }
  end

  -- Materialize every member before choosing the header layout so ZIP64 can
  -- be selected once for the whole archive.
  local prepared = {}
  for _, member in ipairs(members) do
    local name, file_name = member.key, member.file_name
    local temp = os.tmpname()
    npy.save(temp, arrays[name], { version = version })
    local handle = assert(io.open(temp, "rb"))
    local payload = assert(handle:read("*a"))
    handle:close()
    os.remove(temp)
    local crc = crc32(payload)
    local method, stored = 0, payload
    if compressed and deflate_ready then
      local deflated, deflate_error = deflate_raw(payload)
      if deflated == nil then
        error("numlua." .. function_name .. ": cannot deflate entry '" ..
          name .. "': " .. tostring(deflate_error), 2)
      end
      method, stored = 8, deflated
    end
    prepared[#prepared + 1] = {
      key = name,
      file_name = file_name,
      payload = payload,
      stored = stored,
      method = method,
      crc = crc,
    }
  end

  -- Select ZIP64 once.  The internal limits let tests exercise the transition
  -- without allocating multi-gigabyte payloads; normal archives remain
  -- byte-identical to the ZIP32 writer.
  local zip64 = limits.force_zip64 or #names > max_entries or
    #names > 0xffff
  local offset_estimate, central_estimate = 0, 0
  for _, member in ipairs(prepared) do
    local local_size = 30 + #member.file_name + #member.stored
    local central_size = 46 + #member.file_name
    if #member.payload > max_u32 or #member.stored > max_u32 or
        #member.payload > 0xffffffff or #member.stored > 0xffffffff or
        offset_estimate > max_u32 or offset_estimate > 0xffffffff then
      zip64 = true
    end
    offset_estimate = offset_estimate + local_size
    central_estimate = central_estimate + central_size
  end
  if central_estimate > max_u32 or central_estimate > 0xffffffff then
    zip64 = true
  end

  local local_parts, central_parts = {}, {}
  local offset = 0
  for _, member in ipairs(prepared) do
    local local_header, central_header
    if zip64 then
      local local_extra = u16(0x0001) .. u16(16) ..
        u64(#member.payload) .. u64(#member.stored)
      local_header = "PK\003\004" .. u16(45) .. u16(0) ..
        u16(member.method) .. u16(0) .. u16(0) .. u32(member.crc) ..
        u32(0xffffffff) .. u32(0xffffffff) .. u16(#member.file_name) ..
        u16(#local_extra) .. member.file_name .. local_extra
      local central_extra = u16(0x0001) .. u16(24) ..
        u64(#member.payload) .. u64(#member.stored) .. u64(offset)
      central_header = "PK\001\002" .. u16(45) .. u16(45) .. u16(0) ..
        u16(member.method) .. u16(0) .. u16(0) .. u32(member.crc) ..
        u32(0xffffffff) .. u32(0xffffffff) .. u16(#member.file_name) ..
        u16(#central_extra) .. u16(0) .. u16(0) .. u16(0) .. u32(0) ..
        u32(0xffffffff) .. member.file_name .. central_extra
    else
      local_header = "PK\003\004" .. u16(20) .. u16(0) ..
        u16(member.method) .. u16(0) .. u16(0) .. u32(member.crc) ..
        u32(#member.stored) .. u32(#member.payload) ..
        u16(#member.file_name) .. u16(0) .. member.file_name
      central_header = "PK\001\002" .. u16(20) .. u16(20) .. u16(0) ..
        u16(member.method) .. u16(0) .. u16(0) .. u32(member.crc) ..
        u32(#member.stored) .. u32(#member.payload) ..
        u16(#member.file_name) .. u16(0) .. u16(0) .. u16(0) ..
        u16(0) .. u32(0) .. u32(offset) .. member.file_name
    end
    local_parts[#local_parts + 1] = local_header
    local_parts[#local_parts + 1] = member.stored
    central_parts[#central_parts + 1] = central_header
    offset = offset + #local_header + #member.stored
  end

  local local_data = table.concat(local_parts)
  local central = table.concat(central_parts)
  local body
  if zip64 then
    local zip64_eocd_offset = #local_data + #central
    local zip64_eocd = "PK\006\006" .. u64(44) .. u16(45) .. u16(45) ..
      u32(0) .. u32(0) .. u64(#names) .. u64(#names) ..
      u64(#central) .. u64(#local_data)
    local locator = "PK\006\007" .. u32(0) .. u64(zip64_eocd_offset) ..
      u32(1)
    local eocd = "PK\005\006" .. u16(0) .. u16(0) .. u16(0xffff) ..
      u16(0xffff) .. u32(0xffffffff) .. u32(0xffffffff) .. u16(0)
    body = local_data .. central .. zip64_eocd .. locator .. eocd
  else
    local eocd = "PK\005\006" .. u16(0) .. u16(0) .. u16(#names) ..
      u16(#names) .. u32(#central) .. u32(#local_data) .. u16(0)
    body = local_data .. central .. eocd
  end

  local is_handle = archive_target(path, function_name)
  local handle, open_error = path, nil
  local owns_handle = not is_handle
  if owns_handle then
    handle, open_error = io.open(path, "wb")
    if handle == nil then
      error("numlua." .. function_name .. ": cannot open '" .. path .. "': " ..
        tostring(open_error), 2)
    end
  end
  local label = owns_handle and ("'" .. path .. "'") or "file handle"

  local ok, write_error = handle:write(body)
  local close_ok, close_error = true, nil
  if owns_handle then
    close_ok, close_error = handle:close()
  end
  if ok == nil then
    error("numlua." .. function_name .. ": write failed for " .. label ..
      ": " .. tostring(write_error), 2)
  end
  if not close_ok then
    error("numlua." .. function_name .. ": close failed for " .. label ..
      ": " .. tostring(close_error), 2)
  end
  if fallback_used then return true, "stored" end
  return true
end

function M.savez(path, arrays, options)
  local version = parse_options(options, "savez", false)
  return write_archive(path, arrays, "savez", false, nil, version)
end

function M.savez_compressed(path, arrays, options)
  local version, fallback = parse_options(options, "savez_compressed", true)
  return write_archive(path, arrays, "savez_compressed", true, fallback,
    version)
end

-- ---------------------------------------------------------------------------
-- archive reading
-- ---------------------------------------------------------------------------

local function find_eocd(data)
  if #data < 22 then return nil end
  local lowest = math.max(1, #data - 65557)
  for position = #data - 21, lowest, -1 do
    if data:sub(position, position + 3) == "PK\005\006" then
      local comment_length = data:byte(position + 20) +
        data:byte(position + 21) * 256
      if position + 21 + comment_length <= #data then
        return position
      end
    end
  end
  return nil
end

local function member_bytes(data, name, central_start, method, flags,
    crc, compressed_size, uncompressed_size, local_offset)
  local local_header = local_offset + 1
  if local_offset < 0 or local_header + 30 > central_start then
    error("numlua.loadz: truncated local header for '" .. name .. "'", 3)
  end
  if data:sub(local_header, local_header + 3) ~= "PK\003\004" then
    error("numlua.loadz: corrupt local header for '" .. name .. "'", 3)
  end

  local local_flags = read_u16(data, local_header + 6,
    "local header for '" .. name .. "'")
  local local_method = read_u16(data, local_header + 8,
    "local header for '" .. name .. "'")
  local local_crc = read_u32(data, local_header + 14,
    "local header for '" .. name .. "'")
  local local_compressed_size = read_u32(data, local_header + 18,
    "local header for '" .. name .. "'")
  local local_uncompressed_size = read_u32(data, local_header + 22,
    "local header for '" .. name .. "'")
  local local_name_length = read_u16(data, local_header + 26,
    "local header for '" .. name .. "'")
  local local_extra_length = read_u16(data, local_header + 28,
    "local header for '" .. name .. "'")

  local local_name = read_slice(data, local_header + 30,
    local_name_length, "local header name for '" .. name .. "'")
  if local_name ~= name then
    error("numlua.loadz: corrupt local header for '" .. name ..
      "' (member name mismatch)", 3)
  end
  if local_method ~= method then
    error("numlua.loadz: corrupt local header for '" .. name ..
      "' (compression method mismatch)", 3)
  end
  if bit.band(local_flags, 1) ~= 0 then
    error("numlua.loadz: encrypted ZIP entries are not supported ('" ..
      name .. "')", 3)
  end

  local local_extra_start = local_header + 30 + local_name_length
  local_compressed_size, local_uncompressed_size =
    local_zip64_sizes(data, local_extra_start, local_extra_length,
      local_compressed_size, local_uncompressed_size, name)

  local descriptor = bit.band(flags, 8) ~= 0
  if not descriptor then
    if local_crc ~= crc then
      error("numlua.loadz: CRC mismatch between local and central " ..
        "headers for '" .. name .. "'", 3)
    end
    if local_compressed_size ~= compressed_size or
        local_uncompressed_size ~= uncompressed_size then
      error("numlua.loadz: local header size mismatch for '" ..
        name .. "'", 3)
    end
  end

  local payload_start = local_header + 30 + local_name_length +
    local_extra_length
  if payload_start + compressed_size > central_start then
    error("numlua.loadz: truncated local data for '" .. name .. "'", 3)
  end
  return read_slice(data, payload_start, compressed_size,
    "local data for '" .. name .. "'")
end

local function parse_load_options(options)
  if options == nil then return nil end
  if type(options) ~= "table" then
    error("numlua.loadz: options must be a table or nil", 2)
  end
  for key in pairs(options) do
    if key ~= "allow_pickle" and key ~= "mmap_mode" and
        key ~= "max_header_size" and key ~= "fix_imports" and
        key ~= "encoding" then
      error("numlua.loadz: unknown option '" .. tostring(key) .. "'", 2)
    end
  end
  if options.allow_pickle ~= nil and
      type(options.allow_pickle) ~= "boolean" then
    error("numlua.loadz: allow_pickle must be a boolean or nil", 2)
  end
  if options.allow_pickle then
    error("numlua.loadz: pickled object arrays are not supported", 2)
  end
  if options.mmap_mode ~= nil then
    error("numlua.loadz: mmap_mode is not supported", 2)
  end
  if options.fix_imports ~= nil and
      type(options.fix_imports) ~= "boolean" then
    error("numlua.loadz: fix_imports must be a boolean or nil", 2)
  end
  if options.encoding ~= nil and type(options.encoding) ~= "string" then
    error("numlua.loadz: encoding must be a string or nil", 2)
  end
  return {
    allow_pickle = false,
    max_header_size = options.max_header_size,
  }
end

function M.loadz(path, options)
  local load_options = parse_load_options(options)
  local is_handle = archive_target(path, "loadz")
  local data, read_error
  if is_handle then
    -- Caller-owned handles are read from their current position and left
    -- open, matching save/load and the raw/text I/O entry points.
    data, read_error = path:read("*a")
    if data == nil then
      error("numlua.loadz: failed reading file handle: " ..
        tostring(read_error), 2)
    end
  else
    local handle, open_error = io.open(path, "rb")
    if handle == nil then
      error("numlua.loadz: cannot open '" .. path .. "': " ..
        tostring(open_error), 2)
    end
    data = handle:read("*a")
    local close_ok, close_error = handle:close()
    if data == nil then
      error("numlua.loadz: failed reading '" .. path .. "'", 2)
    end
    if not close_ok then
      error("numlua.loadz: cannot close '" .. path .. "': " ..
        tostring(close_error), 2)
    end
  end

  local eocd = find_eocd(data)
  if eocd == nil then
    if data:sub(1, 4) == "PK\003\004" or
        data:find("PK\001\002", 1, true) ~= nil then
      error("numlua.loadz: truncated ZIP archive (missing EOCD)", 2)
    end
    error("numlua.loadz: not a ZIP archive (no EOCD)", 2)
  end

  local disk_number = read_u16(data, eocd + 4, "EOCD")
  local central_disk = read_u16(data, eocd + 6, "EOCD")
  local entries_on_disk = read_u16(data, eocd + 8, "EOCD")
  local entries = read_u16(data, eocd + 10, "EOCD")
  local central_size = read_u32(data, eocd + 12, "EOCD")
  local central_offset = read_u32(data, eocd + 16, "EOCD")
  local comment_length = read_u16(data, eocd + 20, "EOCD")

  if eocd + 21 + comment_length > #data then
    error("numlua.loadz: truncated ZIP archive (incomplete EOCD comment)", 2)
  end

  -- ZIP64 archives put a locator immediately before the classic EOCD and a
  -- 64-bit EOCD record before that.  The classic fields hold 0xffff/0xffffffff
  -- sentinels; the real values live in the ZIP64 record.
  local zip64_start = nil
  if eocd >= 21 and data:sub(eocd - 20, eocd - 17) == "PK\006\007" then
    local locator = eocd - 20
    local locator_disk = read_u32(data, locator + 4, "ZIP64 EOCD locator")
    local record_offset = read_u64(data, locator + 8, "ZIP64 EOCD locator")
    local total_disks = read_u32(data, locator + 16, "ZIP64 EOCD locator")
    if locator_disk ~= 0 or total_disks ~= 1 then
      error("numlua.loadz: multi-disk ZIP archives are not supported", 2)
    end

    local record = record_offset + 1
    if record < 1 or record + 4 > locator or
        data:sub(record, record + 3) ~= "PK\006\006" then
      error("numlua.loadz: corrupt ZIP64 end-of-central-directory record", 2)
    end
    local record_size = read_u64(data, record + 4, "ZIP64 EOCD")
    if record_size < 44 or record + 12 + record_size > locator then
      error("numlua.loadz: corrupt ZIP64 end-of-central-directory record", 2)
    end
    local zip_disk = read_u32(data, record + 16, "ZIP64 EOCD")
    local zip_central_disk = read_u32(data, record + 20, "ZIP64 EOCD")
    local zip_entries_on_disk = read_u64(data, record + 24, "ZIP64 EOCD")
    local zip_entries = read_u64(data, record + 32, "ZIP64 EOCD")
    local zip_central_size = read_u64(data, record + 40, "ZIP64 EOCD")
    local zip_central_offset = read_u64(data, record + 48, "ZIP64 EOCD")
    if zip_disk ~= 0 or zip_central_disk ~= 0 or
        zip_entries_on_disk ~= zip_entries then
      error("numlua.loadz: multi-disk ZIP archives are not supported", 2)
    end
    entries = zip_entries
    central_size = zip_central_size
    central_offset = zip_central_offset
    zip64_start = record
  elseif entries == 0xffff or entries_on_disk == 0xffff or
      central_size == 0xffffffff or central_offset == 0xffffffff then
    error("numlua.loadz: ZIP64 archive is missing its locator", 2)
  elseif disk_number ~= 0 or central_disk ~= 0 or
      entries_on_disk ~= entries then
    error("numlua.loadz: multi-disk ZIP archives are not supported", 2)
  end

  local central_end = central_offset + central_size
  local directory_limit = zip64_start and (zip64_start - 1) or (eocd - 1)
  if central_end > #data or central_end > directory_limit then
    error("numlua.loadz: corrupt central directory", 2)
  end

  local position = central_offset + 1
  local result = {}
  for _ = 1, entries do
    if position + 45 > central_end then
      error("numlua.loadz: truncated central directory", 2)
    end
    if data:sub(position, position + 3) ~= "PK\001\002" then
      error("numlua.loadz: corrupt central directory", 2)
    end

    local flags = read_u16(data, position + 8, "central directory")
    local method = read_u16(data, position + 10, "central directory")
    local crc = read_u32(data, position + 16, "central directory")
    local compressed_size = read_u32(data, position + 20,
      "central directory")
    local uncompressed_size = read_u32(data, position + 24,
      "central directory")
    local name_length = read_u16(data, position + 28, "central directory")
    local extra_length = read_u16(data, position + 30, "central directory")
    local member_comment_length = read_u16(data, position + 32,
      "central directory")
    local start_disk = read_u16(data, position + 34, "central directory")
    local local_offset = read_u32(data, position + 42, "central directory")

    local record_end = position + 45 + name_length + extra_length +
      member_comment_length
    if record_end > central_end then
      error("numlua.loadz: truncated central directory", 2)
    end
    local name = read_slice(data, position + 46, name_length,
      "central directory name")
    if name == "" then
      error("numlua.loadz: corrupt central directory (empty name)", 2)
    end
    compressed_size, uncompressed_size, local_offset, start_disk =
      central_zip64_values(data, position + 46 + name_length, extra_length,
        compressed_size, uncompressed_size, local_offset, start_disk, name)
    if bit.band(flags, 1) ~= 0 then
      error("numlua.loadz: encrypted ZIP entries are not supported ('" ..
        name .. "')", 2)
    end
    if start_disk ~= 0 then
      error("numlua.loadz: multi-disk ZIP archives are not supported", 2)
    end
    if method ~= 0 and method ~= 8 then
      error(string.format(
        "numlua.loadz: unsupported compression method %d for '%s' " ..
        "(only stored and deflate are supported)", method, name), 2)
    end
    if method == 8 and load_zlib() == nil then
      error("numlua.loadz: deflate-compressed entry '" .. name ..
        "' requires " .. zlib_unavailable_reason(), 2)
    end

    local payload = member_bytes(data, name, central_offset + 1, method,
      flags, crc, compressed_size, uncompressed_size, local_offset)

    local raw
    if method == 0 then
      if compressed_size ~= uncompressed_size then
        error("numlua.loadz: stored entry '" .. name ..
          "' has mismatched compressed and uncompressed sizes", 2)
      end
      raw = payload
    else
      local inflated, inflate_error = inflate_raw(payload, uncompressed_size)
      if inflated == nil then
        error("numlua.loadz: cannot inflate entry '" .. name .. "': " ..
          tostring(inflate_error), 2)
      end
      raw = inflated
    end

    local actual_crc = crc32(raw)
    if actual_crc ~= crc then
      error(string.format(
        "numlua.loadz: CRC mismatch for entry '%s' (expected %s, got %s)",
        name, tostring(crc), tostring(actual_crc)), 2)
    end

    local temp = os.tmpname()
    local out, out_error = io.open(temp, "wb")
    if out == nil then
      error("numlua.loadz: cannot create temporary file: " ..
        tostring(out_error), 2)
    end
    local wrote, write_error = out:write(raw)
    local closed, close_write_error = out:close()
    if wrote == nil then
      os.remove(temp)
      error("numlua.loadz: cannot write temporary member '" .. name ..
        "': " .. tostring(write_error), 2)
    end
    if not closed then
      os.remove(temp)
      error("numlua.loadz: cannot close temporary member '" .. name ..
        "': " .. tostring(close_write_error), 2)
    end

    local ok, tensor = pcall(npy.load, temp, load_options)
    local removed, remove_error = os.remove(temp)
    if not ok then
      error("numlua.loadz: invalid .npy member '" .. name .. "': " ..
        tostring(tensor), 2)
    end
    if not removed then
      error("numlua.loadz: cannot remove temporary file: " ..
        tostring(remove_error), 2)
    end

    local key = name:gsub("%.npy$", "")
    result[key] = tensor
    position = record_end + 1
  end

  if position - 1 ~= central_end then
    error("numlua.loadz: corrupt central directory " ..
      "(entry count/size mismatch)", 2)
  end
  return result
end

return M
