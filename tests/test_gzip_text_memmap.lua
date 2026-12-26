--
-- Gzip text I/O (.gz) and top-level memmap compatibility alias.
--

local numlua = require("numlua")
local npz = require("numlua.npz")

local function have_zlib()
  return npz.zlib_available()
end

local function write_gzip(path, text)
  local bytes, err = npz.gzip_compress(text)
  assert(bytes ~= nil, err)
  local handle = assert(io.open(path, "wb"))
  assert(handle:write(bytes))
  assert(handle:close())
end

test("loadtxt reads gzip-compressed text paths", function()
  local path = TMPDIR .. "/loadtxt-data.txt.gz"
  if have_zlib() then
    write_gzip(path, "1 2\n3 4\n")
    local loaded = numlua.loadtxt(path, { dtype = "float64" })
    assert_tensor(loaded, { { 1, 2 }, { 3, 4 } })
  else
    local handle = assert(io.open(path, "wb"))
    handle:write("1 2\n")
    handle:close()
    assert_error(function()
      numlua.loadtxt(path)
    end, "zlib")
  end
end)

test("genfromtxt reads gzip-compressed text paths", function()
  local path = TMPDIR .. "/genfromtxt-data.txt.gz"
  if have_zlib() then
    write_gzip(path, "5,6\n7,8\n")
    local loaded = numlua.genfromtxt(path, { delimiter = ",",
      dtype = "float64" })
    assert_tensor(loaded, { { 5, 6 }, { 7, 8 } })
  else
    local handle = assert(io.open(path, "wb"))
    handle:write("5,6\n")
    handle:close()
    assert_error(function()
      numlua.genfromtxt(path, { delimiter = "," })
    end, "zlib")
  end
end)

test("fromregex reads gzip-compressed text paths", function()
  local path = TMPDIR .. "/fromregex-data.txt.gz"
  if have_zlib() then
    write_gzip(path, "10 20 30\n")
    local values = numlua.fromregex(path, "(%d+)")
    assert_tensor(values, { 10, 20, 30 })
  else
    local handle = assert(io.open(path, "wb"))
    handle:write("10 20\n")
    handle:close()
    assert_error(function()
      numlua.fromregex(path, "(%d+)")
    end, "zlib")
  end
end)

test("savetxt writes gzip-compressed text paths", function()
  local path = TMPDIR .. "/savetxt-data.txt.gz"
  local values = numlua.array({ { 1, 2 }, { 3, 4 } },
    { dtype = "float64" })
  if have_zlib() then
    assert_eq(numlua.savetxt(path, values), true)
    local handle = assert(io.open(path, "rb"))
    local bytes = handle:read("*a")
    handle:close()
    local text, err = npz.gzip_decompress(bytes)
    assert(text ~= nil, err)
    assert_true(text:find("1 2", 1, true) ~= nil)
    assert_tensor(numlua.loadtxt(path, { dtype = "float64" }),
      { { 1, 2 }, { 3, 4 } })
  else
    assert_error(function()
      numlua.savetxt(path, values)
    end, "zlib")
  end
end)

test("top-level memmap mirrors open_memmap", function()
  local path = TMPDIR .. "/top-level-memmap.npy"
  local created = numlua.memmap(path, {
    mode = "w+", dtype = "int32", shape = { 2, 3 },
  })
  assert_shape(created, { 2, 3 })
  assert_eq(created:dtype(), "int32")
  local loaded = numlua.memmap(path, { mode = "r" })
  assert_shape(loaded, { 2, 3 })
  assert_eq(loaded:sum():item(), 0)
  numlua.save(path, numlua.array({ 9, 10 }, { dtype = "float64" }))
  assert_tensor(numlua.memmap(path), { 9, 10 })
  assert_error(function()
    numlua.memmap(path, { mode = "bad" })
  end, "mode must be")
end)
