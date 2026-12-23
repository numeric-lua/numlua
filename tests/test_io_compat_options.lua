--
-- Compatibility options for load/loadz/fromfile/loadtxt/genfromtxt.
--

local numlua = require("numlua")

test("load accepts fix_imports/encoding compatibility options", function()
  local path = TMPDIR .. "/io-compat-load.npy"
  numlua.save(path, { 1, 2, 3 })
  local values = numlua.load(path, { fix_imports = false,
    encoding = "UTF-8" })
  assert_tensor(values, { 1, 2, 3 })
  assert_error(function()
    numlua.load(path, { fix_imports = "no" })
  end, "boolean")
  assert_error(function()
    numlua.load(path, { encoding = 1 })
  end, "string")
end)

test("loadz accepts fix_imports/encoding compatibility options", function()
  local path = TMPDIR .. "/io-compat-loadz.npz"
  numlua.savez(path, { a = { 1, 2 }, b = { 3 } })
  local values = numlua.loadz(path, { fix_imports = true,
    encoding = "ASCII", max_header_size = 10000 })
  assert_tensor(values.a, { 1, 2 })
  assert_tensor(values.b, { 3 })
  assert_error(function()
    numlua.loadz(path, { fix_imports = 1 })
  end, "boolean")
  assert_error(function()
    numlua.loadz(path, { encoding = false })
  end, "string")
end)

test("fromfile accepts like compatibility option", function()
  local path = TMPDIR .. "/io-compat-fromfile.bin"
  numlua.tofile(path, numlua.array({ 4, 5, 6 }, { dtype = "int32" }))
  local values = numlua.fromfile(path, { dtype = "int32", like = {} })
  assert_tensor(values, { 4, 5, 6 })
  assert_error(function()
    numlua.fromfile(path, { dtype = "int32", like = 1 })
  end, "table or nil")
end)

test("loadtxt accepts like compatibility option", function()
  local path = TMPDIR .. "/io-compat-loadtxt.txt"
  local handle = assert(io.open(path, "w"))
  handle:write("1 2\n3 4\n")
  handle:close()
  local values = numlua.loadtxt(path, { like = numlua })
  assert_tensor(values, { { 1, 2 }, { 3, 4 } })
  assert_error(function()
    numlua.loadtxt(path, { like = 1 })
  end, "table or nil")
end)

test("genfromtxt accepts like compatibility option", function()
  local path = TMPDIR .. "/io-compat-genfromtxt.txt"
  local handle = assert(io.open(path, "w"))
  handle:write("1,2\n3,4\n")
  handle:close()
  local values = numlua.genfromtxt(path, { delimiter = ",", like = {} })
  assert_tensor(values, { { 1, 2 }, { 3, 4 } })
  assert_error(function()
    numlua.genfromtxt(path, { delimiter = ",", like = "bad" })
  end, "table or nil")
end)
