--
-- savetxt poly1d, frombuffer/fromiter/fromstring like, and open_memmap.
--

local numlua = require("numlua")
local format = numlua.lib.format

test("savetxt accepts poly1d inputs", function()
  local path = TMPDIR .. "/poly1d-savetxt.txt"
  local p = numlua.poly1d({ 3, 4, 5 })
  assert_eq(numlua.savetxt(path, p), true)
  local loaded = numlua.loadtxt(path, { dtype = "float64" })
  assert_tensor(loaded, { 3, 4, 5 })
end)

test("frombuffer accepts like option", function()
  local buffer = numlua.tobytes(
    numlua.array({ 1, 2, 3 }, { dtype = "int32" }))
  assert_tensor(numlua.frombuffer(buffer, "int32", -1, 0, {}),
    { 1, 2, 3 })
  assert_error(function()
    numlua.frombuffer(buffer, "int32", -1, 0, 1)
  end, "table or nil")
end)

test("fromiter accepts like option", function()
  local values = { 10, 20, 30 }
  local index = 0
  local function next_value()
    index = index + 1
    return values[index]
  end
  assert_tensor(numlua.fromiter(next_value, "int64", -1, {}),
    { 10, 20, 30 })
  assert_error(function()
    local function empty() return nil end
    numlua.fromiter(empty, "int64", -1, "bad")
  end, "table or nil")
end)

test("fromstring accepts like in binary and text modes", function()
  local buffer = numlua.tobytes(
    numlua.array({ 7, 8 }, { dtype = "int32" }))
  assert_tensor(numlua.fromstring(buffer, "int32", -1, "", { like = {} }),
    { 7, 8 })
  assert_tensor(numlua.fromstring("1,2", "int32", -1, ",",
    { encoding = "ASCII", like = {} }), { 1, 2 })
  assert_error(function()
    numlua.fromstring(buffer, "int32", -1, "", { like = 1 })
  end, "table or nil")
  assert_error(function()
    numlua.fromstring("1,2", "int32", -1, ",", { like = 1 })
  end, "table or nil")
end)

test("open_memmap eager compatibility wrapper", function()
  local path = TMPDIR .. "/open-memmap.npy"
  local created = format.open_memmap(path, {
    mode = "w+", dtype = "int32", shape = { 2, 2 },
  })
  assert_shape(created, { 2, 2 })
  assert_eq(created:dtype(), "int32")
  assert_eq(created:sum():item(), 0)
  local loaded = format.open_memmap(path, { mode = "r" })
  assert_shape(loaded, { 2, 2 })
  assert_eq(loaded:sum():item(), 0)
  assert_eq(format.open_memmap(path, { mode = "c" }):numel(), 4)
  local saved = numlua.array({ 5, 6 }, { dtype = "float64" })
  numlua.save(path, saved)
  local reopened = format.open_memmap(path)
  assert_tensor(reopened, { 5, 6 })
  assert_error(function()
    format.open_memmap(path, { mode = "bad" })
  end, "mode must be")
  assert_error(function()
    format.open_memmap(path, { mode = "w+" })
  end, "shape is required")
  assert_error(function()
    format.open_memmap(path, { fortran_order = true })
  end, "fortran_order")
  local handle = assert(io.open(path, "rb"))
  local ok, err = pcall(function() format.open_memmap(handle) end)
  handle:close()
  assert_true(not ok)
  assert_true(tostring(err):find("file handles", 1, true) ~= nil)
end)
