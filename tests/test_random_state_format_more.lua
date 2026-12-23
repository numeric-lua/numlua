--
-- random get_state/set_state, format.read_array/isfileobj, lib.npyio aliases.
--

local numlua = require("numlua")
local format = numlua.lib.format

test("random.get_state/set_state replay the sequence", function()
  numlua.random.seed(2024)
  local state = numlua.random.get_state()
  assert_eq(state.algorithm, "xorshift32")
  assert_true(type(state.state) == "number" and state.state > 0)
  local first = numlua.random.random({ 4 }):totable()
  numlua.random.set_state(state)
  local second = numlua.random.random({ 4 }):totable()
  assert_near(first, second, 0)
  assert_error(function() numlua.random.set_state(1) end, "state table")
  assert_error(function() numlua.random.set_state({ state = 0 }) end,
    "4294967295")
  assert_error(function() numlua.random.set_state({ state = -1 }) end,
    "4294967295")
  numlua.random.seed(-7)
  assert_true(numlua.random.random():item() >= 0)
end)

test("format.read_array reads paths and handles", function()
  local path = TMPDIR .. "/format-read-array.npy"
  local t = numlua.array({ { 1, 2 }, { 3, 4 } }, { dtype = "int32" })
  format.write_array(path, t)
  local from_path = format.read_array(path)
  assert_tensor(from_path, { { 1, 2 }, { 3, 4 } })
  local handle = assert(io.open(path, "rb"))
  local from_handle = format.read_array(handle)
  handle:close()
  assert_tensor(from_handle, { { 1, 2 }, { 3, 4 } })
  assert_error(function()
    format.read_array(path, { max_header_size = 4 })
  end, "exceeds max_header_size")
end)

test("format.isfileobj recognizes file handles and duck types", function()
  local path = TMPDIR .. "/format-isfileobj.npy"
  local handle = assert(io.open(path, "wb"))
  assert_eq(format.isfileobj(handle), true)
  handle:close()
  assert_eq(format.isfileobj(handle), false)
  assert_eq(format.isfileobj(path), false)
  assert_eq(format.isfileobj({ read = function() end,
    write = function() end }), true)
  assert_eq(format.isfileobj({ read = function() end }), false)
end)

test("lib.npyio exposes IO function aliases", function()
  assert_eq(numlua.lib.npyio.load, numlua.load)
  assert_eq(numlua.lib.npyio.save, numlua.save)
  assert_eq(numlua.lib.npyio.loadz, numlua.loadz)
  assert_eq(numlua.lib.npyio.genfromtxt, numlua.genfromtxt)
  local path = TMPDIR .. "/npyio-alias.npy"
  numlua.lib.npyio.save(path, { 1, 2, 3 })
  assert_tensor(numlua.lib.npyio.load(path), { 1, 2, 3 })
end)
