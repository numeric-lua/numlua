--
-- genfromtxt named columns.
--

local numlua = require("numlua")

test("genfromtxt returns named column tables", function()
  local file = TMPDIR .. "/names.csv"
  local handle = assert(io.open(file, "w"))
  handle:write("1,2\n3,4\n")
  handle:close()
  local table_values = numlua.genfromtxt(file, {
    delimiter = ",", dtype = "int64", names = true,
  })
  assert_tensor(table_values.f0, { 1, 3 })
  assert_tensor(table_values.f1, { 2, 4 })
  local named = numlua.genfromtxt(file, {
    delimiter = ",", dtype = "int64", names = { "a", "b" },
  })
  assert_tensor(named.a, { 1, 3 })
  assert_tensor(named.b, { 2, 4 })
  assert_error(function()
    numlua.genfromtxt(file, { delimiter = ",", names = { "a" } })
  end, "entries")
  assert_error(function()
    numlua.genfromtxt(file, { delimiter = ",", names = { "a", "a" } })
  end, "duplicate")
  assert_error(function()
    numlua.genfromtxt(file, { delimiter = ",", names = true,
      unpack = true })
  end, "unpack")
  os.remove(file)
end)
