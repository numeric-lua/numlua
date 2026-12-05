--
-- Text I/O encoding aliases and genfromtxt options.
--

local numlua = require("numlua")

local path = TMPDIR .. "/text-options.txt"

test("loadtxt accepts an encoding option", function()
  assert_true(numlua.savetxt(path, numlua.array({ 1, 2 })))
  assert_tensor(numlua.loadtxt(path, { encoding = "UTF-8" }), { 1, 2 })
  assert_error(function()
    numlua.loadtxt(path, { encoding = 1 })
  end, "encoding")
end)

test("savetxt accepts an encoding option", function()
  assert_true(numlua.savetxt(path, numlua.array({ 3, 4 }), {
    encoding = "UTF-8",
  }))
  assert_tensor(numlua.loadtxt(path), { 3, 4 })
  assert_error(function()
    numlua.savetxt(path, numlua.zeros(1), { encoding = "" })
  end, "encoding")
end)

test("genfromtxt accepts an encoding option", function()
  assert_true(numlua.savetxt(path, numlua.array({ 5, 6 })))
  assert_tensor(numlua.genfromtxt(path, { encoding = "UTF-8" }), { 5, 6 })
end)

test("genfromtxt accepts skiprows as a skip_header alias", function()
  local handle = assert(io.open(path, "w"))
  handle:write("header\n7\n8\n")
  handle:close()
  assert_tensor(numlua.genfromtxt(path, { skiprows = 1 }), { 7, 8 })
  assert_error(function()
    numlua.genfromtxt(path, { skiprows = 1, skip_header = 1 })
  end, "cannot be combined")
end)

test("genfromtxt supports autostrip", function()
  local handle = assert(io.open(path, "w"))
  handle:write('" 1 "," 2 "\n" 3 "," 4 "\n')
  handle:close()
  assert_tensor(numlua.genfromtxt(path, {
    delimiter = ",", quotechar = '"', autostrip = true,
  }), { { 1, 2 }, { 3, 4 } })
  assert_error(function()
    numlua.genfromtxt(path, { autostrip = 1 })
  end, "autostrip")
end)
