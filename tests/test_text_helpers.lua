--
-- recfromcsv and text-helper encoding options.
--

local numlua = require("numlua")

local path = TMPDIR .. "/recfromcsv.csv"

test("recfromcsv reads a header and comma delimiter", function()
  local handle = assert(io.open(path, "w"))
  handle:write("left,right\n1,2\n3,4\n")
  handle:close()
  local values = numlua.recfromcsv(path)
  assert_tensor(values.left, { 1, 3 })
  assert_tensor(values.right, { 2, 4 })
end)

test("recfromcsv accepts overrides", function()
  local handle = assert(io.open(path, "w"))
  handle:write("a;b\n5;6\n")
  handle:close()
  local values = numlua.recfromcsv(path, {
    delimiter = ";", names = { "a", "b" }, skip_header = 1,
  })
  assert_tensor(values.a, { 5 })
  assert_tensor(values.b, { 6 })
end)

test("fromstring accepts an encoding option", function()
  assert_tensor(numlua.fromstring("1 2 3", "int64", nil, " ",
    { encoding = "UTF-8" }), { 1, 2, 3 })
end)

test("fromregex accepts an encoding option", function()
  local handle = assert(io.open(path, "w"))
  handle:write("a=1 b=2")
  handle:close()
  assert_tensor(numlua.fromregex(path, "=(%d+)", "int64", nil,
    { encoding = "UTF-8" }), { 1, 2 })
end)

test("text helpers validate encoding options", function()
  assert_error(function() numlua.fromstring("1", "int64", nil, " ",
    { encoding = 1 }) end, "encoding")
  assert_error(function() numlua.fromregex("1", "(%d)", "int64", nil,
    { nope = true }) end, "unknown")
  assert_error(function() numlua.recfromcsv(path, { nope = true }) end,
    "unknown")
end)
