--
-- fromregex multiple capture groups.
--

local numlua = require("numlua")

test("fromregex returns a matrix for multiple captures", function()
  local file = TMPDIR .. "/fromregex-multi.txt"
  local handle = assert(io.open(file, "w"))
  handle:write("x=1,y=2\nx=3,y=4\n")
  handle:close()
  assert_tensor(numlua.fromregex(file, "x=(%d+),y=(%d+)",
    { "int64", "int64" }), { { 1, 2 }, { 3, 4 } })
  assert_tensor(numlua.fromregex(file, "x=(%d+),y=(%d+)",
    { "int64", "int64" }, 1), { { 1, 2 } })
  assert_error(function()
    numlua.fromregex(file, "x=(%d+),y=(%d+)", { "int64", "float64" })
  end, "match")
  assert_error(function()
    numlua.fromregex(file, "x=(%d+)", { "int64", "int64" })
  end, "capture")
  os.remove(file)
end)
