--
-- genfromtxt header names, sanitization, and aliases.
--

local numlua = require("numlua")

local path = TMPDIR .. "/header-names.csv"

local function write(contents)
  local handle = assert(io.open(path, "w"))
  handle:write(contents)
  handle:close()
end

test("names=true reads the header row", function()
  write("left,right\n1,2\n3,4\n")
  local values = numlua.genfromtxt(path, {
    delimiter = ",", dtype = "int64", names = true,
  })
  assert_tensor(values.left, { 1, 3 })
  assert_tensor(values.right, { 2, 4 })
end)

test("header names delete default characters", function()
  write("a b,c-d\n1,2\n")
  local values = numlua.genfromtxt(path, {
    delimiter = ",", dtype = "int64", names = true,
  })
  assert_tensor(values.a_b, { 1 })
  assert_tensor(values.cd, { 2 })
end)

test("header names honor replace_space and deletechars", function()
  write("a b,c-d\n1,2\n")
  local values = numlua.genfromtxt(path, {
    delimiter = ",", dtype = "int64", names = true,
    deletechars = "", replace_space = "-",
  })
  assert_tensor(values["a-b"], { 1 })
  assert_tensor(values["c-d"], { 2 })
  assert_error(function()
    numlua.genfromtxt(path, { delimiter = ",", names = true,
      deletechars = 1 })
  end, "deletechars")
end)

test("ndfromtxt aliases genfromtxt", function()
  write("x,y\n5,6\n")
  local values = numlua.ndfromtxt(path, {
    delimiter = ",", dtype = "int64", names = true,
  })
  assert_tensor(values.x, { 5 })
  assert_tensor(values.y, { 6 })
end)

test("recfromtxt aliases genfromtxt", function()
  write("x,y\n7,8\n")
  local values = numlua.recfromtxt(path, {
    delimiter = ",", dtype = "int64", names = true,
  })
  assert_tensor(values.x, { 7 })
  assert_tensor(values.y, { 8 })
end)
