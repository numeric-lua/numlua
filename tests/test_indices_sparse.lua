--
-- indices sparse option.
--

local numlua = require("numlua")

test("indices sparse returns one tensor per dimension", function()
  local first, second = numlua.indices({ 2, 3 }, { sparse = true })
  assert_shape(first, { 2, 1 })
  assert_shape(second, { 1, 3 })
end)

test("indices sparse preserves coordinate values", function()
  local first, second = numlua.indices({ 2, 2 }, { sparse = true })
  assert_tensor(first, { { 1 }, { 2 } })
  assert_tensor(second, { { 1, 2 } })
end)

test("indices sparse supports dtype", function()
  local first, second = numlua.indices({ 2, 2 }, {
    sparse = true, dtype = "int32",
  })
  assert_eq(first:dtype(), "int32")
  assert_eq(second:dtype(), "int32")
end)

test("indices dense remains a stacked tensor", function()
  local grid = numlua.indices({ 2, 3 })
  assert_shape(grid, { 2, 2, 3 })
end)

test("indices validates sparse", function()
  assert_error(function()
    numlua.indices({ 2 }, { sparse = 1 })
  end, "sparse")
  assert_error(function()
    numlua.indices({ 2 }, { sparse = true, nope = true })
  end, "unknown")
end)
