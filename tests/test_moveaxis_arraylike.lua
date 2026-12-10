--
-- Array-like inputs for moveaxis.
--

local numlua = require("numlua")

test("moveaxis accepts a table", function()
  assert_shape(numlua.moveaxis({ { 1, 2 }, { 3, 4 } }, 1, 2), { 2, 2 })
end)

test("moveaxis accepts table axes", function()
  assert_shape(numlua.moveaxis({ { 1, 2, 3 }, { 4, 5, 6 } },
    { 1, 2 }, { 2, 1 }), { 3, 2 })
end)

test("moveaxis accepts a 3-D table", function()
  local values = { { { 1, 2 }, { 3, 4 } }, { { 5, 6 }, { 7, 8 } } }
  assert_shape(numlua.moveaxis(values, 3, 1), { 2, 2, 2 })
end)

test("moveaxis accepts a tensor through the same path", function()
  local values = numlua.arange(1, 9):reshape(2, 2, 2)
  assert_shape(numlua.moveaxis(values, 1, 3), { 2, 2, 2 })
end)

test("moveaxis validates array-like inputs", function()
  assert_error(function() numlua.moveaxis("x", 1, 1) end, "tensor, table")
  assert_error(function() numlua.moveaxis({ "x" }, 1, 1) end, "not numeric")
end)
