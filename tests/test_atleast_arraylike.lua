--
-- Array-like inputs for atleast_*.
--

local numlua = require("numlua")

test("atleast_1d accepts a table", function()
  assert_tensor(numlua.atleast_1d({ 1, 2, 3 }), { 1, 2, 3 })
end)

test("atleast_2d accepts a number", function()
  assert_shape(numlua.atleast_2d(5), { 1, 1 })
  assert_eq(numlua.atleast_2d(5):get(1, 1), 5)
end)

test("atleast_3d accepts a matrix table", function()
  assert_shape(numlua.atleast_3d({ { 1, 2 }, { 3, 4 } }), { 2, 2, 1 })
end)

test("atleast_* accept mixed inputs", function()
  local a, b = numlua.atleast_2d({ 1, 2 }, 3)
  assert_shape(a, { 1, 2 })
  assert_shape(b, { 1, 1 })
end)

test("atleast_* reject non-numeric inputs", function()
  assert_error(function() numlua.atleast_1d("x") end, "tensors, tables")
  assert_error(function() numlua.atleast_1d({ "x" }) end, "not numeric")
end)
