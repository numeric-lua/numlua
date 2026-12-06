--
-- return_indices for set helpers.
--

local numlua = require("numlua")

test("intersect1d returns left indices", function()
  local values, left = numlua.intersect1d(
    numlua.array({ 3, 1, 2 }, { dtype = "int64" }),
    numlua.array({ 2, 3 }, { dtype = "int64" }), false, true)
  assert_tensor(values, { 2, 3 })
  assert_tensor(left, { 3, 1 })
end)

test("intersect1d returns right indices", function()
  local _, _, right = numlua.intersect1d(
    numlua.array({ 3, 1, 2 }, { dtype = "int64" }),
    numlua.array({ 2, 3 }, { dtype = "int64" }), false, true)
  assert_tensor(right, { 1, 2 })
end)

test("setdiff1d returns left indices", function()
  local values, left = numlua.setdiff1d(
    numlua.array({ 3, 1, 2 }, { dtype = "int64" }),
    numlua.array({ 2 }, { dtype = "int64" }), false, true)
  assert_tensor(values, { 1, 3 })
  assert_tensor(left, { 2, 1 })
end)

test("return_indices combines with assume_unique", function()
  local values, left = numlua.setdiff1d(
    numlua.array({ 3, 3, 1 }, { dtype = "int64" }),
    numlua.array({ 1 }, { dtype = "int64" }), true, true)
  assert_tensor(values, { 3, 3 })
  assert_tensor(left, { 1, 1 })
end)

test("set helpers validate return_indices", function()
  assert_error(function()
    numlua.intersect1d(numlua.zeros(1), numlua.zeros(1), false, 1)
  end, "return_indices")
  assert_error(function()
    numlua.setdiff1d(numlua.zeros(1), numlua.zeros(1), false, "yes")
  end, "return_indices")
end)
