--
-- setxor1d return_indices.
--

local numlua = require("numlua")

test("setxor1d returns concatenated source indices", function()
  local values, indices = numlua.setxor1d(
    numlua.array({ 1, 2 }, { dtype = "int64" }),
    numlua.array({ 2, 3 }, { dtype = "int64" }), false, true)
  assert_tensor(values, { 1, 3 })
  assert_tensor(indices, { 1, 4 })
end)

test("setxor1d indices point into the left input", function()
  local _, indices = numlua.setxor1d(
    numlua.array({ 4, 1 }, { dtype = "int64" }),
    numlua.array({ 1 }, { dtype = "int64" }), false, true)
  assert_eq(indices:get(1), 1)
end)

test("setxor1d indices point into the right input", function()
  local _, indices = numlua.setxor1d(
    numlua.array({ 1 }, { dtype = "int64" }),
    numlua.array({ 2, 3 }, { dtype = "int64" }), false, true)
  assert_eq(indices:get(1), 1)
  assert_eq(indices:get(2), 2)
  assert_eq(indices:get(3), 3)
end)

test("setxor1d combines return_indices with assume_unique", function()
  local values, indices = numlua.setxor1d(
    numlua.array({ 2, 1 }, { dtype = "int64" }),
    numlua.array({ 1, 3 }, { dtype = "int64" }), true, true)
  assert_tensor(values, { 2, 3 })
  assert_tensor(indices, { 1, 4 })
end)

test("setxor1d validates return_indices", function()
  assert_error(function()
    numlua.setxor1d(numlua.zeros(1), numlua.zeros(1), false, 1)
  end, "return_indices")
end)
