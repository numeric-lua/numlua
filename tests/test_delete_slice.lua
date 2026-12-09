--
-- slice objects for delete.
--

local numlua = require("numlua")

test("delete removes a flat slice", function()
  local values = numlua.array({ 1, 2, 3, 4, 5 }, { dtype = "int64" })
  assert_tensor(numlua.delete(values, numlua.slice(2, 3)), { 1, 4, 5 })
end)

test("delete removes an axis slice", function()
  local values = numlua.array({ { 1, 2, 3 }, { 4, 5, 6 } },
    { dtype = "int64" })
  assert_tensor(numlua.delete(values, numlua.slice(1, 2), 2),
    { { 3 }, { 6 } })
end)

test("delete honors a slice step", function()
  local values = numlua.array({ 1, 2, 3, 4, 5 }, { dtype = "int64" })
  assert_tensor(numlua.delete(values, numlua.slice(1, 5, 2)), { 2, 4 })
end)

test("delete normalizes negative slice bounds", function()
  local values = numlua.array({ 1, 2, 3, 4, 5 }, { dtype = "int64" })
  assert_tensor(numlua.delete(values, numlua.slice(-2, -1)), { 1, 2, 3 })
end)

test("slice validates arguments", function()
  assert_error(function() numlua.slice(1, 2, 0) end, "step")
  assert_error(function() numlua.slice(1.5, 2) end, "start")
  assert_error(function()
    numlua.delete(numlua.zeros(3), numlua.slice(1, 4))
  end, "out of range")
end)
