--
-- N-D lexsort.
--

local numlua = require("numlua")

test("lexsort keeps 1-D behavior", function()
  local indices = numlua.lexsort({
    numlua.array({ 1, 2, 1 }, { dtype = "int64" }),
    numlua.array({ 9, 8, 7 }, { dtype = "int64" }),
  })
  assert_tensor(indices, { 3, 2, 1 })
end)

test("lexsort defaults to the last axis", function()
  local indices = numlua.lexsort({
    numlua.zeros(2, 3, { dtype = "int64" }),
    numlua.array({ { 3, 2, 1 }, { 6, 5, 4 } }, { dtype = "int64" }),
  })
  assert_tensor(indices, { { 3, 2, 1 }, { 3, 2, 1 } })
end)

test("lexsort supports an explicit axis", function()
  local indices = numlua.lexsort({
    numlua.zeros(2, 3, { dtype = "int64" }),
    numlua.array({ { 3, 2, 1 }, { 6, 5, 4 } }, { dtype = "int64" }),
  }, 1)
  assert_tensor(indices, { { 1, 1, 1 }, { 2, 2, 2 } })
end)

test("lexsort supports negative axes", function()
  local indices = numlua.lexsort({
    numlua.zeros(2, 3, { dtype = "int64" }),
    numlua.array({ { 3, 2, 1 }, { 6, 5, 4 } }, { dtype = "int64" }),
  }, -1)
  assert_tensor(indices, { { 3, 2, 1 }, { 3, 2, 1 } })
end)

test("lexsort validates shapes and axes", function()
  assert_error(function()
    numlua.lexsort({ numlua.zeros(2), numlua.zeros(3) })
  end, "same shape")
  assert_error(function() numlua.lexsort({ numlua.zeros(2) }, 0) end,
    "axis")
  assert_error(function() numlua.lexsort({ numlua.zeros(2) }, 2) end,
    "range")
end)
