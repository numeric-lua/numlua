--
-- Array-like inputs for index/string helpers.
--

local numlua = require("numlua")

test("diag_indices_from accepts a table", function()
  local rows, cols = numlua.diag_indices_from({ { 1, 2 }, { 3, 4 } })
  assert_tensor(rows, { 1, 2 })
  assert_tensor(cols, { 1, 2 })
end)

test("tril_indices_from accepts a table", function()
  local rows, cols = numlua.tril_indices_from({ { 1, 2 }, { 3, 4 } })
  assert_tensor(rows, { 1, 2, 2 })
  assert_tensor(cols, { 1, 1, 2 })
end)

test("triu_indices_from accepts a table", function()
  local rows, cols = numlua.triu_indices_from({ { 1, 2 }, { 3, 4 } })
  assert_tensor(rows, { 1, 1, 2 })
  assert_tensor(cols, { 1, 2, 2 })
end)

test("array2string accepts a table", function()
  assert_eq(numlua.array2string({ 1, 2 }), "[1 2]")
end)

test("array_repr accepts a table", function()
  assert_eq(numlua.array_repr({ 1, 2 }), "array([1 2])")
end)
