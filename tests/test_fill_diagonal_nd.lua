--
-- N-D and wrapped fill_diagonal.
--

local numlua = require("numlua")

test("fill_diagonal supports 3-D batches", function()
  local values = numlua.zeros(2, 2, 3, { dtype = "int64" })
  numlua.fill_diagonal(values, 5)
  assert_eq(values:get(1, 1, 1), 5)
  assert_eq(values:get(1, 2, 2), 5)
  assert_eq(values:get(2, 1, 1), 5)
  assert_eq(values:get(2, 2, 2), 5)
  assert_eq(values:get(1, 1, 2), 0)
end)

test("fill_diagonal supports 4-D batches", function()
  local values = numlua.zeros(1, 2, 2, 2, { dtype = "int64" })
  numlua.fill_diagonal(values, 7)
  assert_eq(values:get(1, 1, 1, 1), 7)
  assert_eq(values:get(1, 2, 2, 2), 7)
end)

test("fill_diagonal wraps tall matrices", function()
  local values = numlua.zeros(4, 2, { dtype = "int64" })
  numlua.fill_diagonal(values, 3, true)
  assert_eq(values:get(1, 1), 3)
  assert_eq(values:get(2, 2), 3)
  assert_eq(values:get(3, 1), 3)
  assert_eq(values:get(4, 2), 3)
end)

test("fill_diagonal wraps batched matrices", function()
  local values = numlua.zeros(2, 3, 2, { dtype = "int64" })
  numlua.fill_diagonal(values, 4, true)
  assert_eq(values:get(1, 3, 1), 4)
  assert_eq(values:get(2, 3, 1), 4)
end)

test("fill_diagonal validates rank and wrap", function()
  assert_error(function() numlua.fill_diagonal(numlua.zeros(2), 1) end,
    "2-D")
  assert_error(function()
    numlua.fill_diagonal(numlua.zeros(2, 2), 1, 1)
  end, "wrap")
end)
