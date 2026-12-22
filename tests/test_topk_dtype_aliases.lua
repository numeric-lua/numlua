--
-- top_k and dtype metadata aliases.
--

local numlua = require("numlua")

test("top_k returns largest and smallest with indices", function()
  local values, indices = numlua.top_k({ 3, 1, 4, 2 }, 2)
  assert_tensor(values, { 4, 3 })
  assert_tensor(indices, { 3, 1 })
  local small, small_idx = numlua.top_k({ 3, 1, 4, 2 }, 2,
    { mode = "smallest" })
  assert_tensor(small, { 1, 2 })
  assert_tensor(small_idx, { 2, 4 })
end)

test("top_k works along axes", function()
  local values, indices = numlua.top_k(
    { { 1, 9, 3 }, { 8, 2, 7 } }, 2, { axis = 2 })
  assert_tensor(values, { { 9, 3 }, { 8, 7 } })
  assert_tensor(indices, { { 2, 3 }, { 1, 3 } })
  local col_values, col_indices = numlua.top_k(
    { { 1, 9, 3 }, { 8, 2, 7 } }, 1, { axis = 1, sorted = false })
  assert_tensor(col_values, { { 8, 9, 7 } })
  assert_tensor(col_indices, { { 2, 1, 2 } })
end)

test("top_k handles k=0 and validates", function()
  local values, indices = numlua.top_k({ 1, 2 }, 0)
  assert_shape(values, { 0 })
  assert_shape(indices, { 0 })
  assert_error(function() numlua.top_k({ 1, 2 }, -1) end, "non-negative")
  assert_error(function() numlua.top_k({ 1, 2 }, 3) end, "exceed")
  assert_error(function() numlua.top_k({ 1, 2 }, 1, { mode = "bad" }) end,
    "largest")
end)

test("scalar dtype aliases and typecodes are exposed", function()
  assert_eq(numlua.float32, "float32")
  assert_eq(numlua.double, "float64")
  assert_eq(numlua.int_, "int64")
  assert_eq(numlua.bool_, "bool")
  assert_eq(numlua.dtype(numlua.array({ 1 }, { dtype = numlua.float64 })),
    "float64")
  assert_eq(numlua.typecodes.Float, "efd")
  assert_eq(numlua.sctypeDict.double, "float64")
end)

test("dtype category aliases work with issubdtype/isdtype", function()
  assert_eq(numlua.floating, "floating")
  assert_eq(numlua.integer, "integer")
  assert_true(numlua.issubdtype("float32", numlua.floating))
  assert_true(numlua.issubdtype("int16", numlua.integer))
  assert_true(numlua.isdtype("int16", "signed integer"))
end)
