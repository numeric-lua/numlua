--
-- Dtype promotion in append/concatenate/stack and stacking wrappers.
--

local numlua = require("numlua")

test("append promotes input and values dtypes", function()
  local ints = numlua.array({ 1, 2 }, { dtype = "int64" })
  local floats = numlua.array({ 3.5 }, { dtype = "float64" })
  local result = numlua.append(ints, floats)
  assert_eq(result:dtype(), "float64")
  assert_tensor(result, { 1, 2, 3.5 })
  assert_eq(ints:dtype(), "int64")
  local promoted = numlua.append(
    numlua.array({ 1 }, { dtype = "int32" }),
    numlua.array({ 2 }, { dtype = "float32" }))
  assert_eq(promoted:dtype(), "float64")
  local axis_result = numlua.append(
    numlua.array({ { 1 } }, { dtype = "int32" }),
    numlua.array({ { 2 } }, { dtype = "float32" }), 1)
  assert_eq(axis_result:dtype(), "float64")
end)

test("concatenate promotes dtypes with facade result_type", function()
  local a = numlua.array({ 1, 2 }, { dtype = "int32" })
  local b = numlua.array({ 3 }, { dtype = "float32" })
  local result = numlua.concatenate({ a, b })
  assert_eq(result:dtype(), numlua.result_type("int32", "float32"))
  assert_eq(result:dtype(), "float64")
  assert_tensor(result, { 1, 2, 3 })
  local u8 = numlua.array({ 1 }, { dtype = "uint8" })
  local i8 = numlua.array({ 2 }, { dtype = "int8" })
  local small = numlua.concatenate({ u8, i8 })
  assert_eq(small:dtype(), numlua.result_type("uint8", "int8"))
end)

test("stack promotes dtypes with facade result_type", function()
  local a = numlua.array({ 1, 2 }, { dtype = "int64" })
  local b = numlua.array({ 3, 4 }, { dtype = "float32" })
  local result = numlua.stack({ a, b })
  assert_eq(result:dtype(), "float64")
  assert_shape(result, { 2, 2 })
  local col = numlua.stack({ a, b }, 2)
  assert_eq(col:dtype(), "float64")
  assert_shape(col, { 2, 2 })
end)

test("vstack/hstack/dstack/column_stack promote mixed dtypes", function()
  local i = numlua.array({ { 1, 2 } }, { dtype = "int32" })
  local f = numlua.array({ { 3.5, 4.5 } }, { dtype = "float64" })
  for name, expected_shape in pairs({
    vstack = { 2, 2 }, hstack = { 1, 4 }, dstack = { 1, 2, 2 },
    column_stack = { 1, 4 },
  }) do
    local result = numlua[name]({ i, f })
    assert_eq(result:dtype(), "float64")
    assert_near(result:sizes(), expected_shape)
  end
  local row = numlua.row_stack({ i, f })
  assert_eq(row:dtype(), "float64")
end)

test("block promotes dtypes across nested blocks", function()
  local i = numlua.array({ { 1, 2 } }, { dtype = "int32" })
  local f = numlua.array({ { 3.5, 4.5 } }, { dtype = "float32" })
  local result = numlua.block({ { i, f } })
  assert_eq(result:dtype(), "float64")
  assert_shape(result, { 1, 4 })
  assert_near(result:get(1, 1), 1, 1e-9)
  assert_near(result:get(1, 4), 4.5, 1e-9)
  local nested = numlua.block({ { i }, { f } })
  assert_eq(nested:dtype(), "float64")
  assert_shape(nested, { 2, 2 })
end)
