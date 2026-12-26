--
-- Dtype promotion in dot/inner/outer/cross/kron.
--

local numlua = require("numlua")

test("dot promotes mixed dtypes", function()
  local a = numlua.array({ 1, 2 }, { dtype = "int32" })
  local b = numlua.array({ 1.5, 2.5 }, { dtype = "float32" })
  local result = numlua.dot(a, b)
  assert_eq(result:dtype(), numlua.result_type("int32", "float32"))
  assert_eq(result:dtype(), "float64")
  assert_near(result:item(), 6.5, 1e-9)
  local m = numlua.dot(
    numlua.array({ { 1, 2 } }, { dtype = "int64" }),
    numlua.array({ { 1.5 }, { 2.5 } }, { dtype = "float32" }))
  assert_eq(m:dtype(), "float64")
  assert_near(m:get(1, 1), 6.5, 1e-9)
end)

test("inner promotes mixed dtypes", function()
  local a = numlua.array({ 1, 2 }, { dtype = "int32" })
  local b = numlua.array({ 3.5, 4.5 }, { dtype = "float32" })
  local result = numlua.inner(a, b)
  assert_eq(result:dtype(), "float64")
  assert_near(result:item(), 12.5, 1e-9)
end)

test("outer promotes mixed dtypes", function()
  local a = numlua.array({ 1, 2 }, { dtype = "int32" })
  local b = numlua.array({ 3.5, 4.5 }, { dtype = "float32" })
  local result = numlua.outer(a, b)
  assert_eq(result:dtype(), "float64")
  assert_shape(result, { 2, 2 })
  assert_near(result:get(2, 2), 9, 1e-9)
end)

test("cross promotes mixed dtypes", function()
  local a = numlua.array({ 1, 0, 0 }, { dtype = "int32" })
  local b = numlua.array({ 0, 1.5, 0 }, { dtype = "float32" })
  local result = numlua.cross(a, b)
  assert_eq(result:dtype(), "float64")
  assert_tensor(result, { 0, 0, 1.5 })
end)

test("kron promotes mixed dtypes", function()
  local a = numlua.array({ 1, 2 }, { dtype = "int32" })
  local b = numlua.array({ 1.5, 2.5 }, { dtype = "float32" })
  local result = numlua.linalg.kron(a, b)
  assert_eq(result:dtype(), "float64")
  assert_tensor(result, { 1.5, 2.5, 3, 5 })
  local empty = numlua.linalg.kron(
    numlua.zeros(0, { dtype = "int32" }),
    numlua.zeros(2, { dtype = "float32" }))
  assert_eq(empty:dtype(), "float64")
end)
