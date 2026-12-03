--
-- empty constructor and array/creation options.
--

local numlua = require("numlua")

test("empty constructs shaped tensors", function()
  local value = numlua.empty(2, 3, { dtype = "float64" })
  assert_shape(value, { 2, 3 })
  assert_eq(value:dtype(), "float64")
  local shaped = numlua.empty({ 4 }, { dtype = "int32" })
  assert_shape(shaped, { 4 })
  assert_eq(shaped:dtype(), "int32")
end)

test("array/asarray support ndmin", function()
  assert_shape(numlua.array({ 1, 2 }, { ndmin = 2 }), { 1, 2 })
  assert_shape(numlua.asarray(3, { ndmin = 3 }), { 1, 1, 1 })
  assert_error(function() numlua.array({ 1 }, { ndmin = -1 }) end,
    "ndmin")
end)

test("array/asarray support copy", function()
  local source = numlua.array({ 1, 2 })
  assert_true(numlua.array(source, { copy = false }) == source)
  assert_true(numlua.asarray(source) == source)
  assert_false(numlua.array(source) == source)
end)

test("array/asarray validate order", function()
  local source = numlua.array({ { 1, 2 }, { 3, 4 } })
  assert_true(numlua.array(source, { order = "C" }):is_contiguous())
  assert_true(numlua.asarray(source, { order = "A" }) == source)
  assert_error(function() numlua.array(source, { order = "F" }) end,
    "order")
end)

test("creation helpers accept C/A/K order", function()
  assert_shape(numlua.zeros(2, 3, { order = "C" }), { 2, 3 })
  assert_shape(numlua.ones({ 2, 2 }, { order = "K" }), { 2, 2 })
  assert_shape(numlua.full({ 2 }, 7, { order = "A" }), { 2 })
  local proto = numlua.zeros(2, 2)
  assert_shape(numlua.empty_like(proto, { order = "C" }), { 2, 2 })
  assert_error(function() numlua.zeros(2, { order = "F" }) end, "order")
  assert_error(function() numlua.ones_like(proto, { order = "F" }) end,
    "order")
end)
