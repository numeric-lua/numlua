--
-- Bitwise operations and shifts.
--

local numlua = require("numlua")

test("bitwise_and/or/xor support integer broadcasts", function()
  local a = numlua.array({ 6, 5 }, { dtype = "int32" })
  local b = numlua.array({ 3, 1 }, { dtype = "int32" })
  assert_tensor(numlua.bitwise_and(a, b), { 2, 1 })
  assert_tensor(numlua.bitwise_or(a, b), { 7, 5 })
  assert_tensor(numlua.bitwise_xor(a, b), { 5, 4 })
  assert_tensor(numlua.bitwise_and(a, 3), { 2, 1 })
end)

test("bitwise operations support bool tensors", function()
  local a = numlua.array({ true, false }, { dtype = "bool" })
  local b = numlua.array({ true, true }, { dtype = "bool" })
  assert_tensor(numlua.bitwise_and(a, b), { true, false })
  assert_tensor(numlua.bitwise_or(a, b), { true, true })
  assert_tensor(numlua.bitwise_xor(a, b), { false, true })
  assert_tensor(numlua.invert(a), { false, true })
end)

test("invert wraps integer dtypes", function()
  assert_tensor(numlua.invert(numlua.array({ 0, 1 },
    { dtype = "int8" })), { -1, -2 })
  assert_tensor(numlua.bitwise_not(numlua.array({ 255, 1 },
    { dtype = "uint8" })), { 0, 254 })
end)

test("left_shift/right_shift honor dtype width", function()
  local values = numlua.array({ 1, 2 }, { dtype = "int32" })
  assert_tensor(numlua.left_shift(values, numlua.array({ 3, 1 },
    { dtype = "int32" })), { 8, 4 })
  assert_tensor(numlua.right_shift(numlua.array({ -8, 8 },
    { dtype = "int32" }), numlua.array({ 1, 2 },
    { dtype = "int32" })), { -4, 2 })
  assert_tensor(numlua.left_shift(numlua.array({ 127 },
    { dtype = "int8" }), 1), { -2 })
  assert_tensor(numlua.right_shift(numlua.array({ 255 },
    { dtype = "uint8" }), 4), { 15 })
  assert_tensor(numlua.left_shift(numlua.array({ 1 },
    { dtype = "int32" }), 32), { 0 })
  assert_tensor(numlua.right_shift(numlua.array({ -1 },
    { dtype = "int32" }), 32), { -1 })
end)

test("bitwise/shift validation rejects unsupported dtypes and shifts", function()
  assert_error(function() numlua.bitwise_and(numlua.array({ 1 },
    { dtype = "int64" }), 1) end, "not supported")
  assert_error(function() numlua.left_shift(numlua.array({ true },
    { dtype = "bool" }), 1) end, "integer")
  assert_error(function() numlua.left_shift(numlua.array({ 1 },
    { dtype = "int32" }), -1) end, "non-negative")
end)
