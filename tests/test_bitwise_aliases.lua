--
-- NumPy 2.0 bitwise aliases, bitwise_count, and isdtype.
--

local numlua = require("numlua")

test("bitwise_invert aliases invert", function()
  assert_tensor(numlua.bitwise_invert(numlua.array({ 0, 1 },
    { dtype = "int8" })), { -1, -2 })
end)

test("bitwise shift aliases mirror shift helpers", function()
  local values = numlua.array({ 1, 2 }, { dtype = "int32" })
  assert_tensor(numlua.bitwise_left_shift(values, 2), { 4, 8 })
  assert_tensor(numlua.bitwise_right_shift(values, 1), { 0, 1 })
end)

test("bitwise_count counts set bits", function()
  assert_tensor(numlua.bitwise_count(numlua.array({ -1, 0 },
    { dtype = "int8" })), { 8, 0 })
  assert_tensor(numlua.bitwise_count(numlua.array({ 255, 1 },
    { dtype = "uint8" })), { 8, 1 })
  assert_tensor(numlua.bitwise_count(numlua.array({ true, false },
    { dtype = "bool" })), { 1, 0 })
end)

test("isdtype recognizes string kinds", function()
  assert_eq(numlua.isdtype("int32", "signed integer"), true)
  assert_eq(numlua.isdtype("uint8", "unsigned integer"), true)
  assert_eq(numlua.isdtype("float32", "real floating"), true)
  assert_eq(numlua.isdtype("bool", "bool"), true)
  assert_eq(numlua.isdtype("bool", "integral"), false)
  assert_eq(numlua.isdtype("int8", "numeric"), true)
end)

test("isdtype supports kind tables and validates names", function()
  assert_eq(numlua.isdtype("int32", { kind = "signed integer", bits = 32 }),
    true)
  assert_eq(numlua.isdtype("int32", { kind = "signed integer", bits = 64 }),
    false)
  assert_error(function() numlua.isdtype("int32", "bad kind") end,
    "unsupported")
  assert_error(function() numlua.isdtype("int32", {}) end, "kind")
end)
