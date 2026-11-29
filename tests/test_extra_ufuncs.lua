--
-- Additional transcendental ufuncs.
--

local numlua = require("numlua")

test("expm1 is accurate near zero and preserves floating dtype", function()
  local values = numlua.array({ 1e-6, 1 }, { dtype = "float64" })
  local result = numlua.expm1(values)
  assert_eq(result:dtype(), "float64")
  assert_near(result:get(1), 1e-6 + 0.5e-12, 1e-12)
  assert_near(result:get(2), math.exp(1) - 1, 1e-12)
  assert_eq(numlua.expm1(numlua.array({ 1 }, { dtype = "int32" })):dtype(),
    "float32")
end)

test("logaddexp/logaddexp2 handle infinities", function()
  assert_near(numlua.logaddexp(0, 0):item(), math.log(2), 1e-7)
  assert_near(numlua.logaddexp2(0, 0):item(), 1, 1e-7)
  assert_eq(numlua.logaddexp(-math.huge, -math.huge):item(), -math.huge)
  assert_eq(numlua.logaddexp(math.huge, 1):item(), math.huge)
  assert_near(numlua.logaddexp(1, 2):item(),
    math.log(math.exp(1) + math.exp(2)), 1e-7)
end)

test("cbrt handles negative values", function()
  assert_tensor(numlua.cbrt(numlua.array({ -27, 8 },
    { dtype = "float64" })), { -3, 2 }, 1e-6)
  assert_eq(numlua.cbrt(math.huge):item(), math.huge)
end)

test("copysign follows the sign operand", function()
  assert_tensor(numlua.copysign(numlua.array({ 3, -3 },
    { dtype = "float64" }), numlua.array({ -2, 2 },
    { dtype = "float64" })), { -3, 3 })
  assert_eq(numlua.copysign(2, -1):item(), -2)
end)

test("ldexp scales by integer powers of two", function()
  assert_tensor(numlua.ldexp(numlua.array({ 3, 1 },
    { dtype = "float64" }), numlua.array({ 2, -2 },
    { dtype = "int32" })), { 12, 0.25 })
  assert_error(function() numlua.ldexp(1, 1.5) end, "integers")
end)
