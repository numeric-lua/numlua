--
-- exp2/log2/log10, inverse hyperbolic, modf, and frexp.
--

local numlua = require("numlua")

test("exp2/log2/log10 evaluate base-specific powers and logs", function()
  assert_tensor(numlua.exp2(numlua.array({ 3, -2 },
    { dtype = "float64" })), { 8, 0.25 })
  assert_tensor(numlua.log2(numlua.array({ 8, 1 },
    { dtype = "float64" })), { 3, 0 })
  assert_tensor(numlua.log10(numlua.array({ 100, 1 },
    { dtype = "float64" })), { 2, 0 })
end)

test("inverse hyperbolic functions handle their domains", function()
  assert_near(numlua.asinh(0):item(), 0, 1e-7)
  assert_near(numlua.asinh(1):item(), math.log(1 + math.sqrt(2)), 1e-7)
  assert_near(numlua.acosh(1):item(), 0, 1e-7)
  assert_true(numlua.acosh(0):item() ~= numlua.acosh(0):item())
  assert_near(numlua.atanh(0.5):item(), math.log(3) / 2, 1e-7)
  assert_eq(numlua.atanh(1):item(), math.huge)
end)

test("modf returns fractional and integral tensors", function()
  local fractional, integral = numlua.modf(numlua.array({ -1.25, 2.5 },
    { dtype = "float64" }))
  assert_tensor(fractional, { -0.25, 0.5 })
  assert_tensor(integral, { -1, 2 })
  assert_eq(fractional:dtype(), "float64")
end)

test("frexp returns mantissa and int32 exponent", function()
  local mantissa, exponent = numlua.frexp(numlua.array({ 8, 0.5 },
    { dtype = "float64" }))
  assert_tensor(mantissa, { 0.5, 0.5 })
  assert_tensor(exponent, { 4, 0 })
  assert_eq(exponent:dtype(), "int32")
end)

test("extra math ufuncs promote integers to float32", function()
  assert_eq(numlua.exp2(numlua.array({ 1 }, { dtype = "int32" })):dtype(),
    "float32")
  assert_eq(numlua.asinh(numlua.array({ 1 }, { dtype = "int32" })):dtype(),
    "float32")
end)
