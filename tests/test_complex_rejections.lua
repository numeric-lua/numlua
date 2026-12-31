--
-- Real-only NumPy ufuncs reject complex inputs instead of discarding imag.
--

local numlua = require("numlua")
local torch = require("torch")

local function complex_tensor(real, imag)
  return torch.complex(torch.tensor(real, { dtype = "float64" }),
    torch.tensor(imag, { dtype = "float64" }))
end

test("modf and frexp reject complex inputs but accept real values", function()
  local z = complex_tensor({ 1.5 }, { 2.5 })
  assert_error(function() numlua.modf(z) end, "complex inputs")
  assert_error(function() numlua.frexp(z) end, "complex inputs")
  local fractional, integral = numlua.modf(1.5)
  assert_near(fractional:item(), 0.5, 1e-9)
  assert_near(integral:item(), 1, 1e-9)
  local mantissa, exponent = numlua.frexp(8)
  assert_near(mantissa:item(), 0.5, 1e-9)
  assert_eq(exponent:dtype(), "int32")
  assert_eq(exponent:item(), 4)
end)

test("ldexp and copysign reject complex inputs", function()
  local z = complex_tensor({ 1.5, 2.5 }, { 3.5, -4.5 })
  assert_error(function() numlua.ldexp(z, 2) end, "complex inputs")
  assert_error(function() numlua.ldexp(2, z) end, "complex inputs")
  assert_error(function() numlua.copysign(z, 1) end, "complex inputs")
  assert_error(function() numlua.copysign(1, z) end, "complex inputs")
  assert_near(numlua.ldexp(1.5, 2):item(), 6, 1e-9)
  assert_near(numlua.copysign(2, -1):item(), -2, 1e-9)
end)

test("heaviside and signbit reject complex inputs", function()
  local z = complex_tensor({ 1, -1 }, { 2, 3 })
  assert_error(function() numlua.heaviside(z, 0.5) end, "complex inputs")
  assert_error(function() numlua.heaviside(0, z) end, "complex inputs")
  assert_error(function() numlua.signbit(z) end, "complex inputs")
  assert_near(numlua.heaviside(0, 0.5):item(), 0.5, 1e-9)
  assert_near(numlua.heaviside(1, 0.5):item(), 1, 1e-9)
  local sign = numlua.signbit(0)
  assert_eq(sign:dtype(), "bool")
  assert_eq(sign:item(), false)
  local negatives = numlua.signbit(numlua.array({ -1, 1 },
    { dtype = "float64" }))
  assert_tensor(negatives, { true, false })
end)

test("i0 and fabs reject complex while abs remains complex-aware", function()
  local z = complex_tensor({ 3, 35.6, 20 }, { 4, 17.2, 21 })
  assert_error(function() numlua.i0(z) end, "complex inputs")
  assert_error(function() numlua.fabs(z) end, "complex inputs")
  assert_near(numlua.i0(0):item(), 1, 1e-9)
  assert_near(numlua.fabs(-2.5):item(), 2.5, 1e-9)
  local magnitude = numlua.abs(z)
  assert_true(not magnitude:is_complex())
  assert_near(magnitude:get(1), 5, 1e-9)
end)

test("hypot rejects complex inputs and keeps real broadcasting", function()
  local z = complex_tensor({ 3 }, { 4 })
  assert_error(function() numlua.hypot(z, 1) end, "complex inputs")
  assert_error(function() numlua.hypot(1, z) end, "complex inputs")
  assert_near(numlua.hypot(3, 4):item(), 5, 1e-9)
  local result = numlua.hypot(numlua.array({ 3, 5 }, { dtype = "float64" }),
    4)
  assert_near(result:totable(), { 5, math.sqrt(41) }, 1e-9)
end)
