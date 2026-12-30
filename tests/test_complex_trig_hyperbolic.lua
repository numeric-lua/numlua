--
-- Complex tan/asin/acos/atan/sinh/cosh/asinh/acosh/atanh.
--

local numlua = require("numlua")
local torch = require("torch")

local function complex_from(real, imag, dtype)
  dtype = dtype or "float64"
  return torch.complex(torch.tensor(real, { dtype = dtype }),
    torch.tensor(imag, { dtype = dtype }))
end

local function close_complex(actual, expected, tolerance)
  assert_true(actual:is_complex())
  assert_eq(actual:dtype(), expected:dtype())
  assert_near(actual:real():totable(), expected:real():totable(), tolerance)
  assert_near(actual:imag():totable(), expected:imag():totable(), tolerance)
end

test("tan supports complex inputs", function()
  local z = complex_from({ 0.5, 1.2 }, { 0.3, -0.4 })
  local result = numlua.tan(z)
  local expected = numlua.divide(numlua.sin(z), numlua.cos(z))
  close_complex(result, expected, 1e-9)
  assert_near(numlua.tan(complex_from({ 0 }, { 0 })):real():item(), 0,
    1e-9)
  local real = numlua.tan({ 0 })
  assert_true(not real:is_complex())
end)

test("sinh/cosh support complex inputs", function()
  local z = complex_from({ 0.5, 1.2 }, { 0.3, -0.4 })
  local sinh = numlua.sinh(z)
  local cosh = numlua.cosh(z)
  assert_true(sinh:is_complex())
  assert_true(cosh:is_complex())
  local identity = numlua.subtract(
    numlua.multiply(cosh, cosh), numlua.multiply(sinh, sinh))
  assert_near(identity:real():totable(), { 1, 1 }, 1e-9)
  assert_near(identity:imag():totable(), { 0, 0 }, 1e-9)
  local zero = complex_from({ 0 }, { 0 })
  assert_near(numlua.sinh(zero):real():item(), 0, 1e-9)
  assert_near(numlua.cosh(zero):real():item(), 1, 1e-9)
end)

test("asin/acos support complex inputs", function()
  local z = complex_from({ 0.5, -1.2 }, { 0.3, 0.4 })
  close_complex(numlua.sin(numlua.asin(z)), z, 1e-9)
  close_complex(numlua.cos(numlua.acos(z)), z, 1e-9)
  assert_eq(numlua.arcsin(z):dtype(), "complex128")
  assert_eq(numlua.arccos(z):dtype(), "complex128")
  local zero = complex_from({ 0 }, { 0 })
  assert_near(numlua.asin(zero):real():item(), 0, 1e-9)
  assert_near(numlua.acos(zero):real():item(), math.pi / 2, 1e-9)
end)

test("atan supports complex inputs", function()
  local z = complex_from({ 0.5, 1.2 }, { 0.3, -0.4 })
  close_complex(numlua.tan(numlua.atan(z)), z, 1e-9)
  assert_eq(numlua.arctan(z):dtype(), "complex128")
  local zero = complex_from({ 0 }, { 0 })
  assert_near(numlua.atan(zero):real():item(), 0, 1e-9)
  local real = numlua.atan({ 1 })
  assert_true(not real:is_complex())
end)

test("asinh/acosh/atanh support complex inputs", function()
  local z = complex_from({ 0.5, 1.2 }, { 0.3, -0.4 })
  close_complex(numlua.sinh(numlua.asinh(z)), z, 1e-9)
  local h = complex_from({ 1.5, 2.0 }, { 0.5, -0.3 })
  close_complex(numlua.cosh(numlua.acosh(h)), h, 1e-9)
  local a = complex_from({ 0.3, -0.4 }, { 0.4, 0.2 })
  close_complex(numlua.tanh(numlua.atanh(a)), a, 1e-9)
  assert_eq(numlua.asinh(z):dtype(), "complex128")
  assert_eq(numlua.acosh(h):dtype(), "complex128")
  assert_eq(numlua.atanh(a):dtype(), "complex128")
  local zero = complex_from({ 0 }, { 0 })
  assert_near(numlua.asinh(zero):real():item(), 0, 1e-9)
  assert_near(numlua.acosh(complex_from({ 1 }, { 0 })):real():item(), 0,
    1e-9)
  assert_near(numlua.atanh(zero):real():item(), 0, 1e-9)
end)
