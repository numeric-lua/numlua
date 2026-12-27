--
-- Complex isclose/sign/nan_to_num/isreal/iscomplex and array2string.
--

local numlua = require("numlua")
local torch = require("torch")

local function complex_signal()
  return numlua.fft.fft(numlua.array({ 1, 2, 3, 4 },
    { dtype = "float64" }))
end

test("isclose/allclose use complex magnitude tolerance", function()
  local z = complex_signal()
  assert_true(numlua.allclose(z, z))
  local scaled = z:mul(1.000001)
  assert_true(numlua.allclose(z, scaled))
  assert_true(not numlua.allclose(z, scaled, 0, 1e-9))
  local real_only = numlua.array(z:real():totable(), { dtype = "float64" })
  local close = numlua.isclose(z, real_only, 1e-5, 1e-8)
  assert_eq(close:dtype(), "bool")
  assert_near(close:totable(), { true, false, true, false }, 0)
  local real = torch.tensor({ 1, 2, 3 }, { dtype = "float64" })
  local imag = torch.tensor({ 0 / 0, 1, 2 }, { dtype = "float64" })
  local nan_complex = torch.complex(real, imag)
  assert_true(not numlua.allclose(nan_complex, nan_complex, 1e-5, 1e-8,
    false))
  assert_true(numlua.allclose(nan_complex, nan_complex, 1e-5, 1e-8,
    true))
end)

test("sign returns unit phasors for complex inputs", function()
  local z = complex_signal()
  local signed = numlua.sign(z)
  assert_true(signed:is_complex())
  assert_eq(signed:dtype(), "complex128")
  local magnitude = numlua.abs(signed)
  for _, value in ipairs(magnitude:totable()) do
    assert_near(value, 1, 1e-9)
  end
  local before_abs = numlua.abs(z)
  local expected_real = {}
  local expected_imag = {}
  local zr, zi = z:real():totable(), z:imag():totable()
  local mags = before_abs:totable()
  for index = 1, #zr do
    expected_real[index] = zr[index] / mags[index]
    expected_imag[index] = zi[index] / mags[index]
  end
  assert_near(signed:real():totable(), expected_real, 1e-9)
  assert_near(signed:imag():totable(), expected_imag, 1e-9)
  local zero = numlua.array({ 0 }, { dtype = "complex128" })
  local zero_sign = numlua.sign(zero)
  assert_near(zero_sign:real():totable(), { 0 }, 0)
  assert_near(zero_sign:imag():totable(), { 0 }, 0)
  assert_near(numlua.sign(numlua.array({ -2, 0, 3 },
    { dtype = "int64" })):totable(), { -1, 0, 1 }, 0)
end)

test("nan_to_num replaces complex real/imag components", function()
  local real = torch.tensor({ 0 / 0, 1 / 0, -1 / 0, 4 },
    { dtype = "float64" })
  local imag = torch.tensor({ 2, 0 / 0, 3, -1 / 0 },
    { dtype = "float64" })
  local z = torch.complex(real, imag)
  local cleaned = numlua.nan_to_num(z)
  assert_true(cleaned:is_complex())
  assert_eq(cleaned:dtype(), "complex128")
  local max = 1.7976931348623157e308
  assert_near({ cleaned:real():get(1), cleaned:real():get(2),
    cleaned:real():get(3), cleaned:real():get(4) },
    { 0, max, -max, 4 }, 0)
  assert_near({ cleaned:imag():get(1), cleaned:imag():get(2),
    cleaned:imag():get(3), cleaned:imag():get(4) },
    { 2, 0, 3, -max }, 0)
  local custom = numlua.nan_to_num(z, 9, 10, -10)
  assert_near({ custom:real():get(1), custom:real():get(2),
    custom:real():get(3) }, { 9, 10, -10 }, 0)
  assert_near({ custom:imag():get(2), custom:imag():get(4) },
    { 9, -10 }, 0)
end)

test("isreal/iscomplex test complex imaginary parts elementwise", function()
  local z = numlua.fft.fft(numlua.array({ 1, 2, 3, 4 },
    { dtype = "float64" }))
  local is_real = numlua.isreal(z)
  local is_complex = numlua.iscomplex(z)
  assert_eq(is_real:dtype(), "bool")
  assert_eq(is_complex:dtype(), "bool")
  assert_near(is_real:totable(), { true, false, true, false }, 0)
  assert_near(is_complex:totable(), { false, true, false, true }, 0)
  local real = numlua.array({ 1, 2 }, { dtype = "float64" })
  assert_true(numlua.isreal(real):all():item())
  assert_true(not numlua.iscomplex(real):any():item())
  assert_eq(numlua.isreal(3), true)
  assert_eq(numlua.iscomplex(3), false)
end)

test("array2string formats complex pairs", function()
  local z = torch.complex(
    torch.tensor({ 1, -2 }, { dtype = "float64" }),
    torch.tensor({ 3, 0 }, { dtype = "float64" }))
  local text = numlua.array2string(z)
  assert_true(text:find("1+3j", 1, true) ~= nil)
  assert_true(text:find("-2+0j", 1, true) ~= nil)
  local lower = torch.complex(
    torch.tensor({ 1, 2 }, { dtype = "float64" }),
    torch.tensor({ -4, 5 }, { dtype = "float64" }))
  local lower_text = numlua.array2string(lower, { separator = ", " })
  assert_true(lower_text:find("1-4j", 1, true) ~= nil)
  assert_true(lower_text:find("2+5j", 1, true) ~= nil)
  local matrix = torch.complex(
    torch.tensor({ { 1, 2 }, { 3, 4 } }, { dtype = "float64" }),
    torch.tensor({ { 0, 1 }, { 2, 3 } }, { dtype = "float64" }))
  local matrix_text = numlua.array2string(matrix)
  assert_true(matrix_text:find("1+0j", 1, true) ~= nil)
  assert_true(matrix_text:find("\n", 1, true) ~= nil)
end)
