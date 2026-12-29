--
-- Complex companion matrices for power basis and basis classes.
--

local numlua = require("numlua")
local torch = require("torch")

local function complex_from(real, imag, dtype)
  dtype = dtype or "float64"
  return torch.complex(torch.tensor(real, { dtype = dtype }),
    torch.tensor(imag, { dtype = dtype }))
end

local function complex_scalar(real, imag)
  return complex_from(real, imag)
end

local function check_companion(companion, factor, laguerre)
  local a = complex_scalar(1, 3)
  local b = complex_scalar(2, 4)
  local c = complex_from({ 1, 2 }, { 3, 4 })
  local matrix = companion(c)
  assert_true(matrix:is_complex())
  assert_eq(matrix:dtype(), "complex128")
  assert_shape(matrix, { 1, 1 })
  local quotient = a / b
  local expected = laguerre and (complex_scalar(1, 0) + quotient)
    or quotient:mul(-factor)
  assert_near(matrix:real():get(1, 1), expected:real():item(), 1e-9)
  assert_near(matrix:imag():get(1, 1), expected:imag():item(), 1e-9)
  local quadratic = companion(complex_from({ 1, 0, 2 }, { 3, 4, 5 }))
  assert_true(quadratic:is_complex())
  assert_shape(quadratic, { 2, 2 })
  assert_true(quadratic:imag():abs():sum():item() > 0)
  assert_error(function()
    companion(complex_from({ 1, 0 }, { 0, 0 }))
  end, "at least 1")
  assert_error(function()
    companion(complex_from({ 1 }, { 2 }))
  end, "at least 1")
end

test("power-basis polycompanion supports complex coefficients", function()
  local a = complex_scalar(1, 3)
  local b = complex_scalar(2, 4)
  local matrix = numlua.polynomial.polynomial.polycompanion(
    complex_from({ 1, 2 }, { 3, 4 }))
  assert_true(matrix:is_complex())
  assert_shape(matrix, { 1, 1 })
  local expected = a / b:mul(-1)
  assert_near(matrix:real():get(1, 1), expected:real():item(), 1e-9)
  assert_near(matrix:imag():get(1, 1), expected:imag():item(), 1e-9)
  local quadratic = numlua.polynomial.polynomial.polycompanion(
    complex_from({ 1, 0, 2 }, { 0, 0, 0 }))
  assert_true(quadratic:is_complex())
  assert_shape(quadratic, { 2, 2 })
  assert_near(quadratic:real():get(1, 2), -0.5, 1e-9)
  assert_near(quadratic:real():get(2, 1), 1, 1e-9)
  assert_near(quadratic:imag():abs():sum():item(), 0, 1e-9)
  assert_error(function()
    numlua.polynomial.polynomial.polycompanion(
      complex_from({ 1, 0 }, { 0, 0 }))
  end, "at least 1")
  assert_error(function()
    numlua.polynomial.polynomial.polycompanion(complex_from({ 1 }, { 2 }))
  end, "at least 1")
end)

test("Chebyshev chebcompanion supports complex coefficients", function()
  check_companion(numlua.polynomial.chebyshev.chebcompanion, 1, false)
end)

test("Legendre legcompanion supports complex coefficients", function()
  check_companion(numlua.polynomial.legendre.legcompanion, 1, false)
end)

test("Hermite-family companion supports complex coefficients", function()
  check_companion(numlua.polynomial.hermite.hermcompanion, 0.5, false)
  check_companion(numlua.polynomial.hermite_e.hermecompanion, 1, false)
end)

test("Laguerre lagcompanion supports complex coefficients", function()
  check_companion(numlua.polynomial.laguerre.lagcompanion, 1, true)
end)
