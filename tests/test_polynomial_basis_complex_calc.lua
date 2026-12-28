--
-- Complex derivative/integral support for polynomial basis classes.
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

local function check_basis(der, int, val, derivative_factor,
    integral_factor)
  local c0 = complex_scalar(2, 3)
  local c1 = complex_scalar(4, -1)
  local derivative = der(complex_from({ 0, 4 }, { 0, -1 }))
  assert_true(derivative:is_complex())
  assert_eq(derivative:dtype(), "complex128")
  assert_shape(derivative, { 1 })
  assert_near(derivative:real():get(1), c1:real():item() * derivative_factor,
    1e-9)
  assert_near(derivative:imag():get(1), c1:imag():item() * derivative_factor,
    1e-9)
  local integral = int(complex_from({ 2 }, { 3 }))
  assert_true(integral:is_complex())
  assert_shape(integral, { 2 })
  if integral_factor == -1 then
    assert_near(integral:real():get(1), c0:real():item(), 1e-9)
    assert_near(integral:imag():get(1), c0:imag():item(), 1e-9)
  else
    assert_near(integral:real():get(1), 0, 1e-9)
    assert_near(integral:imag():get(1), 0, 1e-9)
  end
  assert_near(integral:real():get(2), c0:real():item() * integral_factor,
    1e-9)
  assert_near(integral:imag():get(2), c0:imag():item() * integral_factor,
    1e-9)
  local scaled = der(complex_from({ 0, 4 }, { 0, -1 }), 1, 2)
  assert_true(scaled:is_complex())
  assert_near(scaled:real():get(1), 2 * c1:real():item() * derivative_factor,
    1e-9)
  local with_constant = int(complex_from({ 2 }, { 3 }), 1, 5, 0)
  assert_true(with_constant:is_complex())
  local point = numlua.array({ 0 }, { dtype = "float64" })
  local result = val(point, with_constant)
  assert_near(result:real():get(1), 5, 1e-9)
  assert_near(result:imag():get(1), 0, 1e-9)
  local empty = torch.complex(
    torch.tensor({}, { dtype = "float64" }),
    torch.tensor({}, { dtype = "float64" }))
  assert_error(function() der(empty) end, "empty")
  assert_error(function() int(complex_from({ 2 }, { 3 }), -1) end,
    "non-negative")
end

test("Chebyshev complex derivative/integral", function()
  check_basis(numlua.polynomial.chebyshev.chebder,
    numlua.polynomial.chebyshev.chebint,
    numlua.polynomial.chebyshev.chebval, 1, 1)
end)

test("Legendre complex derivative/integral", function()
  check_basis(numlua.polynomial.legendre.legder,
    numlua.polynomial.legendre.legint,
    numlua.polynomial.legendre.legval, 1, 1)
end)

test("Hermite complex derivative/integral", function()
  check_basis(numlua.polynomial.hermite.hermder,
    numlua.polynomial.hermite.hermint,
    numlua.polynomial.hermite.hermval, 2, 0.5)
end)

test("HermiteE complex derivative/integral", function()
  check_basis(numlua.polynomial.hermite_e.hermeder,
    numlua.polynomial.hermite_e.hermeint,
    numlua.polynomial.hermite_e.hermeval, 1, 1)
end)

test("Laguerre complex derivative/integral", function()
  check_basis(numlua.polynomial.laguerre.lagder,
    numlua.polynomial.laguerre.lagint,
    numlua.polynomial.laguerre.lagval, -1, -1)
end)
