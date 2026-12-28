--
-- Complex multiplication/division/power and basis conversions.
--

local numlua = require("numlua")
local torch = require("torch")

local function complex_from(real, imag, dtype)
  dtype = dtype or "float64"
  return torch.complex(torch.tensor(real, { dtype = dtype }),
    torch.tensor(imag, { dtype = dtype }))
end

local function check_basis(mul, div, pow, val, basis2poly, poly2basis)
  local a = complex_from({ 1, 2 }, { 3, 4 })
  local b = complex_from({ 2, 1 }, { 0, 1 })
  local point = complex_from({ 1 }, { 2 })
  local product = mul(a, b)
  assert_true(product:is_complex())
  assert_eq(product:dtype(), "complex128")
  local lhs = val(point, a):mul(val(point, b))
  local rhs = val(point, product)
  assert_near(rhs:real():get(1), lhs:real():get(1), 1e-8)
  assert_near(rhs:imag():get(1), lhs:imag():get(1), 1e-8)
  local quotient, remainder = div(product, a)
  assert_true(quotient:is_complex())
  assert_true(remainder:is_complex())
  assert_shape(quotient, { 2 })
  assert_near(quotient:real():totable(), b:real():totable(), 1e-7)
  assert_near(quotient:imag():totable(), b:imag():totable(), 1e-7)
  assert_near(remainder:real():abs():max():item(), 0, 1e-7)
  assert_near(remainder:imag():abs():max():item(), 0, 1e-7)
  local squared = pow(a, 2)
  assert_true(squared:is_complex())
  local direct = mul(a, a)
  assert_near(squared:real():totable(), direct:real():totable(), 1e-9)
  assert_near(squared:imag():totable(), direct:imag():totable(), 1e-9)
  local one = pow(a, 0)
  assert_true(one:is_complex())
  assert_shape(one, { 1 })
  assert_near(one:real():get(1), 1, 1e-9)
  local power_coeffs = basis2poly(a)
  assert_true(power_coeffs:is_complex())
  local roundtrip = poly2basis(power_coeffs)
  assert_true(roundtrip:is_complex())
  assert_near(roundtrip:real():totable(), a:real():totable(), 1e-8)
  assert_near(roundtrip:imag():totable(), a:imag():totable(), 1e-8)
  assert_error(function()
    div(a, complex_from({ 0 }, { 0 }))
  end, "division by zero")
  assert_error(function() pow(a, 2, 1) end, "too large")
end

test("Chebyshev complex mul/div/pow and conversions", function()
  check_basis(numlua.polynomial.chebyshev.chebmul,
    numlua.polynomial.chebyshev.chebdiv,
    numlua.polynomial.chebyshev.chebpow,
    numlua.polynomial.chebyshev.chebval,
    numlua.polynomial.chebyshev.cheb2poly,
    numlua.polynomial.chebyshev.poly2cheb)
end)

test("Legendre complex mul/div/pow and conversions", function()
  check_basis(numlua.polynomial.legendre.legmul,
    numlua.polynomial.legendre.legdiv,
    numlua.polynomial.legendre.legpow,
    numlua.polynomial.legendre.legval,
    numlua.polynomial.legendre.leg2poly,
    numlua.polynomial.legendre.poly2leg)
end)

test("Hermite complex mul/div/pow and conversions", function()
  check_basis(numlua.polynomial.hermite.hermmul,
    numlua.polynomial.hermite.hermdiv,
    numlua.polynomial.hermite.hermpow,
    numlua.polynomial.hermite.hermval,
    numlua.polynomial.hermite.herm2poly,
    numlua.polynomial.hermite.poly2herm)
end)

test("HermiteE complex mul/div/pow and conversions", function()
  check_basis(numlua.polynomial.hermite_e.hermemul,
    numlua.polynomial.hermite_e.hermediv,
    numlua.polynomial.hermite_e.hermepow,
    numlua.polynomial.hermite_e.hermeval,
    numlua.polynomial.hermite_e.herme2poly,
    numlua.polynomial.hermite_e.poly2herme)
end)

test("Laguerre complex mul/div/pow and conversions", function()
  check_basis(numlua.polynomial.laguerre.lagmul,
    numlua.polynomial.laguerre.lagdiv,
    numlua.polynomial.laguerre.lagpow,
    numlua.polynomial.laguerre.lagval,
    numlua.polynomial.laguerre.lag2poly,
    numlua.polynomial.laguerre.poly2lag)
end)
