--
-- Complex evaluation for all polynomial basis val() helpers.
--

local numlua = require("numlua")
local torch = require("torch")

local function complex_scalar(real, imag)
  return torch.complex(torch.tensor(real, { dtype = "float64" }),
    torch.tensor(imag, { dtype = "float64" }))
end

local point = complex_scalar(2, 1)
local coefficients = torch.complex(
  torch.tensor({ 1, 3 }, { dtype = "float64" }),
  torch.tensor({ 2, 4 }, { dtype = "float64" }))

local function assert_value(tensor, expected_real, expected_imag)
  assert_true(tensor:is_complex())
  assert_eq(tensor:dtype(), "complex128")
  assert_near(tensor:real():item(), expected_real, 1e-9)
  assert_near(tensor:imag():item(), expected_imag, 1e-9)
end

test("chebval evaluates complex points and coefficients", function()
  local value = numlua.polynomial.chebyshev.chebval(point, coefficients)
  -- c0 + c1*x; T1(x)=x, (1+2i)+(3+4i)*(2+i)=3+13i
  assert_value(value, 3, 13)
  local vector = numlua.polynomial.chebyshev.chebval(
    point:reshape({ 1 }), coefficients)
  assert_shape(vector, { 1 })
  assert_near(vector:real():get(1), 3, 1e-9)
  assert_near(vector:imag():get(1), 13, 1e-9)
  local quadratic = numlua.polynomial.chebyshev.chebval(
    point, complex_scalar(1, 0), false)
  assert_value(quadratic, 1, 0)
end)

test("legval evaluates complex points and coefficients", function()
  local value = numlua.polynomial.legendre.legval(point, coefficients)
  -- P1(x)=x
  assert_value(value, 3, 13)
  local vector = numlua.polynomial.legendre.legval(
    point:reshape({ 1 }), coefficients)
  assert_shape(vector, { 1 })
  assert_near(vector:imag():get(1), 13, 1e-9)
  local constant = numlua.polynomial.legendre.legval(
    point, complex_scalar(2, 5))
  assert_value(constant, 2, 5)
end)

test("hermval evaluates complex points and coefficients", function()
  local value = numlua.polynomial.hermite.hermval(point, coefficients)
  -- H1(x)=2x, so c0+c1*(2x): (3+4i)*(4+2i)=4+22i; +c0=5+24i
  assert_value(value, 5, 24)
  local vector = numlua.polynomial.hermite.hermval(
    point:reshape({ 1 }), coefficients)
  assert_shape(vector, { 1 })
  assert_near(vector:real():get(1), 5, 1e-9)
  assert_near(vector:imag():get(1), 24, 1e-9)
end)

test("hermeval evaluates complex points and coefficients", function()
  local value = numlua.polynomial.hermite_e.hermeval(point, coefficients)
  -- He1(x)=x
  assert_value(value, 3, 13)
  local vector = numlua.polynomial.hermite_e.hermeval(
    point:reshape({ 1 }), coefficients)
  assert_shape(vector, { 1 })
  assert_near(vector:real():get(1), 3, 1e-9)
  assert_near(vector:imag():get(1), 13, 1e-9)
end)

test("lagval evaluates complex points and coefficients", function()
  local value = numlua.polynomial.laguerre.lagval(point, coefficients)
  -- L1(x)=1-x=-1-i; (3+4i)*(-1-i)=1-7i; +c0=2-5i
  assert_value(value, 2, -5)
  local vector = numlua.polynomial.laguerre.lagval(
    point:reshape({ 1 }), coefficients)
  assert_shape(vector, { 1 })
  assert_near(vector:real():get(1), 2, 1e-9)
  assert_near(vector:imag():get(1), -5, 1e-9)
end)
