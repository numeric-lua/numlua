--
-- Polynomial class facades (Polynomial/Chebyshev/Legendre/Hermite/HermiteE/
-- Laguerre).
--

local numlua = require("numlua")
local torch = require("torch")

local function complex_from(real, imag, dtype)
  dtype = dtype or "float64"
  return torch.complex(torch.tensor(real, { dtype = dtype }),
    torch.tensor(imag, { dtype = dtype }))
end

test("Polynomial class exposes core fields, evaluation, degree, trim", function()
  local Polynomial = numlua.polynomial.Polynomial
  local p = Polynomial({ 1, 2, 3 })
  assert_eq(p:degree(), 2)
  assert_shape(p.coef, { 3 })
  assert_near(p(2):item(), 17, 1e-9)
  assert_near(p:val(2):item(), 17, 1e-9)
  local trimmed = Polynomial({ 1, 2, 0 }):trim(0)
  assert_shape(trimmed.coef, { 2 })
  assert_eq(trimmed:degree(), 1)
  local copy = p:copy()
  assert_true(copy == p)
  local mapped = Polynomial({ 0, 1 }, { 0, 2 }, { -1, 1 })
  assert_near(mapped(1):item(), 0, 1e-9)
  assert_near(mapped(2):item(), 1, 1e-9)
  assert_error(function() Polynomial({}) end, "empty")
  assert_error(function() Polynomial({ 1 }, { 1 }) end, "2 elements")
  assert_error(function() Polynomial({ 1 }, nil, nil, 7) end, "symbol")
end)

test("Polynomial class arithmetic operators and divmod", function()
  local Polynomial = numlua.polynomial.Polynomial
  local p = Polynomial({ 1, 2 })
  local q = Polynomial({ 2, 1 })
  assert_near((p + q)(2):item(), 9, 1e-9)
  assert_near((p - q)(2):item(), 1, 1e-9)
  assert_near((p * q)(2):item(), 20, 1e-9)
  assert_near((p ^ 2)(2):item(), 25, 1e-9)
  assert_near((-p)(2):item(), -5, 1e-9)
  assert_near((p + 1)(2):item(), 6, 1e-9)
  assert_near((1 - p)(2):item(), -4, 1e-9)
  assert_near((2 * p)(2):item(), 10, 1e-9)
  assert_near((p / 2)(2):item(), 2.5, 1e-9)
  local quotient, remainder = p:divmod(Polynomial({ 1, 1 }))
  assert_true(quotient:degree() <= p:degree())
  assert_true(remainder:degree() <= p:degree())
  assert_error(function() return p / Polynomial({ 0 }) end, "zero")
  assert_error(function() return p ^ 1.5 end, "integer")
  assert_error(function()
    return p + numlua.polynomial.Chebyshev({ 1 })
  end, "both be Polynomial")
end)

test("Polynomial class calculus, roots, companion, and factories", function()
  local Polynomial = numlua.polynomial.Polynomial
  local p = Polynomial({ 1, 0, 1 })
  local derivative = p:deriv()
  assert_shape(derivative.coef, { 2 })
  assert_near(derivative(2):item(), 4, 1e-9)
  local integral = Polynomial({ 2 }):integ(1, 0, 0)
  assert_near(integral(2):item(), 4, 1e-9)
  local roots = p:roots()
  assert_true(roots:is_complex())
  assert_shape(roots, { 2 })
  local companion = p:companion()
  assert_shape(companion, { 2, 2 })
  local basis = Polynomial.basis(2)
  assert_near(basis(3):item(), 9, 1e-9)
  local identity = Polynomial.identity()
  assert_near(identity(4):item(), 4, 1e-9)
  local fromroots = Polynomial.fromroots({ 1, 2 })
  assert_near(fromroots(3):item(), 2, 1e-9)
  local x = numlua.array({ 0, 1, 2 }, { dtype = "float64" })
  local y = numlua.array({ 1, 3, 5 }, { dtype = "float64" })
  local fitted = Polynomial.fit(x, y, 1)
  assert_near(fitted(2):item(), 5, 1e-9)
  local complex_p = Polynomial(complex_from({ 1, 1 }, { 2, 0 }))
  local complex_product = complex_p * complex_p
  assert_true(complex_product.coef:is_complex())
  assert_near(complex_product:degree(), 2, 0)
end)

test("Chebyshev/Legendre classes wrap basis operations", function()
  local vecs = numlua.array({ 0, 1, 2 }, { dtype = "float64" })
  local ys = numlua.array({ 1, 3, 5 }, { dtype = "float64" })
  for _, name in ipairs({ "Chebyshev", "Legendre" }) do
    local C = numlua.polynomial[name]
    local p = C({ 1, 2 })
    local product = p * C({ 1, 1 })
    assert_near(product(1):item(), p(1):item() * C({ 1, 1 })(1):item(),
      1e-9)
    local derivative = p:deriv()
    assert_shape(derivative.coef, { 1 })
    local integral = p:integ()
    assert_shape(integral.coef, { 3 })
    local basis = C.basis(2)
    assert_eq(basis:degree(), 2)
    if name == "Chebyshev" then
      assert_near(basis(0):item(), -1, 1e-9)
    else
      assert_near(basis(0):item(), -0.5, 1e-9)
    end
    local fitted = C.fit(vecs, ys, 1)
    assert_near(fitted(2):item(), 5, 1e-9)
    local roots = C.fromroots({ 1, 2 }):roots()
    assert_shape(roots, { 2 })
    assert_error(function() return p ^ -1 end, "non-negative")
  end
end)

test("Hermite/HermiteE/Laguerre classes wrap basis operations", function()
  for _, name in ipairs({ "Hermite", "HermiteE", "Laguerre" }) do
    local C = numlua.polynomial[name]
    local p = C({ 1, 2 })
    local sum = p + p
    assert_near(sum(0.5):item(), 2 * p(0.5):item(), 1e-9)
    local difference = p - p
    assert_near(difference(0.5):item(), 0, 1e-9)
    local product = p * C({ 1 })
    assert_near(product(0.5):item(), p(0.5):item(), 1e-9)
    local quotient, remainder = p:divmod(C({ 1 }))
    assert_near(quotient(0.5):item(), p(0.5):item(), 1e-9)
    assert_near(remainder(0.5):item(), 0, 1e-9)
    local derivative = p:deriv()
    assert_eq(derivative:degree(), 0)
    local integral = p:integ()
    assert_eq(integral:degree(), 2)
    local basis = C.basis(2)
    assert_eq(basis:degree(), 2)
    local fromroots = C.fromroots(complex_from({ 1, -1 }, { 1, 0 }))
    local recovered = fromroots:roots()
    assert_true(recovered:is_complex())
    assert_shape(recovered, { 2 })
    local companion = p:companion()
    assert_shape(companion, { 1, 1 })
    assert_error(function()
      return C({ 1 }) + numlua.polynomial.Polynomial({ 1, 2 })
    end, "both be " .. name)
  end
end)
