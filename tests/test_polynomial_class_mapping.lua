--
-- Polynomial class domain/window mapping for convert/fit/deriv/integ/roots.
--

local numlua = require("numlua")
local torch = require("torch")

local function complex_from(real, imag, dtype)
  dtype = dtype or "float64"
  return torch.complex(torch.tensor(real, { dtype = dtype }),
    torch.tensor(imag, { dtype = dtype }))
end

test("class convert preserves values across domain/window changes", function()
  local Polynomial = numlua.polynomial.Polynomial
  local Chebyshev = numlua.polynomial.Chebyshev
  local p = Polynomial({ 1, 2, 3 })
  local converted = p:convert({ 0, 2 }, nil, Polynomial)
  assert_shape(converted.domain, { 2 })
  assert_near(converted.domain:get(1), 0, 1e-9)
  assert_near(converted.domain:get(2), 2, 1e-9)
  for _, x in ipairs({ 0, 0.5, 1, 2, 3 }) do
    assert_near(converted(x):item(), p(x):item(), 1e-8)
  end
  local cheb = p:convert(nil, nil, Chebyshev)
  assert_near(cheb(0.25):item(), p(0.25):item(), 1e-8)
  assert_near(cheb.domain:get(1), -1, 1e-9)
  local custom_window = p:convert({ 0, 2 }, { 0, 1 }, Chebyshev)
  for _, x in ipairs({ 0, 0.5, 1, 2 }) do
    assert_near(custom_window(x):item(), p(x):item(), 1e-8)
  end
  local complex_p = Polynomial(complex_from({ 1, 2 }, { 3, 4 }))
  local complex_converted = complex_p:convert({ 0, 2 }, nil, Chebyshev)
  assert_true(complex_converted.coef:is_complex())
  assert_near(complex_converted(1):real():item(),
    complex_p(1):real():item(), 1e-8)
  assert_near(complex_converted(1):imag():item(),
    complex_p(1):imag():item(), 1e-8)
end)

test("class fit maps domain/window and derives default domain from x", function()
  local Polynomial = numlua.polynomial.Polynomial
  local x = numlua.array({ 0, 1, 2 }, { dtype = "float64" })
  local y = numlua.array({ 1, 3, 5 }, { dtype = "float64" })
  local fitted = Polynomial.fit(x, y, 1)
  assert_shape(fitted.domain, { 2 })
  assert_near(fitted.domain:get(1), 0, 1e-9)
  assert_near(fitted.domain:get(2), 2, 1e-9)
  assert_shape(fitted.window, { 2 })
  assert_near(fitted.window:get(1), -1, 1e-9)
  assert_near(fitted.window:get(2), 1, 1e-9)
  assert_near(fitted(0):item(), 1, 1e-8)
  assert_near(fitted(1):item(), 3, 1e-8)
  assert_near(fitted(2):item(), 5, 1e-8)
  local custom = Polynomial.fit(x, y, 1,
    { domain = { 0, 2 }, window = { 0, 1 } })
  assert_near(custom.window:get(2), 1, 1e-9)
  assert_near(custom(1):item(), 3, 1e-8)
  local default_domain = Polynomial.fit(x, y, 1, { domain = {} })
  assert_near(default_domain.domain:get(1), -1, 1e-9)
  assert_near(default_domain(1):item(), 3, 1e-8)
  local constant_x = numlua.array({ 1, 1 }, { dtype = "float64" })
  local constant_y = numlua.array({ 2, 2 }, { dtype = "float64" })
  local constant = Polynomial.fit(constant_x, constant_y, 0)
  assert_near(constant.domain:get(1), 0, 1e-9)
  assert_near(constant.domain:get(2), 2, 1e-9)
end)

test("class deriv applies domain-to-window scale", function()
  local Polynomial = numlua.polynomial.Polynomial
  local p = Polynomial({ 1, 1 }, { 0, 1 }, { -1, 1 })
  local derivative = p:deriv()
  assert_near(derivative(0.5):item(), 2, 1e-9)
  local quadratic = Polynomial({ 1, 0, 1 }, { 0, 1 }, { -1, 1 })
  local second = quadratic:deriv(2)
  assert_near(second(0.5):item(), 8, 1e-9)
  assert_error(function() p:deriv(-1) end, "non-negative")
end)

test("class integ applies domain scale and lbnd mapping", function()
  local Polynomial = numlua.polynomial.Polynomial
  local constant = Polynomial({ 1 }, { 0, 2 }, { -1, 1 })
  local integral = constant:integ(1, 0, 0)
  assert_near(integral(1):item(), 1, 1e-9)
  assert_near(integral(2):item(), 2, 1e-9)
  local scaled = Polynomial({ 1 }, { 0, 1 }, { -1, 1 })
  local scaled_integral = scaled:integ(1, 0, 0)
  assert_near(scaled_integral(0.5):item(), 0.5, 1e-9)
  local linear = Polynomial({ 0, 1 })
  local from_one = linear:integ(1, 0, 1)
  assert_near(from_one(1):item(), 0, 1e-9)
  assert_near(from_one(3):item(), 4, 1e-9)
  assert_error(function() constant:integ(-1) end, "non-negative")
end)

test("class roots maps roots back from window to domain", function()
  local Polynomial = numlua.polynomial.Polynomial
  local p = Polynomial({ -1, 0, 1 }, { 0, 2 }, { -1, 1 })
  local roots = p:roots()
  local values = roots:totable()
  table.sort(values)
  assert_near(values, { 0, 2 }, 1e-7)
  local q = Polynomial({ 1, 0, 1 }, { 0, 2 }, { -1, 1 })
  local complex_roots = q:roots()
  assert_true(complex_roots:is_complex())
  assert_shape(complex_roots, { 2 })
end)
