--
-- Additional polynomial class methods: convert, cutdeg/truncate, linspace,
-- mapparms/has_same*, and Chebyshev.interpolate.
--

local numlua = require("numlua")
local torch = require("torch")

local function complex_from(real, imag, dtype)
  dtype = dtype or "float64"
  return torch.complex(torch.tensor(real, { dtype = dtype }),
    torch.tensor(imag, { dtype = dtype }))
end

test("polynomial classes convert between bases and preserve values", function()
  local Polynomial = numlua.polynomial.Polynomial
  local Chebyshev = numlua.polynomial.Chebyshev
  local Legendre = numlua.polynomial.Legendre
  local Hermite = numlua.polynomial.Hermite
  local HermiteE = numlua.polynomial.HermiteE
  local Laguerre = numlua.polynomial.Laguerre
  local p = Polynomial({ 1, 2, 3 })
  for _, target in ipairs({ Chebyshev, Legendre, Hermite, HermiteE,
      Laguerre }) do
    local converted = p:convert(nil, nil, target)
    assert_eq(getmetatable(converted), target._mt)
    assert_near(converted(0.25):item(), p(0.25):item(), 1e-8)
    local back = converted:convert(nil, nil, Polynomial)
    assert_near(back(0.25):item(), p(0.25):item(), 1e-8)
  end
  local same = p:convert(nil, nil, Polynomial)
  assert_true(same == p)
  local complex_p = Polynomial(complex_from({ 1, 2 }, { 3, 4 }))
  local complex_cheb = complex_p:convert(nil, nil, Chebyshev)
  assert_true(complex_cheb.coef:is_complex())
  assert_eq(complex_cheb.coef:dtype(), "complex128")
  assert_error(function() p:convert(nil, nil, numlua.polynomial) end,
    "kind")
end)

test("polynomial classes cutdeg and truncate adjust coefficient degree", function()
  local Polynomial = numlua.polynomial.Polynomial
  local p = Polynomial({ 1, 2, 3, 4 })
  local cut = p:cutdeg(1)
  assert_shape(cut.coef, { 2 })
  assert_near(cut(2):item(), 5, 1e-9)
  local full = p:cutdeg(10)
  assert_true(full == p)
  local trunc = p:truncate(1)
  assert_shape(trunc.coef, { 2 })
  assert_near(trunc(2):item(), 5, 1e-9)
  local padded = p:truncate(5)
  assert_shape(padded.coef, { 6 })
  assert_near(padded(2):item(), p(2):item(), 1e-9)
  assert_near(padded.coef:get(6), 0, 0)
  local complex_p = Polynomial(complex_from({ 1, 2 }, { 3, 4 }))
  local complex_padded = complex_p:truncate(3)
  assert_true(complex_padded.coef:is_complex())
  assert_shape(complex_padded.coef, { 4 })
  assert_error(function() p:cutdeg(-1) end, "non-negative")
  assert_error(function() p:truncate(1.5) end, "non-negative")
end)

test("polynomial classes linspace returns grid and values", function()
  local Polynomial = numlua.polynomial.Polynomial
  local p = Polynomial({ 1, 2, 3 })
  local x, y = p:linspace(5)
  assert_shape(x, { 5 })
  assert_shape(y, { 5 })
  assert_near(x:totable(), { -1, -0.5, 0, 0.5, 1 }, 1e-9)
  local expected = p(x)
  assert_near(y:totable(), expected:totable(), 1e-9)
  local x2, y2 = p:linspace(3, { 0, 2 })
  assert_near(x2:totable(), { 0, 1, 2 }, 1e-9)
  assert_near(y2:totable(), { 1, 6, 17 }, 1e-9)
  local empty_x, empty_y = p:linspace(0)
  assert_shape(empty_x, { 0 })
  assert_shape(empty_y, { 0 })
  assert_error(function() p:linspace(-1) end, "non-negative")
end)

test("polynomial classes expose mapparms and has_same helpers", function()
  local Polynomial = numlua.polynomial.Polynomial
  local p = Polynomial({ 1, 2 }, { 0, 2 }, { -1, 1 })
  local offset, scale = p:mapparms()
  assert_near(offset, -1, 1e-9)
  assert_near(scale, 1, 1e-9)
  local q = Polynomial({ 1, 2 }, { 0, 2 }, { -1, 1 })
  assert_true(p:has_samecoef(q))
  assert_true(p:has_samedomain(q))
  assert_true(p:has_samewindow(q))
  assert_false(p:has_samecoef(Polynomial({ 1, 3 }, { 0, 2 }, { -1, 1 })))
  assert_false(p:has_samedomain(Polynomial({ 1, 2 }, { -1, 1 },
    { -1, 1 })))
  assert_false(p:has_samewindow(Polynomial({ 1, 2 }, { 0, 2 },
    { 0, 1 })))
  assert_false(p:has_samecoef(numlua.polynomial.Chebyshev({ 1, 2 })))
end)

test("Chebyshev.interpolate constructs interpolating class instances", function()
  local Chebyshev = numlua.polynomial.Chebyshev
  local function square(x) return x:mul(x) end
  local p = Chebyshev.interpolate(square, 2)
  assert_shape(p.coef, { 3 })
  assert_near(p(0.5):item(), 0.25, 1e-9)
  assert_near(p(-0.5):item(), 0.25, 1e-9)
  local mapped = Chebyshev.interpolate(square, 2, { 0, 2 })
  assert_shape(mapped.domain, { 2 })
  assert_near(mapped.domain:get(1), 0, 1e-9)
  assert_near(mapped.domain:get(2), 2, 1e-9)
  assert_near(mapped(1):item(), 1, 1e-7)
  assert_near(mapped(2):item(), 4, 1e-7)
  assert_error(function() Chebyshev.interpolate(5, 2) end, "function")
  assert_error(function() Chebyshev.interpolate(square, -1) end,
    "non-negative")
end)
