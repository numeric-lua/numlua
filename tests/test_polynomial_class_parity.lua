--
-- Polynomial class parity: NumPy convert argument order, identity/fromroots
-- domain mapping, cast, basis_name, and has_sametype.
--

local numlua = require("numlua")
local torch = require("torch")

test("class convert supports NumPy domain/kind/window argument order", function()
  local Polynomial = numlua.polynomial.Polynomial
  local Chebyshev = numlua.polynomial.Chebyshev
  local p = Polynomial({ 1, 2, 3 })
  local converted = p:convert({ 0, 2 }, Chebyshev, nil)
  assert_eq(getmetatable(converted), Chebyshev._mt)
  assert_near(converted.domain:get(1), 0, 1e-9)
  assert_near(converted.domain:get(2), 2, 1e-9)
  for _, x in ipairs({ 0, 0.5, 1, 2 }) do
    assert_near(converted(x):item(), p(x):item(), 1e-8)
  end
  local custom = p:convert({ 0, 2 }, Chebyshev, { 0, 1 })
  assert_near(custom.window:get(1), 0, 1e-9)
  assert_near(custom.window:get(2), 1, 1e-9)
  for _, x in ipairs({ 0, 1, 2 }) do
    assert_near(custom(x):item(), p(x):item(), 1e-8)
  end
  local legacy_order = p:convert({ 0, 2 }, nil, Chebyshev)
  assert_near(legacy_order(1):item(), p(1):item(), 1e-8)
end)

test("class identity satisfies p(x) == x for custom domain/window", function()
  for _, name in ipairs({ "Polynomial", "Chebyshev", "Legendre", "Hermite",
      "HermiteE", "Laguerre" }) do
    local C = numlua.polynomial[name]
    local identity = C.identity({ 0, 2 }, { -1, 1 })
    assert_shape(identity.domain, { 2 })
    assert_near(identity.domain:get(2), 2, 1e-9)
    for _, x in ipairs({ 0, 0.5, 1, 2 }) do
      assert_near(identity(x):item(), x, 1e-8)
    end
  end
  local default = numlua.polynomial.Laguerre.identity()
  assert_near(default.domain:get(1), 0, 1e-9)
  assert_near(default(0.25):item(), 0.25, 1e-8)
  assert_error(function()
    numlua.polynomial.Polynomial.identity({ 0 }, nil)
  end, "2 elements")
end)

test("class fromroots maps roots and derives default domain", function()
  local Polynomial = numlua.polynomial.Polynomial
  local Chebyshev = numlua.polynomial.Chebyshev
  local p = Polynomial.fromroots({ 0, 2 })
  assert_shape(p.domain, { 2 })
  assert_near(p.domain:get(1), 0, 1e-9)
  assert_near(p.domain:get(2), 2, 1e-9)
  assert_near(p.window:get(1), -1, 1e-9)
  assert_near(p(0):item(), 0, 1e-8)
  assert_near(p(2):item(), 0, 1e-8)
  local recovered = p:roots()
  local values = recovered:totable()
  table.sort(values)
  assert_near(values, { 0, 2 }, 1e-7)
  local custom = Chebyshev.fromroots({ 0, 2 }, { 0, 4 }, { -1, 1 })
  assert_near(custom.window:get(2), 1, 1e-9)
  assert_near(custom(0):item(), 0, 1e-8)
  assert_near(custom(2):item(), 0, 1e-8)
  local default_domain = Polynomial.fromroots({ 1, 2 }, {})
  assert_near(default_domain.domain:get(1), -1, 1e-9)
  assert_near(default_domain(2):item(), 0, 1e-7)
  local degenerate = Polynomial.fromroots({ 1 })
  assert_near(degenerate.domain:get(1), 0, 1e-9)
  assert_near(degenerate.domain:get(2), 2, 1e-9)
  assert_error(function() Polynomial.fromroots({{ 1 }}) end, "1-D")
end)

test("class cast converts instances to the target class", function()
  local Polynomial = numlua.polynomial.Polynomial
  local Chebyshev = numlua.polynomial.Chebyshev
  local p = Polynomial({ 1, 2, 3 })
  local cast = Chebyshev.cast(p)
  assert_eq(getmetatable(cast), Chebyshev._mt)
  assert_near(cast(0.5):item(), p(0.5):item(), 1e-8)
  local custom = Chebyshev.cast(p, { 0, 2 }, { -1, 1 })
  assert_near(custom.domain:get(2), 2, 1e-9)
  assert_near(custom(1):item(), p(1):item(), 1e-8)
  local back = Polynomial.cast(custom)
  assert_near(back(0.5):item(), p(0.5):item(), 1e-8)
  assert_error(function() Chebyshev.cast({ 1, 2 }) end, "instance")
end)

test("class exposes basis_name and has_sametype", function()
  local Polynomial = numlua.polynomial.Polynomial
  local Chebyshev = numlua.polynomial.Chebyshev
  local p = Polynomial({ 1, 2 })
  assert_eq(p.basis_name, "Polynomial")
  assert_eq(Chebyshev({ 1 }).basis_name, "Chebyshev")
  local q = Polynomial({ 2, 3 })
  assert_true(p:has_sametype(q))
  assert_false(p:has_sametype(Chebyshev({ 1 })))
end)
