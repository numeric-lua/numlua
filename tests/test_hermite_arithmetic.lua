--
-- Hermite basis conversions and arithmetic.
--

local numlua = require("numlua")
local herm = numlua.polynomial.hermite

test("herm2poly converts to ascending power basis", function()
  assert_tensor(herm.herm2poly({ 1, 2, 3 }), { -5, 4, 12 })
  assert_tensor(herm.poly2herm({ 1, 2, 3 }), { 2.5, 1, 0.75 })
end)

test("herm2poly/poly2herm roundtrip", function()
  assert_tensor(herm.poly2herm(herm.herm2poly({ 1, 2, 3 })), { 1, 2, 3 })
end)

test("hermmul multiplies Hermite series", function()
  -- x = H1/2; x*x = (H2 + 2H0)/4
  assert_tensor(herm.hermmul({ 0, 0.5 }, { 0, 0.5 }), { 0.5, 0, 0.25 })
  local a = { 1, 2, 3 }
  local b = { 2, -1 }
  local product = herm.hermmul(a, b)
  assert_near(herm.hermval(0.4, product):item(),
    herm.hermval(0.4, a):item() * herm.hermval(0.4, b):item(), 1e-9)
end)

test("hermdiv returns quotient and remainder", function()
  local product = herm.hermmul({ 1, 2 }, { 0, 0.5 })
  local quotient, remainder = herm.hermdiv(product, { 0, 0.5 })
  assert_near(quotient:totable(), { 1, 2 }, 1e-9)
  assert_near(remainder:totable(), { 0 }, 1e-9)
  assert_error(function() herm.hermdiv({ 1 }, { 0 }) end, "division by zero")
end)

test("hermpow raises series with maxpower limit", function()
  assert_tensor(herm.hermpow({ 0, 0.5 }, 0), { 1 })
  assert_tensor(herm.hermpow({ 0, 0.5 }, 2), { 0.5, 0, 0.25 })
  assert_error(function() herm.hermpow({ 0, 0.5 }, 3, 2) end, "too large")
  assert_shape(herm.hermpow({ 0, 0.5 }, 3, 3), { 4 })
end)
