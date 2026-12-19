--
-- Legendre multiplication/division/power and multidimensional legval.
--

local numlua = require("numlua")
local leg = numlua.polynomial.legendre

test("legmul multiplies Legendre series", function()
  assert_tensor(leg.legmul({ 0, 1 }, { 0, 1 }), { 1 / 3, 0, 2 / 3 })
  local a = { 1, 2, 3 }
  local b = { 2, -1 }
  local product = leg.legmul(a, b)
  assert_near(leg.legval(0.4, product):item(),
    leg.legval(0.4, a):item() * leg.legval(0.4, b):item(), 1e-9)
end)

test("legdiv returns quotient and remainder", function()
  local product = leg.legmul({ 1, 2 }, { 0, 1 })
  local quotient, remainder = leg.legdiv(product, { 0, 1 })
  assert_near(quotient:totable(), { 1, 2 }, 1e-9)
  assert_near(remainder:totable(), { 0 }, 1e-9)
  assert_error(function() leg.legdiv({ 1 }, { 0 }) end, "division by zero")
end)

test("legpow raises series with maxpower limit", function()
  assert_tensor(leg.legpow({ 0, 1 }, 0), { 1 })
  assert_tensor(leg.legpow({ 0, 1 }, 2), { 1 / 3, 0, 2 / 3 })
  assert_error(function() leg.legpow({ 0, 1 }, 3, 2) end, "too large")
  assert_shape(leg.legpow({ 0, 1 }, 3, 3), { 4 })
end)

test("legval multidimensional tensor=true", function()
  local c = { { 1, 2 }, { 3, 4 } }
  local values = leg.legval({ 0, 1 }, c)
  assert_tensor(values, { { 1, 4 }, { 2, 6 } })
  assert_tensor(leg.legval(2, c), { 7, 10 })
end)

test("legval multidimensional tensor=false", function()
  local c = { { 1, 2 }, { 3, 4 } }
  assert_tensor(leg.legval({ 0, 1 }, c, false), { 1, 6 })
  assert_error(function() leg.legval({ 0, 1 }, c, "bad") end, "boolean")
end)
