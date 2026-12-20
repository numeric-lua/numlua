--
-- Laguerre basis conversions and arithmetic.
--

local numlua = require("numlua")
local lag = numlua.polynomial.laguerre

test("lag2poly converts to ascending power basis", function()
  assert_tensor(lag.lag2poly({ 1, 2, 3 }), { 6, -8, 1.5 })
  assert_tensor(lag.poly2lag({ 1, 2, 3 }), { 9, -14, 6 })
end)

test("lag2poly/poly2lag roundtrip", function()
  assert_tensor(lag.poly2lag(lag.lag2poly({ 1, 2, 3 })), { 1, 2, 3 })
end)

test("lagmul multiplies Laguerre series", function()
  -- x = L0 - L1; x*x = 2L0 - 4L1 + 2L2
  assert_tensor(lag.lagmul({ 1, -1 }, { 1, -1 }), { 2, -4, 2 })
  local a = { 1, 2, 3 }
  local b = { 2, -1 }
  local product = lag.lagmul(a, b)
  assert_near(lag.lagval(0.4, product):item(),
    lag.lagval(0.4, a):item() * lag.lagval(0.4, b):item(), 1e-9)
end)

test("lagdiv returns quotient and remainder", function()
  local product = lag.lagmul({ 1, 2 }, { 1, -1 })
  local quotient, remainder = lag.lagdiv(product, { 1, -1 })
  assert_near(quotient:totable(), { 1, 2 }, 1e-9)
  assert_near(remainder:totable(), { 0 }, 1e-9)
  assert_error(function() lag.lagdiv({ 1 }, { 0 }) end, "division by zero")
end)

test("lagpow raises series with maxpower limit", function()
  assert_tensor(lag.lagpow({ 1, -1 }, 0), { 1 })
  assert_tensor(lag.lagpow({ 1, -1 }, 2), { 2, -4, 2 })
  assert_error(function() lag.lagpow({ 1, -1 }, 3, 2) end, "too large")
  assert_shape(lag.lagpow({ 1, -1 }, 3, 3), { 4 })
end)
