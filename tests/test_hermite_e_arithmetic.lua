--
-- Probabilists' Hermite basis conversions and arithmetic.
--

local numlua = require("numlua")
local he = numlua.polynomial.hermite_e

test("herme2poly converts to ascending power basis", function()
  assert_tensor(he.herme2poly({ 1, 2, 3 }), { -2, 2, 3 })
  assert_tensor(he.poly2herme({ 1, 2, 3 }), { 4, 2, 3 })
end)

test("herme2poly/poly2herme roundtrip", function()
  assert_tensor(he.poly2herme(he.herme2poly({ 1, 2, 3 })), { 1, 2, 3 })
end)

test("hermemul multiplies probabilists' Hermite series", function()
  assert_tensor(he.hermemul({ 0, 1 }, { 0, 1 }), { 1, 0, 1 })
  local a = { 1, 2, 3 }
  local b = { 2, -1 }
  local product = he.hermemul(a, b)
  assert_near(he.hermeval(0.4, product):item(),
    he.hermeval(0.4, a):item() * he.hermeval(0.4, b):item(), 1e-9)
end)

test("hermediv returns quotient and remainder", function()
  local product = he.hermemul({ 1, 2 }, { 0, 1 })
  local quotient, remainder = he.hermediv(product, { 0, 1 })
  assert_near(quotient:totable(), { 1, 2 }, 1e-9)
  assert_near(remainder:totable(), { 0 }, 1e-9)
  assert_error(function() he.hermediv({ 1 }, { 0 }) end, "division by zero")
end)

test("hermepow raises series with maxpower limit", function()
  assert_tensor(he.hermepow({ 0, 1 }, 0), { 1 })
  assert_tensor(he.hermepow({ 0, 1 }, 2), { 1, 0, 1 })
  assert_error(function() he.hermepow({ 0, 1 }, 3, 2) end, "too large")
  assert_shape(he.hermepow({ 0, 1 }, 3, 3), { 4 })
end)
