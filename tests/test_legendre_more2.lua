--
-- Legendre weight/Gauss nodes/fit/basis conversions.
--

local numlua = require("numlua")
local leg = numlua.polynomial.legendre

test("legweight returns ones", function()
  assert_tensor(leg.legweight({ -2, 0, 3 }), { 1, 1, 1 })
  assert_near(leg.legweight(0.5):item(), 1, 1e-9)
end)

test("leggauss returns Gauss-Legendre nodes and weights", function()
  local nodes, weights = leg.leggauss(2)
  local expected = 1 / math.sqrt(3)
  assert_near(nodes:totable(), { -expected, expected }, 1e-9)
  assert_near(weights:totable(), { 1, 1 }, 1e-9)
  local n3, w3 = leg.leggauss(3)
  assert_near(n3:totable(), { -math.sqrt(3 / 5), 0, math.sqrt(3 / 5) },
    1e-9)
  assert_near(w3:totable(), { 5 / 9, 8 / 9, 5 / 9 }, 1e-9)
  assert_error(function() leg.leggauss(0) end, "positive integer")
end)

test("legfit recovers Legendre coefficients with options", function()
  local x = { 0, 0.5, -0.5, 1 }
  local y = {}
  for index = 1, #x do y[index] = leg.legval(x[index], { 1, 2, 3 }):item() end
  assert_near(leg.legfit(x, y, 2):totable(), { 1, 2, 3 }, 1e-5)
  assert_near(leg.legfit(x, y, 2, { w = { 1, 2, 3, 4 },
    rcond = 1e-12 }):totable(), { 1, 2, 3 }, 1e-5)
end)

test("poly2leg converts monomial coefficients", function()
  assert_tensor(leg.poly2leg({ 1, 2, 3 }), { 2, 2, 2 })
  assert_tensor(leg.leg2poly({ 1, 2, 3 }), { -0.5, 2, 4.5 })
end)

test("leg2poly/poly2leg roundtrip", function()
  assert_tensor(leg.leg2poly(leg.poly2leg({ 1, 2, 3, 4 })),
    { 1, 2, 3, 4 })
end)
