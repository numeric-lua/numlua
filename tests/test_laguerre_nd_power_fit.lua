--
-- Laguerre weight/Gauss quadrature/fit and multidimensional lagval.
--

local numlua = require("numlua")
local lag = numlua.polynomial.laguerre

test("lagweight returns exp(-x)", function()
  assert_tensor(lag.lagweight({ 0, 1, -1 }),
    { 1, math.exp(-1), math.exp(1) })
  assert_near(lag.lagweight(0.5):item(), math.exp(-0.5), 1e-9)
end)

test("laggauss returns Gauss-Laguerre nodes and weights", function()
  local nodes, weights = lag.laggauss(2)
  local root2 = math.sqrt(2)
  assert_near(nodes:totable(), { 2 - root2, 2 + root2 }, 1e-9)
  assert_near(weights:totable(),
    { (2 + root2) / 4, (2 - root2) / 4 }, 1e-9)
  local n1, w1 = lag.laggauss(1)
  assert_near(n1:totable(), { 1 }, 1e-9)
  assert_near(w1:totable(), { 1 }, 1e-9)
  assert_error(function() lag.laggauss(0) end, "positive integer")
end)

test("lagfit recovers Laguerre coefficients with options", function()
  local x = { 0, 0.5, 1, 2 }
  local y = {}
  for index = 1, #x do y[index] = lag.lagval(x[index], { 1, 2, 3 }):item() end
  assert_near(lag.lagfit(x, y, 2):totable(), { 1, 2, 3 }, 1e-5)
  assert_near(lag.lagfit(x, y, 2, { w = { 1, 2, 3, 4 },
    rcond = 1e-12 }):totable(), { 1, 2, 3 }, 1e-5)
end)

test("lagval multidimensional tensor=true", function()
  local c = { { 1, 2 }, { 3, 4 } }
  assert_tensor(lag.lagval({ 0, 1 }, c), { { 4, 1 }, { 6, 2 } })
  assert_tensor(lag.lagval(0, c), { 4, 6 })
end)

test("lagval multidimensional tensor=false", function()
  local c = { { 1, 2 }, { 3, 4 } }
  assert_tensor(lag.lagval({ 0, 1 }, c, false), { 4, 2 })
  assert_error(function() lag.lagval({ 0, 1 }, c, "bad") end, "boolean")
end)
