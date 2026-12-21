--
-- Probabilists' Hermite weight/Gauss/fit and multidimensional hermeval.
--

local numlua = require("numlua")
local he = numlua.polynomial.hermite_e

test("hermeweight returns exp(-x^2/2)", function()
  assert_tensor(he.hermeweight({ 0, 1, -1 }),
    { 1, math.exp(-0.5), math.exp(-0.5) })
  assert_near(he.hermeweight(0.5):item(), math.exp(-0.125), 1e-9)
end)

test("hermegauss returns Gauss-Hermite probabilists nodes/weights", function()
  local nodes, weights = he.hermegauss(2)
  local root_two_pi = math.sqrt(2 * math.pi)
  assert_near(nodes:totable(), { -1, 1 }, 1e-9)
  assert_near(weights:totable(),
    { root_two_pi / 2, root_two_pi / 2 }, 1e-9)
  local n1, w1 = he.hermegauss(1)
  assert_near(n1:totable(), { 0 }, 1e-9)
  assert_near(w1:totable(), { root_two_pi }, 1e-9)
  assert_error(function() he.hermegauss(0) end, "positive integer")
end)

test("hermefit recovers coefficients with options", function()
  local x = { 0, 0.5, -0.5, 1 }
  local y = {}
  for index = 1, #x do y[index] = he.hermeval(x[index], { 1, 2, 3 }):item() end
  assert_near(he.hermefit(x, y, 2):totable(), { 1, 2, 3 }, 1e-5)
  assert_near(he.hermefit(x, y, 2, { w = { 1, 2, 3, 4 },
    rcond = 1e-12 }):totable(), { 1, 2, 3 }, 1e-5)
end)

test("hermeval multidimensional tensor=true", function()
  local c = { { 1, 2 }, { 3, 4 } }
  assert_tensor(he.hermeval({ 0, 1 }, c), { { 1, 4 }, { 2, 6 } })
  assert_tensor(he.hermeval(1, c), { 4, 6 })
end)

test("hermeval multidimensional tensor=false", function()
  local c = { { 1, 2 }, { 3, 4 } }
  assert_tensor(he.hermeval({ 0, 1 }, c, false), { 1, 6 })
  assert_error(function() he.hermeval({ 0, 1 }, c, "bad") end, "boolean")
end)
