--
-- Hermite weight/Gauss quadrature/fit and multidimensional hermval.
--

local numlua = require("numlua")
local herm = numlua.polynomial.hermite

test("hermweight returns exp(-x^2)", function()
  assert_tensor(herm.hermweight({ 0, 1, -1 }),
    { 1, math.exp(-1), math.exp(-1) })
  assert_near(herm.hermweight(0.5):item(), math.exp(-0.25), 1e-9)
end)

test("hermgauss returns Gauss-Hermite nodes and weights", function()
  local nodes, weights = herm.hermgauss(3)
  local root = math.sqrt(3 / 2)
  assert_near(nodes:totable(), { -root, 0, root }, 1e-9)
  local root_pi = math.sqrt(math.pi)
  assert_near(weights:totable(),
    { root_pi / 6, 2 * root_pi / 3, root_pi / 6 }, 1e-9)
  local n1, w1 = herm.hermgauss(1)
  assert_near(n1:totable(), { 0 }, 1e-9)
  assert_near(w1:totable(), { root_pi }, 1e-9)
  assert_error(function() herm.hermgauss(0) end, "positive integer")
end)

test("hermfit recovers Hermite coefficients with options", function()
  local x = { 0, 0.5, -0.5, 1 }
  local y = {}
  for index = 1, #x do
    y[index] = herm.hermval(x[index], { 1, 2, 3 }):item()
  end
  assert_near(herm.hermfit(x, y, 2):totable(), { 1, 2, 3 }, 1e-5)
  assert_near(herm.hermfit(x, y, 2, { w = { 1, 2, 3, 4 },
    rcond = 1e-12 }):totable(), { 1, 2, 3 }, 1e-5)
end)

test("hermval multidimensional tensor=true", function()
  local c = { { 1, 2 }, { 3, 4 } }
  assert_tensor(herm.hermval({ 0, 1 }, c), { { 1, 7 }, { 2, 10 } })
  assert_tensor(herm.hermval(1, c), { 7, 10 })
end)

test("hermval multidimensional tensor=false", function()
  local c = { { 1, 2 }, { 3, 4 } }
  assert_tensor(herm.hermval({ 0, 1 }, c, false), { 1, 10 })
  assert_error(function() herm.hermval({ 0, 1 }, c, "bad") end, "boolean")
end)
