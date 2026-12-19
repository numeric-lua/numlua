--
-- Chebyshev points, line, mulx, companion.
--

local numlua = require("numlua")
local cheb = numlua.polynomial.chebyshev

test("chebpts1 returns first-kind points", function()
  local points = cheb.chebpts1(2)
  local root2 = math.sqrt(2) / 2
  assert_near(points:totable(), { -root2, root2 }, 1e-9)
  assert_near(cheb.chebpts1(1):item(), 0, 1e-9)
end)

test("chebpts2 returns second-kind points", function()
  assert_near(cheb.chebpts2(3):totable(), { -1, 0, 1 }, 1e-9)
  assert_near(cheb.chebpts2(2):totable(), { -1, 1 }, 1e-9)
  assert_error(function() cheb.chebpts2(1) end, ">= 2")
end)

test("chebmulx multiplies by x", function()
  assert_tensor(cheb.chebmulx({ 1 }), { 0, 1 })
  assert_tensor(cheb.chebmulx({ 0, 1 }), { 0.5, 0, 0.5 })
  local x = 0.7
  local c = { 2, -1, 3 }
  assert_near(cheb.chebval(x, cheb.chebmulx(c)):item(),
    x * cheb.chebval(x, c):item(), 1e-9)
end)

test("chebline builds a linear series", function()
  local line = cheb.chebline(2, -3)
  assert_tensor(line, { 2, -3 })
  assert_near(cheb.chebval(4, line):item(), -10, 1e-9)
end)

test("chebcompanion builds the Chebyshev companion matrix", function()
  assert_near(cheb.chebcompanion({ -1, 0, 1 }):totable(),
    { { 0, math.sqrt(2) }, { math.sqrt(0.5), 0 } }, 1e-9)
  assert_near(cheb.chebcompanion({ 2, 3 }):get(1, 1), -2 / 3, 1e-9)
  assert_error(function() cheb.chebcompanion({ 1 }) end, "at least 1")
end)
