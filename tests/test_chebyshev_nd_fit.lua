--
-- Chebyshev 2-D/3-D evaluation, grid, and fitting.
--

local numlua = require("numlua")
local cheb = numlua.polynomial.chebyshev

local c2 = { { 1, 2 }, { 3, 4 } }

test("chebval2d evaluates pairwise coefficients", function()
  -- 1 + 2*T1(y) + 3*T1(x) + 4*T1(x)*T1(y)
  local value = cheb.chebval2d({ 0, 1 }, { 0, 1 }, c2)
  assert_tensor(value, { 1, 10 })
  assert_near(cheb.chebval2d(1, 1, c2):item(), 10, 1e-9)
end)

test("chebval3d evaluates 3-D coefficients", function()
  local c3 = { { { 1, 2 }, { 3, 4 } }, { { 5, 6 }, { 7, 8 } } }
  assert_near(cheb.chebval3d(0, 0, 0, c3):item(), 1, 1e-9)
  assert_near(cheb.chebval3d(1, 1, 1, c3):item(), 36, 1e-9)
end)

test("chebgrid2d evaluates a tensor-product grid", function()
  local grid = cheb.chebgrid2d({ 0, 1 }, { 0, 1 }, c2)
  assert_tensor(grid, { { 1, 3 }, { 4, 10 } })
end)

test("chebgrid3d evaluates a 3-D tensor-product grid", function()
  local c3 = { { { 1, 2 }, { 3, 4 } }, { { 5, 6 }, { 7, 8 } } }
  local grid = cheb.chebgrid3d({ 0, 1 }, { 0, 1 }, { 0, 1 }, c3)
  assert_shape(grid, { 2, 2, 2 })
  assert_near(grid:sum():item(), 90, 1e-9)
end)

test("chebfit recovers Chebyshev coefficients", function()
  local x = { 0, 0.5, -0.5, 1 }
  local y = {}
  for index = 1, #x do
    y[index] = cheb.chebval(x[index], { 1, 2, 3 }):item()
  end
  local fitted = cheb.chebfit(x, y, 2)
  assert_near(fitted:totable(), { 1, 2, 3 }, 1e-5)
end)
