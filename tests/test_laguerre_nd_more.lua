--
-- Laguerre valnd, vander2d/3d, grid2d/3d.
--

local numlua = require("numlua")
local lag = numlua.polynomial.laguerre

local c2 = { { 1, 2 }, { 3, 4 } }

test("lagvalnd evaluates generic N-D series", function()
  assert_tensor(lag.lagvalnd({ { 0, 1 }, { 0, 1 } }, c2), { 10, 1 })
  assert_near(lag.lagvalnd({ 0, 0 }, c2):item(), 10, 1e-9)
  assert_error(function() lag.lagvalnd({}, c2) end, "non-empty")
end)

test("lagvander2d builds flattened tensor-product columns", function()
  local v = lag.lagvander2d({ 1, 2 }, { 3, 4 }, { 1, 1 })
  assert_shape(v, { 2, 4 })
  assert_near(v:totable(), {
    { 1, -2, 0, 0 },
    { 1, -3, -1, 3 },
  }, 1e-9)
end)

test("lagvander3d builds flattened tensor-product columns", function()
  local v = lag.lagvander3d(0, 0, 0, { 1, 1, 1 })
  assert_shape(v, { 1, 8 })
  assert_near(v:totable(), { { 1, 1, 1, 1, 1, 1, 1, 1 } }, 1e-9)
end)

test("laggrid2d evaluates a tensor-product grid", function()
  assert_tensor(lag.laggrid2d({ 0, 1 }, { 0, 1 }, c2),
    { { 10, 4 }, { 3, 1 } })
  assert_near(lag.laggrid2d(0, 0, c2):item(), 10, 1e-9)
end)

test("laggrid3d evaluates a 3-D tensor-product grid", function()
  local c3 = { { { 1, 1 }, { 1, 1 } }, { { 1, 1 }, { 1, 1 } } }
  local grid = lag.laggrid3d({ 0, 1 }, { 0, 1 }, { 0, 1 }, c3)
  assert_shape(grid, { 2, 2, 2 })
  assert_near(grid:sum():item(), 27, 1e-9)
end)
