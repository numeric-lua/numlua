--
-- numlua.polynomial.polynomial valnd/vander2d/3d/grid2d/3d.
--

local numlua = require("numlua")
local poly = numlua.polynomial.polynomial

local c2 = { { 1, 2 }, { 3, 4 } }

test("polynomial.polyvalnd evaluates generic N-D series", function()
  assert_tensor(poly.polyvalnd({ { 0, 1 }, { 0, 1 } }, c2), { 1, 10 })
  assert_near(poly.polyvalnd({ 1, 1 }, c2):item(), 10, 1e-9)
  assert_error(function() poly.polyvalnd({}, c2) end, "non-empty")
end)

test("polynomial.polyvander2d builds flattened columns", function()
  local v = poly.polyvander2d({ 1, 2 }, { 3, 4 }, { 1, 1 })
  assert_shape(v, { 2, 4 })
  assert_near(v:totable(), {
    { 1, 3, 1, 3 },
    { 1, 4, 2, 8 },
  }, 1e-9)
end)

test("polynomial.polyvander3d builds flattened columns", function()
  local v = poly.polyvander3d(1, 1, 1, { 1, 1, 1 })
  assert_shape(v, { 1, 8 })
  assert_near(v:totable(), { { 1, 1, 1, 1, 1, 1, 1, 1 } }, 1e-9)
end)

test("polynomial.polygrid2d evaluates a tensor-product grid", function()
  assert_tensor(poly.polygrid2d({ 0, 1 }, { 0, 1 }, c2),
    { { 1, 3 }, { 4, 10 } })
  assert_near(poly.polygrid2d(1, 1, c2):item(), 10, 1e-9)
end)

test("polynomial.polygrid3d evaluates a 3-D grid", function()
  local c3 = { { { 1, 2 }, { 3, 4 } }, { { 5, 6 }, { 7, 8 } } }
  local grid = poly.polygrid3d({ 0, 1 }, { 0, 1 }, { 0, 1 }, c3)
  assert_shape(grid, { 2, 2, 2 })
  assert_near(grid:sum():item(), 90, 1e-9)
end)
