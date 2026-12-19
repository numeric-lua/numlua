--
-- Legendre valnd, vander2d/3d, grid2d/3d.
--

local numlua = require("numlua")
local leg = numlua.polynomial.legendre

local c2 = { { 1, 2 }, { 3, 4 } }

test("legvalnd evaluates generic N-D series", function()
  assert_tensor(leg.legvalnd({ { 0, 1 }, { 0, 1 } }, c2), { 1, 10 })
  assert_near(leg.legvalnd({ 1, 1 }, c2):item(), 10, 1e-9)
  assert_error(function() leg.legvalnd({}, c2) end, "non-empty")
end)

test("legvander2d builds flattened tensor-product columns", function()
  local v = leg.legvander2d({ 1, 2 }, { 3, 4 }, { 1, 1 })
  assert_shape(v, { 2, 4 })
  assert_near(v:totable(), {
    { 1, 3, 1, 3 },
    { 1, 4, 2, 8 },
  }, 1e-9)
end)

test("legvander3d builds flattened tensor-product columns", function()
  local v = leg.legvander3d(1, 1, 1, { 1, 1, 1 })
  assert_shape(v, { 1, 8 })
  assert_near(v:totable(), { { 1, 1, 1, 1, 1, 1, 1, 1 } }, 1e-9)
end)

test("leggrid2d evaluates a tensor-product grid", function()
  assert_tensor(leg.leggrid2d({ 0, 1 }, { 0, 1 }, c2),
    { { 1, 3 }, { 4, 10 } })
  assert_near(leg.leggrid2d(1, 1, c2):item(), 10, 1e-9)
end)

test("leggrid3d evaluates a 3-D tensor-product grid", function()
  local c3 = { { { 1, 2 }, { 3, 4 } }, { { 5, 6 }, { 7, 8 } } }
  local grid = leg.leggrid3d({ 0, 1 }, { 0, 1 }, { 0, 1 }, c3)
  assert_shape(grid, { 2, 2, 2 })
  assert_near(grid:sum():item(), 90, 1e-9)
end)
