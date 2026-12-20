--
-- Hermite valnd, vander2d/3d, grid2d/3d.
--

local numlua = require("numlua")
local herm = numlua.polynomial.hermite

local c2 = { { 1, 2 }, { 3, 4 } }

test("hermvalnd evaluates generic N-D series", function()
  assert_tensor(herm.hermvalnd({ { 0, 1 }, { 0, 1 } }, c2), { 1, 27 })
  assert_near(herm.hermvalnd({ 1, 1 }, c2):item(), 27, 1e-9)
  assert_error(function() herm.hermvalnd({}, c2) end, "non-empty")
end)

test("hermvander2d builds flattened tensor-product columns", function()
  local v = herm.hermvander2d({ 1, 2 }, { 3, 4 }, { 1, 1 })
  assert_shape(v, { 2, 4 })
  assert_near(v:totable(), {
    { 1, 6, 2, 12 },
    { 1, 8, 4, 32 },
  }, 1e-9)
end)

test("hermvander3d builds flattened tensor-product columns", function()
  local v = herm.hermvander3d(1, 1, 1, { 1, 1, 1 })
  assert_shape(v, { 1, 8 })
  assert_near(v:totable(), { { 1, 2, 2, 4, 2, 4, 4, 8 } }, 1e-9)
end)

test("hermgrid2d evaluates a tensor-product grid", function()
  assert_tensor(herm.hermgrid2d({ 0, 1 }, { 0, 1 }, c2),
    { { 1, 5 }, { 7, 27 } })
  assert_near(herm.hermgrid2d(1, 1, c2):item(), 27, 1e-9)
end)

test("hermgrid3d evaluates a 3-D tensor-product grid", function()
  local c3 = { { { 1, 2 }, { 3, 4 } }, { { 5, 6 }, { 7, 8 } } }
  local grid = herm.hermgrid3d({ 0, 1 }, { 0, 1 }, { 0, 1 }, c3)
  assert_shape(grid, { 2, 2, 2 })
  assert_near(grid:sum():item(), 288, 1e-9)
end)
