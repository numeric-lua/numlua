--
-- Probabilists' Hermite valnd, vander2d/3d, grid2d/3d.
--

local numlua = require("numlua")
local he = numlua.polynomial.hermite_e

local c2 = { { 1, 2 }, { 3, 4 } }

test("hermevalnd evaluates generic N-D series", function()
  assert_tensor(he.hermevalnd({ { 0, 1 }, { 0, 1 } }, c2), { 1, 10 })
  assert_near(he.hermevalnd({ 1, 1 }, c2):item(), 10, 1e-9)
  assert_error(function() he.hermevalnd({}, c2) end, "non-empty")
end)

test("hermevander2d builds flattened tensor-product columns", function()
  local v = he.hermevander2d({ 1, 2 }, { 3, 4 }, { 1, 1 })
  assert_shape(v, { 2, 4 })
  assert_near(v:totable(), {
    { 1, 3, 1, 3 },
    { 1, 4, 2, 8 },
  }, 1e-9)
end)

test("hermevander3d builds flattened tensor-product columns", function()
  local v = he.hermevander3d(1, 1, 1, { 1, 1, 1 })
  assert_shape(v, { 1, 8 })
  assert_near(v:totable(), { { 1, 1, 1, 1, 1, 1, 1, 1 } }, 1e-9)
end)

test("hermegrid2d evaluates a tensor-product grid", function()
  assert_tensor(he.hermegrid2d({ 0, 1 }, { 0, 1 }, c2),
    { { 1, 3 }, { 4, 10 } })
  assert_near(he.hermegrid2d(1, 1, c2):item(), 10, 1e-9)
end)

test("hermegrid3d evaluates a 3-D tensor-product grid", function()
  local c3 = { { { 1, 2 }, { 3, 4 } }, { { 5, 6 }, { 7, 8 } } }
  local grid = he.hermegrid3d({ 0, 1 }, { 0, 1 }, { 0, 1 }, c3)
  assert_shape(grid, { 2, 2, 2 })
  assert_near(grid:sum():item(), 90, 1e-9)
end)
