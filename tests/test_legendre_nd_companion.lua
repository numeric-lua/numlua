--
-- Legendre fromroots/roots/companion/2-D/3-D evaluation.
--

local numlua = require("numlua")
local leg = numlua.polynomial.legendre

test("legfromroots builds expected Legendre series", function()
  assert_tensor(leg.legfromroots({ -1, 1 }), { -2 / 3, 0, 2 / 3 })
  assert_tensor(leg.legfromroots({}), { 1 })
end)

test("legroots returns real roots from Legendre series", function()
  local roots = leg.legroots({ -1, 0, 1 }):totable()
  table.sort(roots)
  assert_near(roots, { -1, 1 }, 1e-6)
  assert_shape(leg.legroots({ 1 }), { 0 })
end)

test("legcompanion builds the scaled companion matrix", function()
  assert_near(leg.legcompanion({ -1, 0, 1 }):totable(),
    { { 0, math.sqrt(3) }, { 1 / math.sqrt(3), 0 } }, 1e-9)
  assert_near(leg.legcompanion({ 2, 3 }):get(1, 1), -2 / 3, 1e-9)
  assert_error(function() leg.legcompanion({ 1 }) end, "at least 1")
end)

test("legval2d evaluates and pads coefficients", function()
  local c = { { 1, 2 }, { 3, 4 } }
  assert_tensor(leg.legval2d({ 0, 1 }, { 0, 1 }, c), { 1, 10 })
  assert_near(leg.legval2d(1, 1, { 1, 2 }):item(), 3, 1e-9)
  assert_near(leg.legval2d(1, 1, 5):item(), 5, 1e-9)
end)

test("legval3d evaluates and pads coefficients", function()
  local c = { { { 1 } }, { { 2 } } }
  assert_near(leg.legval3d(1, 1, 1, c):item(), 3, 1e-9)
  assert_near(leg.legval3d(0, 0, 0, 7):item(), 7, 1e-9)
end)
