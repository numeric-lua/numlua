--
-- Probabilists' Hermite fromroots/roots/companion/2-D/3-D evaluation.
--

local numlua = require("numlua")
local he = numlua.polynomial.hermite_e

test("hermefromroots builds expected series", function()
  assert_tensor(he.hermefromroots({ -1, 1 }), { 0, 0, 1 })
  assert_tensor(he.hermefromroots({}), { 1 })
end)

test("hermeroots returns real roots from series", function()
  local roots = he.hermeroots({ 0, 0, 1 }):totable()
  table.sort(roots)
  assert_near(roots, { -1, 1 }, 1e-5)
  assert_shape(he.hermeroots({ 1 }), { 0 })
end)

test("hermecompanion builds the scaled companion matrix", function()
  assert_near(he.hermecompanion({ -1, 0, 1 }):totable(),
    { { 0, 2 }, { 1, 0 } }, 1e-9)
  assert_near(he.hermecompanion({ 2, 3 }):get(1, 1), -2 / 3, 1e-9)
  assert_error(function() he.hermecompanion({ 1 }) end, "at least 1")
end)

test("hermeval2d evaluates and pads coefficients", function()
  local c = { { 1, 2 }, { 3, 4 } }
  assert_tensor(he.hermeval2d({ 0, 1 }, { 0, 1 }, c), { 1, 10 })
  assert_near(he.hermeval2d(1, 1, c):item(), 10, 1e-9)
  assert_near(he.hermeval2d(1, 1, { 1, 2 }):item(), 3, 1e-9)
end)

test("hermeval3d evaluates and pads coefficients", function()
  local c = { { { 1 } }, { { 2 } } }
  assert_near(he.hermeval3d(1, 1, 1, c):item(), 3, 1e-9)
  assert_near(he.hermeval3d(0, 0, 0, 7):item(), 7, 1e-9)
end)
