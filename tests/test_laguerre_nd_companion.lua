--
-- Laguerre fromroots/roots/companion/2-D/3-D evaluation.
--

local numlua = require("numlua")
local lag = numlua.polynomial.laguerre

test("lagfromroots builds expected Laguerre series", function()
  assert_tensor(lag.lagfromroots({ 0, 1 }), { 1, -3, 2 })
  assert_tensor(lag.lagfromroots({}), { 1 })
end)

test("lagroots returns real roots from Laguerre series", function()
  local roots = lag.lagroots(lag.lagfromroots({ 0, 1 })):totable()
  table.sort(roots)
  assert_near(roots, { 0, 1 }, 1e-5)
  assert_tensor(lag.lagroots({ 0, 1 }), { 1 })
  assert_shape(lag.lagroots({ 1 }), { 0 })
end)

test("lagcompanion builds the companion matrix", function()
  assert_near(lag.lagcompanion({ 1, 2, 3 }):totable(),
    { { 1, -1 / 3 }, { -1, 13 / 3 } }, 1e-9)
  assert_near(lag.lagcompanion({ 1, 2 }):get(1, 1), 1.5, 1e-9)
  assert_error(function() lag.lagcompanion({ 1 }) end, "at least 1")
end)

test("lagval2d evaluates and pads coefficients", function()
  local c = { { 1, 2 }, { 3, 4 } }
  assert_tensor(lag.lagval2d({ 0, 1 }, { 0, 1 }, c), { 10, 1 })
  assert_near(lag.lagval2d(0, 0, c):item(), 10, 1e-9)
  assert_near(lag.lagval2d(0, 0, { 1, 2 }):item(), 3, 1e-9)
end)

test("lagval3d evaluates and pads coefficients", function()
  local c = { { { 1 } }, { { 2 } } }
  assert_near(lag.lagval3d(0, 0, 0, c):item(), 3, 1e-9)
  assert_near(lag.lagval3d(0, 0, 0, 7):item(), 7, 1e-9)
end)
