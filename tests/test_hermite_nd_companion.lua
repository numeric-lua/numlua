--
-- Hermite fromroots/roots/companion/2-D/3-D evaluation.
--

local numlua = require("numlua")
local herm = numlua.polynomial.hermite

test("hermfromroots builds expected Hermite series", function()
  assert_tensor(herm.hermfromroots({ -1, 1 }), { -0.5, 0, 0.25 })
  assert_tensor(herm.hermfromroots({}), { 1 })
end)

test("hermroots returns real roots from Hermite series", function()
  local roots = herm.hermroots({ 0, 0, 1 }):totable()
  table.sort(roots)
  local expected = math.sqrt(0.5)
  assert_near(roots, { -expected, expected }, 1e-5)
  assert_shape(herm.hermroots({ 1 }), { 0 })
end)

test("hermcompanion builds the scaled companion matrix", function()
  assert_near(herm.hermcompanion({ 1, 0, 1 }):totable(),
    { { 0, 0.3535533905932738 }, { 0.7071067811865476, 0 } }, 1e-9)
  assert_near(herm.hermcompanion({ 2, 3 }):get(1, 1), -1 / 3, 1e-9)
  assert_error(function() herm.hermcompanion({ 1 }) end, "at least 1")
end)

test("hermval2d evaluates and pads coefficients", function()
  local c = { { 1, 2 }, { 3, 4 } }
  assert_tensor(herm.hermval2d({ 0, 1 }, { 0, 1 }, c), { 1, 27 })
  assert_near(herm.hermval2d(1, 1, c):item(), 27, 1e-9)
  assert_near(herm.hermval2d(1, 1, { 1, 2 }):item(), 5, 1e-9)
end)

test("hermval3d evaluates and pads coefficients", function()
  local c = { { { 1 } }, { { 2 } } }
  assert_near(herm.hermval3d(1, 1, 1, c):item(), 5, 1e-9)
  assert_near(herm.hermval3d(0, 0, 0, 7):item(), 7, 1e-9)
end)
