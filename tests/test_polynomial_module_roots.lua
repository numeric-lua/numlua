--
-- numlua.polynomial.polynomial trim/line/fromroots/roots/companion.
--

local numlua = require("numlua")
local poly = numlua.polynomial.polynomial

test("polynomial.polytrim removes trailing near-zero coefficients", function()
  assert_tensor(poly.polytrim({ 1, 2, 0, 1e-12 }, 1e-9), { 1, 2 })
  assert_tensor(poly.polytrim({ 0, 0 }), { 0 })
end)

test("polynomial.polyline builds linear series", function()
  assert_tensor(poly.polyline(3, 2), { 3, 2 })
  assert_tensor(poly.polyline(3, 0), { 3 })
  assert_error(function() poly.polyline(0 / 0, 1) end, "finite")
end)

test("polynomial.polyfromroots builds monomial coefficients", function()
  assert_tensor(poly.polyfromroots({ -1, 1 }), { -1, 0, 1 })
  assert_tensor(poly.polyfromroots({}), { 1 })
end)

test("polynomial.polyroots returns real roots", function()
  local roots = poly.polyroots(poly.polyfromroots({ -1, 1 })):totable()
  table.sort(roots)
  assert_near(roots, { -1, 1 }, 1e-5)
  assert_shape(poly.polyroots({ 1 }), { 0 })
end)

test("polynomial.polycompanion builds companion matrix", function()
  assert_tensor(poly.polycompanion({ -1, 0, 1 }), { { 0, 1 }, { 1, 0 } })
  assert_near(poly.polycompanion({ 2, 3 }):get(1, 1), -2 / 3, 1e-9)
  assert_error(function() poly.polycompanion({ 1 }) end, "at least 1")
end)
