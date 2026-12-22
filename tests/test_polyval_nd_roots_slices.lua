--
-- polynomial.polyval multidim/fromroots and s_/index_exp slices.
--

local numlua = require("numlua")
local poly = numlua.polynomial.polynomial

test("polynomial.polyval multidimensional tensor=true", function()
  local c = { { 1, 2 }, { 3, 4 } }
  assert_tensor(poly.polyval({ 2, 3 }, c), { { 7, 10 }, { 10, 14 } })
  assert_tensor(poly.polyval(2, c), { 7, 10 })
end)

test("polynomial.polyval multidimensional tensor=false", function()
  local c = { { 1, 2 }, { 3, 4 } }
  assert_tensor(poly.polyval({ 2, 3 }, c, false), { 7, 14 })
  assert_error(function() poly.polyval({ 2, 3 }, c, "bad") end, "boolean")
end)

test("polynomial.polyvalfromroots evaluates products", function()
  assert_near(poly.polyvalfromroots(2, { 1, 2, 3 }):item(), 0, 1e-9)
  assert_tensor(poly.polyvalfromroots({ 0, 1 }, { -1, 1 }), { -1, 0 })
end)

test("polynomial.polyvalfromroots multidimensional modes", function()
  local roots = { { -2, -1 }, { 0, 1 } }
  local tensor_true = poly.polyvalfromroots({ -2, 1 }, roots)
  assert_tensor(tensor_true, { { 0, 3 }, { 3, 0 } })
  local tensor_false = poly.polyvalfromroots({ -2, 1 }, roots, false)
  assert_tensor(tensor_false, { 0, 0 })
end)

test("s_ and index_exp build slice objects", function()
  assert_tensor(numlua.delete({ 1, 2, 3, 4 }, numlua.s_(2, 3)),
    { 1, 4 })
  assert_tensor(numlua.delete({ 1, 2, 3, 4 }, numlua.index_exp(2, 3)),
    { 1, 4 })
end)
