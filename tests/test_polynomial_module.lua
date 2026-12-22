--
-- numlua.polynomial.polynomial ascending power-basis basics.
--

local numlua = require("numlua")
local poly = numlua.polynomial.polynomial

test("polynomial.polyval uses ascending coefficients", function()
  assert_near(poly.polyval(2, { 1, 2, 3 }):item(), 17, 1e-9)
  assert_tensor(poly.polyval({ 0, 1 }, { 1, 2, 3 }), { 1, 6 })
end)

test("polynomial.polyadd pads coefficient lists", function()
  assert_tensor(poly.polyadd({ 1, 2 }, { 3, 4, 5 }), { 4, 6, 5 })
end)

test("polynomial.polysub subtracts coefficient lists", function()
  assert_tensor(poly.polysub({ 1, 2 }, { 3 }), { -2, 2 })
end)

test("polynomial.polymulx multiplies by x", function()
  assert_tensor(poly.polymulx({ 1, 2, 3 }), { 0, 1, 2, 3 })
  assert_tensor(poly.polymulx({ 0 }), { 0 })
end)

test("polynomial.polyvander builds power Vandermonde matrices", function()
  assert_tensor(poly.polyvander({ 0, 1, 2 }, 2),
    { { 1, 0, 0 }, { 1, 1, 1 }, { 1, 2, 4 } })
  assert_tensor(poly.polyvander(2, 1), { 1, 2 })
end)
