--
-- numlua.polynomial.polynomial fit/conversion/2-D/3-D evaluation.
--

local numlua = require("numlua")
local poly = numlua.polynomial.polynomial
local cheb = numlua.polynomial.chebyshev

test("polynomial.polyfit recovers coefficients with options", function()
  local x = { 0, 0.5, -0.5, 1 }
  local y = {}
  for index = 1, #x do y[index] = poly.polyval(x[index], { 1, 2, 3 }):item() end
  assert_near(poly.polyfit(x, y, 2):totable(), { 1, 2, 3 }, 1e-5)
  assert_near(poly.polyfit(x, y, 2, { w = { 1, 2, 3, 4 },
    rcond = 1e-12 }):totable(), { 1, 2, 3 }, 1e-5)
end)

test("polynomial.poly2cheb/cheb2poly convert bases", function()
  assert_tensor(poly.poly2cheb({ 0, 1, 2, 3 }), { 1, 3.25, 1, 0.75 })
  assert_tensor(poly.cheb2poly({ 0, 1, 2, 3 }), { -2, -8, 4, 12 })
  assert_tensor(cheb.cheb2poly(poly.poly2cheb({ 1, 2, 3 })), { 1, 2, 3 })
end)

test("polynomial.polyval2d evaluates and pads coefficients", function()
  local c = { { 1, 2 }, { 3, 4 } }
  assert_tensor(poly.polyval2d({ 0, 1 }, { 0, 1 }, c), { 1, 10 })
  assert_near(poly.polyval2d(1, 1, c):item(), 10, 1e-9)
  assert_near(poly.polyval2d(1, 1, { 1, 2 }):item(), 3, 1e-9)
end)

test("polynomial.polyval3d evaluates and pads coefficients", function()
  local c = { { { 1 } }, { { 2 } } }
  assert_near(poly.polyval3d(1, 1, 1, c):item(), 3, 1e-9)
  assert_near(poly.polyval3d(0, 0, 0, 7):item(), 7, 1e-9)
end)
