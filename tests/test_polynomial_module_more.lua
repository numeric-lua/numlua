--
-- numlua.polynomial.polynomial multiplication/division/calculus.
--

local numlua = require("numlua")
local poly = numlua.polynomial.polynomial

test("polynomial.polymul multiplies ascending coefficients", function()
  assert_tensor(poly.polymul({ 1, 2 }, { 3, 4 }), { 3, 10, 8 })
  local p = poly.polymul({ 1, 2, 3 }, { 2, -1 })
  assert_near(poly.polyval(0.4, p):item(),
    poly.polyval(0.4, { 1, 2, 3 }):item() *
      poly.polyval(0.4, { 2, -1 }):item(), 1e-9)
end)

test("polynomial.polydiv returns ascending quotient/remainder", function()
  local quotient, remainder = poly.polydiv({ 3, 10, 8 }, { 3, 4 })
  assert_near(quotient:totable(), { 1, 2 }, 1e-9)
  assert_near(remainder:totable(), { 0 }, 1e-9)
  assert_error(function() poly.polydiv({ 1 }, { 0 }) end, "division by zero")
end)

test("polynomial.polypow respects maxpower", function()
  assert_tensor(poly.polypow({ 1, 2 }, 0), { 1 })
  assert_tensor(poly.polypow({ 1, 2 }, 2), { 1, 4, 4 })
  assert_error(function() poly.polypow({ 1, 2 }, 3, 2) end, "too large")
  assert_shape(poly.polypow({ 1, 2 }, 3, 3), { 4 })
end)

test("polynomial.polyder differentiates ascending coefficients", function()
  assert_tensor(poly.polyder({ 1, 2, 3 }), { 2, 6 })
  assert_tensor(poly.polyder({ 1, 2, 3 }, 2), { 6 })
  assert_tensor(poly.polyder({ 1, 2 }, 1, -1), { -2 })
end)

test("polynomial.polyint integrates ascending coefficients", function()
  assert_tensor(poly.polyint({ 2, 6 }), { 0, 2, 3 })
  assert_tensor(poly.polyder(poly.polyint({ 1, 2, 3 })), { 1, 2, 3 })
  assert_near(poly.polyval(1, poly.polyint({ 2, 6 })):item(), 5, 1e-9)
end)
