--
-- Chebyshev basis conversion and fromroots.
--

local numlua = require("numlua")
local cheb = numlua.polynomial.chebyshev

test("cheb2poly converts to ascending power basis", function()
  assert_tensor(cheb.cheb2poly({ 0, 1, 2, 3 }), { -2, -8, 4, 12 })
  assert_tensor(cheb.cheb2poly({ 1 }), { 1 })
end)

test("poly2cheb converts ascending power coefficients", function()
  assert_tensor(cheb.poly2cheb({ 0, 1, 2, 3 }), { 1, 3.25, 1, 0.75 })
  assert_tensor(cheb.poly2cheb(cheb.cheb2poly({ 1, 2, 3 })),
    { 1, 2, 3 })
end)

test("chebfromroots builds the expected series", function()
  assert_tensor(cheb.chebfromroots({ -1, 0, 1 }), { 0, -0.25, 0, 0.25 })
  assert_tensor(cheb.chebfromroots({ 2, 2 }), { 4.5, -4, 0.5 })
end)

test("chebfromroots handles empty roots and delegates to cheb2poly", function()
  assert_tensor(cheb.chebfromroots({}), { 1 })
  local poly = cheb.cheb2poly({ 1, 2, 3 })
  assert_tensor(cheb.poly2cheb(poly), { 1, 2, 3 })
end)
