--
-- numlua.polynomial.legendre basic series helpers.
--

local numlua = require("numlua")
local leg = numlua.polynomial.legendre

test("legval evaluates Legendre series", function()
  assert_near(leg.legval(2, { 1, 2, 3 }):item(), 21.5, 1e-9)
  assert_tensor(leg.legval({ 0, 1 }, { 1, 0, 1 }), { 0.5, 2 })
end)

test("legadd pads coefficient lists", function()
  assert_tensor(leg.legadd({ 1, 2 }, { 3, 4, 5 }), { 4, 6, 5 })
end)

test("legsub subtracts coefficient lists", function()
  assert_tensor(leg.legsub({ 1, 2 }, { 3 }), { -2, 2 })
end)

test("legmulx multiplies by x", function()
  assert_tensor(leg.legmulx({ 0, 1 }), { 1 / 3, 0, 2 / 3 })
  assert_near(leg.legval(3, leg.legmulx({ 0, 1 })):item(), 9, 1e-9)
end)

test("legvander builds Legendre Vandermonde matrices", function()
  assert_tensor(leg.legvander({ 0, 1 }, 2),
    { { 1, 0, -0.5 }, { 1, 1, 1 } })
  assert_tensor(leg.legvander(1, 1), { 1, 1 })
end)
