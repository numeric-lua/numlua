--
-- numlua.polynomial.laguerre basic series helpers.
--

local numlua = require("numlua")
local lag = numlua.polynomial.laguerre

test("lagval evaluates Laguerre series", function()
  assert_near(lag.lagval(2, { 1, 2, 3 }):item(), -4, 1e-9)
  assert_tensor(lag.lagval({ 0, 1 }, { 1, 2, 3 }), { 6, -0.5 })
end)

test("lagadd pads coefficient lists", function()
  assert_tensor(lag.lagadd({ 1, 2 }, { 3, 4, 5 }), { 4, 6, 5 })
end)

test("lagsub subtracts coefficient lists", function()
  assert_tensor(lag.lagsub({ 1, 2 }, { 3 }), { -2, 2 })
end)

test("lagmulx multiplies by x", function()
  assert_tensor(lag.lagmulx({ 1 }), { 1, -1 })
  assert_tensor(lag.lagmulx({ 0, 1 }), { -1, 3, -2 })
  assert_near(lag.lagval(2, lag.lagmulx({ 0, 1 })):item(), -2, 1e-9)
end)

test("lagvander builds Laguerre Vandermonde matrices", function()
  assert_tensor(lag.lagvander({ 0, 1 }, 2),
    { { 1, 1, 1 }, { 1, 0, -0.5 } })
  assert_tensor(lag.lagvander(1, 1), { 1, 0 })
end)
