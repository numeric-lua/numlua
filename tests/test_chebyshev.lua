--
-- numlua.polynomial.chebyshev basic series operations.
--

local numlua = require("numlua")
local cheb = numlua.polynomial.chebyshev

test("chebval evaluates Chebyshev series", function()
  -- 1 + 2*x + 3*T2(x) = 6*x^2 + 2*x - 2
  assert_near(cheb.chebval(2, { 1, 2, 3 }):item(), 26, 1e-9)
  assert_tensor(cheb.chebval({ 0, 1, -1 }, { 1, 0, 1 }),
    { 0, 2, 2 })
end)

test("chebadd pads coefficient lists", function()
  assert_tensor(cheb.chebadd({ 1, 2 }, { 3 }), { 4, 2 })
end)

test("chebsub subtracts coefficient lists", function()
  assert_tensor(cheb.chebsub({ 1, 2, 3 }, { 3 }), { -2, 2, 3 })
end)

test("chebmul uses T_m*T_n identities", function()
  local product = cheb.chebmul({ 0, 1 }, { 0, 1 })
  assert_tensor(product, { 0.5, 0, 0.5 })
  assert_near(cheb.chebval(2, product):item(), 4, 1e-9)
end)

test("chebder differentiates Chebyshev series", function()
  -- T2' = 4*T1
  assert_tensor(cheb.chebder({ 1, 2, 3 }), { 2, 12 })
  -- second derivative of 3*T2 is 12*T0
  assert_tensor(cheb.chebder({ 1, 2, 3 }, 2), { 12 })
  assert_error(function() cheb.chebder({ 1 }, -1) end, "non-negative")
end)
