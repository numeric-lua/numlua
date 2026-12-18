--
-- More Chebyshev helpers: integration/division/powers/vander/trim.
--

local numlua = require("numlua")
local cheb = numlua.polynomial.chebyshev

test("chebint integrates and honors lbnd/k/scl", function()
  assert_tensor(cheb.chebint({ 1 }), { 0, 1 })
  local integrated = cheb.chebint({ 1, 2, 3 })
  assert_near(cheb.chebval(2, integrated):item(), 16, 1e-9)
  assert_tensor(cheb.chebder(integrated), { 1, 2, 3 })
  local integral = cheb.chebint({ 1, 2 }, 1, 0, 1)
  assert_near(cheb.chebval(1, integral):item(), 0, 1e-9)
  local scaled = cheb.chebint({ 1 }, 1, 0, 0, 2)
  assert_tensor(scaled, { 0, 2 })
end)

test("chebtrim removes trailing near-zero coefficients", function()
  assert_tensor(cheb.chebtrim({ 1, 2, 0, 1e-12 }, 1e-9), { 1, 2 })
  assert_tensor(cheb.chebtrim({ 0, 0 }), { 0 })
end)

test("chebdiv returns quotient and remainder", function()
  local product = cheb.chebmul({ 0, 1 }, { 0, 1 })
  local quotient, remainder = cheb.chebdiv(product, { 0, 1 })
  assert_tensor(quotient, { 0, 1 })
  assert_tensor(remainder, { 0 })
  local q2, r2 = cheb.chebdiv({ 1, 2 }, { 2 })
  assert_tensor(q2, { 0.5, 1 })
  assert_tensor(r2, { 0 })
end)

test("chebpow computes non-negative integer powers", function()
  assert_tensor(cheb.chebpow({ 0, 1 }, 0), { 1 })
  assert_tensor(cheb.chebpow({ 0, 1 }, 2), { 0.5, 0, 0.5 })
end)

test("chebvander builds Chebyshev Vandermonde matrices", function()
  assert_tensor(cheb.chebvander({ 0, 1 }, 2),
    { { 1, 0, -1 }, { 1, 1, 1 } })
  assert_tensor(cheb.chebvander(2, 1), { 1, 2 })
end)
