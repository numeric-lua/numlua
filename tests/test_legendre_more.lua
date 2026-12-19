--
-- Legendre derivative/integral/line/trim/constants.
--

local numlua = require("numlua")
local leg = numlua.polynomial.legendre

test("legder differentiates Legendre series", function()
  assert_tensor(leg.legder({ 1, 2, 3 }), { 2, 9 })
  assert_tensor(leg.legder({ 1, 2, 3 }, 2), { 9 })
  assert_tensor(leg.legder({ 1, 2 }, 1, -1), { -2 })
end)

test("legint integrates Legendre series", function()
  assert_tensor(leg.legint({ 0, 1 }), { 1 / 6, 0, 1 / 3 })
  assert_near(leg.legval(0, leg.legint({ 0, 1 })):item(), 0, 1e-9)
  assert_tensor(leg.legder(leg.legint({ 1, 2, 3 })), { 1, 2, 3 })
end)

test("legline builds linear series including zero slope", function()
  assert_tensor(leg.legline(2, -3), { 2, -3 })
  assert_tensor(leg.legline(2, 0), { 2 })
  local cheb = numlua.polynomial.chebyshev
  assert_tensor(cheb.chebline(2, 0), { 2 })
end)

test("legtrim removes trailing near-zero coefficients", function()
  assert_tensor(leg.legtrim({ 1, 2, 0, 1e-12 }, 1e-9), { 1, 2 })
  assert_tensor(leg.legtrim({ 0, 0 }), { 0 })
end)

test("Legendre basis constants", function()
  assert_tensor(leg.legdomain, { -1, 1 })
  assert_tensor(leg.legzero, { 0 })
  assert_tensor(leg.legone, { 1 })
  assert_tensor(leg.legx, { 0, 1 })
end)
