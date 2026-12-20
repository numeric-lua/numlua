--
-- Laguerre derivative/integral/line/trim/constants.
--

local numlua = require("numlua")
local lag = numlua.polynomial.laguerre

test("lagder differentiates Laguerre series", function()
  assert_tensor(lag.lagder({ 1, 2, 3 }), { -5, -3 })
  assert_tensor(lag.lagder({ 1, 2, 3 }, 2), { 3 })
  assert_tensor(lag.lagder({ 1, 2 }, 1, -1), { 2 })
end)

test("lagint integrates Laguerre series", function()
  assert_tensor(lag.lagint({ 1 }), { 1, -1 })
  assert_tensor(lag.lagder(lag.lagint({ 1, 2, 3 })), { 1, 2, 3 })
  assert_near(lag.lagval(0, lag.lagint({ 1, 2, 3 })):item(), 0, 1e-9)
end)

test("lagline builds linear series", function()
  assert_tensor(lag.lagline(3, 2), { 5, -2 })
  assert_near(lag.lagval(1, lag.lagline(3, 2)):item(), 5, 1e-9)
  assert_tensor(lag.lagline(3, 0), { 3 })
end)

test("lagtrim removes trailing near-zero coefficients", function()
  assert_tensor(lag.lagtrim({ 1, 2, 0, 1e-12 }, 1e-9), { 1, 2 })
  assert_tensor(lag.lagtrim({ 0, 0 }), { 0 })
end)

test("Laguerre basis constants", function()
  assert_tensor(lag.lagdomain, { 0, 1 })
  assert_tensor(lag.lagzero, { 0 })
  assert_tensor(lag.lagone, { 1 })
  assert_tensor(lag.lagx, { 1, -1 })
end)
