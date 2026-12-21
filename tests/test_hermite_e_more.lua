--
-- Probabilists' Hermite derivative/integral/line/trim/constants.
--

local numlua = require("numlua")
local he = numlua.polynomial.hermite_e

test("hermeder differentiates probabilists' Hermite series", function()
  assert_tensor(he.hermeder({ 1, 2, 3 }), { 2, 6 })
  assert_tensor(he.hermeder({ 1, 2, 3 }, 2), { 6 })
  assert_tensor(he.hermeder({ 1, 2 }, 1, -1), { -2 })
end)

test("hermeint integrates probabilists' Hermite series", function()
  assert_tensor(he.hermeint({ 1 }), { 0, 1 })
  assert_tensor(he.hermeder(he.hermeint({ 1, 2, 3 })), { 1, 2, 3 })
  assert_near(he.hermeval(0, he.hermeint({ 1, 2, 3 })):item(), 0, 1e-9)
end)

test("hermeline builds linear series", function()
  assert_tensor(he.hermeline(3, 2), { 3, 2 })
  assert_near(he.hermeval(1, he.hermeline(3, 2)):item(), 5, 1e-9)
  assert_tensor(he.hermeline(3, 0), { 3 })
end)

test("hermetrim removes trailing near-zero coefficients", function()
  assert_tensor(he.hermetrim({ 1, 2, 0, 1e-12 }, 1e-9), { 1, 2 })
  assert_tensor(he.hermetrim({ 0, 0 }), { 0 })
end)

test("probabilists' Hermite basis constants", function()
  assert_tensor(he.hermedomain, { -1, 1 })
  assert_tensor(he.hermezero, { 0 })
  assert_tensor(he.hermeone, { 1 })
  assert_tensor(he.hermex, { 0, 1 })
end)
