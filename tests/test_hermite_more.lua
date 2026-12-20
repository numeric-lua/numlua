--
-- Hermite derivative/integral/line/trim/constants.
--

local numlua = require("numlua")
local herm = numlua.polynomial.hermite

test("hermder differentiates Hermite series", function()
  assert_tensor(herm.hermder({ 1, 2, 3 }), { 4, 12 })
  assert_tensor(herm.hermder({ 1, 2, 3 }, 2), { 24 })
  assert_tensor(herm.hermder({ 1, 2 }, 1, -1), { -4 })
end)

test("hermint integrates Hermite series", function()
  assert_tensor(herm.hermint({ 1 }), { 0, 0.5 })
  assert_tensor(herm.hermder(herm.hermint({ 1, 2, 3 })), { 1, 2, 3 })
  assert_near(herm.hermval(0, herm.hermint({ 1, 2, 3 })):item(), 0, 1e-9)
end)

test("hermline builds linear series", function()
  local line = herm.hermline(3, 2)
  assert_tensor(line, { 3, 1 })
  assert_near(herm.hermval(1, line):item(), 5, 1e-9)
  assert_tensor(herm.hermline(3, 0), { 3 })
end)

test("hermtrim removes trailing near-zero coefficients", function()
  assert_tensor(herm.hermtrim({ 1, 2, 0, 1e-12 }, 1e-9), { 1, 2 })
  assert_tensor(herm.hermtrim({ 0, 0 }), { 0 })
end)

test("Hermite basis constants", function()
  assert_tensor(herm.hermdomain, { -1, 1 })
  assert_tensor(herm.hermzero, { 0 })
  assert_tensor(herm.hermone, { 1 })
  assert_tensor(herm.hermx, { 0, 0.5 })
end)
