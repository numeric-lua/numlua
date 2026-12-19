--
-- Chebyshev chebvalnd, multidimensional chebval, chebpow limits, weighted fit.
--

local numlua = require("numlua")
local cheb = numlua.polynomial.chebyshev

test("chebvalnd evaluates generic N-D series", function()
  local c2 = { { 1, 2 }, { 3, 4 } }
  assert_tensor(cheb.chebvalnd({ { 0, 1 }, { 0, 1 } }, c2),
    { 1, 10 })
  assert_near(cheb.chebvalnd({ 1, 1 }, c2):item(), 10, 1e-9)
  local c3 = { { { 1 } }, { { 2 } } }
  assert_near(cheb.chebvalnd({ 0, 0, 0 }, c3):item(), 1, 1e-9)
  assert_error(function() cheb.chebvalnd({}, c2) end, "non-empty")
end)

test("chebval handles multidimensional coefficients with tensor=true", function()
  local c = { { 1, 2 }, { 3, 4 } }
  local values = cheb.chebval({ 0, 1 }, c)
  assert_tensor(values, { { 1, 4 }, { 2, 6 } })
  assert_tensor(cheb.chebval(2, c), { 7, 10 })
end)

test("chebval multidimensional tensor=false broadcasts points", function()
  local c = { { 1, 2 }, { 3, 4 } }
  assert_tensor(cheb.chebval({ 0, 1 }, c, false), { 1, 6 })
  assert_error(function() cheb.chebval({ 0, 1 }, c, "bad") end, "boolean")
end)

test("chebpow enforces maxpower", function()
  assert_error(function() cheb.chebpow({ 0, 1 }, 3, 2) end, "too large")
  assert_tensor(cheb.chebpow({ 0, 1 }, 3, 3), { 0, 0.75, 0, 0.25 })
  assert_error(function() cheb.chebpow({ 0, 1 }, -1) end, "non-negative")
end)

test("chebfit supports weights and rcond options", function()
  local x = { 0, 0.5, -0.5, 1 }
  local y = {}
  for index = 1, #x do
    y[index] = cheb.chebval(x[index], { 1, 2, 3 }):item()
  end
  local weighted = cheb.chebfit(x, y, 2, { w = { 1, 2, 3, 4 }, rcond = 1e-12 })
  assert_near(weighted:totable(), { 1, 2, 3 }, 1e-5)
  assert_error(function() cheb.chebfit(x, y, 2, { w = { 1 } }) end,
    "same length")
end)
