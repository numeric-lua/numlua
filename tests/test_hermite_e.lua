--
-- numlua.polynomial.hermite_e basic series helpers.
--

local numlua = require("numlua")
local he = numlua.polynomial.hermite_e

test("hermeval evaluates probabilists' Hermite series", function()
  assert_near(he.hermeval(2, { 1, 2, 3 }):item(), 14, 1e-9)
  assert_tensor(he.hermeval({ 0, 1 }, { 1, 2, 3 }), { -2, 3 })
end)

test("hermeadd pads coefficient lists", function()
  assert_tensor(he.hermeadd({ 1, 2 }, { 3, 4, 5 }), { 4, 6, 5 })
end)

test("hermesub subtracts coefficient lists", function()
  assert_tensor(he.hermesub({ 1, 2 }, { 3 }), { -2, 2 })
end)

test("hermemulx multiplies by x", function()
  assert_tensor(he.hermemulx({ 1 }), { 0, 1 })
  assert_tensor(he.hermemulx({ 0, 1 }), { 1, 0, 1 })
  assert_near(he.hermeval(2, he.hermemulx({ 0, 1 })):item(), 4, 1e-9)
end)

test("hermevander builds probabilists' Hermite Vandermonde matrices", function()
  assert_tensor(he.hermevander({ 0, 1 }, 2),
    { { 1, 0, -1 }, { 1, 1, 0 } })
  assert_tensor(he.hermevander(1, 1), { 1, 1 })
end)
