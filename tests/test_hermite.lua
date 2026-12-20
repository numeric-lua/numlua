--
-- numlua.polynomial.hermite basic series helpers.
--

local numlua = require("numlua")
local herm = numlua.polynomial.hermite

test("hermval evaluates Hermite series", function()
  assert_near(herm.hermval(2, { 1, 2, 3 }):item(), 51, 1e-9)
  assert_tensor(herm.hermval({ 0, 1 }, { 1, 2, 3 }), { -5, 11 })
end)

test("hermadd pads coefficient lists", function()
  assert_tensor(herm.hermadd({ 1, 2 }, { 3, 4, 5 }), { 4, 6, 5 })
end)

test("hermsub subtracts coefficient lists", function()
  assert_tensor(herm.hermsub({ 1, 2 }, { 3 }), { -2, 2 })
end)

test("hermmulx multiplies by x", function()
  assert_tensor(herm.hermmulx({ 1 }), { 0, 0.5 })
  assert_tensor(herm.hermmulx({ 0, 1 }), { 1, 0, 0.5 })
  assert_near(herm.hermval(2, herm.hermmulx({ 0, 1 })):item(), 8, 1e-9)
end)

test("hermvander builds Hermite Vandermonde matrices", function()
  assert_tensor(herm.hermvander({ 0, 1 }, 2),
    { { 1, 0, -2 }, { 1, 2, 2 } })
  assert_tensor(herm.hermvander(1, 1), { 1, 2 })
end)
