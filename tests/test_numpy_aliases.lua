--
-- NumPy-compatible reduction/rounding aliases.
--

local numlua = require("numlua")

test("amax and amin accept tables", function()
  assert_eq(numlua.amax({ 1, 5, 3 }):item(), 5)
  assert_eq(numlua.amin({ 4, 1, 3 }):item(), 1)
end)

test("product accepts a table", function()
  assert_eq(numlua.product({ 2, 3, 4 }):item(), 24)
end)

test("cumproduct accepts a table", function()
  assert_tensor(numlua.cumproduct({ 2, 3, 4 }), { 2, 6, 24 })
end)

test("round_ accepts a table", function()
  assert_tensor(numlua.round_({ 1.6, -1.6 }), { 2, -2 })
end)

test("aliases preserve table conversion", function()
  assert_eq(numlua.dtype(numlua.amax({ 1, 2 })), numlua.dtype({ 1, 2 }))
end)
