--
-- Array-like inputs for bitwise operations.
--

local numlua = require("numlua")

test("bitwise_and accepts tables", function()
  assert_tensor(numlua.bitwise_and({ 6, 5 }, { 3, 3 }), { 2, 1 })
end)

test("bitwise_or accepts tables", function()
  assert_tensor(numlua.bitwise_or({ 4, 1 }, { 1, 2 }), { 5, 3 })
end)

test("bitwise_xor accepts tables", function()
  assert_tensor(numlua.bitwise_xor({ 5, 3 }, { 3, 1 }), { 6, 2 })
end)

test("shifts accept tables", function()
  assert_tensor(numlua.left_shift({ 1, 2 }, { 2, 3 }), { 4, 16 })
  assert_tensor(numlua.right_shift({ 8, 16 }, { 2, 3 }), { 2, 2 })
end)

test("invert and bitwise_count accept tables", function()
  assert_tensor(numlua.invert({ 0, -1 }), { -1, 0 })
  assert_tensor(numlua.bitwise_count({ 7, 8 }), { 3, 1 })
end)
