--
-- Array-like inputs for unstack/window/nditer/msort/take.
--

local numlua = require("numlua")

test("unstack accepts a table", function()
  local parts = numlua.unstack({ { 1, 2 }, { 3, 4 } }, 1)
  assert_tensor(parts[1], { 1, 2 })
  assert_tensor(parts[2], { 3, 4 })
end)

test("sliding_window_view accepts a table", function()
  assert_tensor(numlua.sliding_window_view({ 1, 2, 3 }, 2),
    { { 1, 2 }, { 2, 3 } })
end)

test("nditer accepts a table", function()
  local seen = {}
  for value in numlua.nditer({ 1, 2 }) do seen[#seen + 1] = value end
  assert_eq(seen[1], 1)
  assert_eq(seen[2], 2)
end)

test("msort accepts a table", function()
  assert_tensor(numlua.msort({ 3, 1, 2 }), { 1, 2, 3 })
end)

test("take accepts a table input", function()
  assert_tensor(numlua.take({ 10, 20, 30 }, { 1, 3 }), { 10, 30 })
end)
