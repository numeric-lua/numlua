--
-- Array-like inputs for split helpers.
--

local numlua = require("numlua")

test("split accepts a table", function()
  local parts = numlua.split({ 1, 2, 3, 4 }, 2)
  assert_tensor(parts[1], { 1, 2 })
  assert_tensor(parts[2], { 3, 4 })
end)

test("array_split accepts a table", function()
  local parts = numlua.array_split({ 1, 2, 3, 4, 5 }, 3)
  assert_tensor(parts[1], { 1, 2 })
  assert_tensor(parts[2], { 3, 4 })
  assert_tensor(parts[3], { 5 })
end)

test("hsplit accepts a table", function()
  local parts = numlua.hsplit({ { 1, 2 }, { 3, 4 } }, 2)
  assert_tensor(parts[1], { { 1 }, { 3 } })
  assert_tensor(parts[2], { { 2 }, { 4 } })
end)

test("vsplit accepts a table", function()
  local parts = numlua.vsplit({ { 1, 2 }, { 3, 4 } }, 2)
  assert_tensor(parts[1], { { 1, 2 } })
  assert_tensor(parts[2], { { 3, 4 } })
end)

test("dsplit accepts a table", function()
  local parts = numlua.dsplit(
    { { { 1, 2 } }, { { 3, 4 } } }, 2)
  assert_shape(parts[1], { 2, 1, 1 })
  assert_shape(parts[2], { 2, 1, 1 })
end)
